import numpy as np

from ksp.eval import oracle_events as oe


def width_profile():
    # open 0.08 -> close at 50 (to 0.02 by 60) -> open at 150 (to 0.08 by 160) -> close at 250
    w = np.full(320, 0.08)
    w[50:60] = np.linspace(0.08, 0.02, 10)
    w[60:150] = 0.02
    w[150:160] = np.linspace(0.02, 0.08, 10)
    w[250:262] = np.linspace(0.08, 0.03, 12)
    w[262:] = 0.03
    rng = np.random.default_rng(0)
    return w + rng.normal(0, 5e-4, len(w))  # sensor noise well below the hysteresis


def test_gripper_events_from_width_hysteresis():
    ev = oe.gripper_events_from_width(width_profile())
    kinds = [e["kind"] for e in ev]
    assert kinds == ["close", "open", "close"]
    steps = [e["step"] for e in ev]
    assert abs(steps[0] - 50) <= 2 and abs(steps[1] - 150) <= 2 and abs(steps[2] - 250) <= 2
    qpos = np.stack([width_profile() / 2, -width_profile() / 2], axis=1)
    np.testing.assert_allclose(oe.gripper_width(qpos), width_profile())


def test_gripper_events_from_command_dwell():
    c = -np.ones(100)
    c[20:22] = 1     # blip shorter than dwell -> ignored
    c[40:70] = 1
    c[95:] = 1       # change near the end that persists
    ev = oe.gripper_events_from_command(c, min_dwell=3)
    assert [(e["step"], e["kind"]) for e in ev] == [(40, "close"), (70, "open"), (95, "close")]


def test_debounced_changes_and_contact():
    v = np.zeros((50, 2), bool)
    v[10:12, 0] = True  # glitch
    v[20:, 0] = True
    v[30:40, 1] = True
    ch = oe.debounced_changes(v, min_stable=5)
    assert [(e["step"], e["index"], e["value"]) for e in ch] == [(20, 0, True), (30, 1, True), (40, 1, False)]
    assert oe.contact_onsets(v[:, 1], min_stable=3) == [30]


def test_stage_achievement_next_unsatisfied_and_completion():
    stages = ["Grasp a_1", "Place a_1 b_1", "Grasp c_1", "Place c_1 d_1"]
    tr = oe.transient_flags(stages)
    np.testing.assert_array_equal(tr, [True, False, True, False])
    T = 100
    v = np.zeros((T, 4), bool)
    v[10:30, 0] = True       # holding a
    v[30:, 1] = True         # a placed (released)
    v[50:70, 2] = True       # holding c
    v[70:85, 3] = True       # c placed, then knocked off at 85
    ach = oe.stage_achievement(v, tr)
    assert ach[40, 0] and ach[40, 1] and not ach[40, 2]
    nu = oe.next_unsatisfied(ach)
    assert nu[0] == 0 and nu[15] == 1 and nu[40] == 2 and nu[60] == 3 and nu[75] == 4 and nu[90] == 2
    comp = oe.stage_completion_steps(v, tr, min_stable=5)
    assert comp == [10, 30, 50, 70]
    segs = oe.stage_segments_chunks(comp, n_chunks=5, chunk=20)
    assert segs == [(0, 0), (0, 1), (1, 2), (2, 3)]
    assert oe.stage_completion_steps(np.zeros((10, 2), bool), [True, False]) == [None, None]


def test_event_recall_tolerance():
    keep = np.zeros(10, bool)
    keep[[2, 7]] = True
    r = oe.event_recall(keep, [60, 140, 190])  # chunks 3, 7, 9
    assert r["n_events"] == 3
    np.testing.assert_allclose(r["recall"], 2 / 3)   # 3 (kept 2 within 1), 7 (exact), 9 (nearest 7 -> miss)
    np.testing.assert_allclose(r["precision"], 1.0)
    assert np.isnan(oe.event_recall(keep, [])["recall"])


def test_mutual_information_basics():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, 5000)
    assert oe.mutual_information(x, x, miller_madow=False) > 0.99
    y = rng.integers(0, 4, 5000)
    assert oe.mutual_information(x, y) < 0.01


def test_mi_keep_event_vs_index_detects_event_keeping():
    rng = np.random.default_rng(1)
    keeps, events = [], []
    for _ in range(60):
        n = int(rng.integers(12, 30))
        ev = np.sort(rng.choice(n, size=3, replace=False))
        keep = np.zeros(n, bool)
        keep[ev] = True
        keeps.append(keep)
        events.append(ev.tolist())
    res = oe.mi_keep_event_vs_index(keeps, events, n_perm=50, seed=0)
    assert res["event"]["mi_bits"] > 5 * max(res["index"]["mi_bits"], 1e-3)
    assert res["event"]["p_value"] < 0.05
    # uniform keep masks carry information about index, not events
    ukeeps = [np.isin(np.arange(len(k)), np.round(np.linspace(0, len(k) - 1, 4)).astype(int)) for k in keeps]
    res_u = oe.mi_keep_event_vs_index(ukeeps, events, n_perm=20, seed=0, index_mode="relative")
    assert res_u["event"]["mi_bits"] < res["event"]["mi_bits"]


def test_build_prompt_oracle_and_runs():
    T = 320
    w = width_profile()
    qpos = np.stack([w / 2, -w / 2], axis=1)
    stages = ["Grasp a_1", "Place a_1 b_1"]
    v = np.zeros((T, 2), bool)
    v[60:150, 0] = True
    v[160:, 1] = True
    rec = oe.build_prompt_oracle(n_frames=T, gripper_qpos=qpos, stage_values=v, stages=stages)
    assert rec["n_chunks"] == 16
    assert rec["stage_completion_steps"] == [60, 160]
    assert len(rec["gripper_event_steps"]) == 3
    assert set(rec["gripper_event_chunks"]) <= set(rec["event_chunks"])
    assert 3 in rec["event_chunks"] and 8 in rec["event_chunks"]
    runs = oe._runs(v)
    np.testing.assert_array_equal(oe.runs_to_values(runs, T), v)
