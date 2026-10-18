"""Pure tests of the KSP v7.2 evaluation additions: full-rate prompt construction from transformed ChunkedPrompts
(ksp7.eval_prompt) incl. time-warps / pauses / deletions / surgery, KSP7 trace summaries, VOC, done-aware
re-localization, key-swap metrics, eval_run ksp7 argument checks and the analysis CLI on fake ksp7 runs."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ksp.data import timewarp as tw
from ksp.eval import analysis as an
from ksp.eval import attention as att
from ksp.eval import oracle_events as oe
from ksp.eval import prompt_transforms as pt
from ksp.tests.test_eval_analysis import base_log
from ksp.tests.test_eval_pipeline import _load
from ksp7 import eval_prompt as ep
from ksp7.prompt_plan import plan_prompt


def demo(T=200, close_at=85, open_at=165, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10), np.float32)
    a[:, :3] = 0.01 + rng.normal(0, 0.001, (T, 3))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1.0
    a[close_at:open_at, 9] = 1.0
    return a


def fake_accessor(T, tag=0):
    """Frame accessor whose values encode (source tag, frame): rgb (F, 3, 4, 4) in [0, 1], low-dim raw."""
    def get(frames):
        f = np.asarray(frames, np.int64)
        if f.size and (f.min() < 0 or f.max() >= T):
            raise IndexError("frame outside the episode")
        rgb = np.broadcast_to((f / 1000.0)[:, None, None, None], (len(f), 3, 4, 4)).astype(np.float32)
        return dict(agentview_rgb=rgb.copy(), ee_pos=np.stack([f, np.full(len(f), tag), f * 0], 1).astype(np.float32),
                    gripper_states=np.zeros((len(f), 2), np.float32))
    return get


def assert_raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


# ---------------------------------------------------------------------------------------------------- prompts


def test_step_frames_follow_every_transform():
    a = demo()
    ev = [85, 165]
    for name, params in (("identity", None), ("speed_0.25", None), ("speed_4", None), ("piecewise_out", None),
                         ("pause_long", None), ("delete_event", None), ("delete_transit", None),
                         ("keep", dict(method="uniform", fraction=0.3, application="delete"))):
        cp = pt.apply_transform(name, a, seed=7, params=params, event_steps=ev)
        assert cp.step_frames is not None and cp.step_frames.shape == (cp.n_chunks, 20), name
        assert (cp.step_frames[:, 0] == cp.frames).all(), name
        acts, frames, srcs, pad = ep.full_rate_sequence(cp)
        assert (srcs == 0).all() and not pad.any(), name
        assert np.allclose(acts.reshape(-1)[:], cp.actions.reshape(-1, 10)[:len(acts)].reshape(-1)), name
        if "warp" in cp.meta:
            w = cp.meta["warp"]
            spec = tw.WarpSpec(boundaries=w["boundaries"], speeds=w["speeds"], pauses=[tuple(p) for p in w["pauses"]],
                               offset=w["offset"])
            warped, wf = tw.warp_actions(a.astype(np.float64), spec)
            assert len(acts) == len(warped) and (frames == wf).all(), name
            assert np.allclose(acts, warped.astype(np.float32), atol=1e-6), name
    # resample keeps the full-rate map of the kept chunks
    cp = pt.apply_transform("speed_0.25", a, seed=7)
    rs, _ = pt.handle_overlength(cp, 30, "resample")
    assert (rs.step_frames == cp.step_frames[rs.meta["resample_kept_chunks"]]).all()
    # transform records stay JSON-serializable and do not carry the per-step map
    rec = pt.transform_record(cp)
    json.dumps(rec)
    assert "step_frames" not in rec


def test_ksp7_prompt_time_warp_maps_planned_frames_to_source():
    a = demo()
    cp = pt.apply_transform("speed_0.5", a, seed=3)
    prompt, plan, info = ep.build_ksp7_prompt(cp, [fake_accessor(len(a))])
    warped, wf = tw.warp_actions(a.astype(np.float64), tw.global_speed_spec(len(a), 0.5))
    ref = plan_prompt(warped.astype(np.float32), 20, event_offset=4)
    assert plan.n == cp.n_chunks == ref.n and (plan.frame_steps == ref.frame_steps).all()
    assert (plan.event_steps == ref.event_steps).all() and (plan.post_index == ref.post_index).all()
    # observations are read at the SOURCE frames of the planned (warped-domain) steps
    src = wf[plan.frame_steps]
    assert prompt["obs"]["ee_pos"].shape == (1, len(plan.frame_steps), 3)
    assert (prompt["obs"]["ee_pos"][0, :, 0] == src).all()
    assert prompt["obs"]["agentview_rgb"].shape == (1, len(src), 3, 4, 4)
    np.testing.assert_allclose(prompt["obs"]["agentview_rgb"][0, :, 0, 0, 0], src / 1000.0, rtol=1e-6)
    # the gripper close at source step 85 is an event at warped step ~170 (+4 offset) whose frame is ~85 + 2
    ev = plan.event_steps[plan.event_steps >= 0]
    k = int(np.argmin(np.abs(ev - 174)))
    assert abs(int(ev[k]) - 174) <= 2 and abs(int(wf[ev[k]]) - 87) <= 1
    # actions are the RAW warped chunks (identical to the BPP prompt of the same transform), batch dim 1
    assert prompt["action"].shape == (1, plan.n * 20, 10) and prompt["action"].dtype == np.float32
    assert np.allclose(prompt["action"][0], cp.actions.reshape(-1, 10))
    md = prompt["metadata"]
    assert md["ksp7_n"].shape == (1, 1) and int(md["ksp7_n"][0, 0]) == plan.n
    assert md["ksp7_post_index"].shape == (1, plan.n) and md["ksp7_changepoint"].shape == (1, plan.n)
    assert md["ksp7_post_index"].max() < len(plan.frame_steps)
    assert info["n"] == plan.n and info["n_frames"] == len(plan.frame_steps) and info["source_frames"] == src.tolist()
    assert not info["exceeds_rank_table"]
    json.dumps(info)


def test_ksp7_prompt_out_of_range_tempo_and_pause_exceed_rank_table():
    a = demo()
    cp = pt.apply_transform("speed_0.25", a, seed=3)
    _, plan, info = ep.build_ksp7_prompt(cp, [fake_accessor(len(a))])
    assert plan.n == 40 and not info["exceeds_rank_table"]
    long = demo(T=400, close_at=150, open_at=300)
    cp = pt.apply_transform("speed_0.25", long, seed=3)
    _, plan, info = ep.build_ksp7_prompt(cp, [fake_accessor(len(long))])
    assert plan.n == 80 and info["exceeds_rank_table"]        # no 50-chunk limit; ranks clamp in the encoder
    cp = pt.apply_transform("pause_long", a, seed=3, event_steps=[85, 165])
    prompt, plan, info = ep.build_ksp7_prompt(cp, [fake_accessor(len(a))])
    # pause steps are zero-motion dwell candidates; their frames repeat the paused source frame
    acts, frames, _, _ = ep.full_rate_sequence(cp)
    paused = np.flatnonzero(np.abs(acts[:, :3]).sum(1) == 0)
    assert len(paused) >= 200 and (np.diff(frames[paused]) >= 0).all()
    assert (prompt["obs"]["ee_pos"][0, :, 0] == frames[plan.frame_steps]).all()


def test_ksp7_prompt_deletion_concatenates_kept_chunks():
    a = demo()
    cp = pt.apply_transform("delete_event", a, seed=5, event_steps=[85, 165])
    kept = cp.meta["kept_chunks"]
    acts, frames, _, _ = ep.full_rate_sequence(cp)
    want = np.concatenate([np.arange(c * 20, min((c + 1) * 20, len(a))) for c in kept])
    assert (frames == want).all() and np.allclose(acts, a[want])
    prompt, plan, _ = ep.build_ksp7_prompt(cp, [fake_accessor(len(a))])
    assert plan.n == len(kept) and (prompt["obs"]["ee_pos"][0, :plan.n, 0] == np.asarray(kept) * 20).all()


def test_ksp7_prompt_surgery_two_sources_and_mid_padding():
    a, b = demo(T=190), demo(T=170, close_at=70, open_at=150, seed=1)
    km_a = pt.key_mask_from_events([85, 165], 10)
    km_b = pt.key_mask_from_events([70, 150], 9)
    cp = pt.prompt_surgery(a, b, mode="swap_keys", key_mask_a=km_a, key_mask_b=km_b)
    prompt, plan, info = ep.build_ksp7_prompt(cp, [fake_accessor(len(a), 0), fake_accessor(len(b), 1)])
    tags = prompt["obs"]["ee_pos"][0, :, 1]
    assert set(np.unique(tags).tolist()) == {0.0, 1.0}
    assert (tags[:plan.n] == cp.sources).all() and (prompt["obs"]["ee_pos"][0, :plan.n, 0] == cp.frames).all()
    assert np.allclose(prompt["action"][0], cp.actions.reshape(-1, 10))
    # hand-made prompt with a zero-padded partial chunk in the middle: kept as a zero-action hold
    sf = np.arange(60).reshape(3, 20)
    sf[1, 10:] = -1
    cp2 = pt.ChunkedPrompt(actions=np.ones((3, 20, 10), np.float32), frames=sf[:, 0].copy(), sources=np.zeros(3, np.int64),
                           source_chunks=np.arange(3), step_frames=sf)
    cp2.actions[1, 10:] = 0
    cp2.validate()
    acts, frames, _, pad = ep.full_rate_sequence(cp2)
    assert len(acts) == 60 and pad.sum() == 10 and (frames[30:40] == 29).all()
    sf3 = sf.copy()
    sf3[2, 5:] = -1
    cp3 = pt.ChunkedPrompt(actions=cp2.actions, frames=sf3[:, 0].copy(), sources=np.zeros(3, np.int64),
                           source_chunks=np.arange(3), step_frames=sf3)
    assert len(ep.full_rate_sequence(cp3)[0]) == 45                 # trailing padding dropped


def test_resolve_plan_config():
    cfg = ep.resolve_plan_config(dict(event_offset=0))
    assert cfg["event_offset"] == 0 and cfg["chunk"] == 20 and cfg["use_events"] is True
    assert_raises(ValueError, ep.resolve_plan_config, dict(bogus=1))
    no_step = pt.ChunkedPrompt(actions=np.zeros((1, 20, 10), np.float32), frames=np.zeros(1, np.int64),
                               sources=np.zeros(1, np.int64), source_chunks=np.zeros(1, np.int64))
    assert_raises(ValueError, ep.full_rate_sequence, no_step)


# ---------------------------------------------------------------------------------------------------- trace / metrics


def test_summarize_ksp7_calls_maps_keys_and_done():
    kept = [0, 2, 5]
    rows = [dict(belief=np.array([0.7, 0.2, 0.05, 0.05]), prior=np.array([0.4, 0.4, 0.1, 0.1]),
                 window=np.array([0.5, 0.5, 0, 0]), match=np.array([0.1, 0.2, 0.3]),
                 ego_fraction=np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])),
            dict(belief=np.array([0.0, 0.1, 0.2, 0.7]), prior=np.array([0.1, 0.1, 0.6, 0.2]),
                 window=np.array([0, 0, 1.0, 0]), match=np.array([0.1, 0.2, 0.3]),
                 ego_fraction=np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])),
            dict(belief=np.ones(5) / 5, prior=np.ones(5) / 5, window=np.ones(5) / 5)]   # wrong key count
    s = att.summarize_ksp7_calls([0, 12, 24], rows, kept, 7)
    assert s["belief"].dtype == np.float16 and s["belief"].shape == (3, 7)
    np.testing.assert_allclose(s["belief"][0].astype(float), [0.7, 0, 0.2, 0, 0, 0.05, 0], atol=1e-3)
    assert list(s["belief_argmax_key"][:2]) == [0, 3] and list(s["belief_argmax_chunk"][:2]) == [0, -1]
    assert s["prior_argmax_chunk"][1] == 5 and abs(float(s["belief_done"][1]) - 0.7) < 1e-3
    np.testing.assert_allclose(s["belief_erank"][0], 0.7 + 0.4 + 0.15 + 0.2, atol=1e-6)
    np.testing.assert_allclose(s["belief_erank"][1], 0.2 + 0.6 + 2.8, atol=1e-6)
    assert np.isnan(s["match"][0, 1]) and abs(float(s["match"][0, 5]) - 0.3) < 1e-3
    assert s["ego_fraction"].shape == (3, 7, 2) and abs(float(s["ego_fraction"][0, 5, 0]) - 0.9) < 1e-3
    assert np.isnan(s["belief"][2]).all() and "mapping_error" in s and list(s["K"]) == [3, 3, 4]
    s1 = att.summarize_ksp7_calls([0], rows[:1], kept, 7)
    assert "match" in s1 and "mapping_error" not in s1
    s0 = att.summarize_ksp7_calls([0], [{k: rows[0][k] for k in ("belief", "prior", "window")}], kept, 7)
    assert "match" not in s0 and "ego_fraction" not in s0
    assert att.expected_rank(np.array([0, 0, 1.0])) == 3.0 and np.isnan(att.expected_rank(np.zeros(3)))


def test_voc_trial_and_statistics():
    t = np.arange(10) * 12
    up = dict(ksp7_t=t, ksp7_K=np.full(10, 4), ksp7_belief_erank=np.linspace(1, 5, 10).astype(np.float32),
              ksp7_prior_erank=np.linspace(5, 1, 10).astype(np.float32),
              ksp7_belief_argmax_key=np.r_[np.zeros(8), [4, 4]].astype(np.int16))
    m = dict(status="ok", success=True, task_uid="a", trial_id="a/0")
    r = an.trial_voc(m, up)
    assert abs(r["voc"]["belief"] - 1.0) < 1e-9 and abs(r["voc"]["prior"] + 1.0) < 1e-9
    r = an.trial_voc(m, up, exclude_done_calls=True)
    assert abs(r["voc"]["belief"] - 1.0) < 1e-9
    flat = dict(up, ksp7_belief_erank=np.ones(10, np.float32))
    assert np.isnan(an.trial_voc(m, flat)["voc"]["belief"])
    assert an.trial_voc(m, dict(belief_t=t)) is None
    trials = [(m, up), (dict(m, success=False, task_uid="b"), up), (dict(m, perturbation=dict(kind="P1")), flat),
              (m, flat)]
    s = an.voc_statistics(trials, n_boot=50)
    assert s["n_trials"] == 3 and s["sources"]["belief"]["n_undefined"] == 1
    assert abs(s["sources"]["belief"]["voc"]["mean"] - 1.0) < 1e-9 and abs(s["sources"]["belief"]["voc_failure"] - 1) < 1e-9
    assert an.voc_statistics(trials, clean_only=False, n_boot=50)["n_trials"] == 4


def test_ksp7_relocalization_done_argmax_is_miss():
    a = base_log(240)
    a["stage_values"][30:, 0] = True
    C = 20
    chunks = np.zeros((C, 10))
    done = np.zeros(C)
    for c in range(C):
        chunks[c, 0 if c * 12 <= 30 else 6] = 0.8
    done[18:] = 0.9
    a.update(ksp7_t=np.arange(C) * 12, ksp7_belief=chunks.astype(np.float16), ksp7_belief_done=done.astype(np.float16))
    m = dict(status="ok", success=False, task_uid="t", trial_id="t/0", stages=["Grasp bowl_1", "Place bowl_1 plate_1"],
             prompt_oracle=dict(stage_segments_chunks=[[0, 3], [3, 7]]))
    h = an.call_stage_hits(m, a, chunks, np.arange(C) * 12, done=done)
    assert h["done_argmax"][18:].all() and not h["hit"][18:].any() and not h["wrong"][18:].any()
    assert h["valid"].all() and (h["argmax_source_chunk"][18:] == -1).all()
    r = an.trial_relocalization_sources(m, a, sources=["ksp7_belief", "belief"])
    x = r["sources"]["ksp7_belief"]
    assert abs(x["accuracy"] - 0.9) < 1e-12 and abs(x["done_argmax_rate"] - 0.1) < 1e-12
    assert "belief" not in r["sources"]
    # without the done array the same calls are plain hits (backward compatible behaviour)
    h0 = an.call_stage_hits(m, a, chunks, np.arange(C) * 12)
    assert h0["hit"].all() and "done_argmax" in h0 and not h0["done_argmax"].any()


def test_key_swap_change():
    a = np.zeros((16, 10))
    a[:, 0] = 0.01
    a[:, 9] = -1
    z = an.key_swap_change(a, a)
    assert z["l2"] == 0 and z["rel_l2"] == 0 and abs(z["cos_dir"] - 1) < 1e-12 and z["gripper_flip_frac"] == 0
    b = a.copy()
    b[:, 0] = -0.01
    b[8:, 9] = 1
    z = an.key_swap_change(a, b)
    assert abs(z["angle_deg"] - 180) < 1e-6 and z["gripper_flip_frac"] == 0.5 and z["rel_l2"] > 0.3
    assert_raises(ValueError, an.key_swap_change, a, b[:8])


# ---------------------------------------------------------------------------------------------------- pipeline


def ksp7_run(root: Path, label: str, *, perturb=False, success_fn=lambda i: i % 2 == 0, key_swap=False,
             transform="identity"):
    er = _load("eval_run")
    run_dir = root / label
    task_dir = run_dir / "trials" / "task_a_demo"
    task_dir.mkdir(parents=True)
    actions = demo(T=200, close_at=61, open_at=140)
    oracle_rec = oe.build_prompt_oracle(
        n_frames=200, gripper_command=np.where((np.arange(200) > 60) & (np.arange(200) < 140), 1.0, -1.0),
        stage_values=np.stack([(np.arange(200) >= 61) & (np.arange(200) < 140), np.arange(200) >= 141], 1),
        stages=["Grasp bowl_1", "Place bowl_1 plate_1"])
    oracle = {"ep0": oracle_rec}
    args = SimpleNamespace(wrong_task_prompt=False, policy_kind="ksp7", seed=2, key_swap=key_swap)
    rows = []
    for i in range(6):
        cp = pt.apply_transform(transform, actions, seed=pt.transform_seed(2, "task_a", "ep0"))
        _, plan_obj, info = ep.build_ksp7_prompt(cp, [fake_accessor(200)])
        plan = dict(init_index=i, prompt_index=0, prompt_episode_uid="ep0", status="ok", reason=None, cp=cp,
                    partner=None, ksp7_prompt=info)
        if key_swap:
            plan["key_swap"] = dict(swap_task_uid="task_b", swap_prompt_index=0, swap_prompt_episode_uid="epB",
                                    status="ok", reason=None, n_chunks=8)
        n = cp.n_chunks
        kept = list(range(0, n, 2))
        K = len(kept)
        trows = []
        for c in range(20):
            b = np.full(K + 1, 0.02)
            b[0 if c * 12 <= 30 else 3] = 0.9
            if c >= 18:
                b[K] = 0.95
            trows.append(dict(belief=b / b.sum(), prior=b / b.sum(), window=b / b.sum(), match=np.linspace(0, 1, K),
                              ego_fraction=np.full((K, 2), 0.5)))
        log = base_log(240)
        log["stage_values"][30:, 0] = True
        res = dict(success=success_fn(i), max_reward=float(success_fn(i)), env_steps_total=240,
                   first_action=np.full((16, 10), 0.01), num_available_actions=None,
                   ksp_compiled=dict(keep=[k in kept for k in range(n)], kept_indices=kept, n_chunks=n, K=K,
                                     max_rank=50, rank_clamped=False),
                   ksp7=att.summarize_ksp7_calls(np.arange(20) * 12, trows, kept, n),
                   log=dict(arrays=log, describe=dict(stages=["Grasp bowl_1", "Place bowl_1 plate_1"],
                                                     object_names=["bowl_1", "plate_1", "cheese_1"],
                                                     place_target_names=["plate_1"], goal_atoms=[["on", "bowl_1", "plate_1"]],
                                                     alt_goal_atoms=[]),
                            errors={}, perturbation=dict(kind="P1", applied=True, triggered=True, trigger_step=100,
                                                         stage_index=0) if perturb else None))
        if key_swap:
            sw = np.full((16, 10), 0.01)
            sw[:, :3] = -0.01 * (i + 1)
            res["key_swap"] = dict(first_action=sw, compiled=dict(K=4, kept_indices=[0, 2, 4, 6]),
                                   trace=dict(belief=np.array([0.1, 0.6, 0.1, 0.1, 0.1]), prior=np.ones(5) / 5,
                                              kept_indices=np.array([0, 2, 4, 6])))
        rows.append(er.write_trial(task_dir, dict(task_uid="task_a"), plan, res, args, label, transform, oracle, None,
                                   ["Grasp bowl_1", "Place bowl_1 plate_1"], "task_a"))
    summary = er.summarize(rows, label, 100)
    (run_dir / "run.json").write_text(json.dumps(dict(label=label)))
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir


def test_ksp7_logging_and_analysis_commands():
    ea = _load("eval_analyze")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean = ksp7_run(root, "k7_clean", success_fn=lambda i: i < 5)
        p1 = ksp7_run(root, "k7_p1", perturb=True, success_fn=lambda i: i < 3)
        ks = ksp7_run(root, "k7_keyswap", key_swap=True)
        warp = ksp7_run(root, "k7_speed_0.25", transform="speed_0.25")
        meta = json.loads((clean / "trials/task_a_demo/init_000.json").read_text())
        s = meta["ksp7_summary"]
        assert s["belief_argmax_chunk"][3] == 6 and s["belief_argmax_chunk"][19] == -1 and len(s["t"]) == 20
        assert s["voc_belief"] > 0.5 and meta["ksp7_prompt"]["n"] == 10
        assert meta["ksp_keep_event_recall"]["recall"] is not None
        z = np.load(clean / "trials/task_a_demo/init_000.npz")
        assert z["ksp7_belief"].shape == (20, 10) and z["ksp7_belief_done"].shape == (20,)
        assert z["ksp7_ego_fraction"].shape == (20, 10, 2) and "attn_chunks" not in z
        wm = json.loads((warp / "trials/task_a_demo/init_000.json").read_text())
        assert wm["ksp7_prompt"]["n"] == 40 and wm["transform"]["n_chunks"] == 40
        km = json.loads((ks / "trials/task_a_demo/init_002.json").read_text())
        assert abs(km["key_swap"]["metrics"]["angle_deg"] - 180) < 1e-6 and km["key_swap"]["swap_task_uid"] == "task_b"
        assert km["key_swap"]["first_call"]["swap_belief_K"] == 4 and "true_belief_erank" in km["key_swap"]["first_call"]
        assert "key_swap_first_action" in np.load(ks / "trials/task_a_demo/init_002.npz")
        out = root / "o.json"
        ea.main(["--out", str(out), "--n-boot", "100", "relocalize", str(clean), str(p1)])
        res = json.loads(out.read_text())
        b = res["k7_clean"]["sources"]["ksp7_belief"]
        assert abs(b["accuracy"]["mean"] - 0.9) < 1e-12 and abs(b["done_argmax_rate"]["mean"] - 0.1) < 1e-12
        assert "ksp7_prior" in res["k7_clean"]["sources"] and "belief" not in res["k7_clean"]["sources"]
        assert res["k7_p1"]["sources"]["ksp7_belief"]["time_to_relocalize_steps"]["n"] == 6
        ea.main(["--out", str(out), "--n-boot", "100", "voc", str(clean), str(p1)])
        res = json.loads(out.read_text())
        assert res["k7_clean"]["sources"]["belief"]["voc"]["mean"] > 0.5 and res["k7_p1"]["n_trials"] == 0
        ea.main(["--out", str(out), "--n-boot", "100", "voc", str(p1), "--include-perturbed", "--sources", "prior"])
        assert json.loads(out.read_text())["k7_p1"]["n_trials"] == 6
        ea.main(["--out", str(out), "--n-boot", "100", "key-swap", str(ks), str(clean)])
        res = json.loads(out.read_text())
        assert res["k7_keyswap"]["n_trials"] == 6 and res["k7_keyswap"]["fraction_changed"] == 1.0
        assert res["k7_keyswap"]["swap_tasks"] == {"task_b": 6} and res["k7_clean"]["n_trials"] == 0
        ea.main(["--out", str(out), "pace", str(p1)])
        tax = json.loads(out.read_text())["k7_p1"]
        assert tax["failures"] == 3 and sum(tax["primary"].values()) == 3
        ea.main(["--out", str(out), "--n-boot", "100", "crossover", "--col", "KSP7", str(clean), str(p1)])
        t = json.loads(out.read_text())
        assert t["cells"]["clean"]["KSP7"]["reloc_sources"] == {"ksp7_belief": 6}
        assert abs(t["cells"]["clean"]["KSP7"]["relocalization_accuracy"] - 0.9) < 1e-12
        assert t["cells"]["regression:P1"]["KSP7"]["successes"] == 3


def test_eval_run_ksp7_flag_checks():
    er = _load("eval_run")
    base = dict(keep_method=None, keep_fraction=None, prompt_transform="identity", wrong_task_prompt=False,
                perturbation="none")
    assert er.condition_label(SimpleNamespace(**dict(base, key_swap=True))) == "keyswap"
    assert er.ksp7_argument_errors(SimpleNamespace(policy_kind="ksp7", keep_application="auto", overlength=None)) is None
    assert er.ksp7_argument_errors(SimpleNamespace(policy_kind="bpp")) is None
    common = ["--checkpoint", "c.ckpt", "--bpp-root", ".", "--manifest", "m.json", "--gpu", "0"]
    bad = (["--policy-kind", "ksp7", "--log-attention"],
           ["--policy-kind", "ksp7", "--keep-method", "uniform", "--keep-fraction", "0.3", "--keep-application", "override"],
           ["--policy-kind", "ksp7", "--keep-method", "bpp_attention", "--keep-fraction", "0.3"],
           ["--policy-kind", "ksp7", "--overlength", "resample"],
           ["--policy-kind", "ksp7", "--batching", "native"],
           ["--policy-kind", "ksp7", "--belief-mode", "off"],
           ["--policy-kind", "ksp7", "--key-swap", "--wrong-task-prompt"],
           ["--policy-kind", "ksp", "--key-swap"])
    with tempfile.TemporaryDirectory() as tmp:
        for extra in bad:
            out = Path(tmp) / "never"
            try:
                er.main(common + extra + ["--out", str(out)])
            except SystemExit:
                pass
            else:
                raise AssertionError(f"accepted {extra}")
            assert not out.exists()
