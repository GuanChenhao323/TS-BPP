"""Feasibility labeling, executor clamp, far-target score and the Tier 2 subset selection."""
import numpy as np

from ksp.datagen.envelope import (Envelope, achieved_motion, clamp_action, commanded_motion, demo_summary,
                                  far_target_score, gripper_events, in_box, label_steps, rank_correlation,
                                  select_infeasible_subset, x_range_from_episodes)


def _env(**kw):
    base = dict(z_table=0.9, x_range=(-0.3, 0.3))
    base.update(kw)
    return Envelope(**base)


def test_commanded_motion_scale_and_clip():
    a = np.array([[0.3, 0, 0, 0, 0, 0.1, 1], [2.0, 0, 0, 0, 0, 0, -1], [0.6, 0.8, 0, 0.06, 0.08, 0, 1]])
    dpos, drot = commanded_motion(a)
    assert np.allclose(dpos, [0.015, 0.05, 0.05])     # 2.0 clipped to 1 -> 0.05 m
    assert np.allclose(drot, [0.05, 0.0, 0.05])


def test_achieved_motion_rotation():
    p = np.array([[0, 0, 1.0], [0.01, 0, 1.0], [0.01, 0.02, 1.0]])
    ori = np.array([[0, 0, 0], [0, 0, 0.03], [0, 0, 0.1]])
    dpos, drot = achieved_motion(p, ori)
    assert np.allclose(dpos, [0, 0.01, 0.02])
    assert np.allclose(drot, [0, 0.03, 0.07], atol=1e-9)


def test_label_steps_criteria():
    env = _env()
    p = np.array([[0.0, 0.0, 1.0]] * 5)
    a = np.zeros((5, 7))
    a[1, 0] = 0.3            # exactly 0.015 m -> feasible (boundary)
    a[2, 0] = 0.31           # just above -> dpos violation
    a[3, 5] = 0.2            # 0.1 rad -> drot violation
    p[3:, 2] = 1.26          # z_max = 1.25: positions from step 3 on are above
    lab = label_steps(a, p, env)
    assert lab["dpos_ok"].tolist() == [True, True, False, True, True]
    assert lab["drot_ok"].tolist() == [True, True, True, False, True]
    # commanded target for action k starts from ee_pos[k-1]: step 3 starts at z=1.0, step 4 at 1.26
    assert lab["box_ok"].tolist() == [True, True, True, True, False]
    assert lab["action_feasible"].tolist() == [True, True, False, False, False]
    s = demo_summary(lab)
    assert s["infeasible"] and s["n_infeasible_steps"] == 3 and s["n_box_violations"] == 1


def test_label_sources_differ():
    env = _env()
    p = np.array([[0, 0, 1.0], [0.02, 0, 1.0]])
    a = np.zeros((2, 7))
    a[1, 0] = 0.2  # commanded 0.01 m, but achieved jump of 0.02 m
    assert label_steps(a, p, env, source="commanded")["action_feasible"].all()
    assert not label_steps(a, p, env, source="achieved")["action_feasible"][1]
    assert not label_steps(a, p, env, source="both")["action_feasible"][1]


def test_in_box_and_x_range():
    env = _env()
    pts = np.array([[0, 0.31, 1.0], [0, -0.3, 1.25], [0.31, 0, 1.0], [-0.3, 0, 1.0]])
    assert in_box(pts, env).tolist() == [False, True, False, True]
    r = x_range_from_episodes([np.array([[0.1, 0, 0], [-0.2, 0, 0]]), np.array([[0.25, 0, 0]])], margin_m=0.01)
    assert np.allclose(r, (-0.21, 0.26))


def test_clamp_action_bounds():
    env = _env()
    a, v = clamp_action(np.array([1.0, 0, 0, 0.5, 0, 0, 1.0]), np.zeros(3) + [0, 0, 1.0], env)
    assert np.isclose(np.linalg.norm(a[:3]) * env.pos_scale, 0.015)
    assert np.isclose(np.linalg.norm(a[3:6]) * env.rot_scale, 0.05)
    assert v["dpos"] and v["drot"] and not v["box"] and a[6] == 1.0
    a, v = clamp_action(np.array([0, 0.2, 0, 0, 0, 0, -1]), np.array([0, 0.295, 1.0]), env)
    assert v["box"] and np.isclose(0.295 + a[1] * env.pos_scale, 0.30)
    a, v = clamp_action(np.array([3.0, 0, 0, 0, 0, 0, 2.0]), None, env)
    assert v["axis_clip"] and a[6] == 1.0


def test_clamp_consistent_with_labels():
    rng = np.random.default_rng(0)
    env = _env()
    for _ in range(500):
        p = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(0.95, 1.2)])
        a = np.concatenate([rng.normal(scale=0.3, size=6), [rng.choice([-1.0, 1.0])]])
        lab = label_steps(a[None], p[None], env)
        clamped, v = clamp_action(a, p, env)
        if lab["action_feasible"][0] and not np.any(np.abs(a) > 1):
            assert np.allclose(clamped, a) and not any(v.values())
        else:
            relabel = label_steps(clamped[None], p[None], env)
            assert relabel["dpos_ok"][0] and relabel["drot_ok"][0] and relabel["box_ok"][0]


def test_far_target_score():
    p = np.zeros((10, 3))
    p[:, 0] = np.linspace(0, 0.45, 10)
    g = np.array([-1, -1, 1, 1, 1, 1, 1, -1, -1, -1], dtype=float)
    closes, opens = gripper_events(g)
    assert closes == [2] and opens == [7]
    s = far_target_score(p, g)
    assert np.isclose(s["transport_m"], 0.25) and np.isclose(s["reach_m"], 0.45) and s["score"] == s["reach_m"]


def test_rank_correlation_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, 50).astype(float)
    y = rng.normal(size=50) + x
    assert np.isclose(rank_correlation(x, y), spearmanr(x, y).statistic)


def test_select_infeasible_subset_fraction_and_correlation():
    rng = np.random.default_rng(2)
    per_task = {}
    for t in range(20):
        demos = []
        for i in range(25):
            score = rng.uniform(0, 1)
            demos.append({"episode_uid": f"t{t}::demo_{i}", "infeasible": bool(rng.random() < 0.5), "score": score})
        per_task[f"t{t}"] = demos
    out = select_infeasible_subset(per_task, target_fraction=0.3, keep_per_task=10)
    assert out["n_kept"] == 200 and abs(out["infeasible_fraction"] - 0.3) < 1e-9
    assert out["spearman_infeasible_vs_score"] > 0.5
    for s in out["selection"].values():
        assert s["n_infeasible"] == 3 and len(s["kept"]) == 10 and len(s["kept_feasible"]) == 7
    ctrl = select_infeasible_subset(per_task, target_fraction=0.3, keep_per_task=10, mode="uid")
    assert ctrl["spearman_infeasible_vs_score"] < out["spearman_infeasible_vs_score"]


def test_select_infeasible_subset_shortfall():
    per_task = {"a": [{"episode_uid": f"a{i}", "infeasible": i < 1, "score": float(i)} for i in range(10)]}
    out = select_infeasible_subset(per_task, target_fraction=0.3, keep_per_task=10)
    sel = out["selection"]["a"]
    assert sel["n_kept"] < 10 and sel["n_infeasible"] == 1 and "a" in out["shortfalls"]
