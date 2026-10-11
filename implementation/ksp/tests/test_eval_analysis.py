import numpy as np

from ksp.eval import analysis as an

STAGES = ["Grasp bowl_1", "Place bowl_1 plate_1"]
NAMES = ["bowl_1", "plate_1", "cheese_1"]


def base_log(T=120):
    obj = np.zeros((T, 3, 3))
    obj[:, 0] = [0.0, 0.0, 0.9]
    obj[:, 1] = [0.3, 0.0, 0.9]
    obj[:, 2] = [-0.2, 0.2, 0.9]
    eef = np.tile([0.0, 0.0, 1.2], (T, 1)) + np.linspace(0, 0.1, T)[:, None]
    return dict(phase=np.ones(T, int), t=np.arange(T), eef_pos=eef, eef_quat=np.tile([0, 0, 0, 1.0], (T, 1)),
                gripper_qpos=np.tile([0.04, -0.04], (T, 1)), action=np.tile([0, 0, 0, 0, 0, 0, -1.0], (T, 1)),
                reward=np.zeros(T), obj_pos=obj, obj_quat=np.tile([1.0, 0, 0, 0], (T, 3, 1)),
                grasped=np.zeros((T, 3), bool), contact=np.zeros((T, 3), bool), stage_values=np.zeros((T, 2), bool),
                goal_values=np.zeros((T, 1), bool), alt_goal_values=np.zeros((T, 0), bool),
                target_pos=np.tile([0.3, 0.0, 0.9], (T, 1, 1)), joint_values=np.zeros((T, 0)))


def meta(**kw):
    m = dict(status="ok", success=False, timeout=True, stages=STAGES, object_names=NAMES,
             place_target_names=["plate_1"], task_uid="task", init_index=0, prompt_episode_uid="ep", trial_id="x")
    m.update(kw)
    return m


def grasp_and_release(a, obj_i, t0, t1, release_xy):
    a["grasped"][t0:t1, obj_i] = True
    a["contact"][t0:t1, obj_i] = True
    a["action"][t0:t1, -1] = 1.0
    a["obj_pos"][t1:, obj_i, :2] = release_xy
    if obj_i == 0:
        a["stage_values"][t0:t1, 0] = True
    return a


def test_wrong_object():
    a = grasp_and_release(base_log(), 2, 20, 60, [-0.2, 0.2])
    assert an.classify_failure(meta(), a)["primary"] == "wrong_object"


def test_grasp_failure_attempt():
    a = base_log()
    a["eef_pos"][30:50] = [0.0, 0.0, 0.93]
    a["action"][30:50, -1] = 1.0
    a["contact"][30:35, 0] = True
    r = an.classify_failure(meta(), a)
    assert r["primary"] == "grasp_failure" and r["evidence"]["failed_grasp_attempts"] == 1


def test_wrong_place_vs_inaccuracy():
    a = grasp_and_release(base_log(), 0, 20, 60, [0.0, 0.25])
    r = an.classify_failure(meta(), a)
    assert r["primary"] == "wrong_place" and r["evidence"]["blocking_stage"] == 1
    a = grasp_and_release(base_log(), 0, 20, 60, [0.25, 0.0])
    r = an.classify_failure(meta(), a)
    assert r["primary"] == "place_inaccuracy"
    np.testing.assert_allclose(r["evidence"]["release_xy_distance_to_target_m"], 0.05)


def test_slip_during_transport_is_grasp_failure():
    a = grasp_and_release(base_log(), 0, 20, 60, [0.1, 0.0])
    a["action"][60:70, -1] = 1.0  # still commanding close when the object was lost
    assert an.classify_failure(meta(), a)["primary"] == "grasp_failure"


def test_knocked_and_stall():
    a = base_log()
    a["eef_pos"][:] = [0.0, 0.0, 1.2]
    r = an.classify_failure(meta(), a)
    assert r["primary"] == "stall_timeout" and not r["evidence"]["any_object_contact"]
    a["obj_pos"][50:, 2, 0] = -0.1  # cheese pushed 10 cm without being grasped
    a["contact"][45:50, 2] = True
    r = an.classify_failure(meta(), a)
    assert r["primary"] == "knocked_objects" and r["evidence"]["knocked"] == ["cheese_1"]


def test_step_transition_chain():
    stages = ["Grasp bowl_1", "Place bowl_1 plate_1", "Grasp cheese_1", "Place cheese_1 bowl_1"]
    a = base_log()
    a["stage_values"] = np.zeros((120, 4), bool)  # noqa
    a["target_pos"] = np.tile([0.3, 0.0, 0.9], (120, 2, 1))
    a["grasped"][10:30, 0] = True
    a["stage_values"][10:30, 0] = True
    a["stage_values"][30:, 1] = True
    m = meta(stages=stages, place_target_names=["plate_1", "bowl_1"])
    r = an.classify_failure(m, a)
    assert r["flags"]["step_transition"] and r["primary"] == "step_transition"


def test_failure_taxonomy_counts():
    trials = [(meta(success=True, trial_id="s"), base_log()),
              (meta(trial_id="w"), grasp_and_release(base_log(), 2, 20, 60, [-0.2, 0.2])),
              (meta(trial_id="n"), None)]
    tax = an.failure_taxonomy(trials)
    assert tax["trials"] == 3 and tax["failures"] == 2
    assert tax["primary"] == {"wrong_object": 1, "no_log": 1}


def attn_trial(success, event_heavy, warp_src=None, n=10, calls=20):
    a = base_log(240)
    att = np.full((calls, n), 0.01)
    steps = np.arange(calls) * 12
    for c in range(calls):
        k = min(n - 1, c // 2)
        att[c, k] += 0.5
        if event_heavy:
            att[c, 3] += 1.0
    a["attn_chunks"] = att
    a["attn_t"] = steps
    a["attn_sink"] = np.full(calls, 0.3)
    a["stage_values"][60:, 0] = True
    em = np.zeros(n, bool)
    em[[2, 3, 4]] = True
    tr = dict(source_chunks=list(range(n)) if warp_src is None else warp_src)
    m = meta(success=success, prompt_event_mask=em.tolist(), transform=tr,
             prompt_oracle=dict(stage_segments_chunks=[[0, 4], [4, 9]], stage_completion_steps=[40, 180]))
    return m, a


def test_attention_statistics():
    trials = [attn_trial(True, True) for _ in range(5)] + [attn_trial(False, False) for _ in range(5)]
    res = an.attention_statistics(trials, n_boot=200)
    assert res["n_trials"] == 10
    assert res["event_mass_success_minus_failure"]["diff"] > 0.2
    assert res["spearman_argmax_time"]["mean"] > 0.5
    slow = an.attention_statistics([attn_trial(True, False, warp_src=[i // 2 for i in range(10)])], n_boot=50)
    clean = an.attention_statistics([attn_trial(True, False)], n_boot=50)
    v = an.index_vs_content(clean, slow, speed=0.5)
    assert v["verdict"] == "index"


def test_recovery_relocalization():
    m, a = attn_trial(False, False)
    m["perturbation"] = dict(kind="P1", applied=True, triggered=True, trigger_step=100, stage_index=0)
    a["stage_values"][:] = False
    a["stage_values"][20:90, 0] = True
    a["stage_values"][150:, 0] = True
    a["attn_chunks"][:] = 0.01
    a["attn_chunks"][:, 2] = 1.0   # inside stage-0 segment [0, 4]
    r = an.trial_relocalization(m, a)
    assert r["relocalization_accuracy"] == 1.0 and r["wrong_subgoal_rate"] == 0.0
    np.testing.assert_allclose(r["time_to_recovery_s"], 50 / 20)
    assert r["returns_to_event_chunk"]
    a["attn_chunks"][:] = 0.01
    a["attn_chunks"][:, 8] = 1.0   # inside stage-1 segment -> wrong subgoal
    r = an.trial_relocalization(m, a)
    assert r["relocalization_accuracy"] == 0.0 and r["wrong_subgoal_rate"] == 1.0
    stats = an.recovery_statistics([(m, a), (meta(), base_log())], n_boot=100)
    assert stats["applied"] == 1 and stats["RSR"]["mean"] == 0.0


def test_rate_distortion_and_comparisons():
    metas = []
    for i in range(10):
        for frac, method, succ in ((0.1, "uniform", i < 3), (0.1, "gripper_event", i < 7), (1.0, "uniform", True)):
            metas.append(dict(status="ok", task_uid="t", init_index=i, prompt_episode_uid="e", success=succ,
                              transform=dict(transform="keep", method=method, fraction=frac, k=round(frac * 20),
                                             n_original_chunks=20)))
    rows = an.rate_distortion_table({"run": metas}, n_boot=200)
    by = {(r["method"], r["keep_fraction"]): r for r in rows}
    assert by[("uniform", 0.1)]["success"] == 0.3 and by[("gripper_event", 0.1)]["success"] == 0.7
    np.testing.assert_allclose(by[("uniform", 0.1)]["kept_fraction_actual"], 0.1)
    ref = [m for m in metas if m["transform"]["fraction"] == 1.0]
    oth = [m for m in metas if m["transform"]["method"] == "uniform" and m["transform"]["fraction"] == 0.1]
    cmp_ = an.paired_comparison(ref, oth, n_boot=200)
    np.testing.assert_allclose(cmp_["mean"], -0.7)


def test_surgery_and_wrong_task():
    ref, swap, wrong = [], [], []
    for i in range(6):
        a = base_log()
        a["first_action"] = np.zeros((16, 10))
        ref.append((meta(init_index=i, success=True), a))
        b = base_log()
        b["first_action"] = np.ones((16, 10)) * (i % 2)
        b["attn_chunks"] = np.array([[0.1, 0.8, 0.1]])
        b["attn_t"] = np.array([0])
        swap.append((meta(init_index=i, success=i % 2 == 0,
                          transform=dict(roles=["transit", "key", "transit"])), b))
        wrong.append((meta(init_index=i, success=False, prompt_task_goal_reached=i < 3), b))
    s = an.surgery_statistics(ref, swap, n_boot=100)
    assert s["n_pairs"] == 6
    np.testing.assert_allclose(s["outcome_flip_rate"]["mean"], 0.5)
    np.testing.assert_allclose(s["first_action_l2"]["mean"], np.sqrt(10) / 2)
    np.testing.assert_allclose(s["key_attention_mass"]["mean"], 0.8)
    w = an.wrong_task_statistics(ref, wrong, n_boot=100)
    assert w["intended_success"]["mean"] == 0 and w["prompt_task_success"]["mean"] == 0.5
