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


# ---------------------------------------------------------------- v5: belief re-localization, PACE, crossover

CHAIN = ["Grasp bowl_1", "Place bowl_1 plate_1", "Grasp cheese_1", "Place cheese_1 bowl_1"]


def one_hot_rows(argmax_chunks, n=10, dtype=np.float16):
    out = np.zeros((len(argmax_chunks), n), dtype)
    for i, c in enumerate(argmax_chunks):
        out[i, :] = 0.01
        out[i, c] = 0.9
    return out


def belief_trial(belief_argmax, q0_argmax=None):
    """attn_trial + P1 at step 100: stage 0 achieved on rows 20-89 and 150+ (nu: 0,1,0,1); 20 calls every 12 steps."""
    m, a = attn_trial(False, False)
    m["perturbation"] = dict(kind="P1", applied=True, triggered=True, trigger_step=100, stage_index=0)
    a["stage_values"][:] = False
    a["stage_values"][20:90, 0] = True
    a["stage_values"][150:, 0] = True
    a["belief_t"] = np.arange(20) * 12
    a["belief_b"] = one_hot_rows(belief_argmax)
    if q0_argmax is not None:
        a["belief_q0"] = one_hot_rows(q0_argmax)
    return m, a


ORACLE_NU = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]   # next-unsatisfied stage per call
PERFECT = [2 if k == 0 else 7 for k in ORACLE_NU]
LATE = [2, 2] + [7] * 9 + [2, 2] + [7] * 7       # belief stays on stage 1 for three calls after the slip
NEVER = [7] * 13 + [2] * 7                       # wrong at every call after the trigger (censored)


def test_call_stage_hits_and_time_to_relocalize():
    m, a = belief_trial(LATE, PERFECT)
    h = an.call_stage_hits(m, a, np.asarray(a["belief_b"], float), a["belief_t"])
    np.testing.assert_array_equal(h["stage"], ORACLE_NU)
    np.testing.assert_array_equal(h["hit"], [True] * 8 + [False] * 3 + [True] * 9)
    np.testing.assert_array_equal(h["wrong"], [False] * 8 + [True] * 3 + [False] * 9)
    assert h["valid"].all()
    assert an.time_to_relocalize(h["steps"], h["hit"], h["valid"], 100) == 32
    assert an.time_to_relocalize(h["steps"], h["hit"], h["valid"], 100, sustain=2) == 32
    assert an.time_to_relocalize(h["steps"], h["hit"], h["valid"], 100, sustain=30) is None
    never = np.zeros(20, bool)
    assert an.time_to_relocalize(h["steps"], never, h["valid"], 100) is None


def test_trial_relocalization_sources_belief_q0_readout():
    m, a = belief_trial(LATE, PERFECT)
    a["ksp_readout_chunks"] = one_hot_rows(NEVER, dtype=np.float32)   # readout never re-localizes
    r = an.trial_relocalization_sources(m, a, sources=("belief", "q0", "readout", "attention"))
    b, q, ro = r["sources"]["belief"], r["sources"]["q0"], r["sources"]["readout"]
    np.testing.assert_allclose(b["accuracy"], 17 / 20)
    np.testing.assert_allclose(b["wrong_stage_rate"], 3 / 20)
    np.testing.assert_allclose(b["pre_accuracy"], 8 / 9)
    np.testing.assert_allclose(b["post_accuracy"], 1 / 3)      # calls at 108, 120, 132
    assert b["time_to_relocalize_steps"] == 32 and not b["ttr_censored"]
    assert q["accuracy"] == 1.0 and q["time_to_relocalize_steps"] == 8
    assert ro["time_to_relocalize_steps"] is None and ro["ttr_censored"]
    np.testing.assert_allclose(ro["accuracy"], 6 / 20)
    assert "attention" in r["sources"] and r["perturbation"] == "P1" and r["trigger_step"] == 100
    # no perturbation -> per-step accuracy only
    m2 = dict(m, perturbation=None)
    r2 = an.trial_relocalization_sources(m2, a, sources=("belief",))
    assert "time_to_relocalize_steps" not in r2["sources"]["belief"] and r2["trigger_step"] is None
    # missing oracle segments -> no source
    m3 = dict(m, prompt_oracle={})
    assert an.trial_relocalization_sources(m3, a)["sources"] == {}
    # unmapped (NaN) belief rows are invalid, not misses
    a4 = dict(a)
    bb = np.asarray(a["belief_b"], np.float32).copy()
    bb[8:11] = np.nan
    a4["belief_b"] = bb
    r4 = an.trial_relocalization_sources(m, a4, sources=("belief",))["sources"]["belief"]
    assert r4["n_calls"] == 17 and r4["accuracy"] == 1.0 and r4["time_to_relocalize_steps"] == 32


def test_relocalization_statistics_aggregate():
    trials = [belief_trial(LATE, PERFECT), belief_trial(PERFECT, PERFECT), belief_trial(NEVER, PERFECT),
              (meta(status="not_applicable"), None)]
    res = an.relocalization_statistics(trials, sources=("belief", "q0"), n_boot=100, keep_per_trial=True)
    assert res["n_trials"] == 3 and len(res["per_trial"]) == 3
    b = res["sources"]["belief"]
    ttr = b["time_to_relocalize_steps"]
    assert ttr["n"] == 3 and ttr["n_censored"] == 1 and ttr["median"] == 32.0     # {8, 32, inf}
    np.testing.assert_allclose(b["accuracy"]["mean"], np.mean([17 / 20, 1.0, 6 / 20]))
    assert b["post_minus_pre"]["n_pairs"] == 3 and b["post_minus_pre"]["mean"] < 0
    assert res["sources"]["q0"]["accuracy"]["mean"] == 1.0


def test_offline_belief_filter_matches_key_belief():
    from ksp.model.key_belief import KeyBeliefFilter
    rng = np.random.default_rng(0)
    r = np.zeros((6, 8))
    kept = [0, 2, 3, 7]
    r[:, kept] = rng.random((6, 4))
    params = dict(eps=0.2, kappa=0.5)
    out = an.offline_belief_chunks(r, kept, params)
    f = KeyBeliefFilter(4, params)
    f.reset(1)
    for c in range(6):
        np.testing.assert_allclose(out[c, kept], f.step(r[c, kept][None])[0])
    assert np.all(out[:, [1, 4, 5, 6]] == 0)
    # kappa = 0: pure transition prior from e_1, independent of the readout
    o0 = an.offline_belief_chunks(r, kept, dict(kappa=0.0))
    A = KeyBeliefFilter(4, dict(kappa=0.0)).A
    np.testing.assert_allclose(o0[2, kept], np.array([1.0, 0, 0, 0]) @ A @ A @ A)
    # source plumbing: offline_filter needs ksp_compiled.kept_indices
    m, a = belief_trial(PERFECT)
    a["ksp_readout_chunks"] = one_hot_rows(PERFECT, dtype=np.float32)
    assert "offline_filter" not in an.trial_relocalization_sources(m, a, sources=("offline_filter",))["sources"]
    m["ksp_compiled"] = dict(kept_indices=list(range(10)))
    r2 = an.trial_relocalization_sources(m, a, sources=("offline_filter",), offline_params=dict(kappa=1.0))
    assert r2["sources"]["offline_filter"]["n_calls"] == 20


def chain_log(T=150):
    a = base_log(T)
    a["stage_values"] = np.zeros((T, 4), bool)
    a["target_pos"] = np.tile([0.3, 0.0, 0.9], (T, 2, 1))
    return a


def test_stage_order_out_of_order_and_repeat():
    m = meta(stages=CHAIN, place_target_names=["plate_1", "bowl_1"])
    a = chain_log()
    a["grasped"][20:40, 2] = True              # cheese (stage 2) grasped before the bowl stages
    a["stage_values"][20:40, 2] = True
    v = an.stage_order_violations(m, a)
    assert [e["object"] for e in v["out_of_order"]] == ["cheese_1"] and not v["repeat"]
    r = an.classify_failure_pace(m, a)
    assert r["primary"] == "wrong_stage" and r["stage_order"]["out_of_order"]
    # bowl grasped (stage 0), placed (stage 1 holds from 30), then grasped AGAIN at 60 -> completed stage repeated
    a = chain_log()
    a["grasped"][10:30, 0] = True
    a["stage_values"][10:30, 0] = True
    a["stage_values"][30:60, 1] = True
    a["grasped"][60:80, 0] = True
    a["stage_values"][60:80, 0] = True
    v = an.stage_order_violations(m, a)
    assert not v["out_of_order"] and len(v["repeat"]) == 1 and v["repeat"][0]["step"] == 60
    assert v["repeat"][0]["next_unsatisfied"] == 2
    assert an.classify_failure_pace(m, a)["primary"] == "wrong_stage"
    # same regrasp after a P4-style reversal (place no longer holds) is the correct stage -> no violation
    a["stage_values"][45:60, 1] = False
    assert an.stage_order_violations(m, a) == dict(out_of_order=[], repeat=[])
    # in-order execution (incl. a P1 slip and regrasp) -> no violation
    a = chain_log()
    a["grasped"][10:20, 0] = True
    a["stage_values"][10:20, 0] = True
    a["grasped"][30:50, 0] = True
    a["stage_values"][30:50, 0] = True
    a["stage_values"][50:, 1] = True
    a["grasped"][70:90, 2] = True
    a["stage_values"][70:90, 2] = True
    assert an.stage_order_violations(m, a) == dict(out_of_order=[], repeat=[])


def test_pace_mapping_from_e01_categories():
    assert set(an.PACE_MAPPING) == set(an.FAILURE_CATEGORIES)
    assert set(an.PACE_MAPPING.values()) == set(an.PACE_CATEGORIES)
    wo = grasp_and_release(base_log(), 2, 20, 60, [-0.2, 0.2])
    assert an.classify_failure_pace(meta(), wo)["primary"] == "wrong_target"
    wp = grasp_and_release(base_log(), 0, 20, 60, [0.0, 0.25])
    r = an.classify_failure_pace(meta(), wp)
    assert r["base_primary"] == "wrong_place" and r["primary"] == "wrong_target"
    pi = grasp_and_release(base_log(), 0, 20, 60, [0.25, 0.0])
    assert an.classify_failure_pace(meta(), pi)["primary"] == "wrong_grasp"
    gf = base_log()
    gf["eef_pos"][30:50] = [0.0, 0.0, 0.93]
    gf["action"][30:50, -1] = 1.0
    assert an.classify_failure_pace(meta(), gf)["primary"] == "wrong_grasp"
    st_ = base_log()
    st_["eef_pos"][:] = [0.0, 0.0, 1.2]
    assert an.classify_failure_pace(meta(), st_)["primary"] == "other"
    tax = an.pace_taxonomy([(meta(success=True), base_log()), (meta(), wo), (meta(), pi), (meta(), None),
                            (meta(status="not_applicable"), None)])
    assert tax["trials"] == 4 and tax["failures"] == 3
    assert tax["primary"] == {"wrong_target": 1, "wrong_grasp": 1, "no_log": 1}
    np.testing.assert_allclose(tax["rate_per_trial"]["wrong_target"], 0.25)
    np.testing.assert_allclose(tax["rate_per_failure"]["wrong_grasp"], 1 / 3)
    assert tax["wrong_stage_rate"] == 0.0


def rec(col_seed, i, *, pert="none", applied=False, success=True, pace=None, task="chain_task", stem="put_bowl_demo",
        reloc=None, ttr=None, censored=None, ep="ep"):
    return dict(task_uid=task, init_index=i, prompt_episode_uid=ep, stem=stem, status="ok", condition="c",
                success=success, perturbation=pert, applied=applied, triggered=applied, pace=pace,
                reloc_source="belief" if reloc is not None else None, reloc_accuracy=reloc,
                reloc_post_accuracy=reloc, ttr_steps=ttr, ttr_censored=censored)


def test_wilson_and_censored_median():
    from ksp.eval import stats as st
    w = st.wilson_ci(8, 10)
    np.testing.assert_allclose([w["lo"], w["hi"]], [0.4901625, 0.9433178], atol=1e-6)
    w = st.wilson_ci(0, 20)
    assert w["lo"] == 0.0 and 0.16 < w["hi"] < 0.17
    assert st.wilson_ci(5, 5)["hi"] == 1.0 and np.isnan(st.wilson_ci(0, 0)["rate"])
    assert st.censored_median([10, None, 30])["median"] == 30.0
    assert st.censored_median([10, None])["median"] is None
    assert st.censored_median([None, None, 4])["censored_fraction"] == 2 / 3


def test_crossover_table_cells_rows_and_pairs():
    A, K = [], []
    for i in range(20):   # clean: A 15/20, K 18/20; first 5 / 2 failures; A failures are wrong_stage
        A.append(rec(0, i, success=i >= 5, pace=None if i >= 5 else "wrong_stage", reloc=0.5))
        K.append(rec(1, i, success=i >= 2, pace=None if i >= 2 else "wrong_grasp", reloc=0.8))
    for i in range(10):   # P1 applied: A 2/10 (never relocalizes), K 7/10 (ttr 24)
        A.append(rec(0, i, pert="P1", applied=True, success=i < 2, pace=None if i < 2 else "wrong_stage",
                     reloc=0.2, ttr=None, censored=True))
        K.append(rec(1, i, pert="P1", applied=True, success=i < 7, pace=None if i < 7 else "other",
                     reloc=0.9, ttr=24, censored=False))
    for i in range(10, 12):   # P1 not applied: excluded from regression rows by default
        A.append(rec(0, i, pert="P1", applied=False, success=False, pace="other"))
        K.append(rec(1, i, pert="P1", applied=False, success=True))
    for i in range(4):    # stove subset: clean + P4 (applied); P2 on stove is not part of the aliasing row
        for col, ok in ((A, i < 1), (K, i < 3)):
            col.append(rec(0, i, success=ok, task="stove_task", stem="turn_on_the_stove_demo"))
            col.append(rec(0, i, pert="P4", applied=True, success=ok, task="stove_task", stem="turn_on_the_stove_demo"))
            col.append(rec(0, i, pert="P2", applied=True, success=ok, task="stove_task", stem="turn_on_the_stove_demo"))
    K.append(dict(K[0]))  # duplicate trial (e.g. the same clean run passed twice)
    t = an.crossover_table({"A1": A, "K1": K}, ref="A1", n_boot=200)
    assert t["rows"] == ["clean", "regression", "regression:P1", "regression:P2", "regression:P3", "regression:P4",
                         "aliasing"]
    assert t["duplicates_dropped"] == {"A1": 0, "K1": 1}
    c = t["cells"]
    assert c["clean"]["A1"]["trials"] == 24 and c["clean"]["A1"]["successes"] == 16
    assert c["clean"]["K1"]["successes"] == 21
    np.testing.assert_allclose(c["clean"]["A1"]["wrong_stage_rate"], 5 / 24)
    w = an.st.wilson_ci(16, 24)
    assert (c["clean"]["A1"]["success_lo"], c["clean"]["A1"]["success_hi"]) == (w["lo"], w["hi"])
    assert c["regression:P1"]["A1"]["trials"] == 10 and c["regression:P1"]["K1"]["successes"] == 7
    assert c["regression"]["A1"]["trials"] == 18     # 10 P1 + 4 P2 + 4 P4 (applied only)
    assert c["regression:P3"]["A1"]["trials"] == 0
    assert c["aliasing"]["A1"]["trials"] == 8 and c["aliasing"]["K1"]["successes"] == 6
    p1 = c["regression:P1"]
    assert p1["A1"]["time_to_relocalize_steps"]["median"] is None and p1["A1"]["time_to_relocalize_steps"]["censored_fraction"] == 1.0
    assert p1["K1"]["time_to_relocalize_steps"]["median"] == 24.0
    np.testing.assert_allclose(p1["K1"]["relocalization_accuracy"], 0.9)
    d = t["paired"]["regression:P1"]["K1"]
    assert d["success"]["n_pairs"] == 10
    np.testing.assert_allclose(d["success"]["mean"], 0.5)
    np.testing.assert_allclose(d["wrong_stage"]["mean"], -0.8)
    np.testing.assert_allclose(d["relocalization_accuracy"]["mean"], 0.7)
    np.testing.assert_allclose(t["paired"]["clean"]["K1"]["success"]["mean"], 5 / 24)
    assert "A1" not in t["paired"]["clean"]
    flat = an.crossover_flat_rows(t)
    assert len(flat) == 14 and {r["row"] for r in flat} == set(t["rows"])
    # options: include not-applied, other aliasing filter, no per-kind rows
    t2 = an.crossover_table({"A1": A, "K1": K}, n_boot=50, regression_applied_only=False, per_kind_rows=False,
                            aliasing_filter=["nothing_matches"])
    assert t2["rows"] == ["clean", "regression", "aliasing"] and t2["paired"] == {}
    assert t2["cells"]["regression"]["A1"]["trials"] == 20 and t2["cells"]["aliasing"]["A1"]["trials"] == 0
    try:
        an.crossover_table({"A1": A}, ref="missing")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown reference column accepted")


def test_trial_record_from_logs():
    m, a = belief_trial(LATE, PERFECT)
    r = an.trial_record(m, a)
    assert r["perturbation"] == "P1" and r["applied"] and r["reloc_source"] == "belief"
    np.testing.assert_allclose(r["reloc_accuracy"], 17 / 20)
    assert r["ttr_steps"] == 32 and r["ttr_censored"] is False and r["pace"] is not None
    assert r["stem"] == "task"            # trial_id without '<stem>/' falls back to the task uid
    r = an.trial_record(m, a, reloc_sources=("q0",))
    assert r["reloc_source"] == "q0" and r["ttr_steps"] == 8
    m2, a2 = attn_trial(True, False)
    r = an.trial_record(m2, a2)
    assert r["reloc_source"] == "attention" and r["pace"] is None and r["perturbation"] == "none"
    r = an.trial_record(dict(meta(status="not_applicable"), trial_id="task/init_001"), None)
    assert r["status"] == "not_applicable" and r["stem"] == "task" and r["reloc_accuracy"] is None
