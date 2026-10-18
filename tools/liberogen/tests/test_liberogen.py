"""CPU tests of tools/liberogen (no torch / mujoco / LIBERO / h5py): plan sampler, geometry, segment tagging, the
redundancy hooks against a fake generator, task resolution, manifest construction, render256 plan --files, audit
helpers."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
LG = HERE.parent
REPO = LG.parents[1]
for p in (LG, REPO / "tools" / "data256", REPO / "implementation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import redundant_demos as rd  # noqa: E402
import make_manifests as mm  # noqa: E402
import redundancy_audit as ra  # noqa: E402
import render256  # noqa: E402


# ------------------------------------------------------------------------------------------------ plan sampler
@pytest.mark.parametrize("rtype", rd.TYPES)
def test_plan_deterministic_per_seed(rtype):
    s = rd.stable_seed("libero_goal_chain_selected_view/t", 1000, rtype)
    assert rd.sample_plan(rtype, s) == rd.sample_plan(rtype, s)
    s2 = rd.stable_seed("libero_goal_chain_selected_view/t", 1001, rtype)
    if rtype not in ("regrasp", "none"):                    # regrasp / none have no random draws
        assert rd.sample_plan(rtype, s) != rd.sample_plan(rtype, s2)
    json.dumps(rd.sample_plan(rtype, s))                      # JSON-able


def test_stable_seed_independent_of_hash_salt():
    code = ("import sys; sys.path.insert(0, %r); import redundant_demos as r; "
            "print(r.stable_seed('a/b', 1000, 'pause'))" % str(LG))
    env = dict(os.environ)
    outs = set()
    for salt in ("1", "2"):
        env["PYTHONHASHSEED"] = salt
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                check=True).stdout.strip())
    assert outs == {str(rd.stable_seed("a/b", 1000, "pause"))}
    assert rd.stable_seed("a/b", 1000, "pause") != rd.stable_seed("a/b", 1000, "detour")
    assert 0 <= rd.stable_seed("x") < 2 ** 63


def test_plan_ranges_and_composition():
    for i in range(200):
        s = rd.stable_seed("t", 1000 + i, "x")
        p = rd.sample_plan("pause", s)
        assert set(p) == {"type", "rng_seed", "pause", "prefix"}
        assert len(p["prefix"]["pauses"]) in rd.PREFIX_PAUSE_COUNT and p["prefix"]["f"] == 1.0
        assert all(0 <= q["u"] < rd.PREFIX_PAUSE_MAX_FRAC and q["n"] in rd.PREFIX_PAUSE_STEPS
                   for q in p["prefix"]["pauses"])
        assert len(p["pause"]) in rd.PAUSE_COUNT and set(p["pause"]) <= set(rd.PAUSE_SITES)
        assert all(n in rd.PAUSE_STEPS for n in p["pause"].values())
        h = rd.sample_plan("hesitate", s)["hesitate"]
        assert len(h) == rd.N_SLOTS
        for slot in h:
            assert len(slot["reps"]) in rd.HES_REPS and isinstance(slot["slow_last"], bool)
            for r in slot["reps"]:
                assert rd.HES_DH[0] <= r["d_h"] <= rd.HES_DH[1] and rd.HES_B[0] <= r["b"] <= rd.HES_B[1]
                assert r["hold"] == 0 or rd.HES_HOLD[0] <= r["hold"] <= rd.HES_HOLD[1]
        for d in rd.sample_plan("detour", s)["detour"]:
            assert rd.DET_R_FREE[0] <= d["r_free"] <= rd.DET_R_FREE[1]
            assert rd.DET_R_HOLD[0] <= d["r_hold"] <= rd.DET_R_HOLD[1]
            assert rd.DET_Z[0] <= d["z"] <= rd.DET_Z[1] and 0 <= d["theta"] < 2 * math.pi
        sp = rd.sample_plan("speed", s)
        assert sp["prefix"]["pauses"] == [] and sp["prefix"]["f"] in rd.PREFIX_SPEED_F
        assert len(sp["speed_u"]) == rd.N_SPEED_CALLS and all(0 <= u < 1 for u in sp["speed_u"])
        m = rd.sample_plan("mixed", s)
        assert len(m["pause"]) == 1 and len(m["hesitate"]) == 1 and len(m["hesitate"][0]["reps"]) == 1
        assert len(m["detour"]) == 1 and m["mixed_detour_at"] in ("free", "holding")
        assert m["mixed_hesitate_at"] in ("pregrasp", "intermediate_free") and len(m["speed_u"]) == rd.N_SPEED_CALLS
        assert len(m["prefix"]["pauses"]) == 1 and m["prefix"]["f"] in rd.PREFIX_SPEED_F
        for t in ("hesitate", "detour", "regrasp"):
            assert "prefix" not in rd.sample_plan(t, s)
    assert rd.sample_plan("regrasp", 1)["regrasp"] == dict(hold=10, lift=0.03, max_disp=0.03)
    with pytest.raises(ValueError):
        rd.sample_plan("teleport", 1)


def test_pause_site_counts_cover_both_and_all_sites():
    ks, sites = set(), set()
    for i in range(300):
        p = rd.sample_plan("pause", rd.stable_seed("t", i, "pause"))["pause"]
        ks.add(len(p))
        sites |= set(p)
    assert ks == {2, 3} and sites == set(rd.PAUSE_SITES)


def test_speed_factor_and_scaling():
    us = np.linspace(0, 0.999, 1000)
    assert {rd.speed_factor(u, "intermediate") for u in us} == set(rd.SPEED_F)
    for tag in ("target", "setdown"):
        assert {rd.speed_factor(u, tag) for u in us} == set(rd.SPEED_F_CONTACT)
        assert max(rd.speed_factor(u, tag) for u in us) <= 1.0
    kw = dict(enable_early_termination=True)
    assert rd.scale_move_kwargs(kw, 1.0) == kw
    s = rd.scale_move_kwargs(kw, 0.4)
    assert s["kp_pos"] == pytest.approx(2.4) and s["kp_rot"] == pytest.approx(0.8)
    assert s["max_pos_speed"] == pytest.approx(0.2) and s["max_rot_speed"] == pytest.approx(0.2)
    assert s["early_termination_speed"] == pytest.approx(0.1) and s["max_steps"] == 375
    s = rd.scale_move_kwargs(dict(kp_pos=3.0, max_steps=100), 1.5)
    assert s["kp_pos"] == pytest.approx(4.5) and s["max_steps"] == 100
    # the early-stop distance (early_termination_speed / kp_pos) is unchanged by the speed factor
    assert s["early_termination_speed"] / s["kp_pos"] == pytest.approx(0.25 / 3.0)


# ------------------------------------------------------------------------------------------------ geometry
def test_detour_waypoint_geometry():
    c = np.array([0.1, -0.2, 1.0])
    for th in np.linspace(0, 2 * math.pi, 9):
        w = rd.detour_waypoint(c, th, 0.12, 0.05)
        assert np.linalg.norm((w - c)[:2]) == pytest.approx(0.12)
        assert (w - c)[2] == pytest.approx(0.05)
    w = rd.detour_waypoint(c, 0.0, 0.1, 0.03)
    assert np.allclose(w - c, [0.1, 0.0, 0.03])


def test_retreat_geometry():
    c, t = np.array([0.0, 0.0, 1.0]), np.array([0.3, 0.4, 1.0])
    r = rd.retreat_target(c, t, 0.05)
    assert np.linalg.norm(r - c) == pytest.approx(0.05)
    assert np.dot(r - c, t - c) < 0                              # away from the target, along the approach line
    assert np.allclose(np.cross(r - c, t - c), 0, atol=1e-12)
    assert np.allclose(rd.retreat_target(c, c, 0.03), c + [0, 0, 0.03])


def test_regrasp_correction():
    up = np.array([0, 0, 0, 1.0])
    g = np.r_[0.5, 0.0, 1.0, up]
    b = np.r_[0.5, 0.0, 0.9, up]
    pose, ok, info = rd.regrasp_correction(g, b, np.r_[0.51, 0.0, 0.9, up], 0.03, math.radians(20))
    assert ok and np.allclose(pose[:3], [0.51, 0.0, 1.0]) and np.allclose(pose[3:], up)
    _, ok, info = rd.regrasp_correction(g, b, np.r_[0.55, 0.0, 0.9, up], 0.03, math.radians(20))
    assert not ok and info["reason"] == "moved"
    tilt = np.r_[math.sin(math.radians(15)), 0, 0, math.cos(math.radians(15))]   # 30 deg about x
    _, ok, info = rd.regrasp_correction(g, b, np.r_[0.5, 0.0, 0.9, tilt], 0.03, math.radians(20))
    assert not ok and info["reason"] == "fell_over" and info["tilt_rad"] == pytest.approx(math.radians(30))
    assert np.allclose(rd.quat_z_axis(up), [0, 0, 1])


# ------------------------------------------------------------------------------------------------ tagging
def test_classify_call():
    assert rd.classify_call("set_down_object", dict(enable_early_termination=True, check_stage="s"), False, False) \
        == ("setdown", False)
    assert rd.classify_call("move_from_to", dict(check_stage="s", pos_threshold=0.01), False, True) == ("target", False)
    assert rd.classify_call("move_from_to", dict(check_stage=None, pos_threshold=0.01), False, False)[0] == "target"
    assert rd.classify_call("move_from_to", dict(enable_early_termination=True), True, False) == ("pregrasp", False)
    assert rd.classify_call("move_from_to", dict(enable_early_termination=True), False, True) == ("intermediate", False)
    assert rd.classify_call("move_from_to", dict(enable_early_termination=True), False, False) == ("intermediate", True)
    assert rd.classify_call("elsewhere", {}, False, False) == ("intermediate", True)


# ------------------------------------------------------------------------------------------------ hooks (fake generator)
class FakeEnv:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 1.2])
        self.quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.actions = []
        self.obj = np.r_[0.4, 0.1, 0.9, 0, 0, 0, 1.0]
        self.ep_directory = None

    def step(self, a):
        self.actions.append(np.asarray(a, float).copy())
        return None, 0.0, False, {}


class FakeBase:
    """Same call structure (names, kwargs, locals) as the upstream methods the mixin hooks into."""

    def __init__(self):
        self.env = FakeEnv()
        self.moves = []
        self.object_fall_angle_threshold_rad = math.radians(20)
        self.obj_shift_on_release = np.zeros(3)

    def move_to_pose(self, pose, close_gripper=False, kp_pos=6.0, kp_rot=2.0, max_pos_speed=0.5, max_rot_speed=0.5,
                     pos_threshold=0.01, rot_threshold=0.05, max_steps=150, enable_early_termination=False,
                     early_termination_distance=0.04, early_termination_speed=0.25, check_stage=None,
                     rot_gain_position_scaling=None):
        pose = np.asarray(pose, float)
        d = pose[:3] - self.env.pos
        stop = 0.0
        if enable_early_termination:
            stop = early_termination_distance if early_termination_speed == np.inf else min(
                early_termination_distance, early_termination_speed / kp_pos)
        n = np.linalg.norm(d)
        if n > stop:
            self.env.pos = self.env.pos + d * (1 - stop / n)
        steps = max(1, int(math.ceil(n / (0.05 * max_pos_speed))))
        for _ in range(steps):
            self.env.step(np.r_[d / max(n, 1e-9) * max_pos_speed, 0, 0, 0, 1.0 if close_gripper else -1.0])
        self.moves.append(dict(pose=pose, close_gripper=close_gripper, kp_pos=kp_pos, max_pos_speed=max_pos_speed,
                               max_steps=max_steps, ett=enable_early_termination, etd=early_termination_distance,
                               ets=early_termination_speed, check_stage=check_stage, pos_threshold=pos_threshold))
        return True

    def move_from_to(self, holding):
        close_gripper = holding
        for pose_idx in range(2 if holding else 1):
            varied_intermediate_pose = np.r_[0.2 + 0.05 * pose_idx, 0.0, 1.1, 0, 0, 0, 1.0]
            if not self.move_to_pose(varied_intermediate_pose, close_gripper=close_gripper,
                                     enable_early_termination=True):
                return False
        robot_target_pose = np.r_[0.4, 0.1, 0.95, 0, 0, 0, 1.0]
        if not holding:
            pregrasp_pose = np.r_[0.4, 0.1, 1.05, 0, 0, 0, 1.0]
            if not self.move_to_pose(pregrasp_pose, close_gripper=close_gripper, enable_early_termination=True):
                return False
        return self.move_to_pose(robot_target_pose, close_gripper=close_gripper, check_stage="s", pos_threshold=0.01)

    def set_down_object(self):
        t = np.r_[self.env.pos - [0, 0, 0.05], self.env.quat]
        return self.move_to_pose(t, close_gripper=True, enable_early_termination=True, check_stage="s")

    def grasp_object(self, object_name, stage, max_grasp_steps=15):
        self.env.step(np.r_[np.zeros(6), 1.0])
        return True

    def release_object(self, object_name, stage, max_release_steps=10):
        self.env.step(np.r_[np.zeros(6), -1.0])
        self.env.obj = self.env.obj + np.r_[self.obj_shift_on_release, np.zeros(4)]
        return True

    def copy_actions_from_hdf5(self, demo_idx):          # stands for upstream's unwarped replay
        self.upstream_replay = True
        return True

    def run_demo(self):
        ok = self.move_from_to(False) and self.grasp_object("o", "Grasp o")
        ok = ok and self.move_from_to(True) and self.set_down_object() and self.release_object("o", "Place o p")
        return ok


class FakeGen(rd.RedundancyMixin, FakeBase):
    _lg_robot_pose = staticmethod(lambda env: np.r_[env.pos, env.quat])
    _lg_object_pose = staticmethod(lambda env, name: env.obj.copy())


def run_fake(rtype, demo_idx=1000, shift=None):
    g = FakeGen()
    if shift is not None:
        g.obj_shift_on_release = np.asarray(shift, float)
    g.lg_configure(rtype, "split/task")
    g.lg_begin_demo(demo_idx)
    ok = g.run_demo()
    return g, g.lg_end_demo(ok)


def test_tags_and_segments_from_fake_generator():
    g, st = run_fake("speed")
    assert [c["tag"] for c in st["calls"]] == ["intermediate", "pregrasp", "target", "intermediate", "intermediate",
                                              "target", "setdown"]
    assert [c["segment"] for c in st["calls"]] == [0, 0, 0, 1, 1, 1, 1]
    assert [c["holding"] for c in st["calls"]] == [False, False, False, True, True, True, True]
    assert st["ambiguous"] == 0 and st["success"] and st["total_steps"] == len(g.env.actions)


def test_speed_type_scales_each_call_contact_le_1():
    g, st = run_fake("speed")
    plan = st["plan"]
    for c, m in zip(st["calls"], g.moves):
        assert c["f"] == rd.speed_factor(plan["speed_u"][c["i"]], c["tag"])
        assert m["kp_pos"] == pytest.approx(6.0 * c["f"]) and m["max_pos_speed"] == pytest.approx(0.5 * c["f"])
        if c["tag"] in ("target", "setdown"):
            assert c["f"] <= 1.0
    seen = set()
    for i in range(40):
        _, st = run_fake("speed", 1000 + i)
        seen |= {c["f"] for c in st["calls"] if c["tag"] not in ("target", "setdown")}
    assert 1.5 in seen


def test_pause_type_inserts_exact_holds():
    for i in range(30):
        g, st = run_fake("pause", 1000 + i)
        plan = st["plan"]["pause"]
        pauses = [x for x in st["injections"] if x["kind"] == "pause"]
        assert {p["site"] for p in pauses} == set(plan)
        for p in pauses:
            assert p["t1"] - p["t0"] == plan[p["site"]] == p["n"]
            held = np.stack(g.env.actions[p["t0"]:p["t1"]])
            assert np.all(held[:, :6] == 0)
            assert np.all(held[:, 6] == (1.0 if p["site"] in ("after_grasp", "after_carry_intermediate") else -1.0))
        assert len(g.moves) == 7                                   # no extra moves


def test_detour_type_moves_to_waypoint_before_each_first_intermediate():
    g, st = run_fake("detour")
    det = [x for x in st["injections"] if x["kind"] == "detour"]
    assert [d["segment"] for d in det] == [0, 1] and [d["holding"] for d in det] == [False, True]
    plan = st["plan"]["detour"]
    assert det[0]["r"] == plan[0]["r_free"] and det[1]["r"] == plan[1]["r_hold"]
    # moves: detour wp, intermediate, pregrasp, target, detour wp (holding), intermediate x2, target, setdown
    assert len(g.moves) == 9
    wp0 = g.moves[0]
    start = np.array([0.0, 0.0, 1.2])
    assert np.linalg.norm(wp0["pose"][:2] - start[:2]) == pytest.approx(plan[0]["r_free"])
    assert wp0["pose"][2] - start[2] == pytest.approx(plan[0]["z"])
    assert wp0["ett"] and wp0["close_gripper"] is False and g.moves[4]["close_gripper"] is True


def test_hesitate_type_approach_retreat_then_normal_move():
    for i in range(20):
        g, st = run_fake("hesitate", 1000 + i)
        hes = [x for x in st["injections"] if x["kind"] == "hesitate"]
        tags = {h["tag"] for h in hes}
        assert tags == {"intermediate", "pregrasp"}                # never target / setdown, never holding
        slots = st["plan"]["hesitate"]
        assert len([h for h in hes if h["tag"] == "intermediate"]) == len(slots[0]["reps"])
        assert len([h for h in hes if h["tag"] == "pregrasp"]) == len(slots[1]["reps"])
        slow = [x for x in st["injections"] if x["kind"] == "slow_approach"]
        assert len(slow) == int(slots[1]["slow_last"])
        # stop-short approaches (inf speed gate, d_h) + the slow-approach first leg (inf speed gate, 8 cm)
        stop_short = [m for m in g.moves if m["ets"] == np.inf]
        assert len(stop_short) == len(hes) + len(slow)
        assert sorted(m["etd"] for m in stop_short) == sorted([h["d_h"] for h in hes] + [rd.HES_SLOW_DIST] * len(slow))
        for h in hes:
            assert h["stop_dist_m"] == pytest.approx(h["d_h"], abs=1e-9) or h["stop_dist_m"] < h["d_h"]
        if slow:                                                   # the final leg at speed factor 0.4
            assert any(m["max_pos_speed"] == pytest.approx(0.5 * rd.HES_SLOW_F) and m["ett"] for m in g.moves)
        retreats = [m for m in g.moves if m["max_pos_speed"] == pytest.approx(0.5 * rd.HES_RETREAT_SPEED)
                    and not m["ett"]]
        assert len(retreats) == len(hes)
        assert all(not m["close_gripper"] for m in g.moves if m["ets"] == np.inf)


def test_regrasp_type_and_abort_on_displacement():
    g, st = run_fake("regrasp")
    rg = [x for x in st["injections"] if x["kind"] == "regrasp"]
    assert len(rg) == 1 and rg[0]["regrasped"] and st["success"]
    grip = [a[6] for a in g.env.actions]
    assert grip.count(1.0) >= 2                                   # grasped twice (plus closed-gripper moves)
    with pytest.raises(rd.LGAbort):
        run_fake("regrasp", shift=[0.05, 0, 0])


def test_mixed_type_composition():
    for i in range(30):
        g, st = run_fake("mixed", 1000 + i)
        kinds = [x["kind"] for x in st["injections"]]
        assert kinds.count("pause") == 1 and kinds.count("hesitate") == 1 and kinds.count("detour") == 1
        assert all("f" in c for c in st["calls"])
        det = [x for x in st["injections"] if x["kind"] == "detour"][0]
        assert det["holding"] == (st["plan"]["mixed_detour_at"] == "holding")
        hes = [x for x in st["injections"] if x["kind"] == "hesitate"][0]
        assert hes["tag"] == ("pregrasp" if st["plan"]["mixed_hesitate_at"] == "pregrasp" else "intermediate")


def test_same_demo_same_trajectory_and_hooks_inactive_outside_demo():
    a, sa = run_fake("mixed", 1003)
    b, sb = run_fake("mixed", 1003)
    assert np.array_equal(np.stack(a.env.actions), np.stack(b.env.actions)) and sa["plan"] == sb["plan"]
    g = FakeGen()
    g.lg_configure("pause", "split/task")
    assert g.run_demo() and len(g.moves) == 7 and len(g.env.actions) == g._lg_steps


def test_ambiguous_call_treated_as_intermediate(capsys):
    g = FakeGen()
    g.lg_configure("speed", "split/task")
    g.lg_begin_demo(1000)
    g.move_to_pose(np.r_[0.1, 0, 1.1, 0, 0, 0, 1.0], close_gripper=False, enable_early_termination=True)
    st = g.lg_end_demo(True)
    assert st["calls"][0]["tag"] == "intermediate" and st["calls"][0]["ambiguous"] and st["ambiguous"] == 1
    assert "ambiguous" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ tasks / CLI
def _fake_bddl_tree(tmp_path):
    root = tmp_path / "bddl_files"
    view = root / "libero_goal_chain_selected_view"
    view.mkdir(parents=True)
    (view / "task_a.bddl").write_text("(define)")
    (view / "task_metadata.yaml").write_text("base_split_name: libero_goal\n")
    canon = tmp_path / "canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view"
    canon.mkdir(parents=True)
    man = canon / "task_a_demo.manifest.json"
    man.write_text(json.dumps(dict(canonical_path=str(canon / "task_a_demo.hdf5"))))
    return root, man


def test_resolve_tasks_and_dry_run(tmp_path, capsys):
    root, man = _fake_bddl_tree(tmp_path)
    b = root / "libero_goal_chain_selected_view/task_a.bddl"
    assert rd.resolve_tasks([str(man.parent / "*.manifest.json")], root) == [b]
    assert rd.resolve_tasks(["task_a", str(b)], root) == [b]
    assert rd.task_key(b) == "libero_goal_chain_selected_view/task_a"
    with pytest.raises(ValueError):
        rd.resolve_tasks(["nope"], root)
    with pytest.raises(SystemExit):
        rd.parse_args(["--bpp-root", "x", "--tasks", "t", "--run-dir", "o", "--start-demo-idx", "5"])
    args = rd.parse_args(["--bpp-root", "x", "--tasks", "t", "--run-dir", "o", "--pilot"])
    assert args.n_per_type == 2 and args.types == list(rd.TYPES) and args.max_attempts == 8
    rd.main(["--bpp-root", str(tmp_path), "--bddl-path", str(root), "--tasks", str(man), "--run-dir",
             str(tmp_path / "out"), "--types", "pause,mixed", "--n-per-type", "2", "--dry-run"])
    lines = [json.loads(x) for x in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["tasks"] == ["libero_goal_chain_selected_view/task_a"]
    plans = lines[1:]
    assert [(p["type"], p["demo_idx"]) for p in plans] == [("pause", 1000), ("pause", 1001), ("mixed", 1000),
                                                          ("mixed", 1001)]
    assert plans[0]["plan"] == rd.sample_plan("pause", rd.stable_seed("libero_goal_chain_selected_view/task_a", 1000,
                                                                       "pause"))
    jobs = rd.build_jobs(rd.parse_args(["--bpp-root", "x", "--tasks", "t", "--run-dir", "o", "--egl-devices", "0", "1"]),
                         [b])
    assert len(jobs) == len(rd.TYPES) and [j["egl_device"] for j in jobs] == [i % 2 for i in range(len(rd.TYPES))]


def test_aggregate_plans(tmp_path):
    t = tmp_path / "pause"
    rd._write_json(t / "plans" / "a.json", dict(task_key="s/a", demos=[]))
    rd._write_json(t / "plans" / "b.json", dict(task_key="s/b", demos=[]))
    agg = rd.aggregate_plans(t)
    assert agg["n_tasks"] == 2 and json.loads((t / "plan.json").read_text())["tasks"]["s/b"]["task_key"] == "s/b"


# ------------------------------------------------------------------------------------------------ manifests
CLEAN = dict(status="success", verified=True, canonical_published=True, split="test",
             task_uid="austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_selected_view/"
                      "task_a_demo.hdf5",
             language="do task a", language_source="/data@problem_info.language_instruction",
             canonical_path="/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/"
                            "libero_goal_chain_selected_view/task_a_demo.hdf5",
             episodes=[dict(demo_key="demo_0", episode_uid="u0", role="test", length=300)])


def test_build_record_mirrors_clean_record():
    h = "/data/canonical_redundant/pause/datasets/libero_goal_chain_selected_view/task_a_demo.hdf5"
    plan_task = dict(task_key="libero_goal_chain_selected_view/task_a", start_demo_idx=1000, n_success=2, attempts=3,
                     complete=True, demos=[dict(env_seed=1000, success=True, prefix_source_demo="demo_0",
                                                injections=[dict(kind="pause", t0=10, t1=50)]),
                                           dict(env_seed=1001, success=False), dict(env_seed=1002, success=True)])
    rec = mm.build_record(CLEAN, h, [("demo_0", 320, 1000), ("demo_1", 410, 1002)], "pause", plan_task,
                          sha="ab" * 32, nbytes=123, created_utc="t")
    assert rec["status"] == "success" and rec["verified"] is True and rec["canonical_published"] is True
    assert rec["task_uid"] == CLEAN["task_uid"] and rec["language"] == "do task a"
    assert rec["canonical_path"] == h == rec["canonical"]["path"] and rec["canonical"]["bytes"] == 123
    assert [e["role"] for e in rec["episodes"]] == ["train", "train"]
    assert [e["length"] for e in rec["episodes"]] == [320, 410]
    assert rec["episodes"][0]["liberogen_injections"] == [dict(kind="pause", t0=10, t1=50)]
    assert rec["episodes"][1]["liberogen_demo_idx"] == 1002 and "liberogen_injections" in rec["episodes"][1]
    uids = [e["episode_uid"] for e in rec["episodes"]]
    assert len(set(uids)) == 2 and all(u.startswith("liberogen_redundant/pause::") for u in uids)
    assert rec["selection"]["source_demo_names"] == ["demo_0", "demo_1"]
    assert rec["liberogen"]["clean_canonical_path"] == CLEAN["canonical_path"]
    # the fields tsbpp.hdf5_replay.episode_refs_from_manifests reads
    for e in rec["episodes"]:
        assert {"demo_key", "episode_uid", "role", "length"} <= set(e)
    with pytest.raises(ValueError):
        mm.build_record(CLEAN, h, [], "pause")


def test_build_record_accepted_by_episode_refs():
    pytest.importorskip("h5py")
    pytest.importorskip("behavior_prompting")
    from tsbpp.hdf5_replay import episode_refs_from_manifests
    rec = mm.build_record(CLEAN, "/x/pause/datasets/s/task_a_demo.hdf5", [("demo_0", 5, 1000)], "pause")
    refs = episode_refs_from_manifests([rec])
    assert refs[0].role == "train" and refs[0].length == 5


def test_image_root_layout_maps_128_to_256():
    from ksp9.imagesrc import map_path
    h = "/data/ts_bpp/data/canonical_redundant/pause/datasets/libero_goal_chain_selected_view/task_a_demo.hdf5"
    got = map_path(h, {"from": "/data/ts_bpp/data/canonical_redundant",
                       "to": "/data/ts_bpp/data/canonical_256_redundant"})
    assert got == ("/data/ts_bpp/data/canonical_256_redundant/pause/datasets/libero_goal_chain_selected_view/"
                   "task_a_demo.hdf5")
    # ... the same relative path render256 plan --files --files-root canonical_redundant produces
    job = dict(out_rel=str(Path(h).relative_to("/data/ts_bpp/data/canonical_redundant")))
    assert str(render256.job_out_path(Path("/data/ts_bpp/data/canonical_256_redundant"), job)) == got
    assert Path(got).parent.name == "libero_goal_chain_selected_view"    # eval's hdf5_to_split = the held-out split


# ------------------------------------------------------------------------------------------------ render256 --files
def test_render256_plan_files(tmp_path, monkeypatch):
    root = tmp_path / "canonical_redundant"
    files = []
    for t in ("pause", "detour"):
        f = root / t / "datasets" / "libero_goal_chain_selected_view" / "task_a_demo.hdf5"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        files.append(f)
    monkeypatch.setattr(render256, "_demo_list", lambda p: (["demo_0", "demo_1"], [100, 120]))
    out = tmp_path / "canonical_256_redundant"
    render256.main(["plan", "--out-root", str(out), "--files", str(root / "*/datasets/*/*_demo.hdf5"), str(files[0]),
                    "--files-root", str(root)])
    jobs = json.loads((out / "_jobs" / "jobs_files.json").read_text())
    assert len(jobs) == 2                                         # duplicate dropped
    assert sorted(j["out_rel"] for j in jobs) == sorted(str(f.relative_to(root)) for f in files)
    assert all(j["demos"] == ["demo_0", "demo_1"] and j["lengths"] == [100, 120] for j in jobs)
    assert len({j["id"] for j in jobs}) == 2
    assert render256.job_out_path(out, jobs[0]) == out / jobs[0]["out_rel"]
    assert not (out / "_jobs" / "jobs_r1.json").exists()
    with pytest.raises(SystemExit):
        render256.main(["plan", "--out-root", str(out), "--files", str(files[0])])          # no --files-root
    with pytest.raises(SystemExit):
        render256.main(["worker", "--out-root", str(out), "--files", str(files[0])])
    with pytest.raises(ValueError):
        render256.plan_files([str(files[0])], tmp_path / "elsewhere")


def test_render256_without_files_unchanged(tmp_path, monkeypatch):
    """Without --files: same stage default (r1), same job list file, same job fields / ids / output paths."""
    canon = tmp_path / "canonical"
    runs = tmp_path / "runs"
    test_dir = canon / "repo/demonstration_data/heldout_view"
    test_dir.mkdir(parents=True)
    h_test = test_dir / "t_demo.hdf5"
    (test_dir / "t_demo.manifest.json").write_text(json.dumps(dict(
        canonical_path=str(h_test), episodes=[dict(demo_key="demo_0", length=10), dict(demo_key="demo_1", length=11)])))
    h_tr = canon / "repo/demonstration_data/train_view/u_demo.hdf5"
    man_tr = tmp_path / "u.manifest.json"
    man_tr.write_text(json.dumps(dict(canonical={"path": str(h_tr)}, episodes=[
        dict(demo_key="demo_0", episode_uid="a", length=5), dict(demo_key="demo_1", episode_uid="b", length=6)])))
    (runs / "run1").mkdir(parents=True)
    (runs / "run1" / "selection.json").write_text(json.dumps(dict(
        train_episode_uids=["a"], validation_episode_uids=[], manifest_paths=[str(man_tr)])))
    monkeypatch.setattr(render256, "CANON", str(canon))
    monkeypatch.setattr(render256, "RUNS", str(runs))
    monkeypatch.setattr(render256, "SUITES", (("chain", "run1", "repo/demonstration_data/heldout_view"),))
    out = tmp_path / "out"
    render256.main(["plan", "--out-root", str(out)])
    jobs = json.loads((out / "_jobs" / "jobs_r1.json").read_text())
    assert jobs == [
        dict(suite="chain", split="test", hdf5=str(h_test), demos=["demo_0", "demo_1"], lengths=[10, 11],
             id=render256.job_id(str(h_test))),
        dict(suite="chain", split="train", hdf5=str(h_tr), demos=["demo_0"], lengths=[5],
             id=render256.job_id(str(h_tr)))]
    assert render256.job_out_path(Path(out), jobs[0]) == render256.out_path(Path(out), str(h_test)) \
        == out / "repo/demonstration_data/heldout_view/t_demo.hdf5"
    assert sorted(p.name for p in (out / "_jobs").iterdir()) == ["jobs_r1.json"]
    with pytest.raises(SystemExit):
        render256.main(["plan", "--out-root", str(out), "--stage", "files"])               # files needs --files


# ------------------------------------------------------------------------------------------------ audit helpers
def test_audit_helpers():
    a = np.zeros((60, 7))
    a[:20, 0] = 0.5                                              # chunk 0 moves, chunks 1-2 static (a pause)
    a[:, 6] = -1.0
    assert ra.static_fraction(a) == pytest.approx(2 / 3)
    assert ra.static_fraction(np.zeros((65, 7))) == pytest.approx(1.0)      # trailing partial chunk dropped
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    assert ra.path_ratio(p) == pytest.approx(3.0)
    assert math.isnan(ra.path_ratio(np.zeros((3, 3))))
    red = [dict(steps=300, chunks=15, static_frac=0.3, path_len=2.0, path_ratio=3.0, seed=1000),
           dict(steps=400, chunks=20, static_frac=0.4, path_len=2.5, path_ratio=3.5, seed=1001)]
    clean = [dict(steps=200, chunks=10, static_frac=0.1, path_len=1.5, path_ratio=2.0, seed=0),
             dict(steps=250, chunks=13, static_frac=0.1, path_len=1.5, path_ratio=2.0, seed=51)]
    c = ra.compare(red, clean, n_base=50)
    assert c["steps_ratio"] == pytest.approx(350 / 225) and c["n_pairs"] == 2
    assert c["paired_steps_ratio"] == pytest.approx(np.median([300 / 200, 400 / 250]))
    s = ra.plan_summary(dict(n_success=1, attempts=2, complete=False, n_base_demos=50, demos=[
        dict(success=True, prefix_steps=100, ambiguous=0,
             injections=[dict(kind="pause", t0=0, t1=40), dict(kind="pause", t0=50, t1=70)],
             calls=[dict(tag="target", f=0.6), dict(tag="intermediate", f=1.5)]),
        dict(success=False, failure="LGAbort: regrasp: object moved")]))
    assert s["injections"]["pause"] == dict(n=2, steps=60, per_demo=2.0)
    assert s["speed_factors"]["target"]["mean"] == pytest.approx(0.6) and s["failures"] == {"LGAbort": 1}
    assert ra.k_agreement([3, 3, 4], [3, 3, 2])["agreement"] == pytest.approx(2 / 3)
    md = ra.report_md(dict(gen_root="g", types={"pause": {"task_a": dict(compare=c, plan=s)}}))
    assert "| task_a |" in md


# ------------------------------------------------------------------------------------------------ upstream hook check
def _upstream_source():
    root = os.environ.get("BPP_ROOT") or os.environ.get("KSP_BPP_ROOT")
    p = Path(root or "/nonexistent") / "behavior_prompting/train_network/scripts/libero/generate_demonstrations.py"
    if not p.exists():
        pytest.skip("upstream generator not found (set BPP_ROOT)")
    return p.read_text()


def test_upstream_call_sites_match_the_tagging():
    """The tags rely on upstream's call structure: move_from_to's locals `varied_intermediate_pose` / `pose_idx` /
    `pregrasp_pose` passed positionally with enable_early_termination=True, the target call with check_stage= and
    pos_threshold=, set_down_object's call, and the hooked method signatures."""
    import ast
    tree = ast.parse(_upstream_source())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TaskDemonstrationGenerator")
    meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert [a.arg for a in meth["grasp_object"].args.args] == ["self", "object_name", "stage", "max_grasp_steps"]
    assert [a.arg for a in meth["release_object"].args.args] == ["self", "object_name", "stage", "max_release_steps"]
    mtp = [a.arg for a in meth["move_to_pose"].args.args]
    assert mtp[:3] == ["self", "pose", "close_gripper"] and set(rd.MOVE_DEFAULTS) <= set(mtp)

    def calls(fn):
        return sorted((c for c in ast.walk(meth[fn]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                       and c.func.attr == "move_to_pose"), key=lambda c: c.lineno)
    sites = []
    for c in calls("move_from_to"):
        kws = {k.arg for k in c.keywords}
        arg = c.args[0].id if c.args and isinstance(c.args[0], ast.Name) else None
        loc_pre, loc_int = arg == "pregrasp_pose", arg == "varied_intermediate_pose"
        sites.append(rd.classify_call("move_from_to", {k: True for k in kws}, loc_pre, loc_int))
    assert sites == [("intermediate", False), ("pregrasp", False), ("target", False)]
    sd = calls("set_down_object")
    assert len(sd) == 1 and rd.classify_call("set_down_object", {}, False, False)[0] == "setdown"
    loops = [n for n in ast.walk(meth["move_from_to"]) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Tuple) and any(getattr(e, "id", None) == "pose_idx" for e in n.target.elts)]
    assert loops, "move_from_to no longer iterates `pose_idx` over the intermediate poses"


# ------------------------------------------------------------------------------------------------ prefix warps
def _teleop(T=137, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 7))
    a[:, :6] = rng.uniform(-0.8, 0.8, (T, 6))
    a[:, 6] = -1.0
    a[50:90, 6] = 1.0                                             # close at 50, open at 90 (two flips)
    return a


def _flips(g):
    g = np.asarray(g)
    return [(float(g[i - 1]), float(g[i])) for i in range(1, len(g)) if g[i] != g[i - 1]]


def test_insert_holds_keeps_original_rows():
    a = _teleop()
    w, spans = rd.insert_holds(a, [100, 0, 60], [40, 20, 60])
    assert len(w) == len(a) + 120 and spans == [(0, 20), (80, 140), (180, 220)]
    keep = np.ones(len(w), bool)
    for s0, s1 in spans:
        keep[s0:s1] = False
        assert np.all(w[s0:s1, :6] == 0)
    assert np.array_equal(w[keep], a)                             # non-inserted deltas identical, same order
    assert np.all(w[0:20, 6] == a[0, 6]) and np.all(w[80:140, 6] == a[59, 6]) and np.all(w[180:220, 6] == a[99, 6])
    assert _flips(w[:, 6]) == _flips(a[:, 6])


@pytest.mark.parametrize("f", [0.6, 1.5, 0.4, 2.0])
def test_resample_speed_preserves_sums_and_flips(f):
    a = _teleop()
    w = rd.resample_speed(a, f)
    assert np.allclose(w[:, :6].sum(0), a[:, :6].sum(0), atol=1e-6)
    assert _flips(w[:, 6]) == _flips(a[:, 6])
    for (s0, s1), (t0, t1) in zip(rd.gripper_segments(a[:, 6]), rd.gripper_segments(w[:, 6])):
        assert np.allclose(w[t0:t1, :6].sum(0), a[s0:s1, :6].sum(0), atol=1e-6)    # per gripper run too
        assert t1 - t0 == max(1, round((s1 - s0) / f))
    if f < 1:
        assert len(w) > len(a) and np.abs(w[:, :6]).max() <= np.abs(a[:, :6]).max() * f + 1e-9
    else:
        assert len(w) < len(a)
    back = rd.resample_speed(w, 1.0 / f)                          # inverse-ish: sums still preserved
    assert np.allclose(back[:, :6].sum(0), a[:, :6].sum(0), atol=1e-6) and _flips(back[:, 6]) == _flips(a[:, 6])
    assert abs(len(back) - len(a)) <= 3
    assert np.array_equal(rd.resample_speed(a, 1.0), a)


def test_resample_speed_integer_factors_exact():
    a = _teleop(T=120)
    a[:, 6] = -1.0
    w = rd.resample_speed(a, 2.0)                                 # merge pairs = sums of consecutive deltas
    assert np.allclose(w[:, :6], a[0::2, :6] + a[1::2, :6])
    h = rd.resample_speed(a, 0.5)                                 # split = halves
    assert np.allclose(h[0::2, :6], a[:, :6] / 2) and np.allclose(h[1::2, :6], a[:, :6] / 2)


def test_warp_prefix_composition_and_determinism():
    a = _teleop()
    for t in ("pause", "speed", "mixed"):
        for i in range(30):
            pre = rd.sample_plan(t, rd.stable_seed("s/t", 1000 + i, t))["prefix"]
            w, info = rd.warp_prefix(a, pre)
            w2, info2 = rd.warp_prefix(a, pre)
            assert np.array_equal(w, w2) and info == info2
            assert np.allclose(w[:, :6].sum(0), a[:, :6].sum(0), atol=1e-6) and _flips(w[:, 6]) == _flips(a[:, 6])
            assert info["warped_len"] == len(w) == info["resampled_len"] + sum(q["n"] for q in info["pauses"])
            for q in info["pauses"]:
                assert q["start"] < rd.PREFIX_PAUSE_MAX_FRAC * len(w)       # never in the last 10 %
                assert np.all(w[q["start"]:q["end"], :6] == 0)
            assert info["f"] == pre["f"] and len(info["pauses"]) == len(pre["pauses"])
    w, info = rd.warp_prefix(a, dict(pauses=[], f=1.0))
    assert np.array_equal(w, a)


class FakePrefixGen(FakeGen):
    """+ the attributes upstream's copy_actions_from_hdf5 uses; the 'predicate' is satisfied once the cumulative x
    delta of the replay reaches the teleop demo's total (a stand-in for the first sub-task's goal)."""

    def __init__(self, a):
        super().__init__()
        self.teleop = a
        self.actions_from, self.actions_from_steps = "base_task", ["Open drawer"]
        self.additional_replay_steps_after_stage, self.base_split_name = [], "libero_goal"
        self.task_metadata, self.ep_directory_to_demo_idx = {"demo_idx": 1000}, {}
        self.env._start_new_episode = lambda: None
        self.target_x = a[:, 0].sum()
        self.upstream_called = 0

    _lg_set_state = staticmethod(lambda env, state: None)
    _lg_stage_to_predicate = staticmethod(lambda stage: [x.lower() for x in stage.split()])

    def _lg_load_prefix(self, demo_idx):
        return self.teleop, np.zeros(3)

    def check_predicate_success(self, env, stage):
        acts = np.stack(env.actions[5:]) if len(env.actions) > 5 else np.zeros((0, 7))
        return abs(acts[:, 0].sum() - self.target_x) < 1e-6 if len(acts) else False

    def copy_actions_from_hdf5(self, demo_idx):
        return super().copy_actions_from_hdf5(demo_idx)


def test_prefix_override_replays_warped_stream():
    a = _teleop()
    for t in ("pause", "mixed", "speed"):
        g = FakePrefixGen(a)
        g.lg_configure(t, "s/t")
        st = g.lg_begin_demo(1000)
        assert g.copy_actions_from_hdf5(1000) is True
        w, info = rd.warp_prefix(a, st["plan"]["prefix"])
        replayed = np.stack(g.env.actions[5:])
        assert np.array_equal(replayed, w[:len(replayed)]) and st["prefix_ok"] is True
        assert st["prefix_steps_warped"] == len(replayed) and st["prefix"]["executed_steps"] == len(replayed)
        kinds = [x["kind"] for x in st["injections"]]
        assert kinds.count("prefix_pause") == sum(q["executed"] for q in st["prefix"]["pauses"])
        assert ("prefix_speed" in kinds) == (st["plan"]["prefix"]["f"] != 1.0)
    # --prefix-redundancy off, and the types without prefix redundancy: upstream's replay, untouched
    for t, on in (("pause", False), ("hesitate", True), ("detour", True), ("regrasp", True)):
        g = FakePrefixGen(a)
        g.lg_configure(t, "s/t", prefix_redundancy=on)
        st = g.lg_begin_demo(1000)
        assert g.copy_actions_from_hdf5(1000) is True and getattr(g, "upstream_replay", False)
        assert st["prefix_ok"] is True and st["prefix"] is None and len(g.env.actions) == 0


def test_none_type_has_no_injections():
    """Phase 1d control: the none plan carries no injection key and no prefix warp."""
    plan = rd.sample_plan("none", rd.stable_seed("libero_goal_chain_selected_view/t", 1000, "none"))
    assert set(plan) == {"type", "rng_seed"}
    assert "none" not in rd.PREFIX_TYPES
