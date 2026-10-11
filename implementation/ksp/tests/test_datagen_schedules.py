"""Pure-numpy tests: seeds, perturbation parameter sampling, detour plans/geometry, probe selection."""
import numpy as np

from ksp.datagen.constants import CONTROL_HZ
from ksp.datagen.schedules import (DetourConfig, axis_clipped_norm, choose_prefix_demo_indices, derive_seed,
                                   detour_waypoints, intersect_boxes, make_rng, novel_env_seeds,
                                   sample_detour_stage, sample_free_table_location, sample_p1, sample_p3,
                                   select_probe_tasks, speed_to_action_cap, stratified_fractions)


def test_derive_seed_stable_and_distinct():
    a = derive_seed(1, "task", "kind", 3)
    assert a == derive_seed(1, "task", "kind", 3)
    assert a != derive_seed(1, "task", "kind", 4)
    assert a != derive_seed(1, "task", "kind2", 3)
    assert 0 <= a < 2 ** 63


def test_novel_env_seeds_disjoint_and_counted():
    used = {10, 11, 13, 1000000}
    seeds = novel_env_seeds(used, 5, base=10)
    assert seeds == [12, 14, 15, 16, 17]
    assert not set(seeds) & used
    assert novel_env_seeds(used, 0, base=0) == []


def test_choose_prefix_indices_prefers_unused():
    rng = make_rng("t")
    out = choose_prefix_demo_indices(10, used_base=[0, 1, 2, 13], count=6, rng=rng)
    assert len(out) == 6 and all(novel for _, novel in out)
    assert not {i for i, _ in out} & {0, 1, 2, 3}  # 13 % 10 == 3 is used too
    out = choose_prefix_demo_indices(4, used_base=[0, 1], count=5, rng=rng)
    assert sum(novel for _, novel in out) == 2 and len(out) == 5
    assert all(0 <= i < 4 for i, _ in out)


def test_sample_p1_ranges():
    rng = make_rng("p1")
    eligible = [(1, "bowl"), (3, "plate")]
    seen = set()
    for _ in range(500):
        p = sample_p1(rng, eligible)
        assert 0.2 <= p.delay_s <= 0.5
        assert 4 <= p.delay_steps <= 10 and p.delay_steps == int(round(p.delay_s * CONTROL_HZ))
        assert (p.grasp_stage, p.object_name) in eligible
        seen.add(p.grasp_stage)
        assert p.min_open_steps <= p.max_open_steps
    assert seen == {1, 3}


def test_sample_p3_ranges_and_overrides():
    rng = make_rng("p3")
    for _ in range(200):
        p = sample_p3(rng, [(2, "bowl")], yaw_jitter_deg=10.0)
        assert 0.3 <= p.delay_s <= 1.0 and 6 <= p.delay_steps <= 20
        assert p.place_stage == 2 and p.yaw_jitter_deg == 10.0
        assert p.to_json()["type"] == "P3"
    try:
        sample_p3(rng, [])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_sample_detour_stage_ranges():
    rng = make_rng("b2")
    cfg = DetourConfig()
    counts, dwells, n_wp = [], [], []
    for _ in range(3000):
        plan = sample_detour_stage(rng, cfg)
        n_wp.append(plan.n)
        assert 1 <= plan.n <= 3
        assert list(plan.fractions) == sorted(plan.fractions)
        assert all(0.15 <= f <= 0.85 for f in plan.fractions)
        assert all(-0.25 <= l <= 0.25 for l in plan.laterals)
        assert all(0.0 <= h <= 0.30 for h in plan.lifts)
        assert all(np.linalg.norm(r) <= np.deg2rad(30) + 1e-12 for r in plan.rotvecs)
        assert all(0.2 <= s <= 1.2 for s in plan.speeds)
        for d in plan.dwell_steps:
            counts.append(d > 0)
            if d:
                dwells.append(d)
    assert set(n_wp) == {1, 2, 3}
    assert abs(np.mean(counts) - 0.3) < 0.03
    assert min(dwells) >= 10 and max(dwells) <= 40


def test_stratified_fractions_one_per_stratum():
    rng = make_rng("f")
    for n in (1, 2, 3):
        f = stratified_fractions(rng, n, 0.2, 0.8)
        edges = np.linspace(0.2, 0.8, n + 1)
        assert all(edges[k] <= f[k] <= edges[k + 1] for k in range(n))


def test_detour_waypoints_geometry():
    from ksp.datagen.schedules import DetourStagePlan
    start = np.array([0.0, 0.0, 1.0])
    target_xy = np.array([0.4, 0.0])
    mid = np.array([0.2, 0.0, 1.1])  # upstream intermediate: midpoint xy, transit z
    plan = DetourStagePlan(fractions=(0.25, 0.75), laterals=(0.1, -0.2), lifts=(0.0, 0.3),
                           rotvecs=((0, 0, 0), (0, 0, 0)), speeds=(0.5, 1.0), dwell_steps=(0, 20))
    pos, info = detour_waypoints(start, mid, plan)
    assert np.allclose(info["target_xy"], target_xy)
    assert np.allclose(pos[0], [0.1, 0.1, 1.1])     # normal of +x direction is +y
    assert np.allclose(pos[1], [0.3, -0.2, 1.4])
    pos, info = detour_waypoints(start, mid, plan, z_max=1.3, xy_box=((-1, 1), (-0.15, 0.15)))
    assert info["z_clipped"] == [False, True] and pos[1, 2] == 1.3
    assert info["xy_clipped"] == [False, True] and pos[1, 1] == -0.15


def test_detour_waypoints_degenerate_direction():
    from ksp.datagen.schedules import DetourStagePlan
    plan = DetourStagePlan((0.5,), (0.2,), (0.1,), ((0, 0, 0),), (0.5,), (0,))
    pos, _ = detour_waypoints([0.1, 0.1, 1.0], [0.1, 0.1, 1.05], plan)
    assert np.allclose(pos[0], [0.1, 0.3, 1.15])


def test_free_table_location():
    rng = make_rng("loc")
    box = ((-0.2, 0.2), (-0.2, 0.2))
    obstacles = np.array([[0.0, 0.0], [0.15, 0.15]])
    radii = np.array([0.08, 0.05])
    for _ in range(100):
        xy, tries = sample_free_table_location(rng, box, obstacles, radii, 0.04, clearance=0.02,
                                               exclude_xy=[-0.15, -0.15], min_move_m=0.05)
        assert xy is not None and tries >= 1
        assert -0.2 <= xy[0] <= 0.2 and -0.2 <= xy[1] <= 0.2
        gaps = np.linalg.norm(obstacles - xy, axis=1) - radii - 0.04
        assert np.all(gaps >= 0.02)
        assert np.linalg.norm(xy - [-0.15, -0.15]) >= 0.05
    xy, tries = sample_free_table_location(rng, box, [[0, 0]], [1.0], 0.05, max_tries=20)
    assert xy is None and tries == 20
    assert intersect_boxes(((0, 1), (0, 1)), ((0.5, 2), (-1, 0.2))) == ((0.5, 1), (0, 0.2))


def test_speed_to_action_cap_and_axis_clip():
    assert abs(speed_to_action_cap(0.5) - 0.5) < 1e-12   # upstream default max_pos_speed=0.5 <-> 0.5 m/s
    assert abs(speed_to_action_cap(1.2) - 1.2) < 1e-12
    assert abs(axis_clipped_norm([1, 0, 0], 1.2) - 1.0) < 1e-12          # single axis: clipped to 1
    assert abs(axis_clipped_norm([1, 1, 0], 1.2) - 1.2) < 1e-12          # diagonal: 0.85 per axis, unclipped
    assert axis_clipped_norm([0, 0, 0], 1.0) == 0.0


def test_select_probe_tasks_deterministic():
    items = [{"suite": "chain", "view": "a", "task_uid": f"c{i}"} for i in range(5)] + \
            [{"suite": "combination", "view": "b", "task_uid": f"m{i}"} for i in range(3)]
    q = (("chain", "a", 2), ("combination", "b", 1))
    one = select_probe_tasks(items, q)
    two = select_probe_tasks(list(reversed(items)), q)
    assert [t["task_uid"] for t in one] == [t["task_uid"] for t in two]
    assert len(one) == 3 and sum(t["suite"] == "chain" for t in one) == 2
    try:
        select_probe_tasks(items, (("chain", "a", 9),))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_rng_reproducible_plans():
    a = sample_detour_stage(make_rng(7, "task", 3))
    b = sample_detour_stage(make_rng(7, "task", 3))
    assert a == b
