"""Duck-typed LIBERO state helpers against a fake env; BPP task metadata parsing against the upstream
checkout when present. Server-only checks (real LIBERO) skip when the packages are missing."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ksp.eval import libero_state as ls

BPP_BDDL = Path("/home/claude/bpp_upstream/behavior_prompting/train_network/env/libero/bddl_files")


class FakeData:
    def __init__(self):
        self.body_xpos = np.array([[0, 0, 0.9], [0.3, 0, 0.9], [0.5, 0.5, 0.9]], float)
        self.body_xquat = np.tile([1.0, 0, 0, 0], (3, 1))
        self.time = 1.25
        self.qpos = np.array([-0.15])

    def get_site_xpos(self, name):
        return np.array([0.3, 0.1, 0.95])


class FakeInner:
    def __init__(self):
        self.sim = SimpleNamespace(data=FakeData(), model=SimpleNamespace(get_joint_qpos_addr=lambda j: 0))
        self.obj_body_id = {"bowl_1": 0, "plate_1": 1, "cabinet_1": 2}
        self.objects_dict = {"bowl_1": "B", "plate_1": "P"}
        self.object_sites_dict = {"stove_1_cook_region": SimpleNamespace(joints=[]),
                                  "cabinet_1_top_region": SimpleNamespace(joints=["cab_top_joint"])}
        self.robots = [SimpleNamespace(gripper="G")]
        self.parsed_problem = {"goal_state": [["On", "bowl_1", "plate_1"]]}
        self.grasped = {"bowl_1"}

    def get_object(self, name):
        return name

    def _check_grasp(self, gripper, obj):
        return obj in self.grasped

    def check_contact(self, a, b):
        return b in self.grasped

    def _eval_predicate(self, atom):
        if atom[0] == "on":
            return atom[1:] == ["bowl_1", "plate_1"]
        if atom[0] == "in":
            raise ValueError("unsupported in for plate")
        if atom[0] == "open":
            return False
        raise KeyError(atom[1])

    def _get_observations(self):
        return dict(robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.array([0, 0, 0, 1.0]),
                    robot0_gripper_qpos=np.array([0.04, -0.04]))


def test_parse_and_goal_flatten():
    assert ls.parse_stage("Place Cream_Cheese_1 flat_stove_1_cook_region") == ("place", ("cream_cheese_1", "flat_stove_1_cook_region"))
    st = ["Touch plate_1", "Place plate_1 region_x", "Grasp bowl_1", "Place bowl_1 plate_1"]
    assert ls.stage_objects(st) == ["plate_1", "bowl_1"]
    assert ls.place_targets(st) == ["region_x", "plate_1"]
    assert ls.flatten_goal([["And", ["On", "a", "b"], ["Open", "c"]]]) == [("on", "a", "b"), ("open", "c")]
    assert ls.flatten_goal([["On", "a", "b"], ["On", "c", "d"]]) == [("on", "a", "b"), ("on", "c", "d")]


def test_eval_stage_and_probe_shapes():
    inner = FakeInner()
    errors = {}
    assert ls.eval_stage(inner, "grasp", ("bowl_1",), errors)
    assert ls.eval_stage(inner, "place", ("bowl_1", "plate_1"), errors)
    assert not ls.eval_stage(inner, "place", ("plate_1", "bowl_1"), errors)
    assert ls.eval_stage(inner, "touch", ("bowl_1",), errors)
    assert not ls.eval_stage(inner, "open", ("cabinet_1_top_region",), errors)
    assert not ls.safe_eval_predicate(inner, ("on", "ghost_1", "plate_1"), errors) is None
    spec = ls.ProbeSpec(inner, ["Grasp bowl_1", "Place bowl_1 plate_1", "Place bowl_1 unknown_region"],
                        alt_goal_atoms=[("turnon", "ghost_1")])
    row = spec.probe(inner)
    assert row["obj_pos"].shape == (2, 3) and row["obj_quat"].shape == (2, 4)
    np.testing.assert_array_equal(row["grasped"], [True, False])
    np.testing.assert_array_equal(row["stage_values"], [True, True, False])
    np.testing.assert_array_equal(row["goal_values"], [True])
    np.testing.assert_array_equal(row["alt_goal_values"], [False])
    assert row["target_pos"].shape == (2, 3) and np.isnan(row["target_pos"][1]).all()
    assert "position unknown_region" in spec.errors and "turnon ghost_1" in spec.errors
    assert spec.describe()["articulated_sites"] == ["cabinet_1_top_region"]
    assert row["sim_time"] == 1.25
    np.testing.assert_allclose(row["joint_values"], [-0.15])


def test_load_execution_steps_from_bpp_metadata():
    bddl = BPP_BDDL / "libero_goal_chain_selected_view" / "open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove.bddl"
    if not bddl.parent.is_dir():
        print("SKIP: BPP checkout not present")
        return
    steps = ls.load_execution_steps(bddl)
    assert steps == ["Open wooden_cabinet_1_middle_region", "Grasp cream_cheese_1",
                     "Place cream_cheese_1 flat_stove_1_cook_region"]
    assert ls.load_execution_steps(bddl.parent / "does_not_exist.bddl") is None


def test_every_heldout_task_has_execution_steps():
    for view in ("libero_goal_chain_selected_view", "libero_spatial_selected_combinations_view"):
        d = BPP_BDDL / view
        if not d.is_dir():
            print("SKIP: BPP checkout not present")
            return
        for bddl in sorted(d.glob("*.bddl")):
            steps = ls.load_execution_steps(bddl)
            assert steps, bddl.name
            from ksp.eval.perturbations import select_target_stage
            for kind in ("P1", "P2", "P3", "P4"):
                select_target_stage(steps, kind)


def test_server_instrumented_env_class():
    try:
        import torch  # noqa: F401
        import robosuite  # noqa: F401
        import libero  # noqa: F401
        from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
    except Exception:
        print("SKIP: server-only (torch/robosuite/LIBERO/BPP missing)")
        return
    from ksp.eval import libero_rollout as lr
    assert issubclass(lr.instrumented_env_class(), ControlEnvForRunner)
