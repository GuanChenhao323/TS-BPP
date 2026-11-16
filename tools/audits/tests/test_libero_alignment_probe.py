"""Pure numerical/mock replay checks; no renderer, robot package, or data needed."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import json
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

import tools.audits.libero_alignment_probe as probe


class FakeState:
    def __init__(self, values):
        self.values = values

    def flatten(self):
        return self.values.copy()


class FakeWrapper:
    def __init__(self):
        self.values = np.zeros(4)
        self.sim = self
        self.env = self
        self.robots = []

    def get_state(self):
        return FakeState(self.values)

    def observe(self):
        return {"robot0_eef_pos": self.values[1:].copy(),
                "robot0_eef_quat": np.array([0, 0, 0, 1]),
                "robot0_joint_pos": np.zeros(7), "robot0_gripper_qpos": np.zeros(2)}

    def regenerate_obs_from_state(self, state):
        self.values = np.array(state, copy=True)
        return self.observe()

    def step(self, action):
        self.values[0] += 0.05
        self.values[1:] += np.asarray(action[:3])
        return self.observe(), 0.0, False, {}


def demo_fixture(post_action):
    actions = np.zeros((5, 7))
    actions[:, 0] = 0.1
    states = np.zeros((5, 4))
    states[:, 0] = np.arange(5) * 0.05
    states[:, 1] = np.arange(5) * 0.1
    positions = states[:, 1:].copy()
    if post_action:
        positions[:, 0] += 0.1
    return {"actions": actions, "states": states, "obs": {
        "ee_pos": positions, "ee_ori": np.zeros((5, 3)),
        "joint_states": np.zeros((5, 7)), "gripper_states": np.zeros((5, 2)),
    }}


class AlignmentProbeTests(unittest.TestCase):
    def test_historical_alias_requires_explicit_marker_and_preserves_unknown_prefix(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_asset_test_") as temp:
            assets = Path(temp)
            (assets / "mesh.msh").write_bytes(b"synthetic mesh placeholder")
            xml = '''<mujoco><asset>
                <mesh name="native" file="/old/libero/libero/assets/mesh.msh"/>
                <mesh name="alias" file="/Users/author/chiliocosm/assets/mesh.msh"/>
                <mesh name="unknown" file="/other_project/assets/mesh.msh"/>
                </asset></mujoco>'''
            default_xml, default_mappings = probe.relocate_libero_assets(xml, assets)
            self.assertEqual(len(default_mappings), 1)
            self.assertEqual(ET.fromstring(default_xml).find("asset/mesh[@name='alias']").get("file"),
                             "/Users/author/chiliocosm/assets/mesh.msh")
            processed, mappings = probe.relocate_libero_assets(
                xml, assets, (probe.DEFAULT_LIBERO_ASSET_MARKER, "/chiliocosm/assets/"))
            tree = ET.fromstring(processed)
            self.assertEqual(tree.find("asset/mesh[@name='native']").get("file"), str(assets / "mesh.msh"))
            self.assertEqual(tree.find("asset/mesh[@name='alias']").get("file"), str(assets / "mesh.msh"))
            self.assertEqual(tree.find("asset/mesh[@name='unknown']").get("file"), "/other_project/assets/mesh.msh")
            self.assertEqual([mapping["marker"] for mapping in mappings],
                             [probe.DEFAULT_LIBERO_ASSET_MARKER, "/chiliocosm/assets/"])

    def test_relocate_only_explicit_libero_mesh_and_texture_paths(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_asset_test_") as temp:
            assets = Path(temp) / "assets"
            assets.mkdir()
            (assets / "mesh.msh").write_bytes(b"synthetic mesh placeholder")
            (assets / "texture.png").write_bytes(b"synthetic texture placeholder")
            xml = '''<mujoco><asset>
                <mesh name="bowl" file="/old/deps/LIBERO/libero/libero/assets/mesh.msh" scale="1 2 3"/>
                <texture name="color" file="/old/deps/LIBERO/libero/libero/assets/texture.png"/>
                <mesh name="robot" file="/already/robosuite/assets/robot.msh"/>
                </asset><worldbody><geom type="mesh" mesh="bowl" pos="1 2 3"/></worldbody></mujoco>'''
            processed, mappings = probe.relocate_libero_assets(xml, assets)
            tree = ET.fromstring(processed)
            self.assertEqual(len(mappings), 2)
            self.assertEqual(tree.find("asset/mesh").get("file"), str(assets / "mesh.msh"))
            self.assertEqual(tree.find("asset/mesh").get("scale"), "1 2 3")
            self.assertEqual(tree.find("asset/texture").get("file"), str(assets / "texture.png"))
            self.assertEqual(tree.find("asset/mesh[@name='robot']").get("file"), "/already/robosuite/assets/robot.msh")
            self.assertEqual(tree.find("worldbody/geom").attrib, {"type": "mesh", "mesh": "bowl", "pos": "1 2 3"})
            self.assertIn("/old/deps/LIBERO/libero/libero/assets/mesh.msh", xml)

    def test_relocate_missing_asset_fails(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_asset_test_") as temp:
            with self.assertRaises(FileNotFoundError):
                probe.relocate_libero_assets('<mujoco><asset><mesh file="/old/libero/libero/assets/missing.msh"/></asset></mujoco>', Path(temp))

    def test_relocate_rejects_parent_escape(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_asset_test_") as temp:
            root = Path(temp)
            assets = root / "assets"
            assets.mkdir()
            (root / "outside.msh").write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "escapes"):
                probe.relocate_libero_assets('<mujoco><asset><mesh file="/old/libero/libero/assets/../outside.msh"/></asset></mujoco>', assets)

    def test_relocate_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_asset_test_") as temp:
            root = Path(temp)
            assets = root / "assets"
            assets.mkdir()
            outside = root / "outside.msh"
            outside.write_bytes(b"placeholder")
            (assets / "linked.msh").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes"):
                probe.relocate_libero_assets('<mujoco><asset><mesh file="/old/libero/libero/assets/linked.msh"/></asset></mujoco>', assets)

    def test_post_action_source_comparison_does_not_invent_pre_action_match(self):
        result = probe.probe_window(FakeWrapper(), demo_fixture(True), 1, 2, 0)
        row = result["steps"][0]
        self.assertAlmostEqual(row["after_vs_source"]["0"]["errors"]["ee_pos"]["l2"], 0)
        self.assertAlmostEqual(row["before_vs_source"]["0"]["errors"]["ee_pos"]["l2"], 0.1)
        self.assertAlmostEqual(row["before_vs_source"]["-1"]["errors"]["ee_pos"]["l2"], 0)
        self.assertAlmostEqual(row["replay_vs_next_stored_state"]["l2"], 0)
        summary = probe.summarize_comparisons([result])
        self.assertAlmostEqual(summary["after_vs_source/offset_0/ee_pos/l2"]["median"], 0)
        self.assertEqual(summary["after_vs_source/offset_0/ee_pos/l2"]["count"], 2)
        json.dumps(result, allow_nan=False)

    def test_pre_action_and_terminal_bounds(self):
        result = probe.probe_window(FakeWrapper(), demo_fixture(False), 0, 1, 0)
        row = result["steps"][0]
        self.assertNotIn("-1", row["before_vs_source"])
        self.assertAlmostEqual(row["before_vs_source"]["0"]["errors"]["ee_pos"]["l2"], 0)
        self.assertAlmostEqual(row["after_vs_source"]["1"]["errors"]["ee_pos"]["l2"], 0)
        last = probe.probe_window(FakeWrapper(), demo_fixture(False), 4, 4, 0)
        self.assertEqual(len(last["steps"]), 1)
        self.assertNotIn("replay_vs_next_stored_state", last["steps"][0])

    def test_settling_is_measured_and_not_folded_into_saved_index(self):
        result = probe.probe_window(FakeWrapper(), demo_fixture(False), 0, 1, 10)
        self.assertEqual(result["anchor"], 0)
        self.assertAlmostEqual(result["settle_state_displacement"]["l2"], 0.5)
        self.assertEqual(result["steps"][0]["action_index"], 0)

    def test_quaternion_sign_and_rotation_geodesic(self):
        self.assertAlmostEqual(probe.orientation_error([0, 0, 0, -1], [0, 0, 0])["geodesic_radians"], 0)
        self.assertAlmostEqual(probe.orientation_error([0, 0, 0, 1], [0, 0, np.pi])["geodesic_radians"], np.pi)
        self.assertFalse(probe.orientation_error([0, 0, 0, 0], [0, 0, 0])["comparable"])

    def test_invalid_numeric_shape_and_nonfinite(self):
        self.assertFalse(probe.numeric_error([1], [1, 2])["comparable"])
        self.assertFalse(probe.numeric_error([np.nan], [0])["comparable"])
        self.assertEqual(probe.parse_indices("0,1,mid,last", 8), [0, 1, 4, 7])
        with self.assertRaises(ValueError):
            probe.parse_indices("0,8", 8)

    def test_rgb_flip_is_separate_diagnostic(self):
        rgb = np.arange(12).reshape(2, 2, 3)
        result = probe.compare_observation({"agentview_image": rgb}, {"agentview_rgb": rgb[::-1]}, rgb=True)
        self.assertGreater(result["agentview_rgb"]["raw"]["mae"], 0)
        self.assertEqual(result["agentview_rgb"]["vertical_flip_diagnostic"]["mae"], 0)

    def test_error_json_and_exclusive_output(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_alignment_test_") as temp:
            root = Path(temp)
            output = root / "report.json"
            argv = [str(root / "missing.hdf5"), "--bddl", str(root / "missing.bddl"), "--out", str(output)]
            self.assertEqual(probe.main(argv), 2)
            record = json.loads(output.read_text())
            self.assertEqual(record["status"], "error")
            self.assertFalse(record["time_contract_verified"])
            content = output.read_bytes()
            with self.assertRaises(FileExistsError):
                probe.main(argv)
            self.assertEqual(output.read_bytes(), content)

    def test_repeatable_cli_markers_are_recorded(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_alignment_test_") as temp:
            root = Path(temp)
            output = root / "report.json"
            argv = [str(root / "missing.hdf5"), "--bddl", str(root / "missing.bddl"), "--out", str(output),
                    "--libero-asset-marker", "/chiliocosm/assets/", "--libero-asset-marker", "/another_libero/assets/"]
            self.assertEqual(probe.main(argv), 2)
            record = json.loads(output.read_text())
            self.assertEqual(record["libero_asset_markers"],
                             [probe.DEFAULT_LIBERO_ASSET_MARKER, "/chiliocosm/assets/", "/another_libero/assets/"])


if __name__ == "__main__":
    unittest.main()
