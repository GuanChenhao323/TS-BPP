"""Pure protocol tests for Chain primitive recovery collection."""
import unittest

import numpy as np

import collect_libero_chain_primitive_recovery as recovery


class _Env:
    def __init__(self):
        self.flag = False
    def _eval_predicate(self, predicate):
        action = predicate[0]
        if action in {"open", "turnon"}:
            return self.flag
        if action == "on":
            return self.flag
        if action == "in":
            return False
        raise AssertionError(predicate)


class _Native:
    @staticmethod
    def set_sim_state_from_flattened_with_update(env, state):
        env.flag = bool(np.asarray(state).reshape(-1)[0])


class PrimitiveRecoveryProtocolTests(unittest.TestCase):
    def test_native_first_requirement_classification(self):
        self.assertEqual(recovery.choose_first_requirement(["Open drawer"]), ("open", "Open drawer", 1))
        self.assertEqual(recovery.choose_first_requirement(["Turnon stove"]), ("turnon", "Turnon stove", 1))
        self.assertEqual(
            recovery.choose_first_requirement(["Touch plate", "Place plate target", "Grasp cup"]),
            ("push", "Place plate target", 2))
        with self.assertRaisesRegex(ValueError, "existing missed-grasp"):
            recovery.choose_first_requirement(["Grasp cup", "Place cup target"])

    def test_unknown_first_requirement_is_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            recovery.choose_first_requirement(["Close drawer"])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            recovery.choose_first_requirement(["Touch plate"])

    def test_source_event_requires_false_then_persistent_true(self):
        env = _Env()
        first, values = recovery.first_satisfied_state(
            _Native(), env, np.asarray([[0], [0], [1], [1]], dtype=float), "Open drawer")
        self.assertEqual(first, 2)
        self.assertEqual(values.tolist(), [False, False, True, True])
        with self.assertRaisesRegex(ValueError, "remain true"):
            recovery.first_satisfied_state(
                _Native(), env, np.asarray([[0], [1], [0]], dtype=float), "Open drawer")

    def test_protocol_bounds_are_explicit(self):
        recovery.UnderactProtocol().validate()
        with self.assertRaises(ValueError):
            recovery.UnderactProtocol(motion_scale=0).validate()
        with self.assertRaises(ValueError):
            recovery.UnderactProtocol(max_retry_passes=10).validate()


if __name__ == "__main__":
    unittest.main()
