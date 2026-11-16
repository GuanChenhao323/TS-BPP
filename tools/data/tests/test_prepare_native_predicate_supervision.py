"""Predicate semantics tests; no environment or data collection."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import unittest
import numpy as np

from tools.data.prepare_native_predicate_supervision import goal_atoms, stable_predicates


class NativePredicateSupervisionTests(unittest.TestCase):
    def test_native_goal_conjunction_keeps_exact_atoms_and_rejects_unreviewed_semantics(self):
        goals = [['open', 'drawer'], ['on', 'bowl', 'plate']]
        self.assertEqual(goal_atoms(goals), [('open', 'drawer'), ('on', 'bowl', 'plate')])
        self.assertEqual(goal_atoms(['and', *goals]), goal_atoms(goals))
        for goal in (['or', *goals], ['not', goals[0]], [goals[0], goals[0]]):
            with self.assertRaises(ValueError):
                goal_atoms(goal)

    def test_stability_is_prefix_causal_and_transients_remain_unknown(self):
        values = np.array([[False], [False], [False], [True], [True], [True]], dtype=bool)
        expected = np.array([[False], [False], [True], [False], [False], [True]], dtype=bool)
        np.testing.assert_array_equal(stable_predicates(values, 3), expected)
        for stop in range(1, len(values) + 1):
            np.testing.assert_array_equal(stable_predicates(values[:stop], 3), expected[:stop])


if __name__ == '__main__':
    unittest.main()
