"""Pure CPU fixtures with known correspondence; no dataset/model downloads."""

from dataclasses import replace
from itertools import combinations
import json
import unittest

import numpy as np

from tsbpp.weak_alignment import AlignmentConfig, WindowSequence, align_pair, bootstrap_group, monotone_match


def config(**changes):
    values = dict(channel_weights={"vision/agentview": 1.0}, part_weights=(1., 1., 1.),
                  drop_cost=.3, max_cost=.25, min_margin=.1, min_visibility=.8)
    return AlignmentConfig(**(values | changes))


def sequence(uid, events, **changes):
    # Semantic fixture symbols, independent of any matching implementation.
    features = np.eye(8)[list(events)]
    intervals = np.array([[10 * i + 1, 10 * i + 4] for i in range(len(events))], dtype=np.int64).reshape(-1, 2)
    values = dict(source_uid=uid, realization_uid="collection/" + uid, source_hash="synthetic/" + uid,
                  split="train", task_group="same-task-and-process", feature_source_id="fixed-fixture-observations",
                  time_convention="obs_after_action", time_source_id="synthetic-known-index-contract",
                  raw_length=max(1, 10 * len(events)), obs_intervals=intervals,
                  features={"vision/agentview": np.repeat(features[:, None, :], 3, axis=1)},
                  visibility=np.ones(len(events)), success_evidence="synthetic-reviewed-success/" + uid,
                  source_group_id="synthetic-independent-origin/" + uid,
                  independence_evidence_id="synthetic-origin-record/" + uid)
    return WindowSequence(**(values | changes))


class MonotoneMatchTests(unittest.TestCase):
    def test_exact_cost_against_independent_subset_enumeration(self):
        rng = np.random.default_rng(43)
        for n, m in ((0, 0), (0, 3), (3, 0), (1, 4), (4, 1), (3, 4), (4, 4)):
            for _ in range(5):
                costs = rng.uniform(0, 2, size=(n, m))
                costs[rng.random((n, m)) < .2] = np.inf
                left, right = rng.uniform(.05, .8, n), rng.uniform(.05, .8, m)
                # Enumerate all ordered subset pairings, rather than repeating DP.
                objectives = []
                for length in range(min(n, m) + 1):
                    for rows in combinations(range(n), length):
                        for cols in combinations(range(m), length):
                            objectives.append(sum(costs[i, j] for i, j in zip(rows, cols))
                                              + sum(left[i] for i in range(n) if i not in rows)
                                              + sum(right[j] for j in range(m) if j not in cols))
                result = monotone_match(costs, left, right)
                self.assertAlmostEqual(result.total_cost, min(objectives))
                self.assertEqual(sorted([i for i, _ in result.pairs] + list(result.dropped_left)), list(range(n)))
                self.assertEqual(sorted([j for _, j in result.pairs] + list(result.dropped_right)), list(range(m)))
                self.assertTrue(all(a[0] < b[0] and a[1] < b[1] for a, b in zip(result.pairs, result.pairs[1:])))

    def test_bidirectional_drops_no_forced_endpoint_or_all_match(self):
        costs = np.full((4, 5), 2.)
        costs[1, 0], costs[2, 3] = 0, .05
        result = monotone_match(costs, .3, .3)
        self.assertEqual(result.pairs, ((1, 0), (2, 3)))
        self.assertEqual(result.dropped_left, (0, 3))
        self.assertEqual(result.dropped_right, (1, 2, 4))
        empty = monotone_match(np.full((2, 3), np.inf), .2, .4)
        self.assertEqual(empty.pairs, ())
        self.assertAlmostEqual(empty.total_cost, 1.6)
        self.assertEqual(monotone_match([[.6]], .3, .3).pairs, ())

    def test_invalid_costs_and_size_are_rejected(self):
        for costs in ([[np.nan]], [[-1.]], [[-np.inf]]):
            with self.assertRaises(ValueError):
                monotone_match(costs, .2, .2)
        with self.assertRaises(ValueError):
            monotone_match([[0]], -.1, .2)
        with self.assertRaises(ValueError):
            monotone_match(np.zeros((3, 3)), .2, .2, max_cells=15)


class WeakAlignmentTests(unittest.TestCase):
    def test_known_correspondence_and_extra_segments_on_both_sides(self):
        left, right = sequence("A", [5, 0, 1, 6, 2]), sequence("B", [0, 7, 1, 2, 3])
        result = align_pair(left, right, config())
        self.assertEqual(set(result.candidates), {(1, 0), (2, 2), (4, 3)})
        self.assertEqual(result.forward.pairs, ((1, 0), (2, 2), (4, 3)))
        self.assertEqual(result.backward.pairs, ((0, 1), (2, 2), (3, 4)))
        self.assertEqual(set(result.unknown_left), {0, 3})
        self.assertEqual(set(result.unknown_right), {1, 4})
        for item in result.candidates.values():
            self.assertGreater(item["confidence"], 0)
        self.assertFalse(result.provenance["completion_labels_generated"])

    def test_repeated_indistinguishable_events_are_unknown_even_with_diagonal_path(self):
        result = align_pair(sequence("A", [0, 0]), sequence("B", [0, 0]), config())
        self.assertEqual(len(result.forward.pairs), 2)
        self.assertFalse(result.candidates)
        self.assertEqual(len(result.unknown_left), 2)
        self.assertTrue(all(x["reason"] == "ambiguous_or_not_bidirectional" for x in result.unknown_left.values()))
        self.assertTrue(all(x["confidence"] == 0 for x in result.unknown_left.values()))

    def test_order_conflict_rejects_pair_and_group_not_just_inconvenient_windows(self):
        left, right, third = sequence("A", [0, 1]), sequence("B", [1, 0]), sequence("C", [0, 1])
        result = align_pair(left, right, config())
        self.assertTrue(result.order_conflicts)
        self.assertFalse(result.candidates)
        self.assertEqual({x["reason"] for x in result.unknown_left.values()}, {"order_conflict"})
        group = bootstrap_group([left, right, third], config())
        self.assertTrue(group["ambiguous_group"])
        self.assertTrue(all(not pair["accepted_candidates"] for pair in group["pairs"]))

    def test_before_and_change_disambiguate_identical_after_without_action_input(self):
        left, right = sequence("A", [0, 1]), sequence("B", [0, 1])
        for source in (left, right):
            source.features["vision/agentview"][:, 2] = np.eye(8)[2]
        result = align_pair(left, right, config())
        self.assertEqual(set(result.candidates), {(0, 0), (1, 1)})
        right.features["vision/agentview"][:, 1] *= -1
        self.assertFalse(align_pair(left, right, config()).candidates)

    def test_visibility_zero_and_nonfinite_descriptor_never_become_effect_negatives(self):
        left, right = sequence("A", [0, 1, 2]), sequence("B", [0, 1, 2])
        left.visibility[0] = .1
        left.features["vision/agentview"][1] = 0
        left.features["vision/agentview"][2] = np.nan
        result = align_pair(left, right, config())
        self.assertFalse(result.candidates)
        self.assertTrue(all(x["status"] == "unknown" for x in result.unknown_left.values()))
        self.assertTrue(all(x["reason"] == "insufficient_visible_or_finite_descriptor"
                            for x in result.unknown_left.values()))
        json.dumps(result.audit_record(), allow_nan=False)

    def test_zero_visibility_never_matches_at_zero_threshold_but_positive_low_confidence_can(self):
        sources = [sequence(uid, [0, 1, 2], visibility=np.array([0., 1e-6, 1.]))
                   for uid in ("A", "B", "C")]
        settings = config(min_visibility=0.)
        pair = align_pair(sources[0], sources[1], settings)
        self.assertEqual(set(pair.candidates), {(1, 1), (2, 2)})
        self.assertTrue(np.isinf(pair.cost_matrix[0]).all())
        self.assertTrue(np.isinf(pair.cost_matrix[:, 0]).all())
        self.assertEqual(pair.unknown_left[0]["status"], "unknown")
        self.assertEqual(pair.unknown_right[0]["status"], "unknown")
        self.assertAlmostEqual(pair.candidates[1, 1]["confidence"], 1e-6)
        group = bootstrap_group(sources, settings)
        for result in group["pairs"]:
            self.assertEqual([(x["left_index"], x["right_index"])
                              for x in result["accepted_candidates"]], [(1, 1), (2, 2)])
            self.assertEqual(result["unknown_left"][0]["confidence"], 0.)
            self.assertTrue(all(x["confidence"] > 0 for x in result["accepted_candidates"]))
        # Positive factors may still underflow to zero; zero-weight numerical
        # candidates must not disappear from the unknown accounting either.
        tiny = [sequence(uid, [0, 1], visibility=np.full(2, 1e-300)) for uid in ("D", "E")]
        underflow = align_pair(*tiny, config(min_visibility=0., drop_cost=1e100))
        self.assertFalse(underflow.candidates)
        self.assertEqual(len(underflow.unknown_left), 2)
        self.assertEqual(len(underflow.unknown_right), 2)

    def test_camera_channels_are_compared_separately(self):
        left, right = sequence("A", [0, 1]), sequence("B", [0, 1])
        left = replace(left, features={**left.features, "vision/wrist": np.flip(left.features["vision/agentview"], axis=0).copy()})
        right = replace(right, features={"vision/agentview": left.features["vision/wrist"].copy(),
                                         "vision/wrist": left.features["vision/agentview"].copy()})
        # A pooled camera average would incorrectly make both events identical.
        result = align_pair(left, right, config(channel_weights={"vision/agentview": 1., "vision/wrist": 1.}))
        np.testing.assert_allclose(np.diag(result.cost_matrix), 1.)
        self.assertTrue(result.order_conflicts)

    def test_zero_proprioception_and_stationary_camera_change_are_valid(self):
        a, b = sequence("A", [0, 1]), sequence("B", [0, 1])
        for source in (a, b):
            source.features["vision/wrist"] = source.features["vision/agentview"].copy()
            source.features["vision/wrist"][:, 1] = 0
            source.features["proprio/gripper"] = np.zeros((2, 3, 2))
        result = align_pair(a, b, config(channel_weights={"vision/agentview": 1., "vision/wrist": 1.,
                                                         "proprio/gripper": 1.}))
        self.assertEqual(set(result.candidates), {(0, 0), (1, 1)})
        np.testing.assert_array_equal(np.diag(result.cost_matrix), [0, 0])
        self.assertFalse(result.unknown_left)

    def test_one_sided_zero_change_has_explicit_nonnegative_distance(self):
        a, b = sequence("A", [0]), sequence("B", [0])
        a.features["vision/agentview"][:, 1] = 0
        result = align_pair(a, b, config(max_cost=.4))
        self.assertAlmostEqual(result.cost_matrix[0, 0], 1 / 3)
        reverse = align_pair(b, a, config(max_cost=.4))
        np.testing.assert_array_equal(result.cost_matrix, reverse.cost_matrix.T)
        b.features["vision/agentview"][:, 1] = 0
        self.assertEqual(align_pair(a, b, config()).cost_matrix[0, 0], 0.)

    def test_zero_visual_endpoint_is_explicit_missing_not_zero_change(self):
        a, b = sequence("A", [0]), sequence("B", [0])
        a.features["vision/agentview"][:, 0] = 0
        result = align_pair(a, b, config())
        self.assertFalse(result.candidates)
        self.assertEqual(result.unknown_left[0]["reason"], "insufficient_visible_or_finite_descriptor")

    def test_third_realization_must_support_the_same_window_triangle(self):
        a, b, c = sequence("A", [0, 1]), sequence("B", [0, 1]), sequence("C", [0, 2])
        result = bootstrap_group([a, b, c], config())
        pair = result["pairs"][0]
        self.assertEqual([(x["left_index"], x["right_index"]) for x in pair["accepted_candidates"]], [(0, 0)])
        self.assertEqual(pair["unknown_left"][1]["reason"], "insufficient_independent_support")
        self.assertEqual(pair["accepted_candidates"][0]["support"][0]["window_index"], 0)
        self.assertFalse(result["formal_training_quality_verified"])
        self.assertFalse(result["completion_labels_generated"])
        json.dumps(result, allow_nan=False)

    def test_two_realizations_alone_and_missing_success_provenance_stay_unknown(self):
        a, b, c = sequence("A", [0]), sequence("B", [0]), sequence("C", [0])
        result = bootstrap_group([a, b], config())
        self.assertFalse(result["pairs"][0]["accepted_candidates"])
        self.assertEqual(result["pairs"][0]["unknown_left"][0]["reason"], "insufficient_independent_support")
        result = bootstrap_group([replace(a, success_evidence=None), b, c], config())
        self.assertFalse(result["pairs"][0]["accepted_candidates"])
        self.assertEqual(result["pairs"][0]["unknown_left"][0]["reason"], "unverified_success_source")

    def test_distinct_uids_are_not_proof_of_source_independence(self):
        a, b, c = sequence("A", [0]), sequence("B", [0]), sequence("C", [0])
        for missing in ("source_group_id", "independence_evidence_id"):
            result = bootstrap_group([replace(a, **{missing: None}), b, c], config())
            self.assertEqual(result["pairs"][0]["unknown_left"][0]["reason"], "unsupported_source_independence")
        result = bootstrap_group([a, replace(b, source_group_id=a.source_group_id), c], config())
        self.assertEqual(result["pairs"][0]["unknown_left"][0]["reason"], "same_source_group")
        result = bootstrap_group([a, b, replace(c, source_group_id=a.source_group_id)], config())
        self.assertEqual(result["pairs"][0]["unknown_left"][0]["reason"], "insufficient_independent_support")
        d = sequence("D", [0], source_group_id=c.source_group_id)
        result = bootstrap_group([a, b, c, d], config(min_supporting_realizations=2))
        self.assertFalse(result["pairs"][0]["accepted_candidates"])
        result = bootstrap_group([a, b, c, d], config())
        self.assertEqual(len(result["pairs"][0]["accepted_candidates"][0]["support"]), 1)

    def test_test_split_mixed_splits_wrong_task_or_encoder_and_duplicate_sources_rejected(self):
        a, b = sequence("A", [0]), sequence("B", [0])
        with self.assertRaisesRegex(ValueError, "test is forbidden"):
            replace(a, split="test")
        for changes in ({"split": "validation"}, {"task_group": "different-process"},
                        {"feature_source_id": "changed-backbone"}, {"realization_uid": a.realization_uid}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                align_pair(a, replace(b, **changes), config())
        with self.assertRaises(ValueError):
            bootstrap_group([a, a, b], config())

    def test_source_intervals_empty_candidates_hashes_and_no_input_mutation(self):
        a, b, c = sequence("A", [0, 1]), sequence("B", [0, 1]), sequence("C", [0, 1])
        original = a.features["vision/agentview"].copy()
        result = bootstrap_group([a, b, c], config())
        first = result["pairs"][0]
        self.assertEqual(first["accepted_candidates"][1]["left_obs_interval"], [11, 14])
        source = first["pair_audit"]["provenance"]["left"]
        self.assertEqual(source["source_hash"], a.source_hash)
        self.assertEqual(source["time_source_id"], a.time_source_id)
        self.assertEqual(len(source["descriptor_sha256"]), 64)
        np.testing.assert_array_equal(original, a.features["vision/agentview"])
        self.assertFalse(align_pair(sequence("empty", []), a, config()).candidates)
        with self.assertRaises(ValueError):
            replace(a, obs_intervals=np.array([[11, 14], [1, 4]]))
        with self.assertRaises(ValueError):
            replace(a, features={"action/raw": original})


if __name__ == "__main__":
    unittest.main()
