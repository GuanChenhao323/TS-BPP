"""Timestamp-only sparse-window checks; no RGB, labels, policy, or simulator."""

import unittest

import torch

from tsbpp.state_evidence_windows import (
    ACTION, PROPRIO, VISION, TIME_TOLERANCE_SECONDS,
    WindowSupport, select_state_evidence_windows,
)


def select(boundaries, times, sources, *, modes=None, terminal=None, **kwargs):
    count = len(times)
    return select_state_evidence_windows(
        torch.tensor(boundaries, dtype=torch.float64), torch.tensor(times, dtype=torch.float64),
        torch.tensor(modes if modes is not None else [VISION] * count, dtype=torch.long),
        torch.tensor(sources, dtype=torch.long),
        torch.tensor(terminal if terminal is not None else [False] * count, dtype=torch.bool), **kwargs)


class StateEvidenceWindowTests(unittest.TestCase):
    def test_asynchronous_sources_choose_their_own_pre_and_post_frames(self):
        result = select([0., 2., 4.], [1.2, 2.7, 1.8, 2.1, 1.9, 2.2, 2.0],
                        [7, 7, 13, 13, 29, 29, -1],
                        modes=[VISION] * 4 + [PROPRIO] * 2 + [ACTION])
        diag = result.diagnostics
        self.assertEqual(diag["source_ids"].tolist(), [7, 13, 29])
        torch.testing.assert_close(diag["selected_times"][1],
                                   torch.tensor([[1.2, 2.7], [1.8, 2.1], [1.9, 2.2]], dtype=torch.float64))
        self.assertEqual(diag["source_support_codes"][1].tolist(), [WindowSupport.BOTH] * 3)
        self.assertEqual(int(diag["paired_source_count"][1]), 3)
        self.assertFalse(result.candidate_mask[:, -1].any())

    def test_all_regions_of_selected_frame_survive_and_farther_frames_do_not(self):
        result = select([0., 2., 4.], [1.2, 1.2, 1.8, 1.8, 1.8, 2.3, 2.3, 2.8], [0] * 8)
        self.assertEqual(result.candidate_mask[1].tolist(), [False, False, True, True, True, True, True, False])
        self.assertEqual(result.diagnostics["selected_token_counts"][1, 0].tolist(), [3, 2])
        self.assertEqual(result.diagnostics["selected_first_token_indices"][1, 0].tolist(), [2, 5])

    def test_sparse_missing_frames_do_not_expand_distance_limit(self):
        result = select([0., 10., 20.], [7.5, 12.5], [0, 0])
        self.assertEqual(int(result.diagnostics["support_codes"][1]), WindowSupport.NONE)
        self.assertFalse(result.candidate_mask.any())
        self.assertTrue(torch.isnan(result.diagnostics["selected_times"]).all())
        self.assertTrue((result.diagnostics["selected_first_token_indices"] == -1).all())

    def test_close_boundaries_share_real_pre_post_frames_without_ownership_holes(self):
        result = select([0., 0.4, 0.6, 1.], [0., 0.1, 0.9, 1.], [0] * 4,
                        terminal=[False, False, False, True])
        self.assertEqual(result.diagnostics["support_codes"].tolist(),
                         [WindowSupport.EXACT, WindowSupport.BOTH, WindowSupport.BOTH, WindowSupport.EXACT])
        self.assertEqual(result.candidate_mask[1].tolist(), [False, True, True, False])
        torch.testing.assert_close(result.candidate_mask[1], result.candidate_mask[2])

    def test_terminal_reads_real_endpoint_and_preceding_source_evidence(self):
        result = select([0., 0.5, 1.], [0., 0.1, 0.6, 1., 1., 1.],
                        [0, 1, 0, 0, 0, 1], terminal=[False, False, False, False, True, True])
        self.assertEqual(result.candidate_mask[0].tolist(), [True, True, False, False, False, False])
        self.assertTrue(result.candidate_mask[1, 1:3].all())
        self.assertEqual(result.candidate_mask[-1].tolist(), [False, True, True, True, True, True])
        self.assertFalse(result.before_mask[0].any())
        missing_terminal = select([0., 0.5, 1.], [0., 1.], [0, 0])
        self.assertEqual(int(missing_terminal.diagnostics["support_codes"][-1]), WindowSupport.NONE)

    def test_support_categories_and_cross_source_pairing_are_explicit(self):
        fixtures = [([1.8], WindowSupport.PRE_ONLY), ([2.2], WindowSupport.POST_ONLY),
                    ([1.8, 2.2], WindowSupport.BOTH), ([1.8, 2.], WindowSupport.EXACT),
                    ([], WindowSupport.NONE)]
        for times, expected in fixtures:
            with self.subTest(expected=expected):
                result = select([0., 2., 4.], times, [0] * len(times))
                self.assertEqual(int(result.diagnostics["support_codes"][1]), expected)
        cross_source = select([0., 2., 4.], [1.8, 2.2], [0, 1])
        self.assertEqual(int(cross_source.diagnostics["support_codes"][1]), WindowSupport.BOTH)
        self.assertEqual(int(cross_source.diagnostics["paired_source_count"][1]), 0)
        self.assertEqual(cross_source.diagnostics["source_support_codes"][1].tolist(),
                         [WindowSupport.PRE_ONLY, WindowSupport.POST_ONLY])

    def test_midpoint_ties_record_real_frame_reuse(self):
        result = select([0., 2., 4., 6.], [3., 3.], [4, 4])
        self.assertEqual(result.candidate_mask[:, 0].tolist(), [False, True, True, False])
        self.assertEqual(result.diagnostics["token_reuse_counts"].tolist(), [2, 2])
        self.assertEqual(int(result.diagnostics["selected_frame_state_counts"][1, 0, 1]), 2)
        self.assertEqual(int(result.diagnostics["selected_frame_state_counts"][2, 0, 0]), 2)

    def test_tolerance_does_not_widen_windows_or_merge_distinct_frames(self):
        eps = TIME_TOLERANCE_SECONDS
        result = select([0., 2., 4.], [1. - 2 * eps, 1. - 0.5 * eps, 3. + 2 * eps, 3. + 0.5 * eps], [0] * 4)
        self.assertEqual(result.candidate_mask[1].tolist(), [False, True, False, True])
        near = select([0., 2., 4.], [2. - 2 * eps, 2. - 0.5 * eps, 2.], [0] * 3)
        self.assertEqual(near.before_mask[1].tolist(), [True, False, False])
        self.assertEqual(near.after_mask[1].tolist(), [False, True, False])
        self.assertEqual(int(near.diagnostics["support_codes"][1]), WindowSupport.EXACT)
        self.assertEqual(float(near.diagnostics["selected_times"][1, 0, 1]), 2. - 0.5 * eps)

    def test_empty_and_action_only_inputs_remain_unsupported(self):
        for times, sources, modes in (([], [], []), ([1.], [-1], [ACTION])):
            result = select([0., 2.], times, sources, modes=modes)
            self.assertEqual(result.candidate_mask.shape, (2, len(times)))
            self.assertEqual(result.diagnostics["selected_times"].shape, (2, 0, 2))
            self.assertEqual(result.diagnostics["support_codes"].tolist(), [WindowSupport.NONE] * 2)

    def test_selection_is_detached_and_does_not_change_input_metadata(self):
        boundaries = torch.tensor([0., 2., 4.], dtype=torch.float64, requires_grad=True)
        times = torch.tensor([-9., 1.8, 2.2, 9.], dtype=torch.float64, requires_grad=True)
        modes, sources, terminal = torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool)
        values = [boundaries, times, modes, sources, terminal]
        snapshots = [value.detach().clone() for value in values]
        result = select_state_evidence_windows(*values)
        for original, snapshot in zip(values, snapshots):
            torch.testing.assert_close(original, snapshot, rtol=0, atol=0)
        self.assertFalse(result.candidate_mask[:, [0, 3]].any())
        self.assertTrue(all(not value.requires_grad for value in result.diagnostics.values()))

    def test_malformed_identity_clock_or_terminal_metadata_is_rejected(self):
        cases = [
            ([0., 2.], [1.], [-1], [VISION], [False], "Observation sources"),
            ([0., 2.], [1.], [0], [ACTION], [False], "action sources"),
            ([0., 2.], [0., 1.], [0, 0], [VISION, PROPRIO], [False, False], "mix"),
            ([0., 2.], [1.], [-1], [ACTION], [True], "Actions cannot"),
            ([0., 2.], [1.], [0], [VISION], [True], "final boundary"),
            ([0., 0.], [0.], [0], [VISION], [False], "strictly increasing"),
            ([0., 2.], [float("nan")], [0], [VISION], [False], "finite"),
        ]
        for boundaries, times, sources, modes, terminal, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                select(boundaries, times, sources, modes=modes, terminal=terminal)
        for distance in (-1, float("inf"), float("nan"), True):
            with self.assertRaisesRegex(ValueError, "max_distance_seconds"):
                select([0., 2.], [0.], [0], max_distance_seconds=distance)


if __name__ == "__main__":
    unittest.main()
