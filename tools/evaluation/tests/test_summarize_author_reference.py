
# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import json
import tempfile
import unittest

from tools.evaluation.summarize_author_reference import summarize


class ReferenceSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worker = self.root / 'worker.json'
        self.launch_path = self.root / 'launch.json'
        protocol = dict(seed=1, checkpoint_task='liberogen_goal_chain', checkpoint_sha256='a' * 64,
                        max_steps=600, n_inits=50, n_envs=10)
        tasks = [dict(task_uid=f'task{i}', trials=50, successes=25,
                      metrics={f'score/test_task{i}_{j}': int(j < 25) for j in range(50)},
                      elapsed_seconds=1.0, media=[]) for i in range(10)]
        self.report = dict(status='success', purpose='reference_evaluation', seed=1,
                           checkpoint_task='liberogen_goal_chain', n_inits=50, n_envs=10,
                           max_steps_before_native_gripper_settling=600, policy_or_normalizer_fitting=False,
                           cache_created=False, checkpoint_observed_sha256='a' * 64,
                           strict_loading=dict(missing=[], unexpected=[]), tasks=tasks,
                           inputs=[dict(task_uid=t['task_uid']) for t in tasks],
                           peak_allocated_bytes=1, peak_reserved_bytes=1)
        self.launch = dict(expected_task_uids=[t['task_uid'] for t in tasks], expected_trials=500,
                           reference_protocol=protocol, workers=[dict(rank=0, result=str(self.worker))])

    def run_summary(self):
        self.worker.write_text(json.dumps(self.report))
        self.launch_path.write_text(json.dumps(self.launch))
        return summarize(self.launch_path)

    def test_explicit_chain_seed_and_horizon_are_preserved(self):
        result = self.run_summary()
        self.assertEqual(result['successes'], 250)
        self.assertEqual(result['success_fraction'], .5)
        self.assertEqual(result['reference_protocol']['seed'], 1)
        self.assertIsNone(result['reporting_correction'])

    def test_partial_worker_never_publishes_aggregate(self):
        self.report['status'] = 'running'
        result = self.run_summary()
        self.assertEqual(result['status'], 'pending')
        self.assertNotIn('success_fraction', result)

    def test_wrong_checkpoint_rejected(self):
        self.report['checkpoint_observed_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.run_summary()

    def test_same_trial_count_with_missing_initial_state_rejected(self):
        scores = self.report['tasks'][0]['metrics']
        scores['score/test_task0_100'] = scores.pop('score/test_task0_49')
        with self.assertRaisesRegex(ValueError, 'initial-state index'):
            self.run_summary()

    def test_duplicate_task_cannot_replace_missing_task(self):
        self.report['tasks'][-1] = self.report['tasks'][0]
        with self.assertRaises(ValueError):
            self.run_summary()


if __name__ == '__main__':
    unittest.main()
