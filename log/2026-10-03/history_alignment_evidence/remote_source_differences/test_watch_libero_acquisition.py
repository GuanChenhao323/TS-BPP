import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from watch_libero_acquisition import REMOTE_INSPECTION, event_for


class AcquisitionWatchTests(unittest.TestCase):
    def test_running_stalled_and_resumed_progress(self):
        snapshot = dict(run_id='run', status='running', acquisition_process_alive=True,
                        report_mtime_ns=1, staging_signature=[['partial', 10, 1]])
        state = {}
        self.assertIsNone(event_for(snapshot, state, 0))
        self.assertIsNone(event_for(snapshot, state, 1799))
        self.assertEqual(event_for(snapshot, state, 1800), 'run:stalled')
        snapshot['staging_signature'] = [['partial', 20, 2]]
        self.assertIsNone(event_for(snapshot, state, 1801))

    def test_completion_requires_validated_snapshot_not_just_exit_status(self):
        snapshot = dict(run_id='run', status='completed_this_invocation',
                        acquisition_process_alive=False)
        self.assertEqual(event_for(snapshot, {}, 0), 'run:process_missing')
        snapshot['completion_validated'] = True
        self.assertEqual(event_for(snapshot, {}, 0), 'run:complete')
        snapshot.update(status='stopped_with_error', completion_validated=False)
        self.assertEqual(event_for(snapshot, {}, 0), 'run:error')

    def make_fixture(self, root):
        (root / 'audit').mkdir()
        (root / 'staging').mkdir()
        canonical = root / 'data/canonical'
        canonical.mkdir(parents=True)
        items, completed, manifests = [], [], []
        for uid, split in [('train_task', 'train'), ('test_task', 'test')]:
            item = dict(task_uid=uid, split=split, source_sha256='a' * 64,
                        relative_path=uid + '.hdf5')
            target = canonical / item['relative_path']
            target.write_bytes(b'test payload')
            roles = ['train'] * 20 + ['val'] * 5 if split == 'train' else ['test'] * 2
            manifest = dict(status='success', verified=True, canonical_published=True,
                            task_uid=uid, split=split, source_sha256='a' * 64,
                            canonical=dict(bytes=target.stat().st_size, sha256='b' * 64),
                            selection=dict(source_demo_count=50 if split == 'train' else 2),
                            episodes=[dict(episode_uid=f'{uid}::{i}', role=role) for i, role in enumerate(roles)])
            path = Path(str(target) + '.manifest.json')
            path.write_text(json.dumps(manifest))
            manifests.append(path)
            items.append(item)
            completed.append(dict(task_uid=uid))
        plan = dict(files=items, train_demos_per_task=20, validation_demos_per_task=5)
        path = root / 'audit/libero_formal_data_plan_200gb_20260930.json'
        path.write_text(json.dumps(plan))
        import hashlib
        record = dict(plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      planned_this_invocation=2, started_utc='2026-09-30', run_id='acquire_gen25_test',
                      status='completed_this_invocation', completed=completed)
        report = root / 'audit/acquire_gen25_test.json'
        report.write_text(json.dumps(record))
        return report, manifests

    def inspect_fixture(self, root):
        script = REMOTE_INSPECTION.split("\n", 1)[1].rsplit('\nPY', 1)[0]
        script = script.replace("'/data/guanchenhao/ts_bpp'", repr(str(root)))
        return subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)

    def test_remote_completion_check_accepts_actual_test_count_and_rejects_missing_task(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report, _ = self.make_fixture(root)
            valid = self.inspect_fixture(root)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertTrue(json.loads(valid.stdout)['completion_validated'])
            record = json.loads(report.read_text())
            record['completed'].pop()
            report.write_text(json.dumps(record))
            self.assertNotEqual(self.inspect_fixture(root).returncode, 0)

    def test_remote_check_rejects_role_leakage_and_changed_file_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, manifests = self.make_fixture(root)
            original = json.loads(manifests[0].read_text())
            changed = copy.deepcopy(original)
            changed['episodes'][0]['role'] = 'test'
            manifests[0].write_text(json.dumps(changed))
            self.assertNotEqual(self.inspect_fixture(root).returncode, 0)
            manifests[0].write_text(json.dumps(original))
            (root / 'data/canonical/test_task.hdf5').write_bytes(b'truncated')
            self.assertNotEqual(self.inspect_fixture(root).returncode, 0)


if __name__ == '__main__':
    unittest.main()
