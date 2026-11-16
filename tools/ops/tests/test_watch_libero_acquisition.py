
# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

import tools.ops.watch_libero_acquisition as watcher
from tools.ops.watch_libero_acquisition import REMOTE_INSPECTION, event_for, training_event_for, event_eligible, poll_worker
from tools.ops.continuation_supervisor import run_job, process_identity


class AcquisitionWatchTests(unittest.TestCase):
    def test_training_requires_verified_completion_and_detects_stall(self):
        snapshot = dict(run_id='formal13', status='running', completion_validated=False,
                        progress_signature='epoch0-step1', progress=[])
        state = {}
        self.assertIsNone(training_event_for(snapshot, state, 0))
        self.assertEqual(training_event_for(snapshot, state, 1800), 'training:formal13:stalled')
        snapshot['progress_signature'] = 'epoch1-step1476'
        self.assertIsNone(training_event_for(snapshot, state, 1801))
        snapshot.update(status='complete')
        self.assertIsNone(training_event_for(snapshot, state, 5000))
        snapshot['completion_validated'] = True
        self.assertEqual(training_event_for(snapshot, state, 5001), 'training:formal13:complete')
        snapshot.update(status='failed', completion_validated=False)
        self.assertIn(':error:', training_event_for(snapshot, state, 5002))
        snapshot['status'] = 'prepared'
        self.assertIsNone(training_event_for(snapshot, state, 9999))

    def test_supervisor_exit_receipt_retry_and_dedup(self):
        for code in (0, 23):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'prompt').write_text('fixture')
                job = dict(event='training:r:complete', workspace=str(root), prompt=str(root / 'prompt'),
                           log=str(root / 'log'), receipt=str(root / 'exit.json'),
                           command=[sys.executable, '-c', f'import sys; print("fixture"); sys.exit({code})'])
                path = root / 'job.json';path.write_text(json.dumps(job))
                self.assertEqual(run_job(path), 0 if code == 0 else 1)
                receipt = json.loads((root / 'exit.json').read_text())
                self.assertEqual(receipt['exit_code'], code)
                state = dict(worker_status='running', worker_receipt=job['receipt'], worker_event=job['event'],
                             event_attempts={job['event']: {'status': 'running', 'attempts': 1}},
                             handled_events=[], status='watching')
                self.assertFalse(poll_worker(state, 100))
                self.assertEqual(state['status'], 'watching')
                self.assertFalse(event_eligible(job['event'], state, 100))
                self.assertEqual(event_eligible(job['event'], state, 3700), code != 0)
                with self.assertRaises(FileExistsError):
                    run_job(path)

    @unittest.skipUnless(Path('/proc/self/stat').is_file(), 'Requires Linux /proc process identities')
    def test_live_or_unacknowledged_worker_never_starts_a_duplicate(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            state = dict(worker_status='running', worker_receipt=str(Path(temporary) / 'missing.json'),
                         worker_job=str(Path(temporary) / 'job.json'), worker_identity=process_identity(os.getpid()))
            self.assertTrue(poll_worker(state, 0))
            self.assertEqual(state['worker_status'], 'running')
            state['worker_identity']['start_ticks'] = 'wrong-generation'
            self.assertTrue(poll_worker(state, 1))
            self.assertEqual(state['worker_status'], 'uncertain')

    def test_loop_keeps_inspecting_after_acquisition_and_training_continuations(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary);audit = workspace / 'TS_BPP/audit';audit.mkdir(parents=True)
            (audit / 'libero_formal_data_plan_200gb_20260930.json').write_text('{}')
            calls, launches, clock = [], [], [0.0]
            def acquisition(*args):
                calls.append('acquisition')
                return dict(run_id='acq', status='completed_this_invocation', completion_validated=True,
                            acquisition_process_alive=False)
            def training(*args):
                count = len(calls)
                if count == 3:
                    (audit / 'exit1.json').write_text(json.dumps(dict(status='exited', exit_code=0)))
                if count == 4:
                    (audit / 'libero_acquisition_watch.stop').touch()
                return {'run': dict(run_id='run', status='complete' if count >= 2 else 'running',
                                    completion_validated=count >= 2, progress_signature=str(count), progress=[])}
            def launch(event, workspace, state_path, state, codex):
                launches.append(event)
                receipt = audit / ('exit' + str(len(launches)) + '.json')
                import os
                record = (dict(status='running', supervisor=process_identity(os.getpid()))
                          if len(launches) == 1 else dict(status='exited', exit_code=0))
                receipt.write_text(json.dumps(record))
                state.update(worker_status='running', worker_receipt=str(receipt), worker_event=event)
                state['event_attempts'][event] = dict(status='running')
                return Mock(poll=lambda: 0)
            def sleep(seconds):
                clock[0] += seconds
            argv = ['watch', '--workspace', str(workspace), '--thread-id', 'fixture', '--interval', '60']
            with patch.object(sys, 'argv', argv), patch.object(watcher.shutil, 'which', return_value='codex'), \
                    patch.object(watcher, 'inspect', side_effect=acquisition), \
                    patch.object(watcher, 'inspect_training', side_effect=training), \
                    patch.object(watcher, 'launch_worker', side_effect=launch), \
                    patch.object(watcher.time, 'time', side_effect=lambda: clock[0]), \
                    patch.object(watcher.time, 'sleep', side_effect=sleep):
                watcher.main()
            self.assertEqual(len(calls), 4)
            self.assertEqual(launches, ['acq:complete', 'training:run:complete'])
            saved = json.loads((audit / 'libero_acquisition_watch.json').read_text())
            self.assertEqual(saved['status'], 'stopped')
            self.assertEqual(saved['handled_events'], launches)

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
