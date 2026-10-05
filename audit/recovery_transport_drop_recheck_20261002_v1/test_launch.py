"""Real child cleanup under failed telemetry, timeout and file-stat errors."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, '/home/guanchenhao/TS_BPP/tools')
import check_native_policy

spec = importlib.util.spec_from_file_location('recheck_launcher', Path(__file__).with_name('launch.py'))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ChildCleanupTests(unittest.TestCase):
    def check_failure(self, telemetry_error=None, stat_error=None, write_error=False, bad_manifest=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit, data = root / 'audit', root / 'data'
            audit.mkdir()
            data.mkdir()
            if bad_manifest:
                (audit / 'trial_001').mkdir()
                (audit / 'trial_001/manifest.json').write_text('{partial', encoding='ascii')
            plan = dict(audit_root=str(audit), data_root=str(data), source_root=str(root),
                physical_gpu=2, environment={}, max_new_bytes=1000000000, max_wall_seconds=600,
                command=[sys.executable, '-c', 'import time; time.sleep(60)'],
                independence='synthetic cleanup test only')
            path = root / 'plan.json'
            path.write_text(json.dumps(plan), encoding='ascii')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            real_popen = subprocess.Popen
            children = []
            def spawn(*args, **kwargs):
                child = real_popen(*args, **kwargs)
                children.append(child)
                return child
            real_write = Path.write_text
            def write(target, *args, **kwargs):
                if write_error and target.name == 'running.json':
                    raise OSError('synthetic running receipt write failure')
                return real_write(target, *args, **kwargs)
            started = time.monotonic()
            try:
                with patch.object(sys, 'argv', ['launch.py', '--worker', '--plan', str(path),
                      '--plan-sha256', digest]), patch.object(check_native_policy, 'idle_gpu'), \
                      patch.object(launcher.subprocess, 'Popen', side_effect=spawn), \
                      patch.object(launcher.subprocess, 'check_output', side_effect=telemetry_error), \
                      patch.object(launcher, 'size', side_effect=stat_error if stat_error else launcher.size), \
                      patch.object(Path, 'write_text', write):
                    launcher.main()
                self.assertEqual(len(children), 1)
                self.assertIsNotNone(children[0].poll())
                result = json.loads((audit / 'launch_result.json').read_bytes())
                self.assertEqual(result['status'], 'terminal')
                self.assertIn('supervisor_error', result)
                self.assertLess(result['collector_exit_code'], 0)
                self.assertLess(time.monotonic()-started, 10)
                if bad_manifest:
                    self.assertEqual(result['postflight_error']['type'], 'JSONDecodeError')
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.wait()

    def test_telemetry_error_terminates_actual_child(self):
        self.check_failure(telemetry_error=subprocess.CalledProcessError(1, ['nvidia-smi']))

    def test_telemetry_timeout_terminates_actual_child(self):
        self.check_failure(telemetry_error=subprocess.TimeoutExpired(['nvidia-smi'], 5))

    def test_stat_failure_terminates_actual_child(self):
        self.check_failure(stat_error=OSError('synthetic stat failure'))

    def test_initial_receipt_write_failure_terminates_actual_child(self):
        self.check_failure(write_error=True)

    def test_partial_manifest_preserves_terminal_error_receipt(self):
        self.check_failure(telemetry_error=subprocess.TimeoutExpired(['nvidia-smi'], 5),
                           bad_manifest=True)


if __name__ == '__main__':
    unittest.main()
