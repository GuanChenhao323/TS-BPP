"""Offline transaction tests using local temporary files behind a fake SFTP API."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import tools.data.acquire_libero as acquisition


class FakeSFTP:
    def __init__(self, root):
        self.root = Path(root)
        self.fail_rename_to = None

    def local(self, remote):
        return self.root / remote.lstrip('/')

    def lstat(self, path):
        return self.local(path).lstat()

    def mkdir(self, path):
        self.local(path).mkdir()

    def open(self, path, mode='r'):
        return self.local(path).open({'wx': 'xb', 'r': 'rb'}.get(mode, mode))

    def rename(self, source, destination):
        if destination == self.fail_rename_to:
            self.fail_rename_to = None
            raise ConnectionError('simulated interruption before rename')
        # Atomic no-replace publication, equivalent to the SFTP contract.
        os.link(self.local(source), self.local(destination))
        self.local(source).unlink()

    def posix_rename(self, source, destination):
        os.replace(self.local(source), self.local(destination))

    def remove(self, path):
        self.local(path).unlink()

    def put_bytes(self, path, payload):
        self.local(path).parent.mkdir(parents=True, exist_ok=True)
        self.local(path).write_bytes(payload)

    def put_json(self, path, value):
        self.put_bytes(path, json.dumps(value).encode())


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.sftp = FakeSFTP(self.temporary.name)
        self.item = {'source_sha256': 'a' * 64, 'source_bytes': 1000,
                     'relative_path': 'suite/task.hdf5', 'task_uid': 'repo::task',
                     'split': 'train', 'revision': 'pinned'}
        self.plan = {'train_demos_per_task': 20, 'validation_demos_per_task': 5}
        self.limits = {'data_and_required_cache': 165000000000, 'staging': 5000000000,
                       'checkpoints_logs_diagnostics': 30000000000, 'total': 200000000000}
        self.paths = acquisition.task_paths(self.item)
        for directory in ('/staging', '/audit', '/data/canonical/suite'):
            self.sftp.local(acquisition.REMOTE_ROOT + directory).mkdir(parents=True, exist_ok=True)
        self.payload = b'verified compact canonical bytes'
        names = [f'demo_{i}' for i in range(25)]
        partitions = {'train': names[:20], 'val': names[20:], 'test': []}
        self.report = {'status': 'success', 'verified': True, 'source_sha256': 'a' * 64,
                       'task_uid': self.item['task_uid'], 'split': 'train',
                       'output_bytes': len(self.payload), 'source_deleted': False,
                       'canonical': {'bytes': len(self.payload), 'sha256': hashlib.sha256(self.payload).hexdigest()},
                       'selection': {'retained_demo_count': 25, 'source_demo_count': 50, 'partitions': partitions},
                       'episodes': [{'role': role, 'demo_key': name, 'episode_uid': 'repo::task::' + name}
                                    for role, group in partitions.items() for name in group]}
        self.client = object()
        checksum = mock.patch.object(acquisition, 'remote_sha256',
                                     side_effect=lambda client, path: hashlib.sha256(self.sftp.local(path).read_bytes()).hexdigest())
        checksum.start()
        self.addCleanup(checksum.stop)
        meter = mock.patch.object(acquisition, 'usage', side_effect=lambda client: self.usage())
        meter.start()
        self.addCleanup(meter.stop)

    def usage(self):
        counts = dict.fromkeys(self.limits, 0)
        root = self.sftp.local(acquisition.REMOTE_ROOT)
        for path in root.rglob('*'):
            if path.is_file():
                first = path.relative_to(root).parts[0]
                category = {'data': 'data_and_required_cache', 'staging': 'staging'}.get(first, 'checkpoints_logs_diagnostics')
                counts[category] += path.stat().st_size
        counts['total'] = sum(v for k, v in counts.items() if k != 'total')
        counts['filesystem_free'] = 1000000000000
        return counts

    def stage(self):
        self.sftp.put_bytes(self.paths['stage'], self.payload)
        self.sftp.put_json(self.paths['stage_manifest'], self.report)

    def canonical(self):
        self.sftp.put_bytes(self.paths['destination'], self.payload)
        self.sftp.put_json(self.paths['manifest'], self.report)

    def recover(self, protected=()):
        return acquisition.recover_task(self.client, self.sftp, self.paths, self.item,
                                        self.plan, self.limits, protected)

    def test_reuse_hash_verified_before_owned_raw_and_partial_cleanup(self):
        self.canonical()
        self.sftp.put_bytes(self.paths['raw'], b'redundant raw')
        self.sftp.put_bytes(self.paths['raw'] + '.part', b'partial')
        probe = acquisition.REMOTE_ROOT + '/data/probe.hdf5'
        self.sftp.put_bytes(probe, b'original probe')
        result = self.recover([probe])
        self.assertTrue(result['reused'])
        self.assertFalse(self.sftp.local(self.paths['raw']).exists())
        self.assertFalse(self.sftp.local(self.paths['raw'] + '.part').exists())
        self.assertEqual(self.sftp.local(probe).read_bytes(), b'original probe')

    def test_same_size_corruption_stops_before_any_cleanup(self):
        self.canonical()
        self.sftp.put_bytes(self.paths['destination'], b'X' * len(self.payload))
        self.sftp.put_bytes(self.paths['raw'], b'must remain')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.recover()
        self.assertEqual(self.sftp.local(self.paths['raw']).read_bytes(), b'must remain')

    def test_mismatched_split_roles_or_bytes_are_rejected(self):
        self.canonical()
        for modification in ('split', 'roles', 'bytes', 'uid', 'duplicate'):
            report = copy.deepcopy(self.report)
            if modification == 'split':
                report['split'] = 'test'
            elif modification == 'roles':
                report['episodes'][0]['role'] = 'val'
            elif modification == 'bytes':
                report['canonical']['bytes'] += 1
            elif modification == 'uid':
                report['task_uid'] = 'different'
            else:
                report['episodes'][1] = report['episodes'][0]
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                acquisition.verify_canonical(self.client, self.sftp, self.paths['destination'],
                                              report, self.item, self.plan)

    def test_stage_success_recovers_without_raw_source(self):
        self.stage()
        result = self.recover()
        self.assertTrue(result['recovered_commit'])
        self.assertEqual(self.sftp.local(self.paths['destination']).read_bytes(), self.payload)
        final = acquisition.read_record(self.sftp, self.paths['manifest'])
        self.assertEqual(final['canonical']['path'], self.paths['destination'])
        self.assertFalse(self.sftp.local(self.paths['stage_manifest']).exists())

    def test_crash_after_data_move_before_manifest_publish_recovers(self):
        self.stage()
        self.sftp.fail_rename_to = self.paths['manifest']
        with self.assertRaises(ConnectionError):
            self.recover()
        self.assertTrue(self.sftp.local(self.paths['destination']).exists())
        self.assertFalse(self.sftp.local(self.paths['manifest']).exists())
        self.assertTrue(self.sftp.local(self.paths['stage_manifest']).exists())
        self.assertTrue(self.recover()['recovered_commit'])
        self.assertEqual(self.sftp.local(self.paths['destination']).read_bytes(), self.payload)

    def test_crash_before_data_move_recovers(self):
        self.stage()
        self.sftp.fail_rename_to = self.paths['destination']
        with self.assertRaises(ConnectionError):
            self.recover()
        self.assertTrue(self.sftp.local(self.paths['stage']).exists())
        self.assertTrue(self.recover()['recovered_commit'])

    def test_failed_or_truncated_stage_report_archived_before_retry(self):
        for payload in (b'{"status":"error","error":"conversion failed"}', b'{"status":'):
            self.sftp.put_bytes(self.paths['stage_manifest'], payload)
            self.sftp.put_bytes(self.paths['raw'], b'verified raw retained by caller')
            self.sftp.put_bytes(self.paths['stage'] + '.partial', b'failed derived output')
            archived = acquisition.prepare_retry(self.sftp, self.paths, self.paths['raw'])
            self.assertEqual(self.sftp.local(archived).read_bytes(), payload)
            self.assertTrue(self.sftp.local(self.paths['raw']).exists())
            self.assertFalse(self.sftp.local(self.paths['stage'] + '.partial').exists())

    def test_retry_cleanup_requires_retained_raw(self):
        self.sftp.put_bytes(self.paths['stage_manifest'], b'{"status":"error"}')
        self.sftp.put_bytes(self.paths['stage'] + '.partial', b'preserved without raw')
        with self.assertRaises(FileNotFoundError):
            acquisition.prepare_retry(self.sftp, self.paths, self.paths['raw'])
        self.assertTrue(self.sftp.local(self.paths['stage_manifest']).exists())
        self.assertTrue(self.sftp.local(self.paths['stage'] + '.partial').exists())

    def test_missing_probe_falls_back_to_owned_staging_and_raw_budget(self):
        probe = acquisition.REMOTE_ROOT + '/data/missing_probe.hdf5'
        source, owned = acquisition.select_source(self.sftp, self.item, self.paths, {'a' * 64: probe})
        self.assertEqual(source, self.paths['raw'])
        self.assertTrue(owned)
        current = self.usage()
        self.assertEqual(acquisition.conversion_limit(current, self.limits, 1000),
                         acquisition.conversion_limit(current, self.limits) - 1000)
        with self.assertRaises(RuntimeError):
            acquisition.conversion_limit(current, self.limits, self.limits['staging'])

    def test_existing_manifest_and_unknown_canonical_are_preserved(self):
        self.stage()
        original = b'must not overwrite this existing report'
        self.sftp.put_bytes(self.paths['manifest'], original)
        with self.assertRaises(ValueError):
            self.recover()
        self.assertEqual(self.sftp.local(self.paths['manifest']).read_bytes(), original)
        self.sftp.remove(self.paths['manifest'])
        self.sftp.remove(self.paths['stage_manifest'])
        self.sftp.put_bytes(self.paths['destination'], self.payload)
        with self.assertRaisesRegex(ValueError, 'no verified recovery manifest'):
            self.recover()
        self.assertEqual(self.sftp.local(self.paths['destination']).read_bytes(), self.payload)

    def test_atomic_manifest_does_not_replace_existing_report(self):
        self.sftp.put_json(self.paths['manifest'], {'existing': True})
        with self.assertRaises(FileExistsError):
            acquisition.write_status(self.sftp, self.paths['manifest'], self.report, replace=False)
        self.assertEqual(acquisition.read_record(self.sftp, self.paths['manifest']), {'existing': True})
        self.assertEqual(list(self.sftp.local(self.paths['manifest']).parent.glob('*.new.*')), [])

    def test_delete_boundary_and_probe_protection(self):
        self.sftp.put_bytes(self.paths['raw'], b'protected original')
        self.assertEqual(acquisition.remove_stage_files(self.sftp, self.paths, [self.paths['raw']],
                                                       [self.paths['raw']]), [])
        with self.assertRaises(ValueError):
            acquisition.remove_stage_files(self.sftp, self.paths, [self.paths['destination']])
        self.assertTrue(self.sftp.local(self.paths['raw']).exists())


class UsageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='tsbpp-usage-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, size in (('data/canonical.hdf5', 2), ('staging/source.part', 3),
                           ('tmp/temporary', 5), ('audit/record.json', 7),
                           ('runs/old_state.bin', 11)):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x' * size)

    def usage_with_stat_failure(self, error):
        original_stat = Path.stat
        failing = self.root / 'runs/old_state.bin'

        def changed_stat(path, *args, **kwargs):
            if path == failing:
                raise error(str(path))
            return original_stat(path, *args, **kwargs)

        def local_python(client, script):
            script = script.replace("Path('/data/guanchenhao/ts_bpp')", f'Path({str(self.root)!r})')
            with mock.patch('builtins.print') as output:
                exec(script, {})
            return json.loads(output.call_args.args[0])

        with mock.patch.object(acquisition, 'remote_python', side_effect=local_python), \
                mock.patch.object(Path, 'stat', new=changed_stat):
            return acquisition.usage(object())

    def test_disappearing_training_state_does_not_hide_remaining_usage(self):
        current = self.usage_with_stat_failure(FileNotFoundError)
        self.assertEqual({key: value for key, value in current.items() if key != 'filesystem_free'},
                         {'data_and_required_cache': 2, 'staging': 8,
                          'checkpoints_logs_diagnostics': 7, 'total': 17})
        self.assertGreaterEqual(current['filesystem_free'], 0)

    def test_permission_errors_are_not_treated_as_disappearing_files(self):
        with self.assertRaises(PermissionError):
            self.usage_with_stat_failure(PermissionError)


class StorageAllocationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='tsbpp-storage-allocation-')
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'allocation.json'
        self.plan = {'storage_budget_bytes': {
            'data_and_required_cache': 165000000000, 'staging': 5000000000,
            'checkpoints_logs_diagnostics': 30000000000, 'total': 200000000000}}
        self.plan_sha256 = hashlib.sha256(json.dumps(self.plan).encode()).hexdigest()
        self.allocation = {'schema': 'tsbpp-storage-allocation-1',
                           'plan_sha256': self.plan_sha256,
                           'storage_budget_bytes': {
                               'data_and_required_cache': 150000000000, 'staging': 5000000000,
                               'checkpoints_logs_diagnostics': 45000000000, 'total': 200000000000}}

    def load(self, allocation=None, plan=None):
        self.path.write_text(json.dumps(self.allocation if allocation is None else allocation,
                                        indent=2) + '\n')
        return acquisition.storage_limits(self.plan if plan is None else plan,
                                          self.plan_sha256, self.path)

    def test_default_preserves_original_limits(self):
        before = copy.deepcopy(self.plan)
        limits, receipt = acquisition.storage_limits(self.plan, self.plan_sha256)
        self.assertEqual(limits, before['storage_budget_bytes'])
        self.assertIsNone(receipt)
        self.assertEqual(self.plan, before)

    def test_reallocation_binds_receipt_to_exact_bytes_without_changing_plan(self):
        before = copy.deepcopy(self.plan)
        limits, receipt = self.load()
        self.assertEqual(limits, self.allocation['storage_budget_bytes'])
        self.assertEqual(receipt, {
            'path': str(self.path.resolve()),
            'sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(),
            'record': self.allocation})
        self.assertEqual(self.plan, before)

    def test_wrong_or_missing_schema_and_plan_hash_are_rejected(self):
        for key in ('schema', 'plan_sha256'):
            for missing in (False, True):
                with self.subTest(key=key, missing=missing):
                    allocation = copy.deepcopy(self.allocation)
                    if missing:
                        allocation.pop(key)
                    else:
                        allocation[key] = 'different'
                    with self.assertRaises(ValueError):
                        self.load(allocation)

    def test_missing_or_extra_budget_keys_are_rejected(self):
        for key in self.allocation['storage_budget_bytes']:
            with self.subTest(missing=key):
                allocation = copy.deepcopy(self.allocation)
                allocation['storage_budget_bytes'].pop(key)
                with self.assertRaises(ValueError):
                    self.load(allocation)
        allocation = copy.deepcopy(self.allocation)
        allocation['storage_budget_bytes']['unaccounted_cache'] = 1
        with self.assertRaises(ValueError):
            self.load(allocation)

    def test_all_budget_values_require_positive_integers(self):
        for key, valid in self.allocation['storage_budget_bytes'].items():
            for invalid in (True, float(valid), -1, 0):
                with self.subTest(key=key, invalid=invalid):
                    allocation = copy.deepcopy(self.allocation)
                    allocation['storage_budget_bytes'][key] = invalid
                    with self.assertRaises(ValueError):
                        self.load(allocation)

    def test_category_sum_must_equal_total(self):
        allocation = copy.deepcopy(self.allocation)
        allocation['storage_budget_bytes']['data_and_required_cache'] -= 1
        with self.assertRaises(ValueError):
            self.load(allocation)

    def test_explicit_expansion_accepts_400gb_without_changing_original_plan(self):
        before = copy.deepcopy(self.plan)
        allocation = copy.deepcopy(self.allocation)
        allocation['storage_budget_bytes']['checkpoints_logs_diagnostics'] += 200_000_000_000
        allocation['storage_budget_bytes']['total'] = 400_000_000_000
        limits, receipt = self.load(allocation)
        self.assertEqual(limits, allocation['storage_budget_bytes'])
        self.assertEqual(receipt['record'], allocation)
        self.assertEqual(self.plan, before)

    def test_total_cannot_exceed_400gb_even_with_explicit_allocation(self):
        allocation = copy.deepcopy(self.allocation)
        allocation['storage_budget_bytes']['checkpoints_logs_diagnostics'] += 200_000_000_001
        allocation['storage_budget_bytes']['total'] = 400_000_000_001
        with self.assertRaises(ValueError):
            self.load(allocation)
        oversized_plan = copy.deepcopy(self.plan)
        oversized_plan['storage_budget_bytes'] = allocation['storage_budget_bytes']
        with self.assertRaises(ValueError):
            acquisition.storage_limits(oversized_plan, self.plan_sha256)

    def test_staging_cannot_borrow_more_capacity(self):
        allocation = copy.deepcopy(self.allocation)
        allocation['storage_budget_bytes']['staging'] += 1
        allocation['storage_budget_bytes']['data_and_required_cache'] -= 1
        with self.assertRaises(ValueError):
            self.load(allocation)

    def test_reallocation_accepts_31gb_but_keeps_45gb_checkpoint_ceiling(self):
        current = {'data_and_required_cache': 127000000000, 'staging': 2000000000,
                   'checkpoints_logs_diagnostics': 31000000000, 'total': 160000000000,
                   'filesystem_free': 300000000000}
        with self.assertRaisesRegex(RuntimeError, 'checkpoints_logs_diagnostics'):
            acquisition.check_budget(current, self.plan['storage_budget_bytes'])
        limits, _ = self.load()
        acquisition.check_budget(current, limits)
        self.assertGreater(acquisition.conversion_limit(current, limits), 0)
        current.update(checkpoints_logs_diagnostics=45000000000, total=174000000000)
        acquisition.check_budget(current, limits)
        current['checkpoints_logs_diagnostics'] += 1
        current['total'] += 1
        with self.assertRaisesRegex(RuntimeError, 'checkpoints_logs_diagnostics'):
            acquisition.check_budget(current, limits)


if __name__ == '__main__':
    unittest.main()
