"""Ensure maximum-prompt selection cannot silently use VAL or partial clocks."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
from types import SimpleNamespace
import unittest

from tools.checks.check_joint_logical_batch import maximum_train_source


class MaximumTrainSourceTests(unittest.TestCase):
    def setUp(self):
        sources = {'train-short': dict(split='train', raw_length=50),
                   'train-long': dict(split='train', raw_length=477),
                   'val-longer': dict(split='val', raw_length=999)}
        self.contract = SimpleNamespace(sha256='contract', episodes={
            uid: SimpleNamespace(source=row) for uid, row in sources.items()})
        self.registry = dict(time_contract_sha256='contract', entries={
            uid: dict(role=row['split'], raw_length=row['raw_length'])
            for uid, row in sources.items()})

    def test_train_maximum_excludes_longer_validation_episode(self):
        self.assertIs(maximum_train_source(self.contract, self.registry),
                      self.contract.episodes['train-long'].source)

    def test_partial_and_extra_registry_coverage_refused(self):
        for changed in ('missing', 'extra'):
            with self.subTest(changed=changed):
                registry = copy.deepcopy(self.registry)
                if changed == 'missing':
                    del registry['entries']['train-long']
                else:
                    registry['entries']['unbound'] = dict(role='train', raw_length=1000)
                with self.assertRaisesRegex(ValueError, 'complete clock coverage'):
                    maximum_train_source(self.contract, registry)

    def test_rebound_role_or_length_refused(self):
        for key, value in (('role', 'val'), ('raw_length', 1)):
            with self.subTest(key=key):
                registry = copy.deepcopy(self.registry)
                registry['entries']['train-long'][key] = value
                with self.assertRaisesRegex(ValueError, 'role/length'):
                    maximum_train_source(self.contract, registry)

    def test_other_time_contract_refused(self):
        self.registry['time_contract_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'causal contract differ'):
            maximum_train_source(self.contract, self.registry)

    def test_validation_only_contract_refused(self):
        self.contract.episodes = {'val-longer': self.contract.episodes['val-longer']}
        self.registry['entries'] = {'val-longer': self.registry['entries']['val-longer']}
        with self.assertRaisesRegex(ValueError, 'TRAIN episode'):
            maximum_train_source(self.contract, self.registry)


if __name__ == '__main__':
    unittest.main()
