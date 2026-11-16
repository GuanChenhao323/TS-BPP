"""Tiny formal-run/proc fixtures; never execute training or deserialize weights."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import json
import shutil
import tempfile
import unittest
from unittest.mock import patch

import yaml

import tools.ops.inspect_formal_training as inspect


class FormalInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'runs/formal'
        self.out.mkdir(parents=True)
        self.source = self.root / 'frozen'
        self.entry = self.source / 'tools/trainers/train_bpp_formal.py'
        self.proc = self.root / 'proc'
        (self.proc / 'sys/kernel/random').mkdir(parents=True)
        (self.proc / 'sys/kernel/random/boot_id').write_text('fixture-boot')
        self.addCleanup(patch.stopall)
        patch.object(inspect, 'PROC_ROOT', self.proc).start()
        self.cfg = {'training': {'num_epochs': 13, 'max_train_steps': None, 'use_ema': True},
                    'training_state': {'save_final': True, 'stop_after_epoch': None,
                        'protocol': {'implementation_files': {'implementation/tsbpp/epoch_resume.py': 'a'*64,
                                     'tools/trainers/train_bpp_formal.py': 'c'*64},
                                     'native_workspace_sha256': 'b'*64}}}
        self.prep = {'suite': 'combination', 'formal_epochs': 13, 'max_train_steps': None,
                     'world_size': 2, 'source_root': str(self.source)}
        self.save_cfg()

    def write_json(self, path, value):
        path.write_text(json.dumps(value))

    def save_cfg(self):
        path = self.out / 'resolved_config.yaml'
        path.write_text(yaml.safe_dump(self.cfg))
        self.prep['config_sha256'] = inspect.sha(path)
        self.write_json(self.out / 'preparation.json', self.prep)

    def process(self, pid, *, worker=True, out=None, state='S', start=100):
        path = self.proc / str(pid)
        path.mkdir(exist_ok=True)
        fields = [state] + ['0']*20
        fields[19] = str(start)
        (path / 'stat').write_text(f'{pid} (python worker) ' + ' '.join(fields))
        args = ['/python'] + ([] if worker else ['-m', 'torch.distributed.run'])
        args += [str(self.entry), '--worker', '--out', str(out or self.out)]
        (path / 'cmdline').write_bytes(('\0'.join(args)+'\0').encode())

    def launch(self, *, complete=False, alive=True):
        epochs = self.prep['formal_epochs']
        self.write_json(self.out / 'launch.json', {'launcher_pid': 100})
        if alive: self.process(100, worker=False)
        for rank in range(2):
            row = {'pid': 200+rank, 'rank': rank, 'world_size': 2, 'formal_epochs': epochs,
                   'max_train_steps': None, 'config_sha256': self.prep['config_sha256'],
                   'completed_epochs': epochs if complete else 1, 'gradient_steps': 20,
                   'started_utc': '2026-10-01T00:00:00Z', 'status': 'complete' if complete else 'training'}
            self.write_json(self.out/f'progress.rank{rank}.json', row)
            if alive: self.process(200+rank)

    def final_state(self):
        epochs = self.prep['formal_epochs']
        state = self.out/'training_state'/f'epoch_{epochs:06d}'
        state.mkdir(parents=True)
        names = ['pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
                 'custom_checkpoint_1.pkl', 'rng_rank_0.pt', 'rng_rank_1.pt',
                 'random_states_0.pkl', 'random_states_1.pkl']
        for name in names: (state/name).write_bytes(b'opaque synthetic checkpoint')
        (state/'resolved_config.yaml').write_text(yaml.safe_dump(self.cfg))
        files = {p.name: {'bytes': p.stat().st_size, 'sha256': inspect.sha(p)} for p in state.iterdir()}
        record = {'schema': 'tsbpp-epoch-training-state-1', 'identity': inspect.state_identity(self.cfg, 2),
                  'next_epoch': epochs, 'world_size': 2, 'output_dir': str(self.out.resolve()),
                  'boundary': 'after_validation_ema_restore_and_counters', 'files': files}
        self.write_json(state/'complete.json', record)
        (self.out/'checkpoints').mkdir()
        (self.out/'checkpoints/latest.ckpt').write_bytes(b'opaque final inference checkpoint')
        return state

    def inspect(self, cache=None):
        return inspect.inspect_runs(self.root, {} if cache is None else cache)['formal']

    def test_unlaunched_prepared_is_not_failure(self):
        self.assertEqual(self.inspect()['status'], 'prepared')

    def test_historical_entry_is_read_from_immutable_run_manifest(self):
        files = self.cfg['training_state']['protocol']['implementation_files']
        files['tools/train_bpp_formal.py'] = files.pop('tools/trainers/train_bpp_formal.py')
        self.entry = self.source / 'tools/train_bpp_formal.py'
        self.save_cfg()
        self.launch()
        self.assertTrue(self.inspect()['workers_alive'])

    def test_chain_requires_seven_complete_epochs(self):
        self.prep.update(suite='chain', formal_epochs=7)
        self.cfg['training']['num_epochs']=7; self.save_cfg()
        self.launch(complete=True, alive=False); self.final_state()
        result=self.inspect()
        self.assertTrue(result['completion_validated']); self.assertEqual(result['expected_epochs'],7)

    def test_config_sha_and_step_cutoff_are_rejected(self):
        path=self.out/'resolved_config.yaml'; path.write_text(path.read_text()+'\n# changed\n')
        self.assertIn('configuration SHA',self.inspect()['error'])
        self.cfg['training']['max_train_steps']=20; self.save_cfg()
        self.assertEqual(self.inspect()['status'],'invalid')

    def test_active_run_and_process_state_change_does_not_fake_progress(self):
        self.launch()
        before = self.inspect()
        self.assertEqual(before['status'], 'running')
        self.assertTrue(before['workers_alive'])
        self.process(200, state='R')
        self.assertEqual(self.inspect()['progress_signature'], before['progress_signature'])

    def test_complete_requires_all_ranks_and_exited_processes(self):
        self.launch(complete=True)
        self.final_state()
        self.assertEqual(self.inspect()['status'], 'finishing')
        shutil.rmtree(self.proc/'100'); shutil.rmtree(self.proc/'200'); shutil.rmtree(self.proc/'201')
        result = self.inspect()
        self.assertEqual(result['status'], 'complete')
        self.assertTrue(result['completion_validated'])
        row = json.loads((self.out/'progress.rank1.json').read_text()); row['status'] = 'training'
        self.write_json(self.out/'progress.rank1.json', row)
        self.assertEqual(self.inspect()['status'], 'failed')

    def test_false_complete_short_epochs_is_rejected(self):
        self.launch(complete=True, alive=False)
        for rank in range(2):
            path = self.out/f'progress.rank{rank}.json'; row = json.loads(path.read_text()); row['completed_epochs']=2
            self.write_json(path,row)
        self.assertEqual(self.inspect()['status'], 'failed')
        self.cfg['training']['num_epochs']=2; self.save_cfg()
        self.assertEqual(self.inspect()['status'], 'invalid')

    def test_missing_final_state_ema_or_inference_is_invalid(self):
        self.launch(complete=True, alive=False)
        self.assertEqual(self.inspect()['status'], 'invalid')
        state = self.final_state()
        self.assertTrue(self.inspect()['completion_validated'])
        ema = state/'custom_checkpoint_1.pkl'; raw = ema.read_bytes(); ema.unlink()
        self.assertEqual(self.inspect()['status'], 'invalid')
        ema.write_bytes(raw)
        (self.out/'checkpoints/latest.ckpt').unlink()
        self.assertEqual(self.inspect()['status'], 'invalid')

    def test_state_sha_and_identity_are_checked(self):
        self.launch(complete=True, alive=False); state = self.final_state()
        path=state/'optimizer.bin'; raw=path.read_bytes(); path.write_bytes(b'x'*len(raw))
        self.assertIn('SHA mismatch', self.inspect()['error'])
        path.write_bytes(raw)
        p=state/'complete.json'; record=json.loads(p.read_text()); record['identity']='c'*64
        self.write_json(p,record)
        self.assertIn('identity', self.inspect()['error'])

    def test_pid_reuse_wrong_run_zombie_and_changed_birth(self):
        self.launch(); before=self.inspect()
        self.process(200, out=self.root/'other')
        self.assertEqual(self.inspect()['status'], 'failed')
        self.process(200, state='Z')
        self.assertEqual(self.inspect()['status'], 'failed')
        self.process(200, start=101)
        self.assertEqual(self.inspect({'formal':before})['status'], 'failed')

    def test_terminal_cache_reused_and_changed_payload_rehashed(self):
        self.launch(complete=True, alive=False); state=self.final_state()
        first=self.inspect(); original=inspect.sha
        def no_payload_rehash(path):
            if Path(path).suffix in {'.bin','.pkl','.pt','.ckpt'}: raise AssertionError('Large payload rehashed')
            return original(path)
        with patch.object(inspect,'sha',side_effect=no_payload_rehash):
            second=self.inspect({'formal':first})
        self.assertTrue(second['verification_cache_hit'])
        path=state/'optimizer.bin'; raw=path.read_bytes(); path.write_bytes(b'!'+raw[1:])
        self.assertEqual(self.inspect({'formal':first})['status'],'invalid')

    def test_one_invalid_run_does_not_hide_others_and_config_stop_rejected(self):
        other=self.root/'runs/broken'; other.mkdir(); (other/'preparation.json').write_text('{bad')
        result=inspect.inspect_runs(self.root,{})
        self.assertEqual(result['formal']['status'],'prepared'); self.assertEqual(result['broken']['status'],'invalid')
        self.cfg['training_state']['stop_after_epoch']=2; self.save_cfg()
        self.assertEqual(self.inspect()['status'],'invalid')


if __name__ == '__main__':
    unittest.main()
