"""Independent native chunks, explicit clocks and same-episode CPU collation."""
from dataclasses import fields
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from tsbpp.causal_history import build_causal_unroll, read_native_history
from tsbpp.structured_batching import collate_causal_unroll


def fixture(uid='task::demo_0', *, length=24, archived=True, start=2,
            stride=1, reset=None, unknown=None):
    action_time=np.arange(1,length+1,dtype=np.float64)*.05
    obs_time=action_time.copy() if archived else np.arange(length+1,dtype=np.float64)*.05
    clocks=dict(obs_time=obs_time,action_end_time=action_time,
                action_valid=np.ones(length,dtype=bool),manual_reset=np.zeros(len(obs_time),dtype=bool))
    if reset is not None: clocks['manual_reset'][reset]=True
    if unknown is not None:
        clocks['action_valid'][unknown]=False;clocks['action_end_time'][unknown]=np.nan
    plan=build_causal_unroll(uid,**clocks,
        query_obs_index=np.arange(length-1 if archived else length,dtype=np.int64),
        query_action_index=np.arange(1 if archived else 0,length,dtype=np.int64),
        start_query=start,query_stride=stride)
    # Synthetic source values are keyed by raw indices, not by query number.
    obs=torch.arange(len(obs_time)*3,dtype=torch.float32).reshape(-1,3)
    action=torch.arange(length*10,dtype=torch.float32).reshape(-1,10)/100
    sample={'source_uid':uid,'current_obs':{'ee_pos':obs[plan.current_obs_source_index.copy()]},
            'history_obs':{'ee_pos':obs[plan.history_obs_source_index.copy()]},
            'history_action_exec':torch.zeros(4,8,10)}
    for field in fields(plan):
        value=getattr(plan,field.name)
        if isinstance(value,np.ndarray):
            sample[field.name]=torch.tensor(value,dtype=torch.float32 if value.dtype.kind=='f' else None)
    valid=sample['history_action_valid']; ids=sample['history_action_source_index']
    sample['history_action_exec'][valid]=action[ids[valid]]
    sample['query_action']=torch.zeros(4,10)
    qvalid=sample['query_action_valid']; qids=sample['query_action_source_index']
    sample['query_action'][qvalid]=action[qids[qvalid]]
    chunks=torch.full((4,16,10),float('nan'))
    chunk_valid=torch.zeros(4,16,dtype=torch.bool)
    chunk_ids=torch.full((4,16),-1,dtype=torch.long)
    later_reset=np.flatnonzero(clocks['manual_reset'] & (np.arange(len(obs_time))>plan.query_obs_source_index[0]))
    stop_time=obs_time[later_reset[0]] if len(later_reset) else float('inf')
    for u in range(4):
        if not plan.query_valid[u]:continue
        for h in range(16):
            index=int(qids[u])+h
            if index>=length:continue
            chunk_ids[u,h]=index;chunks[u,h]=action[index]
            chunk_valid[u,h]=bool(clocks['action_valid'][index] and action_time[index]<=stop_time)
    return sample,clocks,chunks,chunk_valid,chunk_ids


def collate_args(*rows,stride=1):
    return dict(samples=[r[0] for r in rows],action_chunks=torch.stack([r[2] for r in rows]),
                action_valid=torch.stack([r[3] for r in rows]),
                action_source_indices=torch.stack([r[4] for r in rows]),
                action_uids=[r[0]['source_uid'] for r in rows],
                clocks_by_uid={r[0]['source_uid']:r[1] for r in rows},query_stride=stride)


class StructuredBatchingTests(unittest.TestCase):
    def test_two_episode_rows_keep_full_native_chunks_and_real_times(self):
        args=collate_args(fixture(),fixture('new::demo_2',archived=False,start=4))
        result=collate_causal_unroll(**args)
        self.assertEqual(result['query_uids'],('task::demo_0','new::demo_2'))
        self.assertEqual(len(result['steps']),4)
        for u,step in enumerate(result['steps']):
            self.assertEqual(set(step),{'obs','action','action_valid','history','meta'})
            self.assertEqual(step['obs']['ee_pos'].shape,(2,2,3))
            self.assertEqual(step['history']['history_obs']['ee_pos'].shape,(2,8,2,3))
            self.assertEqual(step['history']['history_pair_offsets'].shape,(2,8,2))
            self.assertEqual(step['action'].shape,(2,16,10))
            torch.testing.assert_close(step['action'],args['action_chunks'][:,u])
            self.assertFalse(torch.equal(step['action'][:,0],step['action'][:,1]))
            self.assertEqual(step['meta']['observation_time'].dtype,torch.float64)
            torch.testing.assert_close(step['meta']['observation_time'],torch.tensor([(.15+.05*u),(.2+.05*u)],dtype=torch.float64))
            self.assertNotIn('observation_quality',step['meta'])
            self.assertNotIn('history_sufficient',step['meta'])

    def test_end_padding_masks_targets_without_mutating_input(self):
        args=collate_args(fixture(length=8,start=5))
        # Safe raw tail repetition is allowed solely as masked padding.
        args['action_source_indices'][0,0,2:]=7
        before=args['action_chunks'].clone()
        result=collate_causal_unroll(**args)
        self.assertTrue(result['steps'][0]['meta']['query_valid'][0])
        self.assertFalse(result['steps'][2]['meta']['query_valid'][0])
        self.assertFalse(result['steps'][2]['action_valid'].any())
        self.assertFalse(result['steps'][2]['action'].any())
        self.assertFalse(result['steps'][0]['action'][0,2:].any())
        torch.testing.assert_close(args['action_chunks'],before,equal_nan=True)
        result['steps'][0]['action'][0,0,0]=-123
        self.assertNotEqual(args['action_chunks'][0,0,0,0],-123)

    def test_reset_terminates_unroll_and_chunk_before_new_segment(self):
        args=collate_args(fixture(archived=False,start=2,reset=4))
        result=collate_causal_unroll(**args)
        self.assertEqual([bool(s['meta']['query_valid'][0]) for s in result['steps']],[True,True,False,False])
        self.assertEqual(result['steps'][0]['action_valid'].sum(),2)
        # Completion exactly at reset obs belongs to the old action segment;
        # the following action belongs to the new segment and must be masked.
        args['action_valid'][0,0,2]=True
        with self.assertRaisesRegex(ValueError,'reset'):collate_causal_unroll(**args)

    def test_post_reset_history_discards_previous_segment(self):
        args=collate_args(fixture(archived=False,start=4,reset=4))
        result=collate_causal_unroll(**args)
        self.assertFalse(result['steps'][0]['history']['history_action_valid'].any())
        args['samples'][0]['history_obs_source_index'][0,0,0]=3
        with self.assertRaisesRegex(ValueError,'reset segment'):collate_causal_unroll(**args)

    def test_query_stride_is_distinct_from_native_chunk_stride_one(self):
        args=collate_args(fixture(length=40,stride=4),stride=4)
        result=collate_causal_unroll(**args)
        self.assertEqual([int(s['meta']['action_index'][0]) for s in result['steps']],[3,7,11,15])
        self.assertEqual(result['steps'][0]['meta']['action_source_indices'][0,:3].tolist(),[3,4,5])
        args['action_source_indices'][0,0,1]=7
        with self.assertRaisesRegex(ValueError,'stride 1'):collate_causal_unroll(**args)

    def test_uid_u_horizon_and_query_order_must_match(self):
        for case in ('uid','u','horizon','source','query_order','query_after_padding'):
            args=collate_args(fixture(length=8,start=5) if case=='query_after_padding' else fixture())
            if case=='uid':args['action_uids'][0]='other::demo'
            if case=='u':args['expected_unroll']=3
            if case=='horizon':args['action_chunks']=args['action_chunks'][:,:,:1]
            if case=='source':args['action_source_indices'][0,0,0]+=1
            if case=='query_order':args['samples'][0]['query_obs_source_index'][1]+=1
            if case=='query_after_padding':args['samples'][0]['query_valid'][3]=True
            with self.subTest(case=case),self.assertRaises(ValueError):collate_causal_unroll(**args)

    def test_unknown_execution_cannot_be_promoted_to_imitation(self):
        args=collate_args(fixture(unknown=4))
        result=collate_causal_unroll(**args)
        self.assertFalse(result['steps'][0]['action_valid'][0,1])
        args['action_valid'][0,0,1]=True
        with self.assertRaisesRegex(ValueError,'unavailable'):collate_causal_unroll(**args)

    def test_future_observation_target_action_or_false_clock_rejected(self):
        for case in ('future_obs','target_action','pair_clock','action_clock'):
            args=collate_args(fixture()); sample=args['samples'][0]
            if case=='future_obs':sample['history_obs_source_index'][0,0,0]=3
            if case=='target_action':sample['history_action_source_index'][0,-1]=3
            if case=='pair_clock':sample['history_pair_offsets'][0,-1,-1]=-.2
            if case=='action_clock':sample['history_action_offsets'][0,-1]=-.2
            with self.subTest(case=case),self.assertRaises(ValueError):collate_causal_unroll(**args)

    def test_original_clock_masks_are_required_and_not_inferred(self):
        for case in ('no_reset','integer_reset','duplicate_time','missing_uid'):
            args=collate_args(fixture());clock=args['clocks_by_uid']['task::demo_0']
            if case=='no_reset':del clock['manual_reset']
            if case=='integer_reset':clock['manual_reset']=clock['manual_reset'].astype(int)
            if case=='duplicate_time':clock['obs_time'][2]=clock['obs_time'][1]
            if case=='missing_uid':args['clocks_by_uid']={}
            with self.subTest(case=case),self.assertRaises(ValueError):collate_causal_unroll(**args)

    def test_reject_nonfinite_valid_targets_and_single_step_disagreement(self):
        for case in ('nan','query_value','oracle_field','oracle_obs'):
            args=collate_args(fixture());sample=args['samples'][0]
            if case=='nan':args['action_chunks'][0,0,0,0]=float('nan')
            if case=='query_value':sample['query_action'][0,0]+=1
            if case=='oracle_field':sample['completion_label']=torch.ones(4)
            if case=='oracle_obs':
                sample['current_obs']['states']=sample['current_obs']['ee_pos']
                sample['history_obs']['states']=sample['history_obs']['ee_pos']
            with self.subTest(case=case),self.assertRaises(ValueError):collate_causal_unroll(**args)

    def test_optional_single_step_target_is_not_needed_or_used_as_chunk(self):
        args=collate_args(fixture());del args['samples'][0]['query_action']
        result=collate_causal_unroll(**args)
        self.assertEqual(result['steps'][0]['action'].shape,(1,16,10))
        del args['action_chunks']
        with self.assertRaises(TypeError):collate_causal_unroll(**args)


class NativeReaderCollationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_canonical_libero_hooks as fixture_module
        cls.fixture=fixture_module
        fixture_module.CanonicalHookTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.CanonicalHookTests.tearDownClass()

    def test_real_reader_and_independently_loaded_native_action_chunk(self):
        from tsbpp.hdf5_replay import EpisodeRef, _native_lowdim_values
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        args=collate_args(fixture(length=8,start=5))
        clocks=args['clocks_by_uid']['task::demo_0']
        plan=build_causal_unroll('task::demo_0',**clocks,query_obs_index=np.arange(7),
                                 query_action_index=np.arange(1,8),start_query=5)
        raw_actions=np.arange(56,dtype=np.float64).reshape(8,7)*.001
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'source.hdf5'
            with h5py.File(path,'w') as handle:
                handle['data/demo_0/actions']=raw_actions
                handle['data/demo_0/obs/ee_pos']=np.arange(24,dtype=float).reshape(8,3)
            ref=EpisodeRef(str(path),'task','demo_0','task::demo_0','train',8)
            args['samples']=[read_native_history(ref,plan,rgb_keys=(),lowdim_keys=('ee_pos',),include_query_actions=True)]
            # Independent native chunk loader, using the same official rotation
            # conversion; never expand the reader's [U,10] query target.
            with h5py.File(path,'r') as handle:
                native=_native_lowdim_values('action',handle['data/demo_0/actions'][:],
                    RotationTransformer(from_rep='axis_angle',to_rep='rotation_6d'))
            valid=args['action_valid'];indices=args['action_source_indices']
            args['action_chunks'][valid]=torch.from_numpy(native)[indices[valid]]
            result=collate_causal_unroll(**args)
        torch.testing.assert_close(result['steps'][0]['action'][0,:2],torch.from_numpy(native[6:8]))
        self.assertEqual(result['steps'][2]['meta']['observation_index'].tolist(),[-1])
        self.assertFalse(result['steps'][2]['action_valid'].any())


if __name__=='__main__':
    unittest.main()
