"""Past-only history, continuous unroll/reset and real native HDF5 transforms."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from tsbpp.causal_history import build_causal_unroll, read_native_history, read_native_histories


def inputs(length=12, *, archived=True):
    end = np.arange(1, length+1, dtype=np.float64)*.05
    obs = end.copy() if archived else np.arange(length+1, dtype=np.float64)*.05
    return dict(obs_time=obs, action_end_time=end, action_valid=np.ones(length, dtype=bool),
                query_obs_index=np.arange(length-1 if archived else length, dtype=np.int64),
                query_action_index=np.arange(1 if archived else 0, length, dtype=np.int64),
                start_query=0, manual_reset=np.zeros(len(obs), dtype=bool))


class CausalHistoryPlanTests(unittest.TestCase):
    def test_r1_history_never_contains_current_target_or_future_observations(self):
        args=inputs(); args['start_query']=3
        plan=build_causal_unroll('task::demo_0', **args)
        np.testing.assert_array_equal(plan.query_obs_source_index, [3,4,5,6])
        np.testing.assert_array_equal(plan.query_action_source_index, [4,5,6,7])
        for u in range(4):
            q, action=plan.query_obs_source_index[u], plan.query_action_source_index[u]
            self.assertTrue(np.all(plan.history_obs_source_index[u] <= q))
            self.assertTrue(np.all(plan.history_pair_offsets[u] <= 0))
            valid=plan.history_action_valid[u]; ids=plan.history_action_source_index[u,valid]
            self.assertTrue(np.all(ids < action))
            anchors=plan.history_obs_source_index[u,valid,1]
            self.assertTrue(np.all(args['action_end_time'][ids] <= args['obs_time'][anchors]))
            np.testing.assert_allclose(plan.history_action_offsets[u,valid], args['action_end_time'][ids]-args['obs_time'][q])
        with self.assertRaises(ValueError): plan.query_obs_source_index[0]=0

    def test_t_plus_one_first_query_has_no_executed_actions(self):
        plan=build_causal_unroll('new', **inputs(3,archived=False))
        np.testing.assert_array_equal(plan.query_obs_source_index,[0,1,2,-1])
        np.testing.assert_array_equal(plan.query_action_source_index,[0,1,2,-1])
        self.assertFalse(plan.history_action_valid[0].any())
        self.assertEqual(plan.history_valid[0].sum(),1)
        self.assertFalse(plan.query_valid[-1])
        self.assertFalse(plan.history_pair_valid[-1].any())
        self.assertTrue((plan.history_obs_source_index[-1] == 2).all())

    def test_archive_initial_action_is_executed_but_not_invented_preobs(self):
        plan=build_causal_unroll('archive', **inputs())
        self.assertEqual(plan.history_action_source_index[0,-1],0)
        np.testing.assert_array_equal(plan.current_obs_valid[0],[False,True])
        np.testing.assert_array_equal(plan.history_pair_valid[0,-1],[False,True])

    def test_reset_truncates_unroll_and_discards_old_history(self):
        args=inputs(10,archived=False); args['manual_reset'][4]=True; args['start_query']=2
        before=build_causal_unroll('episode',**args)
        np.testing.assert_array_equal(before.query_valid,[True,True,False,False])
        self.assertTrue((before.history_obs_source_index[2:]<=3).all())
        args['start_query']=4
        after=build_causal_unroll('episode',**args)
        self.assertTrue((after.history_obs_source_index>=4).all())
        self.assertFalse(after.history_action_valid[0].any())
        np.testing.assert_array_equal(after.current_obs_source_index[0],[4,4])
        for u in range(4):
            valid=after.history_action_valid[u]
            ids=after.history_action_source_index[u,valid]
            self.assertTrue((args['action_end_time'][ids]>args['obs_time'][4]).all())

    def test_explicit_stride_remains_same_episode_and_cannot_jump_over_reset(self):
        args=inputs(20,archived=False); args['manual_reset'][7]=True
        plan=build_causal_unroll('episode',**args,query_stride=4)
        np.testing.assert_array_equal(plan.query_obs_source_index,[0,4,-1,-1])

    def test_irregular_clocks_use_seconds_and_bounded_pair_context(self):
        obs=np.array([0,.03,.2,.6,1.6,2.1,2.7,3.0])
        args=inputs(7,archived=False);args.update(obs_time=obs,action_end_time=obs[1:],start_query=6)
        plan=build_causal_unroll('irregular',**args,history_size=3)
        np.testing.assert_array_equal(plan.history_obs_source_index[0,:,1],[4,5,6])
        np.testing.assert_allclose(plan.history_offsets[0],[-1.1,-.6,0])
        self.assertFalse(plan.history_pair_valid[0,0,0])
        self.assertTrue((plan.history_pair_offsets[0] >= -2).all())

    def test_unknown_actions_are_masked_without_claiming_imitation_quality(self):
        args=inputs(); args['action_valid'][2]=False; args['action_end_time'][2]=np.nan
        plan=build_causal_unroll('episode',**args)
        self.assertFalse(plan.query_action_valid[1])
        self.assertNotIn(2,plan.history_action_source_index[plan.history_action_valid])
        self.assertTrue(plan.query_valid.all())

    def test_reject_wrong_mapping_random_queries_and_unavailable_clocks(self):
        args=inputs()
        for kind in ('random','offset','future','clock','reset','valid'):
            modified={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in args.items()}
            if kind=='random': modified['query_obs_index'][2]+=1
            if kind=='offset': modified['query_action_index']-=1
            if kind=='future': modified['action_end_time']-=.2
            if kind=='clock': modified['obs_time'][3]=modified['obs_time'][2]
            if kind=='reset': modified['manual_reset']=np.zeros(len(args['obs_time']),dtype=int)
            if kind=='valid': modified['action_valid']=np.ones(len(args['action_end_time']),dtype=int)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                build_causal_unroll('episode',**modified)


class NativeHistoryReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Existing fixture configures only a temporary process-local LIBERO
        # path, so importing the actual dataset helper cannot prompt or edit
        # the production global config. It launches no environment or model.
        import test_canonical_libero_hooks as fixture
        cls.fixture=fixture
        fixture.CanonicalHookTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        cls.fixture.CanonicalHookTests.tearDownClass()

    def setUp(self):
        from tsbpp.hdf5_replay import EpisodeRef
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'fixture.hdf5'
        self.ref=EpisodeRef(str(self.path),'task','demo_0','task::demo_0','train',8)

    def create(self, archived=True):
        args=inputs(8,archived=archived)
        length=len(args['obs_time'])
        self.raw_actions=np.arange(8*7,dtype=np.float64).reshape(8,7)*.001
        self.raw_rgb=np.arange(length*2*3*3,dtype=np.uint8).reshape(length,2,3,3)
        with h5py.File(self.path,'w') as h:
            h.create_dataset('data/demo_0/actions',data=self.raw_actions)
            for key,values in {'agentview_rgb':self.raw_rgb,'eye_in_hand_rgb':255-self.raw_rgb,
                               'ee_pos':np.zeros((length,3)),'ee_ori':np.zeros((length,3)),
                               'gripper_states':np.ones((length,2))}.items():
                h.create_dataset('data/demo_0/obs/'+key,data=values)
            # Forbidden simulator/future task metadata is present but must never
            # be discovered or offered as model observations.
            h['data/demo_0/states']=h5py.ExternalLink('DO_NOT_OPEN.hdf5','/states')
        return args

    def test_real_native_preprocessing_and_encoder_ready_shapes(self):
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        from tsbpp.hdf5_replay import _native_lowdim_values
        args=self.create(); plan=build_causal_unroll(self.ref.episode_uid,**args)
        result=read_native_history(self.ref,plan,include_query_actions=True)
        self.assertEqual(tuple(result['current_obs']['agentview_rgb'].shape),(4,2,3,224,224))
        self.assertEqual(tuple(result['history_obs']['agentview_rgb'].shape),(4,8,2,3,224,224))
        self.assertEqual(tuple(result['history_action_exec'].shape),(4,8,10))
        self.assertEqual(tuple(result['history_obs']['ee_ori'].shape),(4,8,2,6))
        self.assertEqual(tuple(result['query_action'].shape),(4,10))
        native=_receding_rgb_numpy_thwc_to_float_chw(self.raw_rgb)
        np.testing.assert_array_equal(result['current_obs']['agentview_rgb'].numpy(),native[plan.current_obs_source_index])
        converted=_native_lowdim_values('action',self.raw_actions,RotationTransformer(from_rep='axis_angle',to_rep='rotation_6d'))
        valid=plan.history_action_valid
        np.testing.assert_array_equal(result['history_action_exec'].numpy()[valid],converted[plan.history_action_source_index[valid]])
        np.testing.assert_array_equal(result['query_action'].numpy(),converted[plan.query_action_source_index])
        self.assertNotIn('states',result['history_obs'])
        self.assertEqual(result['history_obs']['agentview_rgb'].device.type,'cpu')

    def test_t_plus_one_read_and_end_padding_never_reads_terminal_future(self):
        args=self.create(archived=False);args['start_query']=6
        plan=build_causal_unroll(self.ref.episode_uid,**args)
        with h5py.File(self.path,'r+') as h:
            h['data/demo_0/obs/ee_pos'][8]=np.nan
        result=read_native_history(self.ref,plan,include_query_actions=True)
        np.testing.assert_array_equal(result['query_valid'].numpy(),[True,True,False,False])
        self.assertFalse(result['query_action'][2:].any())
        self.assertTrue(np.isfinite(result['history_obs']['ee_pos'].numpy()).all())

    def test_default_reader_does_not_touch_unexecuted_final_target(self):
        args=self.create();args['start_query']=6
        with h5py.File(self.path,'r+') as h: h['data/demo_0/actions'][7]=np.nan
        plan=build_causal_unroll(self.ref.episode_uid,**args)
        result=read_native_history(self.ref,plan)
        self.assertNotIn('query_action',result)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            read_native_history(self.ref,plan,include_query_actions=True)

    def test_changing_future_inputs_cannot_change_first_query_history(self):
        args=self.create();plan=build_causal_unroll(self.ref.episode_uid,**args)
        before=read_native_history(self.ref,plan)
        with h5py.File(self.path,'r+') as h:
            h['data/demo_0/obs/agentview_rgb'][1:]=255
            h['data/demo_0/obs/ee_pos'][1:]=123
            h['data/demo_0/actions'][1:]=.3
        after=read_native_history(self.ref,plan)
        for key in before['history_obs']:
            np.testing.assert_array_equal(before['history_obs'][key][0].numpy(),after['history_obs'][key][0].numpy())
        np.testing.assert_array_equal(before['history_action_exec'][0].numpy(),after['history_action_exec'][0].numpy())
        self.assertFalse(np.array_equal(before['history_obs']['agentview_rgb'][3].numpy(),after['history_obs']['agentview_rgb'][3].numpy()))

    def test_reject_test_role_wrong_uid_and_privileged_observation_before_io(self):
        plan=build_causal_unroll(self.ref.episode_uid,**inputs(8))
        with patch('h5py.File',side_effect=AssertionError('Must reject before I/O')):
            with self.assertRaisesRegex(ValueError,'TEST'):
                read_native_history(replace(self.ref,role='test'),plan)
            with self.assertRaisesRegex(ValueError,'source episode'):
                read_native_history(replace(self.ref,episode_uid='different'),plan)
            with self.assertRaisesRegex(ValueError,'declared RGB'):
                read_native_history(self.ref,plan,lowdim_keys=('states',))

    def test_grouped_reads_exact_native_indices_once_without_cross_query_history(self):
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        from tsbpp.hdf5_replay import _native_lowdim_values
        args=self.create(archived=False)
        first=build_causal_unroll(self.ref.episode_uid,**args)
        args['start_query']=6
        last=build_causal_unroll(self.ref.episode_uid,**args)
        original=h5py.Dataset.read_direct
        reads=[]
        def counted(source,dest,source_sel=None,dest_sel=None):
            reads.append((source.name,np.arange(source_sel.start,source_sel.stop)))
            return original(source,dest,source_sel=source_sel,dest_sel=dest_sel)
        with patch.object(h5py.Dataset,'read_direct',new=counted):
            results=read_native_histories([self.ref,self.ref],[first,last],include_query_actions=True)
        self.assertEqual(len(reads),6)
        union=np.unique(np.concatenate([np.r_[p.current_obs_source_index.ravel(),
            p.history_obs_source_index.ravel()] for p in [first,last]]))
        for name,indices in reads:
            if '/obs/' in name:
                np.testing.assert_array_equal(indices,union)
        native=_receding_rgb_numpy_thwc_to_float_chw(self.raw_rgb)
        converted=_native_lowdim_values('action',self.raw_actions,
            RotationTransformer(from_rep='axis_angle',to_rep='rotation_6d'))
        for plan,result in zip([first,last],results):
            np.testing.assert_array_equal(result['current_obs']['agentview_rgb'].numpy(),
                native[plan.current_obs_source_index])
            np.testing.assert_array_equal(result['history_obs']['agentview_rgb'].numpy(),
                native[plan.history_obs_source_index])
            np.testing.assert_array_equal(result['history_action_exec'].numpy()[plan.history_action_valid],
                converted[plan.history_action_source_index[plan.history_action_valid]])
            np.testing.assert_array_equal(result['query_action'].numpy()[plan.query_action_valid],
                converted[plan.query_action_source_index[plan.query_action_valid]])
            self.assertFalse(result['query_action'][~plan.query_action_valid].any())
            np.testing.assert_array_equal(result['history_pair_valid'].numpy(),plan.history_pair_valid)
        before=results[0]
        with h5py.File(self.path,'r+') as handle:
            handle['data/demo_0/obs/agentview_rgb'][1:]=255
            handle['data/demo_0/actions'][1:]=.3
        after=read_native_histories([self.ref,self.ref],[first,last])[0]
        np.testing.assert_array_equal(before['history_obs']['agentview_rgb'][0].numpy(),
            after['history_obs']['agentview_rgb'][0].numpy())
        np.testing.assert_array_equal(before['history_action_exec'][0].numpy(),
            after['history_action_exec'][0].numpy())

    def test_grouped_sources_preserve_interleaved_row_order_and_reject_aliases_before_io(self):
        args=self.create()
        second=replace(self.ref,demo_key='demo_1',episode_uid='task::demo_1')
        with h5py.File(self.path,'r+') as handle:
            handle.copy('data/demo_0','data/demo_1')
            handle['data/demo_1/obs/ee_pos'][:]=17
        a=build_causal_unroll(self.ref.episode_uid,**args)
        b=build_causal_unroll(second.episode_uid,**args)
        results=read_native_histories([self.ref,second,self.ref],[a,b,a])
        self.assertEqual([r['source_uid'] for r in results],['task::demo_0','task::demo_1','task::demo_0'])
        self.assertTrue((results[1]['current_obs']['ee_pos']==17).all())
        self.assertFalse(results[0]['current_obs']['ee_pos'].any())
        self.assertFalse(results[2]['current_obs']['ee_pos'].any())
        with patch('h5py.File',side_effect=AssertionError('Must reject before I/O')):
            with self.assertRaisesRegex(ValueError,'different physical sources'):
                read_native_histories([self.ref,replace(self.ref,demo_key='demo_1')],[a,a])
            with self.assertRaisesRegex(ValueError,'TEST'):
                read_native_histories([self.ref,replace(second,role='test')],[a,b])


if __name__=='__main__':
    unittest.main()
