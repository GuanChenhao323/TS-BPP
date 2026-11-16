"""Resource observers must not become the source of retained objects."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import gc
from types import SimpleNamespace
import unittest
import weakref

import numpy as np
from tools.audits.audit_joint_epoch_resources import array_owner,ResourceObserver,validate_epoch_events


class EpochResourceAuditTests(unittest.TestCase):
    def test_views_share_one_actual_owner_allocation(self):
        owner=np.arange(48,dtype=np.int64).reshape(16,3)
        observer=ResourceObserver()
        observer.array(owner)
        observer.array(owner[:8])
        observer.array(owner[:,1])
        self.assertEqual(len(observer.arrays),1)
        self.assertEqual(observer.arrays[0][1],48*8)
        self.assertIs(array_owner(owner[:,1]),array_owner(owner))

    def test_loader_and_array_tracking_is_weak_and_does_not_change_lifetime(self):
        class Loader:
            def __init__(self): self.dataset=SimpleNamespace(order=np.arange(6))
        observer=ResourceObserver()
        loader=Loader()
        lref=weakref.ref(loader)
        aref=weakref.ref(loader.dataset.order)
        observer.loader(loader,'prepared_train',0)
        self.assertIs(observer.loaders[0][0](),loader)
        del loader
        gc.collect()
        self.assertIsNone(lref()); self.assertIsNone(aref())
        self.assertTrue(all(ref() is None for ref,size in observer.arrays))

    def test_validation_plan_arrays_are_observed_without_retention(self):
        class Loader:
            def __init__(self):
                self.dataset=SimpleNamespace(plans=[(0,np.arange(5),None)],
                    prompt_indices=np.arange(7))
        observer=ResourceObserver()
        loader=Loader()
        observer.loader(loader,'validation',0)
        self.assertEqual(sum(size for ref,size in observer.arrays),12*8)
        self.assertEqual(len(observer.arrays),2)
        del loader
        gc.collect()
        self.assertTrue(all(ref() is None for ref,size in observer.arrays))

    def test_counter_guard_rejects_stale_validation_and_scheduler(self):
        import copy
        events=[]
        for epoch in range(13):
            updates=3*(epoch+1)
            events.extend([dict(stage='epoch_start_before_loader_refresh',epoch=epoch,
                validation_objectives_after_reset=0,validation_summary_after_reset_cleared=True),
                dict(stage='epoch_end_after_validation_restore',epoch=epoch+1,
                optimizer_updates=updates,ema_updates=updates,optimizer_state_steps=[updates],
                schedulers=[dict(last_epoch=updates,step_count=updates+1,last_lr=[.001])],
                validation=dict(weights='raw',losses=dict(action=.4),supervision_denominators=dict(action=64)))])
        validate_epoch_events(events)
        conditional=copy.deepcopy(events)
        conditional[-1]['optimizer_state_steps']=[33,37,38,39]
        validate_epoch_events(conditional)
        changed=copy.deepcopy(events);changed[2]['validation_summary_after_reset_cleared']=False
        with self.assertRaisesRegex(ValueError,'validation reset'):validate_epoch_events(changed)
        changed=copy.deepcopy(events);changed[3]['schedulers'][0]['last_epoch']=3
        with self.assertRaisesRegex(ValueError,'scheduler'):validate_epoch_events(changed)
        changed=copy.deepcopy(events);changed[1]['optimizer_state_steps']=[0]
        with self.assertRaisesRegex(ValueError,'optimizer'):validate_epoch_events(changed)
        changed=copy.deepcopy(events);changed[1]['optimizer_state_steps']=[1.5,3]
        with self.assertRaisesRegex(ValueError,'optimizer'):validate_epoch_events(changed)


    def test_live_same_array_is_not_counted_twice_but_distinct_copy_is(self):
        observer=ResourceObserver()
        source=np.arange(3)
        observer.metadata({'source':source,'view':source[:],'copy':source.copy()})
        self.assertEqual(len(observer.arrays),2)
        self.assertEqual(sum(ref() is not None for ref,size in observer.arrays),1)
        with self.assertRaises(TypeError): array_owner([1,2])


if __name__=='__main__':
    unittest.main()
