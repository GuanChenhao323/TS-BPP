"""Read-only epoch resource evidence from actual TS/native CPU fixtures.

Thirteen complete tiny joint-model epochs are distinct from a supplementary
thirteen-generation canonical HDF5 batching-metadata experiment. Neither is
formal LIBERO training. Observers own weak references only; no Accelerator
registry is mutated and no compatibility shim or lifecycle fix is executed.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import time
import weakref


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_stats():
    import resource
    import psutil
    status = dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    return dict(rss_bytes=int(status['VmRSS'].split()[0])*1024,
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
        open_fd_count=len(os.listdir('/proc/self/fd')),
        child_pids=[p.pid for p in psutil.Process().children()])


def array_owner(value):
    import numpy as np
    if not isinstance(value,np.ndarray):
        raise TypeError('Require an actual native NumPy index allocation')
    while isinstance(value.base,np.ndarray):
        value=value.base
    return value


class ResourceObserver:
    """Weak-only lifetime observations; never keep a loader or array alive."""
    def __init__(self):
        self.loaders=[]
        self.arrays=[]
        self.events=[]
        self.accelerator=None

    def array(self,value):
        owner=array_owner(value)
        if not any(ref() is owner for ref,size in self.arrays):
            self.arrays.append((weakref.ref(owner),int(owner.nbytes)))

    def metadata(self,value):
        import numpy as np
        if isinstance(value,np.ndarray):
            self.array(value)
        elif isinstance(value,dict):
            for item in value.values(): self.metadata(item)
        elif isinstance(value,(tuple,list)):
            for item in value: self.metadata(item)

    def loader(self,loader,kind,epoch):
        self.loaders.append((weakref.ref(loader),kind,epoch))
        dataset=loader.dataset
        for name in ('order','_indices','_mask','_task_to_episode','_ec','_plans','plans','prompt_indices'):
            if hasattr(dataset,name):self.metadata(getattr(dataset,name))

    def snapshot(self,stage,epoch,accelerator=None,**extra):
        # This private registry is observed only; there is no mutation.
        registry=(None if accelerator is None else len(accelerator._dataloaders))
        alive={kind:sum(ref() is not None for ref,k,e in self.loaders if k==kind)
               for kind in sorted({k for ref,k,e in self.loaders})}
        row=dict(stage=stage,epoch=epoch,registered_loaders=registry,alive_loaders=alive,
            observed_array_allocations=len(self.arrays),
            live_array_allocations=sum(ref() is not None for ref,size in self.arrays),
            live_array_bytes=sum(size for ref,size in self.arrays if ref() is not None),
            **process_stats(),**extra)
        self.events.append(row)
        return row


def validate_epoch_events(events):
    """Require actual native per-update scheduler and per-epoch reset behavior."""
    starts=[row for row in events if row['stage']=='epoch_start_before_loader_refresh']
    ends=[row for row in events if row['stage']=='epoch_end_after_validation_restore']
    if len(starts)!=13 or len(ends)!=13:
        raise ValueError('Require thirteen observed complete epoch boundaries')
    for index,(start,end) in enumerate(zip(starts,ends),1):
        if (start['epoch']!=index-1 or end['epoch']!=index
                or start['validation_objectives_after_reset']!=0
                or not start['validation_summary_after_reset_cleared']):
            raise ValueError('Native validation reset or epoch progression failed')
        updates=3*index
        if (end['optimizer_updates']!=updates or end['ema_updates']!=updates
                or not end['optimizer_state_steps']
                or max(end['optimizer_state_steps'])!=updates
                or any(type(step) is not int or step<=0 or step>updates for step in end['optimizer_state_steps'])):
            raise ValueError('Native optimizer or EMA update progression failed')
        schedules=end['schedulers']
        if (len(schedules)!=1 or schedules[0]['last_epoch']!=updates
                or schedules[0]['step_count']!=updates+1
                or not all(math.isfinite(value) for value in schedules[0]['last_lr'])):
            raise ValueError('Native per-optimizer-update scheduler progression failed')
        summary=end['validation']
        if (not summary or summary['weights']!='raw' or not summary['losses']
                or not all(math.isfinite(value) for value in summary['losses'].values())
                or not any(value>0 for value in summary['supervision_denominators'].values())):
            raise ValueError('Require finite support-weighted raw validation each epoch')


def workspace_experiment(out,observer):
    import torch
    from test_joint_workspace import JointWorkspaceTests
    from tsbpp.joint_workspace import ResumableJointTrainPolicyWorkspace
    from tsbpp.joint_task_batching import take_single_joint_batch

    class ObservedWorkspace(ResumableJointTrainPolicyWorkspace):
        def make_accelerator(self,cfg,timeout,dynamo_plugin):
            accelerator=super().make_accelerator(cfg,timeout,dynamo_plugin)
            observer.accelerator=weakref.ref(accelerator)
            return accelerator

        def make_train_batch_dataset(self,cfg,dataset,settings,prompt_dataset):
            return dataset,{**settings,'batch_size':1,'collate_fn':take_single_joint_batch}

        def make_validation_batch_dataset(self,cfg,dataset,settings):
            return dataset,{**settings,'batch_size':1,'collate_fn':take_single_joint_batch}

        def prepare_epoch_dataloaders(self,accelerator,training,validation):
            observer.loader(training,'raw_train',self.epoch)
            observer.loader(validation,'raw_val',self.epoch)
            training,validation=super().prepare_epoch_dataloaders(accelerator,training,validation)
            observer.loader(training,'prepared_train',self.epoch)
            observer.loader(validation,'prepared_val',self.epoch)
            gc.collect()
            observer.snapshot('loaders_prepared',self.epoch,accelerator)
            return training,validation

        def on_training_ready(self,**values):
            super().on_training_ready(**values)
            observer.snapshot('training_ready',self.epoch,values['accelerator'])

        def on_training_epoch_start(self):
            super().on_training_epoch_start()
            accelerator=observer.accelerator()
            observer.snapshot('epoch_start_before_loader_refresh',self.epoch,accelerator,
                validation_objectives_after_reset=len(self._validation_objectives),
                validation_summary_after_reset_cleared=self._validation_summary is None)

        def on_training_epoch_end(self,**values):
            stop=super().on_training_epoch_end(**values)
            accelerator=values['accelerator']
            schedules=[dict(last_epoch=s.state_dict().get('last_epoch'),
                step_count=s.state_dict().get('_step_count'),last_lr=s.get_last_lr())
                for s in accelerator._schedulers]
            optimizer_steps=sorted({int(state['step']) for state in self.optimizer.state.values() if 'step' in state})
            gc.collect()
            observer.snapshot('epoch_end_after_validation_restore',self.epoch,accelerator,
                optimizer_updates=self.num_grad_steps,optimizer_state_steps=optimizer_steps,
                ema_updates=values['ema_model'].optimization_step,schedulers=schedules,
                validation=self._validation_summary,stop_requested=stop)
            return stop

    cfg=JointWorkspaceTests().config()
    cfg.training.num_epochs=13
    cfg.training_state.save_every=0
    cfg.training_state.save_final=False
    cfg.checkpoint.save_last_ckpt=False
    cfg.checkpoint.topk.k=0
    cfg.logging.project='tsbpp-epoch-resource-engineering'
    workspace=ObservedWorkspace(cfg,output_dir=str(out))
    started=time.monotonic()
    workspace.run()
    gc.collect()
    cleanup=observer.snapshot('after_native_run_and_gc',workspace.epoch,
                              observer.accelerator(),optimizer_updates=workspace.num_grad_steps)
    ends=[event for event in observer.events if event['stage']=='epoch_end_after_validation_restore']
    if (workspace.epoch!=13 or workspace.num_grad_steps!=39 or len(ends)!=13
            or any(row['ema_updates']!=3*row['epoch'] for row in ends)
            or any(row['optimizer_updates']!=3*row['epoch'] for row in ends)):
        raise ValueError('Thirteen complete native fixture epochs did not finish correctly')
    validate_epoch_events(observer.events)
    files=[str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()]
    if any(p.endswith(('.ckpt','.pt','.pkl')) and 'normalizer' not in p for p in files):
        raise ValueError('Bounded resource experiment unexpectedly saved model training states')
    return dict(status='passed_13_complete_tiny_joint_epochs',seconds=time.monotonic()-started,
        epochs=workspace.epoch,optimizer_updates=workspace.num_grad_steps,
        ema_updates=ends[-1]['ema_updates'],scope='actual TS model/native workspace; synthetic tiny raw data',
        workers=0,training_batches_per_epoch=3,validation_batches_per_epoch=2,
        cleanup=cleanup,output_files=files,events=observer.events)


def canonical_metadata_experiment(observer):
    import torch
    from accelerate import Accelerator
    from accelerate.data_loader import prepare_data_loader
    from test_canonical_joint_batch import CanonicalJointBatchTests
    from tsbpp.joint_task_batching import JointBatchedByTaskDataset,JointValidationDataset,take_single_joint_batch
    CanonicalJointBatchTests.setUpClass()
    fixture=CanonicalJointBatchTests()
    fixture.setUp()
    validation=fixture.dataset.get_validation_dataset()
    fixture.addCleanup(validation.replay_buffer.close)
    accelerator=Accelerator(cpu=True)
    observer.accelerator=weakref.ref(accelerator)
    settings=dict(batch_size=2,num_workers=0,persistent_workers=False,shuffle=False,drop_last=False)
    try:
        for epoch in range(13):
            if epoch:
                fixture.dataset.shuffle_data_ordering(seed=epoch)
                validation.shuffle_data_ordering(seed=epoch)
            training_data=JointBatchedByTaskDataset(fixture.adapter(),settings,balanced=True)
            validation_data=JointValidationDataset(fixture.adapter(validation),batch_size=2,seed=0)
            training=accelerator.prepare(torch.utils.data.DataLoader(training_data,batch_size=1,
                num_workers=0,collate_fn=take_single_joint_batch))
            val=prepare_data_loader(torch.utils.data.DataLoader(validation_data,batch_size=1,
                num_workers=0,collate_fn=take_single_joint_batch),device=accelerator.device,
                num_processes=1,process_index=0,split_batches=False,put_on_device=True,
                dispatch_batches=False,even_batches=False)
            observer.loader(training,'canonical_prepared_train',epoch)
            observer.loader(val,'canonical_prepared_val',epoch)
            # One actual current-source native read proves handles/reader behavior.
            # This supplementary experiment does not train or iterate a full epoch.
            iterator=iter(training)
            batch=next(iterator)
            del batch,iterator
            gc.collect()
            observer.snapshot('canonical_generation',epoch,accelerator,
                training_source_rows=len(training_data._indices),
                source_index_bytes=int(training_data._indices.nbytes),
                open_train_hdf5_handles=len(fixture.dataset.replay_buffer._pool.handles),
                open_val_hdf5_handles=len(validation.replay_buffer._pool.handles),
                train_val_share_handle_pool=fixture.dataset.replay_buffer._pool is validation.replay_buffer._pool,
                note='one native read per generation; not full canonical epoch training')
        accelerator.end_training()
        observer.snapshot('canonical_after_end_training_with_accelerator_alive',13,accelerator)
        del training,val,training_data,validation_data,accelerator
        gc.collect()
        observer.snapshot('canonical_after_accelerator_release',13,observer.accelerator())
    finally:
        fixture.doCleanups()
        CanonicalJointBatchTests.tearDownClass()
    return dict(status='completed_13_canonical_metadata_generations',events=observer.events,
        scope='existing tiny synthetic HDF5 fixtures; real canonical batching classes and source reads',
        workers=0,semantic_labels_supplied=False)


def render(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,3,figsize=(11,3.8))
    full=[r for r in report['workspace']['events'] if r['stage']=='epoch_end_after_validation_restore']
    meta=[r for r in report['canonical_metadata']['events'] if r['stage']=='canonical_generation']
    axes[0].plot([r['epoch'] for r in full],[r['registered_loaders'] for r in full],marker='o',label='native workspace')
    axes[0].plot([r['epoch']+1 for r in meta],[r['registered_loaders'] for r in meta],marker='x',label='canonical metadata')
    axes[0].set_ylabel('Registered prepared TRAIN loaders');axes[0].legend(fontsize=8)
    axes[1].plot([r['epoch'] for r in full],[r['rss_bytes']/2**20 for r in full],marker='o')
    axes[1].set_ylabel('Observed workspace RSS (MiB)')
    axes[2].plot([r['epoch']+1 for r in meta],[r['live_array_bytes']/1024 for r in meta],marker='o')
    axes[2].set_ylabel('Observed live canonical index/plan KiB')
    for ax in axes:ax.set_xlabel('Completed epoch / metadata generation')
    figure.suptitle('CPU resource audit:13 actual tiny TS epochs + separate canonical metadata generations',fontsize=11)
    figure.tight_layout(rect=(0,0,1,.92));figure.savefig(path,dpi=130);plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--libero-config',type=Path,required=True)
    args=parser.parse_args()
    if platform.system()!='Linux' or args.out.exists() or not (args.libero_config/'config.yaml').is_file():
        raise ValueError('Require Linux, a fresh audit and existing LIBERO configuration')
    os.environ.update(ACCELERATE_USE_CPU='true',CUDA_VISIBLE_DEVICES='',WANDB_MODE='disabled',
        LIBERO_CONFIG_PATH=str(args.libero_config),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import accelerate
    import torch
    from accelerate import Accelerator
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',pid=os.getpid(),formal_training=False,gpu_used=False,
        torch=torch.__version__,accelerate=accelerate.__version__,python=platform.python_version(),
        private_registry_observation_only=True,private_registry_mutated=False)
    def save():
        (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='ascii')
    save()
    try:
        library_sources={name:inspect.getsource(getattr(Accelerator,name)) for name in
                         ('prepare_data_loader','end_training','free_memory')}
        (args.out/'accelerate_public_lifecycle_sources.json').write_text(json.dumps(library_sources,indent=2)+'\n',encoding='ascii')
        report['library_source_sha256']=sha(inspect.getfile(Accelerator))
        observer=ResourceObserver()
        workspace_out=args.out/'tiny_workspace'
        workspace_out.mkdir()
        report['workspace']=dict(status='running',events=observer.events)
        report['workspace']=workspace_experiment(workspace_out,observer)
        save()
        metadata=ResourceObserver()
        report['canonical_metadata']=dict(status='running',events=metadata.events)
        report['canonical_metadata']=canonical_metadata_experiment(metadata)
        gc.collect()
        report['canonical_metadata']['after_fixture_cleanup']=metadata.snapshot('after_fixture_return_and_gc',13,metadata.accelerator())
        report['status']='completed_read_only_resource_measurement'
        render(report,args.out/'epoch_resources.png')
        save()
    except Exception as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error));save();raise


if __name__=='__main__':
    main()
