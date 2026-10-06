"""Diagnostic spawn materialization; source planning stays in the parent."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import torch

from tsbpp.joint_task_batching import JointMaterialization, JointMaterializationDataset


_worker_source = None


def initialize_source(source, num_threads):
    global _worker_source
    if torch.cuda.is_initialized() or torch.distributed.is_initialized():
        raise RuntimeError('Source worker must remain CPU-only and outside NCCL')
    torch.set_num_threads(num_threads)
    _worker_source = source


def materialize_source(plan):
    if _worker_source is None:
        raise RuntimeError('Source worker was not initialized')
    batch = _worker_source.materialize_plan(plan)
    if torch.cuda.is_initialized() or torch.distributed.is_initialized():
        raise RuntimeError('Source materialization initialized CUDA or NCCL')
    return batch


class ProcessMaterializationDataset(JointMaterializationDataset):
    def __getitem__(self, index):
        plan = self.source.plan_batch(index)
        if self.executor is None:
            self.executor = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize_source, initargs=(self.source, torch.get_num_threads()))
        return JointMaterialization(self.executor.submit(materialize_source, plan))
