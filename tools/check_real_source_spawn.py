"""Exact real source-plan payload and parent RNG check; no model or GPU work."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, is_dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import random
import time

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from joint_source_process_probe import initialize_source, materialize_source
from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter
from tsbpp.joint_task_batching import JointBatchedByTaskDataset


def identical(actual, expected):
    assert type(actual) is type(expected), (type(actual), type(expected))
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(actual, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            identical(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            identical(value, reference)
    elif is_dataclass(actual):
        for field in fields(actual):
            identical(getattr(actual, field.name), getattr(expected, field.name))
    else:
        assert actual == expected, (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    s = cfg.joint_data
    adapter = CanonicalJointBatchAdapter(dataset,
        clock_provider=hydra.utils.instantiate(s.clock_provider, dataset=dataset),
        quality_provider=hydra.utils.instantiate(s.quality_provider) if s.quality_provider else None,
        supervision_provider=hydra.utils.instantiate(s.supervision_provider) if s.supervision_provider else None,
        pair_provider=hydra.utils.instantiate(s.pair_provider) if s.get('pair_provider') else None,
        model_version=s.model_version, unroll_steps=s.unroll_steps, history_size=s.history_size,
        max_history_seconds=s.max_history_seconds, query_stride=s.query_stride,
        supervision_mode=s.supervision_mode, visual_history=s.visual_history)
    source = JointBatchedByTaskDataset(adapter, OmegaConf.to_container(cfg.dataloader, resolve=True),
        balanced=bool(cfg.training.group_dataloader_by_task.balanced))
    plan = source.plan_batch(0)
    reference = source.materialize_plan(plan)
    started = time.perf_counter()
    serialized = pickle.dumps(source, protocol=5)
    pickle_bytes = len(serialized)
    pickle_seconds = time.perf_counter() - started
    del serialized
    before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_source, initargs=(source, torch.get_num_threads())) as executor:
        start = time.perf_counter()
        first = executor.submit(materialize_source, plan).result()
        first_seconds = time.perf_counter() - start
        identical(first, reference)
        start = time.perf_counter()
        second = executor.submit(materialize_source, plan).result()
        steady_seconds = time.perf_counter() - start
        identical(second, reference)
    after = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    identical(after, before)
    result = dict(status='real_spawn_source_payload_exact', pickle_bytes=pickle_bytes,
        pickle_seconds=pickle_seconds, first_start_and_materialization_seconds=first_seconds,
        repeated_materialization_seconds=steady_seconds, parent_rng_preserved=True,
        query_rows=len(plan.queries), prompt_uid=plan.prompt_uid,
        paired_prompt_uid=plan.paired_prompt_uid, third_prompt_uid=plan.third_prompt_uid,
        model_or_optimizer_updates=0, production_source_changed=False,
        configuration_sha256=hashlib.sha256((args.run / 'resolved_config.yaml').read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256((Path(__file__).parent / 'joint_source_process_probe.py').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
