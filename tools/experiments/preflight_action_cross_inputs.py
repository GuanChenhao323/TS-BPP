#!/usr/bin/env python3
"""Native Screen E/candidate sampling and initialization checks; isolated GPU smoke.

The reference mode runs under Screen E's frozen PYTHONPATH. The candidate mode
runs under the new snapshot. The smoke uses four ranks and the real batch=100,
never saves weights or alters the seven-epoch training schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import socket


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    import numpy as np
    import torch
    h = hashlib.sha256()

    def add(item):
        if torch.is_tensor(item):
            item = item.detach().cpu().contiguous()
            h.update(str((str(item.dtype), tuple(item.shape))).encode())
            h.update(item.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            h.update(str((str(item.dtype), item.shape)).encode())
            if item.dtype.hasobject:
                add(item.tolist())
            else:
                h.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                if str(key).startswith('ksp11_'):
                    continue
                h.update(str(key).encode())
                add(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                add(child)
        else:
            h.update(repr(item).encode())
    add(value)
    return h.hexdigest()


def seed(value):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def inputs(cfg):
    import hydra
    from omegaconf import OmegaConf
    from ksp11.data import KSP11Dataset
    from ksp11.workspace import data_config
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    params = OmegaConf.to_container(cfg.task.dataset, resolve=True)
    params.update(only_prompt=True, training_split_info=dataset.get_training_split_info(),
                  replay_buffer=dataset.replay_buffer, dataset_path=None)
    prompt = hydra.utils.instantiate(params)
    dataset.set_ignore_prompt(True)
    KSP11Dataset.data_config = data_config(cfg)
    adapter = KSP11Dataset(dataset, OmegaConf.to_container(cfg.dataloader, resolve=True), cfg.task.shape_meta, True, prompt)
    return dataset, adapter


def model(cfg, normalizer):
    import hydra
    from ksp11.workspace import warm_start_ksp11
    seed(int(cfg.training.seed))
    policy = hydra.utils.instantiate(cfg.model)
    warm_start_ksp11(policy, cfg.ksp9_init.checkpoint)
    policy.set_normalizer(normalizer)
    return policy


def initial_probe(policy, base_width):
    import torch
    policy.eval()
    seed(717)
    x = torch.randn(2, policy.action_horizon, policy.action_dim)
    cond = torch.randn(2, base_width)
    if policy.obs_feature_dim > base_width:
        cond = torch.cat([cond, torch.ones(2, policy.obs_feature_dim - base_width)], dim=1)
    with torch.no_grad():
        return policy.model(x, torch.tensor([1, 17]), local_cond=None, global_cond=cond).cpu()


def sampling_summary(observations, epoch_batches, order, combinations, normalizer_state):
    """Use JSON-stable types on both sides of the separate-process comparison."""
    return dict(sampling=observations, epoch_batches=epoch_batches, task_order_sha256=fingerprint(order),
                combinations=[list(pair) for pair in sorted(combinations)],
                normalizer_sha256=fingerprint(normalizer_state),
                scheduler=dict(global_total_steps=epoch_batches * 7, warmup_steps=int(epoch_batches * 7 * .05),
                               optimizer_steps_per_rank_at_epoch2=13062))


def task_order(adapter):
    # Native BPP stores an index -> task mapping; iterate values in index order.
    return [adapter.dataset_index_to_task_name[i] for i in range(len(adapter))]


def cpu_probe(run, cfg, prep, mode):
    import numpy as np
    import torch
    from tsbpp.cross_episode_batching import shared_prompt_batch_scope
    with open(Path(prep['reference']) / 'normalizer.pkl', 'rb') as stream:
        normalizer = pickle.load(stream)
    with shared_prompt_batch_scope():
        seed(0)
        dataset, adapter = inputs(cfg)
        assert (len(adapter) + 3) // 4 == 6531, 'Per-rank epoch budget differs from Screen E'
        if mode == 'candidate':
            pinned = dataset.get_normalizer()
            assert fingerprint(pinned.state_dict()) == fingerprint(normalizer.state_dict()), 'Normalizer differs'
        order = task_order(adapter)
        covered = next(i for i, task in enumerate(order) if task in adapter._query_aug)
        other = next(i for i, task in enumerate(order) if task not in adapter._query_aug)
        observations = []
        combinations = set()
        for i, value in [(other, 900)] + [(covered, 901 + k) for k in range(16)]:
            seed(value)
            chosen = []
            original_choose = adapter._choose_prompt
            def remember(task):
                choice = original_choose(task)
                chosen.append((task, choice))
                return choice
            adapter._choose_prompt = remember
            try:
                batch = adapter[i]
            finally:
                adapter._choose_prompt = original_choose
            rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
            observations.append(dict(index=i, seed=value, batch=fingerprint(batch), rng=fingerprint(rng)))
            if i == covered:
                query_idx = batch['metadata']['ksp_query_index']
                # Actual selected segments, after augmentation and time mapping.
                rows = adapter._query_indices[np.asarray(query_idx, dtype=np.int64)][:, :3]
                qflags = adapter._is_aug[rows[:, 2].astype(np.int64)]
                assert len(chosen) == 1
                task, choice = chosen[0]
                prompt_index = adapter._plans[task][2][choice]
                p_aug = bool(adapter._is_aug[int(adapter._prompt_indices[prompt_index])])
                combinations.update((p_aug, bool(q)) for q in qflags)
            if mode == 'candidate':
                for key, value_tensor in batch['ksp11_history']['obs'].items():
                    torch.testing.assert_close(value_tensor[:, -1], batch['obs'][key][:, -1], rtol=0, atol=0)
        assert combinations == {(False, False), (False, True), (True, False), (True, True)}, combinations
        result = sampling_summary(observations, len(adapter), order, combinations, normalizer.state_dict())
        dataset.replay_buffer.close()
    del dataset, adapter, batch
    policy = model(cfg, normalizer)
    width = 22 * 768
    output = initial_probe(policy, width)
    tensors = {name: dict(shape=list(value.shape), sha256=fingerprint(value))
               for name, value in policy.state_dict().items() if torch.is_tensor(value)}
    if mode == 'reference':
        result.update(status='reference_recorded', tensors=tensors, output=output.tolist(),
                      reference_config_sha256=sha(Path(prep['reference']) / 'resolved_config.yaml'))
        save(run / 'reference_inputs.json', result)
        return
    expected = json.loads((run / 'reference_inputs.json').read_text())
    assert expected['status'] == 'reference_recorded', 'Reference probe is incomplete'
    for key in result:
        assert result[key] == expected[key], 'Shared input mismatch: ' + key
    actual = policy.state_dict()
    for name, entry in expected['tensors'].items():
        value = actual[name]
        if list(value.shape) != entry['shape']:
            assert name.startswith('model.') and name.endswith('cond_encoder.1.weight'), name
            assert list(value.shape) == [entry['shape'][0], entry['shape'][1] + 2 * 768], name
            assert value[:, entry['shape'][1]:].count_nonzero() == 0, name
            value = value[:, :entry['shape'][1]]
        assert fingerprint(value) == entry['sha256'], 'Shared initial parameter differs: ' + name
    torch.testing.assert_close(output, torch.tensor(expected['output']), rtol=1e-5, atol=1e-6)
    result.update(status='passed', config_sha256=sha(run / 'resolved_config.yaml'),
                  shared_initial_tensors=len(expected['tensors']), initial_action_head_equal=True,
                  shared_input_and_sampling_rng_equal=True, historical_source=prep['reference_source'])
    save(run / 'input_equivalence.json', result)


def smoke(run, cfg, prep):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from behavior_prompting.common.pytorch_util import dict_apply
    from tsbpp.cross_episode_batching import shared_prompt_batch_scope
    assert int(os.environ['WORLD_SIZE']) == 4
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    device = torch.device('cuda', rank)
    try:
        with shared_prompt_batch_scope():
            seed(1100 + rank)
            dataset, adapter = inputs(cfg)
            index = next(i for i, task in enumerate(task_order(adapter)) if task in adapter._query_aug)
            batch = adapter[index]
            assert len(batch['action']) == 100
            normalizer = dataset.get_normalizer()
            dataset.replay_buffer.close()
        policy = model(cfg, normalizer).to(device).train()
        policy.ksp_total_train_steps = 6531 * 7
        network = DistributedDataParallel(policy, device_ids=[rank])
        optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=2e-4,
                                      betas=(.95, .999), weight_decay=1e-6)
        batch = dict_apply(batch, lambda value: value.to(device) if torch.is_tensor(value) else value)
        losses, gradients = [], []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = network(batch)
            assert torch.isfinite(loss)
            loss.backward()
            cross = policy.obs_encoder.ksp11_slow.corr.cross_image
            values = {name: float(param.grad.float().norm()) for name, param in
                      [('output', cross.attn.out_proj.weight), ('context', cross.context[0].weight)]}
            gradients.append(values)
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), .3, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        assert gradients[1]['output'] > 0 and gradients[2]['context'] > 0, gradients
        assert all(not p.requires_grad and p.grad is None for p in policy.obs_encoder.ksp11_spatial.parameters())
        save(run / f'engineering.rank{rank}.json', dict(status='passed', batch_size=100, world_size=4,
            precision='bf16', losses=losses, staged_gradients=gradients, final_grad_norm=float(norm),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device), source='real data + native policy',
            checkpoint_written=False, config_sha256=sha(run / 'resolved_config.yaml')))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    import torch
    from omegaconf import OmegaConf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--mode', choices=('reference', 'candidate', 'smoke'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    run = args.run.resolve()
    receipt = run / ({'reference': 'reference_inputs.json', 'candidate': 'input_equivalence.json',
                      'smoke': f'engineering.rank{os.environ.get("LOCAL_RANK", "0")}.json'}[args.mode])
    save(receipt, dict(status='checking', mode=args.mode))
    prep = json.loads((run / 'preparation.json').read_text())
    path = Path(prep['reference']) / 'resolved_config.yaml' if args.mode == 'reference' else run / 'resolved_config.yaml'
    from nas_paths import normalize
    cfg = OmegaConf.create(normalize(OmegaConf.to_container(OmegaConf.load(path), resolve=False)))
    try:
        if args.mode == 'smoke':
            smoke(run, cfg, prep)
        else:
            cpu_probe(run, cfg, prep, args.mode)
    except Exception as exc:
        save(receipt, dict(status='failed', mode=args.mode, reason=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
