"""Whole-support-weighted control updates; no optimizer/EMA step here."""
from contextlib import nullcontext

import torch


def action_support(batch):
    return sum(int((step['action_valid'] & step['meta']['query_valid'][:, None]).sum())
               for step in batch['steps'])


def _rows(value, rows):
    if torch.is_tensor(value):
        return value[rows]
    if isinstance(value, dict):
        return {name: _rows(item, rows) for name, item in value.items()}
    raise TypeError('Actor fields must contain only batch-major tensors and mappings')


def slice_control_batch(batch, rows, encoding, randomness):
    # No auxiliary sidecar, quality, paired-prompt or oracle field is forwarded.
    return dict(prompt_uid=batch['prompt_uid'], query_uids=tuple(batch['query_uids'][row] for row in rows),
        ordinary_prompt_encoding=encoding, control_randomness=[value.rows(rows) for value in randomness],
        steps=[dict(obs=_rows(step['obs'], rows), history=_rows(step['history'], rows),
            action=step['action'][rows], action_valid=step['action_valid'][rows],
            meta={'query_valid': step['meta']['query_valid'][rows]}) for step in batch['steps']])


def backward_control_batch(model, policy, batch, *, microbatch_size, autocast,
                           backward=None, no_sync=None):
    size, total = len(batch['query_uids']), action_support(batch)
    if type(microbatch_size) is not int or microbatch_size < 1 or not size or not total:
        raise ValueError('A control update requires actual BC support and positive microbatch size')
    if not callable(autocast):
        raise ValueError('Require the native precision context')
    if any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.training
           for module in policy.modules()):
        raise ValueError('Row splitting cannot preserve training BatchNorm behavior')
    backward = backward or (lambda loss, **kwargs: loss.backward(**kwargs))
    no_sync = no_sync or (lambda unused: nullcontext())
    # Whole-batch independent random draws are sliced for identical loss noise
    # across full/split CPU tests. Their distribution is unchanged from native.
    randomness = [policy.draw_randomness(size) for _ in batch['steps']]
    with autocast():
        encoding = policy.encode_training_prompt(batch['prompt'])
    parts = [list(range(start, min(start + microbatch_size, size)))
             for start in range(0, size, microbatch_size)]
    reports, loss_value = [], 0.
    for index, rows in enumerate(parts):
        part = slice_control_batch(batch, rows, encoding, randomness)
        count = action_support(part)
        scope = no_sync(model) if index + 1 < len(parts) else nullcontext()
        with scope, autocast():
            loss = model(part)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite control BC loss')
            scaled = loss * (count / total)
            backward(scaled, retain_graph=index + 1 < len(parts))
        loss_value += float(loss.detach()) * count / total
        reports.append(policy.get_training_report())
    return dict(loss=loss_value, action_target_count=total, query_rows=size,
                microbatches=len(parts), reports=reports, optimizer_steps_performed=0)


def evaluate_control_batch(policy, batch, *, microbatch_size, autocast):
    size = len(batch['query_uids'])
    if policy.training or type(microbatch_size) is not int or microbatch_size < 1 or not size:
        raise ValueError('Require eval mode and nonempty control query rows')
    total, weighted = action_support(batch), 0.
    with torch.inference_mode(), autocast():
        encoding = policy.encode_training_prompt(batch['prompt'])
        randomness = [policy.draw_randomness(size) for _ in batch['steps']]
        for start in range(0, size, microbatch_size):
            rows = list(range(start, min(start + microbatch_size, size)))
            part = slice_control_batch(batch, rows, encoding, randomness)
            count = action_support(part)
            loss = policy(part)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite control validation loss')
            weighted += float(loss) * count
    return dict(loss=weighted / total if total else 0., action_target_count=total, query_rows=size)
