"""Pure CPU bridge from causal raw readers to per-step joint-policy inputs.

Full native action chunks and their raw indices are independent required inputs.
No chunk, quality decision, weak label, normalization or prompt is synthesized.
Clock tables are the four original causal_history inputs, keyed by episode UID.
"""
from collections.abc import Mapping

import torch


_MASKS = ('query_valid', 'query_action_valid', 'current_obs_valid', 'history_pair_valid',
          'history_valid', 'history_action_valid')
_INDICES = ('query_obs_source_index', 'query_action_source_index', 'current_obs_source_index',
            'history_obs_source_index', 'history_action_source_index')
_OFFSETS = ('history_offsets', 'history_pair_offsets', 'history_action_offsets')
_HISTORY = ('history_obs_source_index', 'history_pair_valid', 'history_pair_offsets',
            'history_valid', 'history_offsets', 'history_action_source_index',
            'history_action_valid', 'history_action_offsets', 'history_action_exec')
_KEYS = {'agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'joint_states'}


def _cpu_tensor(value, name, *, dtype=None):
    if not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
        raise ValueError(name + ' must be a CPU tensor')
    if dtype is not None and value.dtype != dtype:
        raise ValueError(name + ' has the wrong dtype')
    return value


def _clock_tensor(value, name, *, boolean=False):
    if isinstance(value, torch.Tensor):
        value = _cpu_tensor(value, name).clone()
    else:
        value = torch.tensor(value)
    if value.ndim != 1 or not len(value):
        raise ValueError(name + ' must be a nonempty vector')
    if boolean:
        if value.dtype != torch.bool:
            raise ValueError(name + ' must be an explicit bool mask')
        return value
    if not value.is_floating_point():
        raise ValueError(name + ' must be explicit floating-point seconds')
    return value.to(torch.float64)


def _clocks(record):
    if (not isinstance(record, Mapping)
            or not {'obs_time', 'action_end_time', 'action_valid', 'manual_reset'} <= set(record)):
        raise ValueError('Each UID requires explicit clock/control arrays')
    obs = _clock_tensor(record['obs_time'], 'obs_time')
    action = _clock_tensor(record['action_end_time'], 'action_end_time')
    valid = _clock_tensor(record['action_valid'], 'source action_valid', boolean=True)
    reset = _clock_tensor(record['manual_reset'], 'manual_reset', boolean=True)
    if (len(obs) not in (len(action), len(action)+1) or valid.shape != action.shape
            or reset.shape != obs.shape or not torch.isfinite(obs).all()
            or (obs.diff() <= 0).any() or not torch.isfinite(action[valid]).all()
            or (action[valid].diff() <= 0).any()):
        raise ValueError('Invalid original observation/action clocks or control masks')
    return obs, action, valid, reset


def _same_offsets(actual, expected, mask, name):
    if (not actual.is_floating_point() or not torch.isfinite(actual[mask]).all()
            or (actual[mask] > 0).any()
            or not torch.allclose(actual[mask].double(), expected[mask], rtol=0, atol=1e-6)):
        raise ValueError(name + ' differs from explicit past-only source clocks')


def _validate_sample(sample, clock, u, stride):
    required = {'source_uid', 'current_obs', 'history_obs', 'history_action_exec', *_MASKS, *_INDICES, *_OFFSETS}
    if set(sample) - (required | {'query_action'}) or not required <= set(sample):
        raise ValueError('Require the explicit read_native_history schema, without extra model inputs')
    for name in _MASKS:
        _cpu_tensor(sample[name], name, dtype=torch.bool)
    for name in _INDICES:
        _cpu_tensor(sample[name], name, dtype=torch.int64)
    for name in (*_OFFSETS, 'history_action_exec'):
        _cpu_tensor(sample[name], name)
    qv, qo, qa = (sample[key] for key in ('query_valid', 'query_obs_source_index', 'query_action_source_index'))
    hv = sample['history_valid']
    if hv.ndim != 2 or hv.shape[0] != u or not hv.shape[1]:
        raise ValueError('History must have U rows and a nonempty fixed anchor window')
    w = hv.shape[1]
    shapes = {'query_valid': (u,), 'query_action_valid': (u,), 'query_obs_source_index': (u,),
        'query_action_source_index': (u,), 'current_obs_source_index': (u,2), 'current_obs_valid': (u,2),
        'history_obs_source_index': (u,w,2), 'history_pair_valid': (u,w,2),
        'history_pair_offsets': (u,w,2), 'history_offsets': (u,w),
        'history_action_source_index': (u,w), 'history_action_valid': (u,w),
        'history_action_offsets': (u,w), 'history_action_exec': (u,w,10)}
    if any(tuple(sample[key].shape) != shape for key,shape in shapes.items()):
        raise ValueError('Reader fields disagree on U/W/native horizon/dimensions')
    obs, action, execution_valid, reset = clock
    n, na = len(obs), len(action)
    if (not qv[0] or ((~qv[:-1]) & qv[1:]).any() or (qo[~qv] != -1).any() or (qa[~qv] != -1).any()
            or ((qo[qv] < 0) | (qo[qv] >= n)).any() or ((qa[qv] < 0) | (qa[qv] >= na)).any()
            or (qo[qv].diff() != stride).any() or (qa[qv].diff() != stride).any()
            or not torch.equal(qa[qv], qo[qv]+(1 if n == na else 0))):
        raise ValueError('Queries must be one contiguous explicit R1/T+1 unroll with trailing padding')
    if not torch.equal(sample['query_action_valid'][qv], execution_valid[qa[qv]]) or sample['query_action_valid'][~qv].any():
        raise ValueError('Query execution validity differs from the source clock table')
    if (action[qa[qv]][execution_valid[qa[qv]]] <= obs[qo[qv]][execution_valid[qa[qv]]]).any():
        raise ValueError('Query targets must occur after the observed query frame')
    observed_time = torch.zeros(u, dtype=torch.float64)
    observed_time[qv] = obs[qo[qv]]
    reset_ids = reset.nonzero().flatten()
    before = reset_ids[reset_ids <= qo[0]]
    segment_start = int(before[-1]) if len(before) else 0
    reset_time = obs[segment_start] if len(before) else -torch.inf
    after = reset_ids[reset_ids > qo[0]]
    segment_end = int(after[0]) if len(after) else n
    if (qo[qv] >= segment_end).any():
        raise ValueError('An unroll cannot cross a manual reset')
    pair = sample['history_obs_source_index']; pair_valid = sample['history_pair_valid']
    current = sample['current_obs_source_index']; current_valid = sample['current_obs_valid']
    for indices in (pair, current):
        if ((indices < segment_start) | (indices >= n)).any():
            raise ValueError('Observation indices escape the episode/reset segment')
    if (not torch.equal(hv, pair_valid[...,1]) or not torch.equal(current_valid[:,1], qv)
            or pair_valid[~qv].any() or current_valid[~qv].any()
            or (pair_valid[...,0] & ~hv).any()):
        raise ValueError('History/current existence masks disagree with query validity')
    last_obs = int(qo[qv][-1])
    for step in range(u):
        bound = int(qo[step]) if qv[step] else last_obs
        if (pair[step] > bound).any() or (current[step] > bound).any():
            raise ValueError('Future observations cannot appear even as safe padding')
        if not qv[step]:
            continue
        anchors = pair[step,:,1][hv[step]]
        if (not len(anchors) or anchors[-1] != qo[step] or (anchors.diff() <= 0).any()
                or current[step,1] != qo[step]
                or (pair[step,:,0] > pair[step,:,1]).any() or current[step,0] > current[step,1]):
            raise ValueError('Require ordered unique history anchors ending at the real current observation')
    expected_pair = obs[pair] - observed_time[:,None,None]
    _same_offsets(sample['history_pair_offsets'], expected_pair, pair_valid, 'history_pair_offsets')
    _same_offsets(sample['history_offsets'], expected_pair[...,1], hv, 'history_offsets')
    av, ai = sample['history_action_valid'], sample['history_action_source_index']
    if (av & ~hv).any() or (ai[~av] != -1).any() or ((ai[av] < 0) | (ai[av] >= na)).any():
        raise ValueError('Executed-action indices and existence masks disagree')
    safe = ai.clamp_min(0)
    if (not execution_valid[safe[av]].all() or (ai[av] >= qa[:,None].expand_as(ai)[av]).any()
            or (action[safe][av] > obs[pair[...,1]][av]).any() or (action[safe][av] <= reset_time).any()):
        raise ValueError('History actions contain a target/future/unexecuted/pre-reset action')
    _same_offsets(sample['history_action_offsets'], action[safe]-observed_time[:,None], av, 'history_action_offsets')
    if not sample['history_action_exec'].is_floating_point() or not torch.isfinite(sample['history_action_exec'][av]).all():
        raise ValueError('Valid native executed actions must be finite floats')
    if (not isinstance(sample['current_obs'], Mapping) or not isinstance(sample['history_obs'], Mapping)
            or not sample['current_obs'] or set(sample['current_obs']) != set(sample['history_obs'])
            or not set(sample['current_obs']) <= _KEYS):
        raise ValueError('Only matching declared RGB/proprio dictionaries may enter the policy')
    for key, values in sample['current_obs'].items():
        history = sample['history_obs'][key]
        _cpu_tensor(values, 'current_obs.'+key); _cpu_tensor(history, 'history_obs.'+key)
        if (values.ndim < 3 or tuple(values.shape[:2]) != (u,2)
                or tuple(history.shape[:3]) != (u,w,2) or history.shape[3:] != values.shape[2:]
                or not values.is_floating_point() or not history.is_floating_point()
                or not torch.isfinite(values).all() or not torch.isfinite(history[pair_valid]).all()):
            raise ValueError('Native current/history tensor shapes or finite values are invalid')
    return observed_time, (None if segment_end == n else obs[segment_end])


def collate_causal_unroll(samples, *, action_chunks, action_valid, action_source_indices,
                          action_uids, clocks_by_uid, query_stride=1,
                          expected_unroll=4, action_horizon=16):
    """Return query_uids/stride and steps of {obs, action, action_valid, history, meta}.

    action_chunks is independently supplied [B,U,H,10] in native, unnormalized
    action space. action_valid is an explicit imitation/padding mask; it cannot
    promote an unexecuted source action. Invalid indices may be -1 or a safe
    in-episode repeated padding index, but never become training targets.
    This checks provenance metadata and shape, not the physical truth of action
    values; the caller still owns loading chunks from the declared source.
    """
    if any(type(value) is not int or value < 1 for value in (query_stride, expected_unroll, action_horizon)):
        raise ValueError('Explicit positive query stride, U and native action horizon are required')
    if not isinstance(samples, (list,tuple)) or not samples:
        raise ValueError('Provide a nonempty list of single-episode reader results')
    b, u, h = len(samples), expected_unroll, action_horizon
    chunks = _cpu_tensor(action_chunks, 'action_chunks')
    mask = _cpu_tensor(action_valid, 'action_valid', dtype=torch.bool)
    indices = _cpu_tensor(action_source_indices, 'action_source_indices', dtype=torch.int64)
    if (tuple(chunks.shape) != (b,u,h,10) or tuple(mask.shape) != (b,u,h)
            or indices.shape != mask.shape or not chunks.is_floating_point()
            or not torch.isfinite(chunks[mask]).all()):
        raise ValueError('Require independent full native action chunks [B,U,H,10] with explicit validity/indices')
    if not isinstance(action_uids, (list,tuple)) or len(action_uids) != b:
        raise ValueError('Each action-chunk row requires an explicit episode UID')
    if not isinstance(clocks_by_uid, Mapping):
        raise ValueError('Require original clock/control arrays keyed by UID')
    uids, times = [], []
    for row,sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ValueError('Each reader row must be an explicit dictionary')
        uid = sample.get('source_uid')
        if not isinstance(uid,str) or not uid or action_uids[row] != uid or uid not in clocks_by_uid:
            raise ValueError('Action chunks, reader rows and clock-table UID must agree')
        clock = _clocks(clocks_by_uid[uid])
        time, next_reset = _validate_sample(sample, clock, u, query_stride)
        obs_time, action_time, execution_valid, _ = clock
        current_indices, valid = indices[row], mask[row]
        if ((current_indices < -1) | (current_indices >= len(action_time))).any():
            raise ValueError('Even padded action indices must be -1 or safe in-episode indices')
        wanted = sample['query_action_source_index'][:,None] + torch.arange(h)
        if ((valid & ~sample['query_valid'][:,None]).any() or (current_indices[valid] != wanted[valid]).any()
                or (current_indices[valid] < 0).any()):
            raise ValueError('Valid chunk indices must start at each raw query action and advance with stride 1')
        selected = current_indices.clamp_min(0)
        if (not execution_valid[selected[valid]].all()
                or (action_time[selected][valid] <= time[:,None].expand_as(valid)[valid]).any()
                or (next_reset is not None and (action_time[selected][valid] > next_reset).any())):
            raise ValueError('Valid action chunks cannot include unavailable actions or cross a reset')
        if 'query_action' in sample:
            first = _cpu_tensor(sample['query_action'], 'query_action')
            if first.shape != (u,10) or not torch.equal(first[valid[:,0]], chunks[row,:,0][valid[:,0]]):
                raise ValueError('Independent chunk start disagrees with the optional single-step target')
        uids.append(uid); times.append(time)
    current_keys = set(samples[0]['current_obs'])
    if any(set(s['current_obs']) != current_keys for s in samples):
        raise ValueError('All batch rows must use identical native observation keys')
    if any(s['history_valid'].shape != samples[0]['history_valid'].shape
           or any(s['current_obs'][key].shape != samples[0]['current_obs'][key].shape
                  for key in current_keys) for s in samples):
        raise ValueError('All batch rows must share native observation shapes and history window size')
    steps = []
    for step in range(u):
        stack = lambda key: torch.stack([sample[key][step] for sample in samples])
        history = {key: stack(key) for key in _HISTORY}
        history['history_obs'] = {key: torch.stack([s['history_obs'][key][step] for s in samples]) for key in sorted(current_keys)}
        # Padding is zero only in the separate future-target tensor; native
        # observation padding retains the real earliest/last source frame.
        action = chunks[:,step].clone().masked_fill(~mask[:,step,:,None], 0)
        steps.append({'obs': {key: torch.stack([s['current_obs'][key][step] for s in samples]) for key in sorted(current_keys)},
            'action': action, 'action_valid': mask[:,step].clone(), 'history': history,
            'meta': {'observation_index': stack('query_obs_source_index'), 'action_index': stack('query_action_source_index'),
                'observation_time': torch.stack([t[step] for t in times]), 'query_valid': stack('query_valid'),
                'query_action_valid': stack('query_action_valid'), 'current_obs_source_index': stack('current_obs_source_index'),
                'current_obs_valid': stack('current_obs_valid'), 'action_source_indices': indices[:,step].clone(),
                'source_uids': tuple(uids)}})
    return {'query_uids': tuple(uids), 'query_stride': query_stride, 'steps': steps}
