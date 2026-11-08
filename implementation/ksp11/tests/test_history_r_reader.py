"""Causal sampling, candidate identity and differentiable short-history readout."""
import copy

import numpy as np
import pytest

from ksp11 import config as C
from ksp11 import keyframes as KF
from ksp11.history import ObservationHistory, history_steps, sample_history


def test_sampling_is_causal_and_keeps_current_without_fake_duplicates():
    indices, valid, offsets = history_steps(0, 4, 1.0, .05)
    assert indices.tolist() == [0, 0, 0, 0]
    assert valid.tolist() == [False, False, False, True]
    assert offsets.tolist() == [0., 0., 0., 0.]
    ids, mask, dt = history_steps(23, 4, 1.0, .05)
    assert ids[-1] == 23 and mask[-1] and dt[-1] == 0
    assert len(np.unique(ids[mask])) == mask.sum()
    assert np.all(ids[mask] <= 23) and np.all(dt[mask] >= -1.0)
    np.testing.assert_allclose(dt[mask], (ids[mask] - 23) * .05, atol=1e-7)
    one, yes, zero = history_steps(23, 1, 1.0, .05)
    assert one.tolist() == [23] and yes.all() and zero.tolist() == [0.]


def test_online_and_replay_use_the_same_physical_sampling():
    replay, valid, offsets = history_steps(53, 4, 1.0, .05)
    retained = np.arange(30, 54)
    local, online_valid, online_offsets = sample_history(retained * .05, 4, 1.0)
    np.testing.assert_array_equal(retained[local][online_valid], replay[valid])
    np.testing.assert_array_equal(online_valid, valid)
    np.testing.assert_allclose(online_offsets, offsets)
    with pytest.raises(ValueError):
        sample_history([0., .1, .05], 4, 1.0)


def test_control_step_ring_keeps_frames_between_policy_calls_and_resets():
    history = ObservationHistory(4, 1.0, .05, ('image', 'gripper'))
    history.reset({'image': np.array([0]), 'gripper': np.array([0.0])})
    for step in range(1, 25):
        history.append(step, {'image': np.array([step]), 'gripper': np.array([step / 10])})
    sample = history.sample()
    steps, valid, offsets = history_steps(24, 4, 1.0, .05)
    np.testing.assert_array_equal(sample['obs']['image'][:, 0][valid], steps[valid])
    np.testing.assert_array_equal(sample['valid'], valid)
    np.testing.assert_allclose(sample['offsets'], offsets)
    assert 12 not in steps[valid]  # evidence includes frames beyond sparse policy-call endpoints
    history.reset({'image': np.array([100]), 'gripper': np.array([0.0])})
    reset = history.sample()
    assert reset['valid'].tolist() == [False, False, False, True]
    assert reset['obs']['image'][-1, 0] == 100


def test_query_history_reads_query_segments_and_preserves_exact_current(monkeypatch):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace as NS
    from ksp11 import data as data
    cfg = data.ksp11_data_defaults()
    cfg.update(r_selection='short_history', r_history_frames=4, r_history_seconds=1.0, r_history_dt=.05)
    keys = ('agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states')
    dims = ((3, 2, 2), (3, 2, 2), (3,), (6,), (2,))
    ds = NS(cfg11=cfg, cfg9={'query_frame_offset': 1},
            dataset=NS(replay_buffer=NS(task_lengths=[80, 80])),
            prompt_dataset=NS(sampler=object()))
    calls = []

    def read(sampler, seg, steps):
        calls.append((seg, np.asarray(steps).copy()))
        return {k: np.broadcast_to((np.asarray(steps) + seg * 100).reshape((-1,) + (1,) * len(shape)),
                                   (len(steps), *shape)).astype(np.float32).copy()
                for k, shape in zip(keys, dims)}

    monkeypatch.setattr(data, 'native_raw_frames', read)
    monkeypatch.setattr(data, 'decode_like_prompt', lambda dataset, idx, raw: raw)
    batch = dict(obs={k: torch.full((3, 2, *shape), 999.) for k, shape in zip(keys, dims)})
    trip = np.array([[0, 7, 0], [24, 8, 1], [40, 8, 1]])
    history = data.query_history(ds, batch, trip, prompt_index=3)
    assert len(calls) == 2 and {seg for seg, _ in calls} == {0, 1}
    assert history['obs']['ee_pos'].shape == (3, 4, 3)
    assert torch.equal(history['obs']['ee_pos'][:, -1], batch['obs']['ee_pos'][:, -1])
    for b, (t, _, seg) in enumerate(trip):
        indices, valid, offsets = history_steps(t + 1, 4, 1., .05)
        np.testing.assert_allclose(history['offsets'][b], offsets)
        np.testing.assert_array_equal(history['valid'][b], valid)
        for j in np.flatnonzero(valid)[:-1]:
            assert float(history['obs']['ee_pos'][b, j, 0]) == indices[j] + seg * 100


def test_rollout_history_matches_vector_buffer_dtype_before_preprocessing():
    torch = pytest.importorskip('torch')
    pytest.importorskip('dill')
    from types import SimpleNamespace as NS
    from ksp11.eval import _attach_history
    from ksp11.history import HISTORY_KEY
    current = {
        'image': np.full((1, 2, 2, 2, 3), 127, dtype=np.float32),
        'pose': np.full((1, 2, 3), .1, dtype=np.float32)}
    raw_row = dict(obs={
        'image': np.full((4, 2, 2, 3), 127, dtype=np.uint8),
        'pose': np.full((4, 3), .1, dtype=np.float64)},
        valid=np.ones(4, bool), offsets=np.array([-1., -.7, -.35, 0.], np.float32))
    calls = []

    class Env:
        def call_each(self, method, args_list):
            calls.append(method)
            return [None] if len(calls) == 1 else [raw_row]

    seen = []

    def prepare(obs, device, horizons=None):
        seen.append({k: value.dtype for k, value in obs.items()})
        # Same batch-independent operations as the native image preparation.
        image = torch.from_numpy((obs['image'] / 255).transpose(0, 1, 4, 2, 3))
        b, t = image.shape[:2]
        image = torch.nn.functional.interpolate(image.reshape(b * t, 3, 2, 2),
                                                size=(5, 5), mode='bilinear', align_corners=False)
        return dict(rgb=image.reshape(b, t, 3, 5, 5), xyz=torch.from_numpy(obs['pose']))

    runner = NS(env=Env(), env_fns=[None], runner_key_to_obs_key={'image': 'rgb', 'pose': 'xyz'},
                key_horizon={'rgb': 2, 'xyz': 2})
    engine = NS(runner=runner, _prepare_obs=prepare)
    _attach_history(engine, None, dict(r_history_frames=4, r_history_seconds=1., r_history_dt=.05))
    result = engine._prepare_obs(current, torch.device('cpu'))
    assert seen[0] == seen[1] == {'image': np.dtype('float32'), 'pose': np.dtype('float32')}
    for key in ('rgb', 'xyz'):
        torch.testing.assert_close(result[key][:, -1], result[HISTORY_KEY]['obs'][key][:, -1],
                                   rtol=0, atol=0)


def test_event_order_uses_native_offset_not_kind_priority():
    cands = [
        dict(kind='release', chunk=3, step=79, is_native=True),
        dict(kind='transit_start', chunk=3, step=None, is_native=False),
        dict(kind='grasp', chunk=3, step=61, is_native=True),
        dict(kind='random', chunk=1, step=None, is_native=False),
        dict(kind='first', chunk=0, step=None, is_native=False),
    ]
    order = KF.structural_event_order(cands, 20)
    assert order.tolist() == [2, 0, 1, -1, -1]
    subset = [0, 2]
    assert order[subset].tolist() == [2, 1]  # camera subsets retain shared ordinals
    no_random = [x for x in cands if x['kind'] != 'random']
    assert KF.structural_event_order(no_random, 20).tolist() == [2, 0, 1, -1]


def test_reader_config_keeps_legacy_default_and_requires_correspondence():
    assert C.resolve({})['r_selection'] == 'hard'
    cfg = C.resolve(dict(r_selection='short_history'))
    assert cfg['r_history_frames'] == 4 and cfg['r_history_dt'] == .05
    for bad in (dict(slow='off'), dict(corr='learned'), dict(explicit_readout='off'),
                dict(r_history_frames=0), dict(r_history_dt=-1), dict(r_reader_dim=15)):
        with pytest.raises(ValueError):
            C.resolve(dict(r_selection='short_history', **bad))


def reader_inputs():
    torch = pytest.importorskip('torch')
    from ksp11.history_r_reader import ShortHistoryRReader
    torch.manual_seed(17)
    cfg = C.resolve(dict(r_selection='short_history', r_reader_dim=16, r_reader_heads=4,
                         r_history_layers=1))
    reader = ShortHistoryRReader(cfg, d_model=24, d_feat=12)
    features = torch.randn(2, 4, 5, 24, requires_grad=True)
    offsets = torch.tensor([[-1., -.7, -.35, 0.]]).expand(2, -1)
    valid = torch.ones(2, 4, dtype=torch.bool)
    h = torch.randn(4, 24, requires_grad=True)
    region = torch.randn(4, 12, requires_grad=True)
    kinds = torch.tensor([KF.type_index(k) for k in ('release', 'random', 'grasp', 'grasp')])
    ids = torch.tensor([9, 5, 8, 2])
    order = torch.tensor([3, -1, 1, 2])
    r = torch.randn(2, 4, 24, requires_grad=True)
    kappa = torch.tensor([[.2, .5, .7, .6], [.4, .8, .1, .3]], requires_grad=True)
    return torch, reader, features, offsets, valid, h, region, kinds, ids, order, r, kappa


def test_all_event_candidates_read_across_types_and_random_is_unchanged():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    mem = reader.compile_memory(h, region, kinds, ids, order, 0)
    assert mem['candidate_ids'].tolist() == [9, 8, 2]
    state = reader.encode_history(f, dt, valid)
    slots, trace = reader.read_view(state, mem, r, kap, kinds, 0)
    assert slots.shape == (2, 5, 24)
    assert trace['r_weights'].shape == (2, 4, 4)
    torch.testing.assert_close(trace['r_weights'].sum(-1), torch.ones(2, 4))
    expected_random = kap[:, 1, None] * r[:, 1] / (kap[:, 1, None] + 1e-8)
    torch.testing.assert_close(slots[:, -1], expected_random)
    assert (trace['r_weights'][..., :-1] > 0).all()


def test_gradients_detach_shared_features_and_keys_but_train_values_and_query():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    mem = reader.compile_memory(h, region, kinds, ids, order, 0)
    state = reader.encode_history(f, dt, valid)
    slots, trace = reader.read_view(state, mem, r, kap, kinds, 0)
    key_grad = torch.autograd.grad(trace['r_weights'][..., 0].sum(), r, allow_unused=True,
                                   retain_graph=True)[0]
    assert key_grad is None
    slots[:, :4].square().mean().backward()
    assert f.grad is None and h.grad is None and region.grad is None
    assert r.grad[:, [0, 2, 3]].abs().sum() > 0
    assert reader.q_proj.weight.grad.abs().sum() > 0
    assert reader.key_mlp[0].weight.grad.abs().sum() > 0
    assert reader.history_encoder.layers[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert all(p.grad is not None for p in reader.parameters())


def test_candidate_permutation_preserves_output_when_ids_and_order_follow():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    state = reader.encode_history(f, dt, valid)
    mem = reader.compile_memory(h, region, kinds, ids, order, 0)
    out, _ = reader.read_view(state, mem, r, kap, kinds, 0)
    p = torch.tensor([3, 1, 0, 2])
    perm = reader.compile_memory(h[p], region[p], kinds[p], ids[p], order[p], 0)
    changed, _ = reader.read_view(state, perm, r[:, p], kap[:, p], kinds[p], 0)
    torch.testing.assert_close(out, changed, atol=2e-6, rtol=2e-6)


def test_history_and_candidate_semantics_affect_selection():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    mem = reader.compile_memory(h, region, kinds, ids, order, 0)
    state = reader.encode_history(f, dt, valid)
    _, original = reader.read_view(state, mem, r, kap, kinds, 0)
    changed_f = f.detach().clone()
    changed_f[:, :-1] = torch.randn_like(changed_f[:, :-1]) * 3
    other_state = reader.encode_history(changed_f, dt, valid)
    _, other = reader.read_view(other_state, mem, r, kap, kinds, 0)
    assert not torch.allclose(original['r_weights'], other['r_weights'])
    altered = reader.compile_memory(h.flip(0), region, kinds, ids, order, 0)
    _, other = reader.read_view(state, altered, r, kap, kinds, 0)
    assert not torch.allclose(original['r_weights'], other['r_weights'])


def test_empty_and_invalid_events_choose_null_without_nan_and_keep_ddp_graph():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    state = reader.encode_history(f, dt, valid)
    empty = reader.compile_memory(h[:0], region[:0], kinds[:0], ids[:0], order[:0], 1)
    slots, trace = reader.read_view(state, empty, r[:, :0], kap[:, :0], kinds[:0], 1)
    assert torch.equal(slots, torch.zeros_like(slots))
    assert torch.equal(trace['r_weights'], torch.ones(2, 4, 1))
    slots.sum().backward()
    assert all(p.grad is not None for p in reader.parameters())

    reader.zero_grad(set_to_none=True)
    kinds = kinds[[0, 2, 3]]
    memory = reader.compile_memory(h[:3], region[:3], kinds, ids[:3], order[:3], 0)
    bad_r = torch.full((2, 3, 24), float('nan'), requires_grad=True)
    state = reader.encode_history(f, dt, valid)
    slots, trace = reader.read_view(state, memory, bad_r, torch.zeros(2, 3), kinds, 0)
    assert torch.isfinite(slots).all() and not trace['valid'].any()
    assert (trace['r_weights'][..., -1] == 1).all()
    slots.sum().backward()
    assert torch.isfinite(bad_r.grad).all()


def test_masked_history_padding_does_not_change_state_or_require_finite_payload():
    torch, reader, f, dt, valid, *_ = reader_inputs()
    valid[:, :2] = False
    state = reader.encode_history(f, dt, valid)
    f2 = f.detach().clone()
    f2[:, :2] = float('nan')
    dt2 = dt.clone()
    dt2[:, :2] = float('nan')
    torch.testing.assert_close(reader.encode_history(f2, dt2, valid), state)
    with pytest.raises(ValueError):
        reader.encode_history(f, dt, torch.zeros_like(valid))


def test_state_dict_roundtrip_and_cpu_autocast():
    torch, reader, f, dt, valid, h, region, kinds, ids, order, r, kap = reader_inputs()
    twin = copy.deepcopy(reader)
    twin.load_state_dict(reader.state_dict(), strict=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        state = twin.encode_history(f, dt, valid)
        mem = twin.compile_memory(h, region, kinds, ids, order, 0)
        slots, trace = twin.read_view(state, mem, r, kap, kinds, 0)
    assert torch.isfinite(slots).all() and torch.isfinite(trace['r_weights']).all()
