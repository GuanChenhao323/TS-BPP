"""KSP v10 pure parts: config / switches, RoPE tables (relative property, sinks at delta 0), dup-norm softmax, the
segment-local ordinal u_i, n_dup, event layout and inputs, memory entry layout and padding (numpy only)."""
import math

import numpy as np
import pytest

from ksp9 import augment as A
from ksp9 import config as C9
from ksp10 import config as C
from ksp10 import layout as LY


# ------------------------------------------------------------------------------------------------ config
def test_defaults_are_the_brief_values():
    c = C.resolve()
    for k, v in dict(mem_split='paired', events='on', u_pe='on', dup_norm='on', rope='task', prompt_pe='none',
                     query_world_token='on', query_coord_token='on', prompt_self_layers=2, bias='off', pt_jitter=0.0,
                     dup_pos_tol_m=0.001, d_rope=32, rope_period_min=0.5, rope_period_max=16.0).items():
        assert c[k] == v, k
    for k, v in dict(prompt_proprio='absolute', hsmm_trainable_stage1='off', world_vit='frozen_copy',
                     world_proj='fixed', patch_space='full', localizer_proj_dim=16, localizer='geometric',
                     localizer_phase='static_only', localizer_metric='task_weighted', world_augment='off',
                     world_image='invisible').items():
        assert c[k] == v, k
    assert C.resolve_train()['stage1_event_losses'] == 'off' and C.resolve_train()['stage'] == 1
    assert set(C9.DEFAULT_KSP9) <= set(C.DEFAULT_KSP10)          # every v9 key (Stage 0 / localiser) is inherited


def test_invalid_values_and_combinations_are_errors():
    for bad in (dict(mem_split='x'), dict(rope='abs'), dict(prompt_self_layers=1), dict(unknown_key=1),
                dict(pt_jitter=-0.1), dict(d_rope=31),
                dict(world_vit='shared'), dict(hsmm_trainable_stage1='on'), dict(prompt_proprio='none')):
        with pytest.raises(ValueError):
            C.resolve(bad)
    # hybrid (spec §14, 2026-10-17): BPP's slots + task RoPE now resolves; the slots are used regardless of rope
    h = C.resolve(dict(rope='task', prompt_pe='absolute'))
    assert C.uses_absolute_slots(h) and h['rope'] == 'task' and C.query_localisation_needed(h)
    assert not C.is_bpp_equivalent(h) and C.uses_absolute_slots(C.resolve(dict(rope='off', prompt_pe='absolute')))
    assert not C.uses_absolute_slots(C.resolve(dict(rope='off', prompt_pe='none')))
    with pytest.raises(ValueError):
        C.resolve_train(dict(stage=0))
    with pytest.raises(ValueError):
        C.resolve_train(dict(stage1_event_losses='on'))


def test_ksp9_view_and_world_branch():
    c = C.resolve()
    v = C.ksp9_view(c)
    assert v['events'] == 'on' and v['prompt_pe'] == 'absolute' and v['bias'] == 'off'
    assert C9.events_enabled(C9.resolve(v))
    reg = C.resolve(dict(C.BPP_SWITCHES10))
    assert C.is_bpp_equivalent(reg) and not C.world_branch_needed(reg) and not C.query_localisation_needed(reg)
    v = C.ksp9_view(reg)
    assert v['events'] == 'off' and not C9.events_enabled(C9.resolve(v))
    assert C.n_extra_query_tokens(c) == 2 and C.n_extra_query_tokens(reg) == 0
    assert C.uses_absolute_slots(reg) and not C.uses_absolute_slots(c)
    # each world-reading switch alone needs the world branch
    for k, val in dict(events='on', u_pe='on', dup_norm='on', query_world_token='on', query_coord_token='on',
                       bias='on').items():
        assert C.world_branch_needed(C.resolve(dict(C.BPP_SWITCHES10, **{k: val}))), k
    assert C.world_branch_needed(C.resolve(dict(C.BPP_SWITCHES10, rope='task', prompt_pe='none')))
    # paired memory alone reads no world quantity
    assert not C.world_branch_needed(C.resolve(dict(C.BPP_SWITCHES10, mem_split='paired')))


# ------------------------------------------------------------------------------------------------ RoPE
def test_rope_periods_are_geometric_in_the_spec_range():
    om = LY.rope_omegas(32, 0.5, 16.0)
    per = 2 * math.pi / om
    assert len(om) == 16 and np.isclose(per[0], 0.5) and np.isclose(per[-1], 16.0)
    r = per[1:] / per[:-1]
    assert np.allclose(r, r[0])
    f = LY.coord_freqs(8, 0.5, 16.0)
    assert np.isclose(f.min(), 1 / 16) and np.isclose(f.max(), 2.0) and len(LY.fourier_np(0.3, f)) == 16
    fu = LY.fourier_freqs(8, 0.5, 8.0)
    assert np.isclose(fu[0], 0.5) and np.isclose(fu[-1], 8.0)


def _logit(q, k, pq, pk, om, d_rope=32):
    return float(LY.rope_rotate_np(q, pq * om, d_rope) @ LY.rope_rotate_np(k, pk * om, d_rope))


def test_rope_logits_depend_only_on_the_coordinate_difference():
    rng = np.random.default_rng(0)
    om = LY.rope_omegas(32)
    q, k = rng.normal(size=96), rng.normal(size=96)
    for pq, pk in ((0.0, 1.0), (0.3, 2.7), (2.0, 0.5)):
        base = _logit(q, k, pq, pk, om)
        for shift in (-1.3, 0.25, 7.0):
            assert abs(_logit(q, k, pq + shift, pk + shift, om) - base) < 1e-9
    # different differences -> different logits (the rotation is not trivial); the unrotated 64 dims are content only
    assert abs(_logit(q, k, 0.0, 1.0, om) - _logit(q, k, 0.0, 0.0, om)) > 1e-3
    q2 = q.copy(); q2[:32] = 0
    assert abs(_logit(q2, k, 0.0, 3.0, om) - float(q2 @ k)) < 1e-12


def test_sinks_rotated_with_p_t_have_delta_zero():
    rng = np.random.default_rng(1)
    om = LY.rope_omegas(32)
    q, s = rng.normal(size=96), rng.normal(size=96)
    for pt in (0.0, 0.7, 3.4):
        assert abs(_logit(q, s, pt, pt, om) - float(q @ s)) < 1e-9


# ------------------------------------------------------------------------------------------------ dup-norm
def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def test_dup_norm_makes_n_identical_chunks_carry_the_mass_of_one():
    base = np.array([0.3, -0.2, 1.1, 0.5])            # sink, chunk a, chunk b, event
    for N in (1, 2, 5, 17):
        logits = np.concatenate([base, np.full(N, 0.8)])     # N copies of one paused chunk
        n_dup = np.concatenate([np.ones(4), np.full(N, N)])
        no = _softmax(logits)
        yes = _softmax(logits + LY.dup_logit_bias(n_dup))
        single = _softmax(np.concatenate([base, [0.8]]))
        assert np.isclose(yes[4:].sum(), single[4]) and np.allclose(yes[:4], single[:4])
        if N > 1:
            assert no[4:].sum() > single[4]          # without it the run's mass grows with its length


# ------------------------------------------------------------------------------------------------ robot-static / u / n_dup
def demo(T=200):
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1.0
    a[80:150, 9] = 1.0
    a[:, 0] = 0.01                                    # 1 cm per step: moving
    return a


def test_inserted_pause_chunks_are_robot_static_and_the_demo_chunks_are_not():
    a = demo()
    cp = A.augment(a, 'pause', np.random.default_rng(3), dict(pause_chunks=(2, 2)))
    st = LY.robot_static_chunks(cp.actions, 1e-3, 0.005)
    full = np.flatnonzero(A.pause_step_mask(cp).all(1))          # chunks made only of inserted pause steps
    part = np.setdiff1d(A.static_chunk_indices(cp), full)        # > 50 % pause but with moving steps (max rule)
    assert len(full) >= 1 and st[full].all() and not st[part].any()
    assert not st[np.setdiff1d(np.arange(cp.n_chunks), full)].any()
    # a grasp chunk (command flips inside the chunk) is never static even without motion
    g = np.zeros((1, 20, 10)); g[0, 10:, 9] = 1.0
    assert not LY.robot_static_chunks(g)[0]
    assert LY.robot_static_chunks(np.zeros((1, 20, 10)))[0]
    assert not LY.robot_static_chunks(np.full((1, 20, 10), 0.002) * np.r_[np.ones(3), np.zeros(7)])[0]


def test_u_transit_is_rho_and_plateau_u_is_monotone_in_unit_interval():
    phase = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0])
    k = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2])
    rho = np.array([0, 0, 0, .2, .5, .9, 0, 0, 0, 0, .4, .8, 0])
    st = np.zeros(13, bool)
    out = LY.segment_ordinals(phase, k, rho, st)
    u = out['u']
    assert np.allclose(u[phase == 1], rho[phase == 1])
    for j in (0, 1):
        uu = u[(phase == 0) & (k == j)]
        assert (np.diff(uu) > 0).all() and uu[0] == 0 and uu[-1] == 1
    assert u[12] == 0.0                                # single-chunk plateau
    assert (out['n_dup'] == 1).all() and (u >= 0).all() and (u <= 1).all()


def test_pauses_collapse_to_the_ordinal_of_the_runs_first_chunk():
    # plateau 0: m m s s s m ; transit ; plateau 1: s m (s s at the start is a separate run per plateau)
    phase = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    k = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    rho = np.array([0, 0, 0, 0, 0, 0, .3, .7, 0, 0, 0])
    st = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0], bool)       # a static transit chunk is not collapsed
    out = LY.segment_ordinals(phase, k, rho, st)
    assert out['rank'][:6].tolist() == [0, 1, 2, 2, 2, 3]
    assert np.allclose(out['u'][:6], [0, 1 / 3, 2 / 3, 2 / 3, 2 / 3, 1])
    assert out['n_dup'].tolist() == [1, 1, 3, 3, 3, 1, 1, 1, 2, 2, 1]
    assert np.isclose(out['u'][6], .3)
    assert out['rank'][8:].tolist() == [0, 0, 1]
    # the ordinal is invariant to the pause length (1 vs 5 inserted chunks)
    long = LY.segment_ordinals(np.r_[np.zeros(9, int)], np.zeros(9, int), np.zeros(9),
                               np.array([0, 0, 1, 1, 1, 1, 1, 1, 0], bool))
    short = LY.segment_ordinals(np.zeros(4, int), np.zeros(4, int), np.zeros(4), np.array([0, 0, 1, 0], bool))
    assert np.allclose(np.unique(long['u']), np.unique(short['u']))


def test_pause_inserted_by_augmentation_keeps_the_plateau_ordinals():
    """End to end: a pause-augmented prompt whose pause falls inside one plateau gets the same set of plateau
    ordinals as the clean prompt (the inserted chunks share the first chunk's ordinal), all chunks kept."""
    T = 200
    a = np.zeros((T, 10)); a[:, 3:9] = [1, 0, 0, 0, 1, 0]; a[:, 9] = -1.0
    a[:, 0] = 0.01
    a[60:120, 0] = 0.0                                 # a natural dwell: chunks 3..5 are robot-static
    clean = LY.robot_static_chunks(a, 1e-3, 0.005)
    n = len(clean)
    o0 = LY.segment_ordinals(np.zeros(n, int), np.zeros(n, int), np.zeros(n), clean)
    from ksp.eval import prompt_transforms as pt
    from ksp.data import timewarp as tw
    spec = tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(80, 60)], offset=0)
    cp = pt.warp_prompt(a, spec, 'test_pause', 20)
    st = LY.robot_static_chunks(cp.actions, 1e-3, 0.005)
    m = cp.n_chunks
    o1 = LY.segment_ordinals(np.zeros(m, int), np.zeros(m, int), np.zeros(m), st)
    assert m == n + 3 and np.allclose(np.unique(o0['u']), np.unique(o1['u']))
    assert o1['n_dup'].max() == o0['n_dup'].max() + 3


# ------------------------------------------------------------------------------------------------ events
def test_event_tokens_count_position_and_normalised_inputs():
    phase = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0])
    k = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2])
    K = 3
    lay = LY.event_layout(phase, k, K)
    assert len(lay) == K - 1 and [e['p'] for e in lay] == [0.5, 1.5]
    assert lay[0]['pre'].tolist() == [0, 1] and lay[0]['post'].tolist() == [4, 5, 6] and lay[1]['post'].tolist() == [8]
    rng = np.random.default_rng(0)
    W = rng.normal(size=(9, 5)) * 3.0
    X = LY.event_inputs_np(W, lay)
    assert X.shape == (2, 15)
    for row in X:
        a, b, d = row[:5], row[5:10], row[10:]
        assert np.isclose(np.linalg.norm(a), 1) and np.isclose(np.linalg.norm(b), 1) and np.allclose(d, b - a)
    assert LY.event_layout(np.zeros(4, int), np.zeros(4, int), 1) == []


# ------------------------------------------------------------------------------------------------ entries
def test_entry_layout_and_padding_for_different_n_and_K():
    lay = LY.entry_layout([5, 8], [2, 0], n_sinks=4)
    assert lay['M'] == 12 and lay['M_b'].tolist() == [11, 12]
    et = lay['entry_type']
    assert et[0].tolist() == [0] * 4 + [1] * 5 + [2] * 2 + [-1]
    assert et[1].tolist() == [0] * 4 + [1] * 8
    assert lay['key_padding'][0].tolist() == [False] * 11 + [True] and not lay['key_padding'][1].any()
    assert lay['chunk_col'][0, 4:9].tolist() == list(range(5)) and lay['event_col'][0, 9:11].tolist() == [0, 1]


def test_type_mass():
    et = np.array([0, 0, 1, 1, 1, 2, -1])
    w = np.array([[.1, .1, .2, .2, .1, .3, 0.0], [.5, 0, 0, .5, 0, 0, 0]])
    m = LY.type_mass(w, et)
    assert np.allclose(m, [[.2, .5, .3], [.5, .5, 0]])


# ------------------------------------------------------------------------------------------ warm start key policy
def test_split_warm_start_keys_ignores_non_tensor_entries_and_reshapes_only_unet():
    """K10_P0_issue_warm_start.md: BPP stores `_extra_training_split_info` (a dict) in the policy state dict; it must
    pass through untouched, never shape-compared. Only `model.*` (U-Net) tensors may change shape."""
    from ksp10.warmstart import check_ksp10_keys, split_warm_start_keys

    class T:                                   # stand-in for a tensor (anything with a .shape)
        def __init__(self, *shape):
            self.shape = tuple(shape)

    state = {'_extra_training_split_info': {'demo_0': 1, 'demo_1': 2}, 'model.cond.weight': T(4, 20),
             'obs_encoder.dec.w': T(8, 8), 'obs_encoder.ksp9_pe.proj': T(2)}
    model = {'_extra_training_split_info': {'other': 0}, 'model.cond.weight': T(4, 22),
             'obs_encoder.dec.w': T(8, 8), 'obs_encoder.ksp10_tok.state_pool.latent': T(1, 8)}
    keep, reshaped = split_warm_start_keys(state, model)
    assert reshaped == ['model.cond.weight']
    assert '_extra_training_split_info' in keep and keep['_extra_training_split_info'] == state['_extra_training_split_info']
    assert 'model.cond.weight' not in keep and 'obs_encoder.dec.w' in keep
    # a reshaped tensor outside the U-Net is an error
    try:
        split_warm_start_keys({'obs_encoder.dec.w': T(8, 9)}, {'obs_encoder.dec.w': T(8, 8)})
    except ValueError as e:
        assert 'outside the U-Net' in str(e)
    else:
        raise AssertionError('reshape outside model.* must raise')
    # missing keys: new v10 modules and the fixed world head are allowed, anything else is not
    check_ksp10_keys(missing=['obs_encoder.ksp10_tok.state_pool.latent', 'obs_encoder.ksp9_world.R', 'model.cond.weight'],
                     unexpected=[], reshaped=reshaped, source_world_proj='fixed')
    try:
        check_ksp10_keys(missing=['obs_encoder.dec.w'], unexpected=[], reshaped=[], source_world_proj='fixed')
    except ValueError as e:
        assert 'lacks keys' in str(e)
    else:
        raise AssertionError('a missing non-v10 key must raise')
