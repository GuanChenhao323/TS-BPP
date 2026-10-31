"""v11 slow-path trace summaries and the Stage 0 -> v11 warm-start key rules (numpy / pure python)."""
import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import trace as T
from ksp11 import warmstart as W


def fake_rows(calls=3, B=2):
    kinds = np.array([KF.type_index(k) for k in ('first', 'grasp', 'transit_start', 'random', 'random', 'last')])
    C = len(kinds)
    rows = []
    for c in range(calls):
        rows.append(dict(ksp11_gates=np.array([0.01 * c, 0.02 * c], np.float32), ksp11_a=np.zeros(2, np.float32),
                         ksp11_g=np.full(C, 0.119, np.float32), ksp11_kind=kinds, ksp11_chunk=np.arange(C) * 2,
                         ksp11_budget=c == 0, ksp11_n_transit=2, ksp11_n_events=1,
                         ksp11_kappa=np.tile(np.linspace(0.1, 0.6, C), (B, 1)) + 0.01 * c,
                         ksp11_m=np.full((B, C, 2), 0.5) + 0.01 * c, ksp11_valid=np.ones((B, 5), bool),
                         ksp11_attn_kind=np.tile(np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.1, 0.3]), (B, 1))))
    return rows, kinds


def test_summarize_and_summary():
    rows, kinds = fake_rows()
    arr = T.summarize_trace11([0, 12, 24], rows, 1)
    assert arr['gates'].shape == (3, 2) and arr['kappa'].shape == (3, 6) and arr['m'].shape == (3, 6, 2)
    assert arr['kind'].tolist() == kinds.tolist() and arr['budget'].tolist() == [True]
    assert arr['attn_kind'].shape == (3, 7) and 'kappa_w' not in arr
    s = T.trace_summary11(arr, inserted=np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], bool))
    assert s['calls'] == 3 and s['n_candidates'] == 6 and s['n_transit'] == 2 and s['budget']
    assert s['count_by_kind']['random'] == 2 and s['g_by_kind']['grasp'] == pytest.approx(0.119, abs=1e-6)
    assert s['g_by_kind']['release'] is None and s['kappa_by_kind']['first'] == pytest.approx(0.11)
    assert s['attn_mass_by_kind']['random'] == pytest.approx(0.3) and s['gates_last'] == [0.02, 0.04]
    assert s['n_inserted_candidates'] == 1 and s['g_inserted'] == pytest.approx(0.119, abs=1e-6)  # chunk 2 = grasp
    assert T.trace_summary11({}) == dict(calls=0)
    empty = T.summarize_trace11([0], [{}], 0)
    assert set(empty) == {'t'} and len(empty['t']) == 0


def test_v11_1_trace_nan_outside_the_explicit_candidates():
    """corr frozen / learned_aux: kappa / m / m_hard / H are NaN for first / last; the summary skips them."""
    rows, kinds = fake_rows()
    off = np.isin(kinds, [KF.type_index('first'), KF.type_index('last')])
    for c, r in enumerate(rows):
        r['ksp11_kappa'] = r['ksp11_kappa'].copy()
        r['ksp11_kappa'][:, off] = np.nan
        r['ksp11_m'] = r['ksp11_m'].copy()
        r['ksp11_m'][:, off] = np.nan
        r['ksp11_m_hard'] = np.where(off[None, :, None], np.nan, 0.25 + 0.5 * (c == 2)) * np.ones((2, len(kinds), 2))
        r['ksp11_H'] = np.where(off[None], np.nan, 0.4 + 0.1 * c) * np.ones((2, len(kinds)))
    arr = T.summarize_trace11([0, 12, 24], rows, 0)
    assert arr['m_hard'].shape == (3, 6, 2) and arr['H'].shape == (3, 6) and np.isnan(arr['kappa'][:, off]).all()
    s = T.trace_summary11(arr, inserted=np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], bool))     # chunk 0 = first
    assert s['kappa_by_kind']['first'] is None and s['kappa_by_kind']['last'] is None
    assert s['kappa_by_kind']['grasp'] == pytest.approx(0.2 + 0.01)
    assert s['H_by_kind']['random'] == pytest.approx(0.5) and s['H_by_kind']['first'] is None
    assert s['m_mean'] == [pytest.approx(0.51), pytest.approx(0.51)] and np.isfinite(s['m_std_over_calls'])
    assert s['m_hard_change_frac'] == pytest.approx(0.5)                # the argmax moves at the 2nd of 2 steps
    assert s['kappa_inserted'] is None and s['g_inserted'] == pytest.approx(0.119, abs=1e-6)
    import json
    json.dumps(s, allow_nan=False)                                      # no NaN reaches the JSON summary


def test_train_log_rows():
    cols = T.train_log_rows([dict(ksp11_a_1=0.0, loss=1.0), dict(ksp11_a_1=0.1, ksp11_g_random=0.12)])
    assert cols == dict(ksp11_a_1=[0.0, 0.1], ksp11_g_random=[0.12])


def test_warm_start_key_rules():
    missing = ['obs_encoder.ksp10_world_mlp.fc1.weight', 'obs_encoder.ksp11_slow.a_1',
               'obs_encoder.ksp11_spatial.model.blocks.0.attn.qkv.weight', 'obs_encoder.ksp9_world.A']
    W.check_ksp11_keys(missing, [], ['model.down_modules.0.0.cond_encoder.1.weight'], 'fixed')
    assert W.new_key_counts(missing) == dict(ksp10=1, ksp11_slow=1, ksp11_spatial=1)
    with pytest.raises(ValueError, match='lacks'):
        W.check_ksp11_keys(missing + ['obs_encoder.prompt_with_obs_decoder.layers.0.linear1.weight'], [], [], 'fixed')
    with pytest.raises(ValueError, match='lacks'):
        W.check_ksp11_keys(['obs_encoder.ksp9_world.A'], [], [], 'learned_v90')
    with pytest.raises(ValueError, match='unexpected'):
        W.check_ksp11_keys([], ['obs_encoder.ksp9_pe.weight'], [], 'fixed')
    state = dict(a=np.zeros((2, 3)), b=np.zeros(4), c={'x': 1})
    model = {'a': np.zeros((2, 5)), 'b': np.zeros(4), 'c': {'x': 1}}
    with pytest.raises(ValueError, match='outside the U-Net'):
        W.split_warm_start_keys(state, model)
    st, rs = W.split_warm_start_keys({'model.a': np.zeros((2, 3)), 'b': np.zeros(4)},
                                     {'model.a': np.zeros((2, 5)), 'b': np.zeros(4)})
    assert rs == ['model.a'] and set(st) == {'b'}


def test_warm_start_accepts_the_v12_servo_keys():
    """v12 servo_residual on (brief M6): W lives at obs_encoder.ksp11_slow.servo.W.* - new keys the Stage 0 warm start
    accepts as missing (counted under ksp11_slow); a servo outside the slow pathway (e.g. a renamed U-Net) would not be."""
    servo = ['obs_encoder.ksp11_slow.servo.W.weight', 'obs_encoder.ksp11_slow.servo.W.bias']
    W.check_ksp11_keys(servo, [], [], 'fixed')
    assert W.new_key_counts(servo)['ksp11_slow'] == 2
    with pytest.raises(ValueError, match='lacks'):
        W.check_ksp11_keys(['model.servo.W.weight'], [], [], 'fixed')


def test_warm_start_accepts_the_v13_servo13_keys():
    """v13 servo_version v13 (brief M7): the servo head lives at obs_encoder.ksp11_slow.servo13.{fc1, fc2}.* - new keys
    the Stage 0 warm start accepts as missing (counted under ksp11_slow)."""
    keys = [f'obs_encoder.ksp11_slow.servo13.{n}.{p}' for n in ('fc1', 'fc2') for p in ('weight', 'bias')]
    W.check_ksp11_keys(keys, [], [], 'fixed')
    assert W.new_key_counts(keys)['ksp11_slow'] == 4


def test_warm_start_accepts_the_v14_servo14_keys():
    """v14 servo_version v14 (brief M10): the gain head lives at obs_encoder.ksp11_slow.servo14.{fc1, fc2}.* + theta - new
    keys the Stage 0 warm start accepts as missing (counted under ksp11_slow); the same keys outside the slow pathway
    would not be."""
    keys = [f'obs_encoder.ksp11_slow.servo14.{n}' for n in ('fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias', 'theta')]
    W.check_ksp11_keys(keys, [], [], 'fixed')
    assert W.new_key_counts(keys)['ksp11_slow'] == 5
    with pytest.raises(ValueError):
        W.check_ksp11_keys(['model.servo14.theta'], [], [], 'fixed')


def test_warm_start_accepts_the_v15_where_keys():
    """v15 where_cond on (brief M13): the projection lives at obs_encoder.ksp11_slow.where.{weight, bias} - new keys the
    Stage 0 warm start accepts as missing (counted under ksp11_slow), with or without the servo14.* of servo_shift on;
    the same keys outside the slow pathway would not be."""
    where = ['obs_encoder.ksp11_slow.where.weight', 'obs_encoder.ksp11_slow.where.bias']
    servo14 = [f'obs_encoder.ksp11_slow.servo14.{n}' for n in ('fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias',
                                                                'theta')]
    for keys, n in ((where, 2), (where + servo14, 7)):
        W.check_ksp11_keys(keys, [], ['model.down_modules.0.0.cond_encoder.1.weight'], 'fixed')
        assert W.new_key_counts(keys)['ksp11_slow'] == n
    with pytest.raises(ValueError, match='lacks'):
        W.check_ksp11_keys(['obs_encoder.where.weight'], [], [], 'fixed')
