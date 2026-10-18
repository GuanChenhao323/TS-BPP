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
