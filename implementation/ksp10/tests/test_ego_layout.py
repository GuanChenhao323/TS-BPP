"""KSP v10.1 ego_world pure parts (numpy only): arc_fraction, plateau chunk sets, the ego_world coordinate and event
positions, coord_max, the coord_scheme / ego_* config switches (default 'world' leaves every shipped config unchanged),
and the pure numpy metric helpers of tools/ksp10/k10_eta_check.py on synthetic data."""
import importlib.util
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

from ksp10 import config as C
from ksp10 import layout as LY

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / 'implementation' / 'ksp10' / 'configs'
PRE_V101 = 'a842101'          # last commit before v10.1 (spec §15 + brief), for the unchanged-behaviour checks
NEW_KEYS = dict(coord_scheme='world', ego_metric='task_weighted', ego_key='eye_in_hand_rgb', ego_simplify_rel=0.0)


# ------------------------------------------------------------------------------------------------ arc_fraction
def test_arc_fraction_linear_path_is_linspace():
    X = np.linspace(0, 1, 6)[:, None] * np.array([[3.0, -1.0, 2.0]])
    assert np.allclose(LY.arc_fraction(X), np.linspace(0, 1, 6))


def test_arc_fraction_duplicated_vertices_keep_the_originals():
    g = np.random.default_rng(0)
    X = np.cumsum(g.normal(size=(7, 5)), 0)
    eta = LY.arc_fraction(X)
    dup = [0, 1, 1, 1, 2, 3, 4, 4, 5, 6, 6]           # pauses = repeated vertices (zero-length steps)
    eta_d = LY.arc_fraction(X[dup])
    first = [dup.index(i) for i in range(7)]
    assert np.allclose(eta_d[first], eta)
    assert np.allclose(eta_d, eta[dup])                # a repeated vertex shares the eta of its original


def test_arc_fraction_resampled_straight_path_is_equal_at_shared_frames():
    a, b = np.array([1.0, 2.0, -1.0]), np.array([4.0, -2.0, 3.0])
    t = np.linspace(0, 1, 5)
    t2 = np.linspace(0, 1, 9)                          # 2x resampling: every other vertex is an original one
    X, X2 = a + t[:, None] * (b - a), a + t2[:, None] * (b - a)
    assert np.allclose(LY.arc_fraction(X2)[::2], LY.arc_fraction(X))


def test_arc_fraction_degenerate_cases():
    assert LY.arc_fraction(np.ones((1, 4))).tolist() == [0.0]
    assert LY.arc_fraction(np.zeros((0, 4))).shape == (0,)
    assert np.array_equal(LY.arc_fraction(np.ones((5, 3))), np.zeros(5))
    e = LY.arc_fraction(np.random.default_rng(1).normal(size=(6, 2)))
    assert e[0] == 0.0 and e[-1] == 1.0 and np.all(np.diff(e) >= 0)


# ------------------------------------------------------------------------------------------------ coordinates
PHASE = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 0])
KK = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
RHO = np.array([0, 0, 0, 0.4, 0.8, 0, 0, 0.5, 0, 0])
ETA = np.array([0, 0.5, 1.0, 0, 0, 0, 1.0, 0, 0, 1.0])


def test_plateau_chunk_sets():
    sets = LY.plateau_chunk_sets(PHASE, KK, 3)
    assert [s.tolist() for s in sets] == [[0, 1, 2], [5, 6], [8, 9]]
    assert LY.plateau_chunk_sets(PHASE, KK, 4)[3].tolist() == []


def test_ego_world_coords_and_continuity():
    p = LY.ego_world_coords(PHASE, KK, RHO, ETA)
    assert np.allclose(p, [0, 0.5, 1.0, 1.4, 1.8, 2.0, 3.0, 3.5, 4.0, 5.0])
    # plateau end (eta = 1) = transit start (2k + 1); transit end (rho = 1) = next plateau start (2k + 2)
    assert LY.ego_world_coords([0], [1], [0.0], [1.0])[0] == LY.ego_world_coords([1], [1], [0.0], [0.0])[0] == 3.0
    assert LY.ego_world_coords([1], [1], [1.0], [0.0])[0] == LY.ego_world_coords([0], [2], [0.0], [0.0])[0] == 4.0
    K = 3
    assert p.min() >= 0.0 and p.max() <= LY.coord_max(K, 'ego_world')
    assert np.all(np.diff(p) >= 0)                     # monotone along a demo whose eta / rho are monotone


def test_ego_world_event_p():
    assert np.allclose(LY.ego_world_event_p(4), [1.5, 3.5, 5.5])
    assert len(LY.ego_world_event_p(4)) == 3
    assert LY.ego_world_event_p(1).shape == (0,) and LY.ego_world_event_p(0).shape == (0,)
    # the event sits between the transit k-1 -> k (2k - 1 + rho) and plateau k (2k + eta)
    lay = LY.event_layout(PHASE, KK, 3)
    assert [e['k'] for e in lay] == [1, 2] and np.allclose(LY.ego_world_event_p(3), [2 * e['k'] - 0.5 for e in lay])


def test_coord_max():
    assert LY.coord_max(3, 'world') == 2.0 and LY.coord_max(3, 'ego_world') == 5.0
    assert LY.coord_max(1, 'world') == 0.0 and LY.coord_max(1, 'ego_world') == 1.0
    with pytest.raises(ValueError):
        LY.coord_max(3, 'time')


# ------------------------------------------------------------------------------------------------ config
def test_ego_world_config_resolves_and_needs_the_world_branch():
    c = C.resolve(dict(coord_scheme='ego_world'))
    assert c['coord_scheme'] == 'ego_world' and c['ego_metric'] == 'task_weighted' and c['ego_key'] == 'eye_in_hand_rgb'
    assert C.resolve(dict(coord_scheme='ego_world', ego_metric='pooled'))['ego_metric'] == 'pooled'
    for bad in (dict(coord_scheme='ego'), dict(ego_metric='cls'),
                dict(C.BPP_SWITCHES10, coord_scheme='ego_world'),             # no world branch
                dict(coord_scheme='ego_world', ego_key='agentview_rgb')):      # ego_key == world_key
        with pytest.raises(ValueError):
            C.resolve(bad)
    assert C.BPP_SWITCHES10['coord_scheme'] == 'world'
    assert C.is_bpp_equivalent(C.resolve(dict(C.BPP_SWITCHES10)))
    assert not C.is_bpp_equivalent(C.resolve(dict(coord_scheme='ego_world')))
    assert {'coord_scheme', 'ego_metric', 'ego_key'} <= set(C.switches(C.resolve()))
    # ego only changes p where p is already used: the branch / localisation predicates do not read it
    for sw in (dict(), dict(rope='off', prompt_pe='absolute', query_world_token='off', query_coord_token='off')):
        a, b = C.resolve(sw), C.resolve(dict(sw, coord_scheme='ego_world'))
        assert C.world_branch_needed(a) == C.world_branch_needed(b)
        assert C.query_localisation_needed(a) == C.query_localisation_needed(b)


def _pre_v101_config():
    try:
        src = subprocess.run(['git', 'show', f'{PRE_V101}:implementation/ksp10/config.py'], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f'pre-v10.1 config not available from git: {exc}')
    mod = types.ModuleType('ksp10_config_pre_v101')
    exec(compile(src, f'{PRE_V101}:config.py', 'exec'), mod.__dict__)
    return mod


def test_default_world_leaves_every_existing_config_unchanged():
    yaml = pytest.importorskip('yaml')
    old = _pre_v101_config()
    names = sorted(p.stem for p in CONFIGS.glob('*.yaml') if not p.stem.startswith('ksp10_E_'))
    assert 'ksp10_bpp_regression' in names and 'ksp10_L3_full' in names
    for n in names + [None]:
        enc = {} if n is None else yaml.safe_load((CONFIGS / f'{n}.yaml').read_text())['encoder']
        new, ref = C.resolve(enc), old.resolve(enc)
        assert {k: new[k] for k in NEW_KEYS} == NEW_KEYS, n
        assert {k: v for k, v in new.items() if k not in NEW_KEYS} == ref, n
        assert C.ksp9_view(new) == old.ksp9_view(ref), n
        assert C.is_bpp_equivalent(new) == old.is_bpp_equivalent(ref), n
        assert C.world_branch_needed(new) == old.world_branch_needed(ref), n
    assert set(C.V10_SWITCHES) - set(old.V10_SWITCHES) == set(NEW_KEYS)


# ------------------------------------------------------------------------------------------------ k10_eta_check helpers
def _tool():
    spec = importlib.util.spec_from_file_location('k10_eta_check_test', ROOT / 'tools' / 'ksp10' / 'k10_eta_check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eta_check_spearman_and_plateau_spearman():
    T = _tool()
    assert T.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert T.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(T.spearman([1, 1, 1], [1, 2, 3]))
    assert np.allclose(T.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    sc = pytest.importorskip('scipy.stats')
    g = np.random.default_rng(0)
    x, y = g.normal(size=20), g.normal(size=20)
    y[3] = y[5]
    assert T.spearman(x, y) == pytest.approx(sc.spearmanr(x, y)[0])
    phase = np.array([0] * 5 + [1] * 2 + [0] * 3 + [1] + [0] * 6)
    k = np.array([0] * 7 + [1] * 4 + [2] * 6)
    eta = np.zeros(len(phase))
    eta[:5] = np.linspace(0, 1, 5)
    eta[7:10] = [0, 0.5, 1]                            # 3 chunks: below the 4-chunk minimum
    eta[11:] = [0, 0.2, 0.2, 0.6, 0.5, 1.0]            # a pause tie and one inversion
    s = T.plateau_spearman(eta, phase, k, 3)
    assert len(s) == 2 and s[0] == pytest.approx(1.0) and 0.8 < s[1] < 1.0


def _state(frames, eta, phase, k, K):
    return dict(frames=np.asarray(frames), eta=np.asarray(eta, float), phase=np.asarray(phase), k=np.asarray(k), K=K)


def test_eta_check_matched_shift_pause_and_speed():
    T = _tool()
    # original: plateau 0 = chunks at frames 0, 20, 40, 60 (eta linear in frame), transit at 80, plateau 1 at 100, 120
    orig = _state([0, 20, 40, 60, 80, 100, 120], [0, 1 / 3, 2 / 3, 1, 0, 0, 1], [0, 0, 0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0, 1, 1], 2)
    assert T.eta_at_frame(orig, 0, 30) == pytest.approx(0.5) and np.isnan(T.eta_at_frame(orig, 0, 70))
    # pause: a repeated frame (inserted chunk) and shifted frames afterwards; same eta at the same source frame
    aug = _state([0, 20, 20, 30, 50, 60, 80, 100, 120], [0, 1 / 3, 1 / 3, 0.5, 5 / 6, 1, 0, 0, 1],
                 [0, 0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1], 2)
    keep = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1], bool)
    d, sk, e = T.matched_eta_shift(orig, aug, keep)
    assert len(d) == 7 and sk == 0 and d.max() < 1e-9
    # edge distance: plateau 0 of aug = chunks 0..5 (kept 0, 1, 3, 4, 5) -> edge 0 for chunks 0 and 5; plateau 1 = 7, 8
    assert e.tolist() == [0, 1, 2, 1, 0, 0, 0]
    aug2 = dict(aug, eta=aug['eta'] + np.array([0, 0, 0, 0.04, 0, 0, 0, 0, 0]))
    d, _, e = T.matched_eta_shift(orig, aug2, keep)
    assert d.max() == pytest.approx(0.04)
    ps = T.pair_stats(d, e, 0.05)
    assert ps['n_pairs'] == 7 and ps['interior_n'] == 3 and ps['edge_n'] == 4
    assert ps['interior_p90'] == pytest.approx(0.04 * 0.8, abs=1e-9) or ps['interior_p90'] <= 0.04 + 1e-9
    assert ps['edge_p90'] < 1e-9 and ps['all_frac_le'] == 1.0
    # K disagrees -> every plateau chunk skipped
    d, sk, e = T.matched_eta_shift(orig, dict(aug, K=3), keep)
    assert len(d) == 0 and sk == 7 and len(e) == 0
    # a frame outside the plateau's range is skipped, not compared
    d, sk, e = T.matched_eta_shift(orig, _state([0, 70], [0, 1], [0, 0], [0, 0], 2))
    assert len(d) == 1 and sk == 1
    s = T.summarize_max([0.01, 0.2, 0.03, float('nan')], 0.05)
    assert s['n_demos'] == 3 and s['median'] == pytest.approx(0.03) and s['frac_le'] == pytest.approx(2 / 3)
    empty = T.pair_stats([], [], 0.05)
    assert empty['n_pairs'] == 0 and empty['interior_p90'] is None


def test_eta_check_cross_demo_criteria_and_report(tmp_path):
    T = _tool()
    c = T.cross_demo_stats([0.1, 0.5, 0.9, 0.2], [0.0, 0.5, 0.5, 0.2])
    assert c['n_rows'] == 4 and c['frac_within'] == pytest.approx(0.75) and c['median_abs'] == pytest.approx(0.05)
    stats = dict(checkpoint='x', config='ksp10_E_full', ego_metric='task_weighted', n_demos=10,
                 spearman_eta_time={'n_plateaus': 30, 'median': 0.95, 'frac_spearman_ge_0.9': 0.8},
                 pause_eta_shift=dict(median=0.02, frac_le=0.9, n_demos=10, K_mismatch_demos=1,
                                      pairs=dict(interior_p90=0.03, interior_median=0.01, interior_n=20, edge_p90=0.2,
                                                 edge_median=0.1, edge_n=10)),
                 speed_eta_shift={'speed_0.5': dict(median=0.05, frac_le=1.0, median_pairs=0.01, K_mismatch_demos=0,
                                                    pairs=dict(interior_p90=0.05, interior_median=0.02, edge_p90=0.3)),
                                  'speed_2': dict(median=0.08, frac_le=0.9, median_pairs=0.02, K_mismatch_demos=2,
                                                  pairs=dict(interior_p90=0.09, interior_median=0.0, edge_p90=0.2))},
                 cross_demo=dict(metric='task_weighted', pairs=8, skipped=2, main=dict(frac_within=0.85, median_abs=0.1),
                                 pooled=dict(frac_within=0.7, median_abs=0.2)))
    crit = T.write_report(tmp_path, stats)
    assert [ok for _, ok, _ in crit] == [True, True, True, True]
    md = (tmp_path / 'eta_check.md').read_text()
    assert 'G-a(eta): PASS' in md and md.count('PASS') >= 5
    import json
    rec = json.loads((tmp_path / 'eta_check.json').read_text())
    assert rec['gate_pass'] is True and rec['all_pass'] is True
    assert set(rec['criteria']) == {'a_spearman_eta_time', 'b_pause_eta_shift', 'c_speed_eta_shift', 'd_cross_demo'}
    bad = dict(stats, cross_demo=dict(stats['cross_demo'], main=dict(frac_within=0.6, median_abs=0.3)),
               speed_eta_shift={'speed_0.5': dict(median=0.05, pairs=dict(interior_p90=0.05)),
                                'speed_2': dict(median=0.2, pairs=dict(interior_p90=0.2))})
    crit = T.criteria(bad)
    assert [ok for _, ok, _ in crit] == [True, True, False, False]
    md = T.report_md(bad, crit)
    assert 'G-a(eta): FAIL' in md and 'c_speed_eta_shift' in md.split('G-a(eta)')[-1]
    # (d) passes but (b) / (c) fail -> the gate passes with notes naming the failing items (the 2026-10-17 run)
    notes = dict(stats, speed_eta_shift=bad['speed_eta_shift'],
                 pause_eta_shift=dict(stats['pause_eta_shift'], pairs=dict(interior_p90=0.12)))
    crit = T.criteria(notes)
    assert [ok for _, ok, _ in crit] == [True, False, False, True]
    md = T.report_md(notes, crit)
    assert 'PASS WITH NOTES' in md and 'b_pause_eta_shift, c_speed_eta_shift' in md
    assert T.criteria({})[0][1] is None


# ------------------------------------------------------------------------------------------------ eps-simplified eta
def _rough_path(n, seed=0, amp=0.3):
    """A straight path of n vertices with zero-mean roughness of amplitude amp per vertex (sub-chunk feature noise)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, n)
    return np.stack([t, np.zeros(n)], 1) + rng.normal(0.0, amp, (n, 2))


def test_simplify_vertices_and_arc_fraction_eps():
    X = np.stack([np.linspace(0, 1, 6), np.zeros(6)], 1)                     # straight: every interior vertex on the chord
    assert LY.simplify_vertices(X, 0.0).tolist() == list(range(6))
    assert LY.simplify_vertices(X, 0.01).tolist() == [0, 5]
    assert np.allclose(LY.arc_fraction(X, 0.0), LY.arc_fraction(X))         # eps = 0 is the exact function
    assert np.allclose(LY.arc_fraction(X, 0.01), np.linspace(0, 1, 6))      # dropped vertices: projection on the chord
    D = X[[0, 1, 1, 1, 2, 3, 4, 5]]                                          # pause duplicates share one value
    d = LY.arc_fraction(D, 0.01)
    assert d[1] == d[2] == d[3] == pytest.approx(0.2) and d[-1] == 1.0 and d[0] == 0.0
    Z = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)                   # a real corner is kept
    assert LY.simplify_vertices(Z, 0.1).tolist() == [0, 1, 2, 3]
    assert LY.simplify_vertices(X[:2], 10.0).tolist() == [0, 1]              # m <= 2: both kept
    assert LY.arc_fraction(np.zeros((4, 2)), 0.5).tolist() == [0.0] * 4     # zero total -> zeros


def test_eps_simplified_length_is_sampling_invariant_on_a_rough_path():
    coarse = np.stack([np.linspace(0, 10, 11), np.zeros(11)], 1)           # 11 vertices on a straight path, 1.0 apart
    fine = np.repeat(coarse, 2, axis=0)[:-1].copy()                          # 21 vertices along the same path ...
    fine[1::2] = 0.5 * (coarse[:-1] + coarse[1:]) + np.random.default_rng(2).normal(0.0, 0.4, (10, 2))  # ... + roughness

    def length(V, eps):
        K = V[LY.simplify_vertices(V, eps)]
        return float(np.linalg.norm(K[1:] - K[:-1], axis=-1).sum())
    assert length(fine, 0.0) / length(coarse, 0.0) > 1.15                   # the raw length grows with the density
    eps = 1.0                                                                # above the roughness, below the extent
    assert abs(length(fine, eps) / length(coarse, eps) - 1.0) < 0.1          # the simplified length is invariant
    e_c0, e_f0 = LY.arc_fraction(coarse, 0.0), LY.arc_fraction(fine, 0.0)[::2]
    e_c1, e_f1 = LY.arc_fraction(coarse, eps), LY.arc_fraction(fine, eps)[::2]
    assert np.abs(e_f1 - e_c1).max() < 0.5 * np.abs(e_f0 - e_c0).max()      # eta at shared vertices moves far less


def test_ego_simplify_rel_config_switch():
    from ksp10 import config as C
    base = C.resolve(dict(coord_scheme='ego_world'))
    assert base['ego_simplify_rel'] == 0.0
    assert C.resolve(dict(coord_scheme='ego_world', ego_simplify_rel=0.25))['ego_simplify_rel'] == 0.25
    with pytest.raises(ValueError):
        C.resolve(dict(coord_scheme='ego_world', ego_simplify_rel=-0.1))


def test_eta_check_sweep_table():
    T = _tool()
    st = dict(pause_eta_shift=dict(pairs=dict(interior_p90=0.03, interior_median=0.01)),
              speed_eta_shift={'speed_0.5': dict(pairs=dict(interior_p90=0.08, interior_median=0.02)),
                               'speed_2': dict(pairs=dict(interior_p90=0.09, interior_median=0.03))},
              cross_demo=dict(main=dict(frac_within=0.88, median_abs=0.08)))
    crit = [('a', True, ''), ('b_pause_eta_shift', True, ''), ('c_speed_eta_shift', True, ''), ('d_cross_demo', True, '')]
    md = T.sweep_md([(0.0, st, [(n, False, '') if n != 'd_cross_demo' else (n, True, '') for n, _, _ in crit]),
                     (0.2, st, crit)])
    assert '| 0 |' in md and '| 0.2 |' in md and 'PASS WITH NOTES' in md and md.count('| PASS |') == 1
