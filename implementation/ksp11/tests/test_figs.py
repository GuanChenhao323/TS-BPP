"""Paper figure generators (brief M9; tools/ksp11/figs/paper_figs.py), CPU: the reference dict against
K11_RESULTS_TABLE.md (a literal check), cell / split parsing, the results figures on synthetic dicts (expected numbers of
lines / bands / bars, missing cells skipped or blank) and on the repo's real JSONs, the method panels (a) / (d) on a
synthetic trial npz + json with the documented trace keys (attn_*, ksp10_* / ksp9_*, ksp11_*, the optional v13 servo keys),
an eval_heat.py-format heat_calls.npz and a pinhole camera, the data-generation figure, the geometry against ksp11.spatial,
and the CLI. Rendering tests skip without matplotlib; the HDF5 reader test skips without h5py.
Run: PYTHONPATH=/usr/local/lib/python3.13/dist-packages:/usr/lib/python3/dist-packages /root/.local/bin/pytest
     implementation/ksp11/tests/test_figs.py -q -p no:cacheprovider"""
import importlib.util
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
FIGS = REPO / 'tools' / 'ksp11' / 'figs' / 'paper_figs.py'
DATA = REPO / 'docs' / 'collaboration' / 'results' / 'data'


def _load():
    spec = importlib.util.spec_from_file_location('ksp11_paper_figs_test', FIGS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PF = _load()


@pytest.fixture
def mpl():
    return pytest.importorskip('matplotlib')


def _gids(fig, prefix, kind='lines'):
    out = []
    for ax in fig.axes + [ch for a in fig.axes for ch in getattr(a, 'child_axes', [])]:   # + inset axes
        arts = {'lines': ax.get_lines(), 'patches': ax.patches, 'collections': ax.collections, 'images': ax.images}[kind]
        out += [a for a in arts if (a.get_gid() or '').startswith(prefix)]
    return out


def _png_size(path):
    with open(path, 'rb') as f:
        head = f.read(24)
    assert head[:8] == b'\x89PNG\r\n\x1a\n'
    return struct.unpack('>II', head[16:24])


def _check_files(res, stem, widths=('1col', '2col')):
    want = [f'{stem}_{w}.{e}' for w in widths for e in ('pdf', 'png')]
    assert sorted(res['files']) == sorted(want)
    for p in want:
        assert Path(p).stat().st_size > 1000
        if p.endswith('.pdf'):
            assert Path(p).read_bytes()[:5] == b'%PDF-'
        else:
            w, h = _png_size(p)
            inches = 3.25 if '_1col' in p else 6.875
            assert abs(w - inches * 300) <= 2 and h > 100


# ================================================================================================ reference dict
def test_reference_dict_is_the_results_table_literally():
    assert PF.REF_NOAUG_7EP == {'bpp': {0: 81.8, 3: 69.0, 5: 44.0, 8: 11.2},
                                'm0': {0: 79.4, 3: 63.4, 5: 41.6, 8: 11.2},
                                'l2': {0: 81.6, 3: 63.6, 5: 36.4, 8: 9.0}}
    md = (REPO / 'docs' / 'collaboration' / 'results' / 'K11_RESULTS_TABLE.md').read_text()
    rows = {}
    for line in md.splitlines():
        cols = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cols) >= 12 and cols[1] == '7 ep':
            rows[cols[0]] = cols
    names = {'bpp': 'BPP R1@256', 'm0': 'M0_tempo', 'l2': 'L2 (v10)'}
    num = r'(\d+(?:\.\d+)?)'
    m8 = re.search(rf'Relocation 8 cm \(7 ep, D2c\): BPP {num}, M0 {num}, L2 {num}', md)
    assert m8 is not None
    eight = dict(zip(('bpp', 'm0', 'l2'), (float(x) for x in m8.groups())))
    for key, row_name in names.items():
        cols = rows[row_name]                     # model | train | clean | ... | reloc 3 cm | reloc 5 cm | report
        table = {0: float(cols[2]), 3: float(cols[10]), 5: float(cols[11]), 8: eight[key]}
        assert PF.REF_NOAUG_7EP[key] == table, key
    assert 'K11_RESULTS_TABLE.md' in PF.REF_SOURCE


# ================================================================================================ parsing / styles
def test_cell_parsing_aliases_and_missing_cells():
    assert PF.reloc_cm('reloc_0.05') == (5.0, False)
    assert PF.reloc_cm('reloc_0.10_rel') == (10.0, True)
    assert PF.reloc_cm('reloc_0.1') == (10.0, False)
    assert PF.reloc_cm('clean') is None and PF.reloc_cm('P2') is None
    cells = {'r/clean': dict(n=500, mean=80.0, lo=77.0, hi=83.0), 'r/reloc_0.03': dict(n=500, mean=70.0, lo=66.0, hi=74.0),
             'r/reloc_0.05': dict(n=500, mean=float('nan'), lo=None, hi=None),      # still running -> missing
             'r/p2_0.08': dict(n=500, mean=33.0, lo=30.0, hi=36.0), 'q/clean': dict(n=500, mean=60.0)}
    assert PF.cell_stats(cells, 'r', 'P2') == (33.0, 30.0, 36.0, 500)               # the alias
    assert PF.cell_stats(cells, 'r', 'reloc_0.05') is None
    assert PF.cell_stats(cells, 'q', 'clean') == (60.0, None, None, 500)
    assert PF.reloc_series(cells, 'r', False) == [(0.0, 80.0, 77.0, 83.0), (3.0, 70.0, 66.0, 74.0)]
    assert PF.reloc_series(cells, 'r', True) == []                                  # no relational cell: no clean
    assert PF.reloc_series(cells, 'q', False) == []
    assert PF.runs_of(cells) == ['r', 'q']


def test_wilson_interval():
    lo, hi = PF.wilson(50.0, 100)
    assert abs(lo - 40.38) < 0.01 and abs(hi - 59.62) < 0.01
    lo, hi = PF.wilson(0.0, 10)
    assert abs(lo) < 1e-9 and 0 < hi < 35
    assert all(math.isnan(x) for x in PF.wilson(10.0, 0))


def test_style_inference_and_resolution():
    sk = PF.style_key
    assert sk('k11G_l2_aug7') == 'ours' and sk('k11G_l2_aug7_w1') == 'ours_w1'
    assert sk('k11G_bpp_aug7') == 'bpp_aug' and sk('k11G_m0_aug7') == 'm0_aug'
    assert sk('k9_bppr1_256_chain') == 'bpp' and sk('k9_m0tempo_chain') == 'm0' and sk('k10_chain') == 'l2'
    assert sk('k11k_F13_v13') == 'v13' and sk('something_else') is None
    assert sk('k11G_l2_aug7/reloc_0.05') == 'ours'
    st = PF.resolve_styles(['k11G_l2_aug7', 'k11G_l2_aug7_plate', 'mystery'], labels={'mystery': 'X'})
    assert st['k11G_l2_aug7']['color'] == PF.PALETTE['ours']
    assert st['k11G_l2_aug7_plate']['color'] != PF.PALETTE['ours']            # same family: its own colour + run name
    assert 'k11G_l2_aug7_plate' in st['k11G_l2_aug7_plate']['label']
    assert st['mystery']['label'] == 'X' and st['mystery']['key'] is None
    with pytest.raises(ValueError):
        PF.resolve_styles(['a'], styles={'a': 'nope'})
    assert PF.order_runs(['k11G_l2_aug7', 'k11G_bpp_aug7', 'zz', 'k11G_m0_aug7']) == \
        ['k11G_bpp_aug7', 'k11G_m0_aug7', 'k11G_l2_aug7', 'zz']
    # colours: one per family, the brief's assignment
    assert PF.MODEL_STYLES['bpp_aug']['color'] == PF.PALETTE['bpp'] == '#8C8C8C'
    assert PF.MODEL_STYLES['m0_aug']['color'] == PF.PALETTE['m0'] == '#E69F00'
    assert PF.MODEL_STYLES['l2']['color'] == PF.PALETTE['l2'] and PF.MODEL_STYLES['v13']['color'] == PF.PALETTE['v13']


# ================================================================================================ results figures
def _cell(mean, half=3.0):
    return dict(n=500, mean=mean, lo=mean - half, hi=mean + half)


def synthetic_cells():
    c = {}
    for cell, v in (('clean', 85), ('reloc_0.03', 73), ('reloc_0.05', 53), ('reloc_0.08', 29), ('reloc_0.03_rel', 79),
                    ('reloc_0.05_rel', 62), ('pause_long', 84), ('speed_0.5', 85), ('mixed', 84), ('retry', 88),
                    ('P2', 40)):
        c[f'run_l2_aug/{cell}'] = _cell(v)
    for cell, v in (('clean', 78), ('reloc_0.03', 66), ('reloc_0.08', 23), ('pause_long', 67), ('mixed', 74),
                    ('P2', 32)):                  # no reloc_0.05, no relational cell, no speed_0.5 / retry
        c[f'run_bpp_aug/{cell}'] = _cell(v)
    for cell, v in (('clean', 80), ('reloc_0.05', 55), ('reloc_0.08', 35), ('reloc_0.10', 25), ('reloc_0.10_rel', 30),
                    ('reloc_0.05_rel', 60)):      # v13 screen-like: 10 cm, no tempo cells
        c[f'run_v13/{cell}'] = _cell(v)
    return c


def test_reloc_lines_bands_refs_and_skips(tmp_path, mpl):
    res = PF.fig_reloc(synthetic_cells(), tmp_path / 'reloc', keep=True)
    _check_files(res, str(tmp_path / 'reloc'))
    for wd in ('single', 'double'):
        c = res['counts'][wd]
        assert c['ticks'] == [0.0, 3.0, 5.0, 8.0, 10.0]
        ind, rel = c['independent'], c['relational']
        assert (ind['lines'], ind['bands'], ind['refs']) == (3, 3, 3)
        assert (rel['lines'], rel['bands'], rel['refs']) == (2, 2, 0)
        assert rel['skipped'] == ['run_bpp_aug']
        assert ind['points']['run_bpp_aug'] == [0.0, 3.0, 8.0]                       # the missing 5 cm point skipped
        assert ind['points']['run_v13'] == [0.0, 5.0, 8.0, 10.0]
        assert rel['points']['run_v13'] == [0.0, 5.0, 10.0]
        fig = res['figs'][wd]
        ax_ind, ax_rel = fig.axes[0], fig.axes[1]
        assert len(_gids(fig, 'model:')) == 5 and len(_gids(fig, 'ref:')) == 3
        assert len([a for a in ax_ind.get_lines() if (a.get_gid() or '').startswith('ref:')]) == 3
        assert not [a for a in ax_rel.get_lines() if (a.get_gid() or '').startswith('ref:')]
        assert len(_gids(fig, 'band:', 'collections')) == 5
        line = next(a for a in ax_ind.get_lines() if a.get_gid() == 'model:run_bpp_aug')
        assert list(line.get_xdata()) == [0.0, 3.0, 8.0] and list(line.get_ydata()) == [78.0, 66.0, 23.0]
        ref = next(a for a in ax_ind.get_lines() if a.get_gid() == 'ref:l2')
        assert list(ref.get_ydata()) == [81.6, 63.6, 36.4, 9.0] and ref.get_linestyle() != '-'
        texts = [t.get_text() for a in fig.axes for leg in ([a.get_legend()] if a.get_legend() else []) for t in leg.get_texts()]
        assert 'L2-aug (ours)' in texts and 'L2 (no aug)' in texts and 'v13' in texts
    order = [a.get_gid() for a in res['figs']['single'].axes[0].get_lines() if (a.get_gid() or '').startswith('model:')]
    assert order == ['model:run_bpp_aug', 'model:run_l2_aug', 'model:run_v13']              # baselines first


def test_reloc_run_selection_and_no_refs(tmp_path, mpl):
    res = PF.fig_reloc(synthetic_cells(), None, runs=['run_v13', 'not_a_run'], show_refs=False, widths='single',
                       keep=True)
    c = res['counts']['single']
    assert res['files'] == [] and c['skipped_runs'] == ['not_a_run']
    assert c['independent']['lines'] == 1 and c['independent']['refs'] == 0
    with pytest.raises(ValueError):
        PF.fig_reloc({'a/clean': _cell(50)}, None)


def synthetic_split():
    def dirs(t, s, a, n=(100, 300, 100)):
        return dict(toward=dict(n=n[0], success=t), sideways=dict(n=n[1], success=s), away=dict(n=n[2], success=a),
                    all=dict(n=sum(n), success=(t + s + a) / 3))
    d = {'run_l2_aug/reloc_0.05': {k: v for k, v in dirs(57, 53, 49).items() if k != 'away'},   # 'away' missing
         'run_l2_aug/reloc_0.08': dirs(38, 28, 23), 'run_bpp_aug/reloc_0.05': dirs(59, 52, 50),
         'run_l2_aug/reloc_0.05_rel': dirs(64, 62, 60), 'run_bpp_aug/reloc_0.03': dirs(65, 64, 70)}
    return dict(direction=d, per_task={})


def test_direction_bars_missing_cells_and_ci(tmp_path, mpl):
    res = PF.fig_direction(synthetic_split(), tmp_path / 'dir', distances=(0.05, 0.08, 0.10), keep=True)
    _check_files(res, str(tmp_path / 'dir'))
    for wd in ('single', 'double'):
        c = res['counts'][wd]
        assert c['skipped_panels'] == [10.0]
        assert c['5cm']['bars'] == 5 and 'run_l2_aug:away' in c['5cm']['skipped']
        assert c['8cm']['bars'] == 3 and c['8cm']['skipped'] == ['run_bpp_aug']
        assert c['5cm']['n'] == {'toward': [100], 'sideways': [300], 'away': [100]}
        fig = res['figs'][wd]
        assert len(_gids(fig, 'bar:', 'patches')) == 8
        bar = _gids(fig, 'bar:run_bpp_aug:toward', 'patches')[0]
        assert abs(bar.get_height() - 59.0) < 1e-9
        labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert labels[0] == 'toward\n(n = 100)'
    rel = PF.fig_direction(synthetic_split(), None, mode='rel', widths='single', ci=False)
    assert rel['counts']['single']['5cm']['bars'] == 3
    with pytest.raises(ValueError):
        PF.fig_direction(synthetic_split(), None, distances=(0.10,))


def test_tempo_bars_blank_slots(tmp_path, mpl):
    res = PF.fig_tempo(synthetic_cells(), tmp_path / 'tempo', keep=True)
    _check_files(res, str(tmp_path / 'tempo'))
    c = res['counts']['single']
    assert c['bars'] == 5 + 3                                                       # v13 has no tempo cell: not drawn
    assert sorted(c['blank']) == ['run_bpp_aug:retry', 'run_bpp_aug:speed_0.5']
    fig = res['figs']['double']
    assert len(_gids(fig, 'bar:', 'patches')) == 8 and not _gids(fig, 'bar:run_v13', 'patches')
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()][-1].startswith('P2')
    assert {t.get_text() for t in fig.axes[0].texts} == {'prompt tempo', 'recovery'}
    only = PF.fig_tempo(synthetic_cells(), None, conditions=['clean', 'P2'], widths='single')
    assert only['counts']['single']['bars'] == 5                          # v13 has clean


def test_results_figures_on_the_repo_jsons(tmp_path, mpl):
    cells = PF.load_json_files([DATA / 'K11_7ep_aug_cells.json'])
    split = PF.load_json_files([DATA / 'K11_7ep_aug_split.json'])
    r = PF.fig_reloc(cells, tmp_path / 'reloc', widths='single')
    c = r['counts']['single']
    assert c['independent']['lines'] == 4 and c['independent']['refs'] == 3 and c['relational']['lines'] == 4
    assert c['independent']['points']['k11G_l2_aug7'] == [0.0, 3.0, 5.0, 8.0]
    d = PF.fig_direction(split, tmp_path / 'dir', widths='single')
    assert d['counts']['single']['5cm']['bars'] == 12 and d['counts']['single']['8cm']['bars'] == 12
    assert d['counts']['single']['8cm']['n'] == {'toward': [92], 'sideways': [300], 'away': [108]}
    t = PF.fig_tempo(cells, tmp_path / 'tempo', widths='single')
    assert t['counts']['single']['bars'] == 17
    assert sorted(t['counts']['single']['blank']) == ['k11G_l2_aug7_w1:mixed', 'k11G_l2_aug7_w1:retry',
                                                      'k11G_l2_aug7_w1:speed_0.5']


# ================================================================================================ synthetic trial
N_CH, H_EXEC, T_POL, N_SETTLE = 12, 12, 300, 10
KINDS = ['first', 'grasp', 'transit_start', 'release', 'grasp', 'release']
CHUNKS = [0, 2, 3, 5, 8, 11]
CORR = [1, 2, 3, 4, 5]                               # the explicit candidates (first has no correspondence)
OBJ = {'bowl': np.array([-0.05, -0.12, 0.92]), 'plate': np.array([0.05, 0.15, 0.91]),
       'cabinet': np.array([-0.30, 0.20, 1.00])}
CAND_OBJ = [None, 'bowl', 'bowl', 'plate', 'plate', 'cabinet']


def synthetic_camera():
    """A pinhole agentview-like camera (world -> homogeneous pixel of the upright 256 frame)."""
    C = np.array([1.0, 0.0, 1.6])
    f = np.array([-0.2, 0.0, 0.85]) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    K = np.array([[300.0, 0.0, 128.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]])
    P = np.eye(4)
    P[:3, :3] = K @ R
    P[:3, 3] = -K @ R @ C
    return P


def chunk_p():
    return np.array([0, 0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.25, 1.5, 1.75, 2.0])


def eef_path(t):
    key = [(0, np.array([-0.25, 0.0, 1.15])), (100, OBJ['bowl'] + [0, 0, 0.03]), (160, OBJ['plate'] + [0, 0, 0.06]),
           (220, OBJ['plate'] + [0, 0, 0.05]), (300, OBJ['cabinet'] + [0, 0, 0.08])]
    ts = [k for k, _ in key]
    return np.stack([np.interp(t, ts, [p[i] for _, p in key]) for i in range(3)], -1)


def synthetic_trial(tmp_path, *, servo=True, e_key=True, compiled_p=True, ksp11=True, name='init_000'):
    rng = np.random.default_rng(0)
    P = synthetic_camera()
    calls = np.arange(0, T_POL, H_EXEC)
    C = len(calls)
    p_t = np.interp(calls, [0, 60, 140, 200, 280, 299], [0.0, 0.3, 1.0, 1.1, 1.9, 2.0])
    A = np.zeros((C, N_CH))
    centre = PF.p_to_chunk_axis(p_t, chunk_p())
    for i in range(C):
        w = np.exp(-0.5 * ((np.arange(N_CH) - centre[i] - rng.normal(0, 0.6)) / 1.2) ** 2)
        A[i] = 0.9 * w / w.sum()
    t_rows = np.r_[-np.ones(N_SETTLE), np.arange(T_POL)].astype(np.int64)
    eef = eef_path(np.maximum(t_rows, 0))
    sv = np.zeros((len(t_rows), 2), bool)
    sv[t_rows >= 140, 0] = True
    sv[t_rows >= 280, 1] = True
    z = dict(t=t_rows, phase=(t_rows >= 0).astype(np.int8), eef_pos=eef, gripper_qpos=np.zeros((len(t_rows), 2)),
             action=np.zeros((len(t_rows), 7), np.float32), stage_values=sv, attn_t=calls.astype(np.int64),
             attn_chunks=A.astype(np.float32), attn_sink=np.full(C, 0.1, np.float32),
             ksp9_t=calls.astype(np.int32), ksp9_p_t=p_t.astype(np.float32),
             ksp10_t=calls.astype(np.int32), ksp10_p_t=p_t.astype(np.float32))
    meta = dict(trial_id=f'task_demo/{name}', condition='reloc_0.05', init_index=0, success=True,
                prompt_episode_uid='libero::libero_goal_chain_selected_view/task_demo.hdf5::demo_3',
                relocation=dict(applied=True, objects=[]), transform=dict(frames=list(range(0, 20 * N_CH, 20))),
                ksp_compiled=dict(n_chunks=N_CH, K=2))
    if compiled_p:
        meta['ksp_compiled']['p'] = chunk_p().tolist()
    if ksp11:
        codes = [PF.TRACE_KIND_NAMES.index(k) for k in KINDS]
        m = np.full((C, len(KINDS), 2), np.nan, np.float32)
        kap = np.full((C, len(KINDS)), np.nan, np.float32)
        for j, o in enumerate(CAND_OBJ):
            if o is None:
                continue
            xn, _ = PF.corr_of_pixel(PF.project_points(P, OBJ[o]))
            m[:, j] = (xn + rng.normal(0, 0.006, size=(C, 2))).astype(np.float32)
            kap[:, j] = rng.uniform(0.05, 0.35, size=C).astype(np.float32)
        rows = PF.rows_of_steps(z, calls)
        e, _ = PF.corr_of_pixel(PF.project_points(P, eef[rows]))
        z.update(ksp11_t=calls.astype(np.int32), ksp11_kind=np.asarray(codes, np.int16),
                 ksp11_chunk=np.asarray(CHUNKS, np.int32), ksp11_g=np.full(len(KINDS), 0.119, np.float32),
                 ksp11_gates=np.zeros((C, 2), np.float32), ksp11_m=m, ksp11_kappa=kap)
        if e_key:
            z.update(ksp11_e=e.astype(np.float32), ksp11_e_valid=np.ones(C, bool))
        if servo:
            active = np.where(calls < 110, 1, np.where(calls < 170, 3, np.where(calls < 230, 4, 5))).astype(np.int64)
            shift = np.zeros((C, 10), np.float32)
            for i, a in enumerate(active):
                dxy = OBJ[CAND_OBJ[a]][:2] - eef[rows[i]][:2]
                shift[i, :2] = 0.1 * dxy / max(np.linalg.norm(dxy), 1e-6)
            z.update(ksp11_servo_shift=shift, ksp11_servo_phi=np.zeros((C, 6), np.float32), ksp11_servo_active=active,
                     ksp11_servo_closed=np.isin(active, [3, 5]))
        meta['ksp_compiled']['ksp11'] = dict(kinds=KINDS, chunks=CHUNKS, p=chunk_p()[CHUNKS].tolist(),
                                             corr_cands=CORR, corr_key_chunk=[-1, -1, 2, -1, 8])
    path = tmp_path / 'trials' / 'task_demo' / f'{name}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta))
    np.savez_compressed(path.with_suffix('.npz'), **z)
    return path


def synthetic_heat(tmp_path, meta, z, *, mismatch=False):
    """heat_calls.npz in eval_heat.py's format (object arrays, one entry per correspond call, batch 1): a call of an
    earlier trial, then every world-view call (C_e = 5, q peaked at the logged m) followed by a wrist call (C_e = 2)."""
    rng = np.random.default_rng(1)
    G = 14
    m = np.asarray(z['ksp11_m'])
    rec = dict(q=[], omega=[], kinds=[], grid=[], m_soft=[], kappa=[])

    def add(q, ms):
        rec['q'].append(q.astype(np.float32))
        rec['omega'].append(np.ones((q.shape[1], G * G), np.float32))
        rec['kinds'].append(np.zeros(q.shape[1], np.int64))
        rec['grid'].append(G)
        rec['m_soft'].append(ms.astype(np.float32))
        rec['kappa'].append(q.sum(-1).astype(np.float32))
    add(rng.uniform(0, 1e-3, (1, len(CORR), G * G)), rng.uniform(0, 1, (1, len(CORR), 2)))
    yy, xx = np.mgrid[0:G, 0:G]
    for i in range(len(m)):
        q = np.zeros((1, len(CORR), G * G))
        for j, c in enumerate(CORR):
            cx, cy = m[i, c] * G - 0.5
            q[0, j] = (0.2 * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 0.8)).reshape(-1) + 1e-4
        ms = m[i, CORR][None].copy()
        if mismatch and i == 3:
            ms = ms + 0.05
        add(q, ms)
        add(rng.uniform(0, 1e-2, (1, 2, G * G)), rng.uniform(0, 1, (1, 2, 2)))
    path = tmp_path / 'heat_calls.npz'
    np.savez(path, **{k: np.array(v + [None], dtype=object)[:-1] for k, v in rec.items()})
    return dict(np.load(path, allow_pickle=True))


def synthetic_prompt_frames():
    T = 20 * N_CH
    fr = np.zeros((T, 64, 64, 3), np.uint8)
    for t in range(T):
        fr[t, ...] = (40 + t // 2, 90, 160 - t // 3)
        x = 4 + int(48 * t / T)
        fr[t, 40:52, x:x + 12] = 255
    return fr


def synthetic_frames(z, steps):
    """Current frames: a table with the objects as discs and the end effector as a grey disc (upright 256)."""
    P = synthetic_camera()
    yy, xx = np.mgrid[0:256, 0:256]
    out = {}
    rows = PF.rows_of_steps(z, steps)
    for s, r in zip(steps, rows):
        img = np.zeros((256, 256, 3), np.uint8)
        img[...] = (205, 180, 140)
        img[:70] = (120, 120, 130)
        for o, colr in (('bowl', (40, 40, 40)), ('plate', (240, 240, 240)), ('cabinet', (90, 60, 30))):
            u, v = PF.project_points(P, OBJ[o])
            img[(xx - u) ** 2 + (yy - v) ** 2 < 100] = colr
        u, v = PF.project_points(P, np.asarray(z['eef_pos'])[r])
        img[(xx - u) ** 2 + (yy - v) ** 2 < 36] = (150, 150, 150)
        out[int(s)] = img
    return out


# ================================================================================================ panel (a)
def test_progress_helpers():
    assert np.allclose(PF.p_to_chunk_axis([0.0, 0.25, 1.0, 1.125, 2.0, 5.0], chunk_p()),
                       [0.5, 2.0, 6.0, 7.0, 11.0, 11.0])                     # plateaus -> their centre; clamped
    assert list(PF.chunk_frame_index({'transform': {'frames': [0, 20, 20, 40]}}, 4)) == [0, 20, 20, 40]
    assert list(PF.chunk_frame_index({}, 3)) == [0, 20, 40]
    z = dict(t=np.r_[-1, -1, np.arange(10)], stage_values=np.zeros((12, 2), bool))
    z['stage_values'][0, 0] = True                                           # true while settling: ignored
    z['stage_values'][6:, 0] = True
    z['stage_values'][11:, 1] = True
    assert PF.stage_done_steps(z) == [4, 9]


def test_progress_panel_from_a_synthetic_trial(tmp_path, mpl):
    path = synthetic_trial(tmp_path)
    meta, z = PF.load_trial(path.with_suffix('.npz'))                        # either path works
    d = PF.progress_data(meta, z)
    assert d['n'] == N_CH and d['p_src'] == 'ksp10_p_t' and d['p_map'] == 'ksp_compiled.p'
    assert d['stage_done'] == [140, 280]
    assert np.allclose(d['p_y'][0], 0.5) and np.allclose(d['p_y'][-1], PF.p_to_chunk_axis(z['ksp10_p_t'][-1:], chunk_p()))
    bpp = synthetic_trial(tmp_path, ksp11=False, compiled_p=False, name='init_bpp')
    bm, bz = PF.load_trial(bpp)
    for k in ('ksp9_t', 'ksp9_p_t', 'ksp10_t', 'ksp10_p_t'):
        bz.pop(k)
    res = PF.fig_progress(meta, z, synthetic_prompt_frames(), tmp_path / 'prog', compare=(bm, bz), keep=True,
                          mark_candidates=True)
    _check_files(res, str(tmp_path / 'prog'))
    for wd, n_show in (('single', 6), ('double', 12)):
        c = res['counts'][wd]
        assert c['n_chunks'] == N_CH and len(c['strip']) == n_show and c['heat_rows'] == 2
        assert c['p_line'] and not c['compare_p_line'] and c['stage_done'] == [140, 280]
        fig = res['figs'][wd]
        assert len(_gids(fig, 'attention', 'collections')) == 2
        assert len(_gids(fig, 'p_t')) == 1 and len(_gids(fig, 'argmax')) == 2
        assert len(_gids(fig, 'stage_done')) == 4                              # 2 completions x 2 heat rows
        assert c['candidates_marked'] == len(_gids(fig, 'cand:', 'patches')) > 0
    one = PF.fig_progress(meta, z, synthetic_prompt_frames(), None, widths='double', strip_every=1)
    assert len(one['counts']['double']['strip']) == N_CH and one['counts']['double']['heat_rows'] == 1


def test_progress_p_mapping_fallbacks(tmp_path):
    meta, z = PF.load_trial(synthetic_trial(tmp_path, compiled_p=False))
    d = PF.progress_data(meta, z)
    assert d['p_map'].startswith('ksp11 candidates') and d['p_y'] is not None
    z2 = {k: v for k, v in z.items() if k not in ('ksp10_t', 'ksp10_p_t')}
    assert PF.progress_data(meta, z2)['p_src'] == 'ksp9_p_t'
    z3 = {k: v for k, v in z2.items() if k not in ('ksp9_t', 'ksp9_p_t')}
    d3 = PF.progress_data(meta, z3)
    assert d3['p_y'] is None and d3['p_src'] is None
    with pytest.raises(ValueError):
        PF.progress_data(meta, {k: v for k, v in z.items() if k != 'attn_chunks'})


# ================================================================================================ panel (d)
def test_resolve_active_rules():
    kinds = ['first', 'grasp', 'release', 'grasp', 'release']
    C = 4
    m = np.zeros((C, 5, 2))
    m[:, 0] = np.nan
    kap = np.tile([np.nan, 0.2, 0.3, 0.4, 0.1], (C, 1))
    act, rule = PF.resolve_active({}, kinds, m, kap)
    assert rule == 'largest kappa' and list(act) == [3, 3, 3, 3]
    act, rule = PF.resolve_active({'ksp11_servo_active': np.array([1, 2, -1, 9])}, kinds, m, kap)
    assert rule.endswith('(index)') and list(act) == [1, 2, -1, -1]
    w = np.zeros((C, 5))
    w[0, 2] = w[1, 4] = 1.0
    act, _ = PF.resolve_active({'ksp11_servo_active': w}, kinds, m, kap)
    assert list(act) == [2, 4, -1, -1]
    p_c = np.array([0.0, 0.2, 0.8, 1.2, 1.8])
    z = {'ksp11_servo_closed': np.array([False, True, False, True]),
         'ksp11_servo_active': np.array([True, True, True, False])}
    act, rule = PF.resolve_active(z, kinds, m, kap, p_c=p_c, p_t=np.array([0.0, 0.5, 1.0, 1.6]))
    assert rule.startswith('v13') and list(act) == [1, 2, 3, -1]
    act, rule = PF.resolve_active({'ksp11_servo_active': np.array([1.0, 2.0, -1.0, 3.0])}, kinds, m, kap)
    assert rule.endswith('(index)') and list(act) == [1, 2, -1, 3]                   # an index stored as float
    zf = dict(z, ksp11_servo_active=np.array([1.0, 0.0, 1.0, 1.0]))                 # a 0 / 1 flag stored as float
    act, _ = PF.resolve_active(zf, kinds, m, kap, p_c=p_c, p_t=np.array([0.0, 0.5, 1.0, 1.6]))
    assert list(act) == [1, -1, 3, 4]
    m2 = m.copy()
    m2[1, 2] = np.nan                                                          # no correspondence -> no active state
    act, _ = PF.resolve_active(z, kinds, m2, kap, p_c=p_c, p_t=np.array([0.0, 0.5, 1.0, 1.6]))
    assert act[1] == 4                                                         # the next release with a finite m
    act, rule = PF.resolve_active({}, kinds, m2, kap, cand=2)
    assert list(act) == [2, -1, 2, 2] and rule == 'fixed candidate 2'
    with pytest.raises(ValueError):
        PF.resolve_active({}, kinds, m, kap, cand=7)


def test_heat_matching_follows_viz_heat(tmp_path):
    meta, z = PF.load_trial(synthetic_trial(tmp_path))
    H = synthetic_heat(tmp_path, meta, z)
    idx = PF.match_heat_calls(H, np.asarray(z['ksp11_m']), CORR)
    assert idx == [1 + 2 * i for i in range(len(z['ksp11_t']))]                # earlier trial + wrist calls skipped
    hm = PF.heat_maps(H, idx)
    assert hm.shape == (len(z['ksp11_t']), len(CORR), 14, 14) and np.allclose(hm.sum((-1, -2)), 1.0)
    i, j = 5, 2
    r, c = np.unravel_index(np.argmax(hm[i, j]), (14, 14))
    assert np.allclose([c + 0.5, r + 0.5], np.asarray(z['ksp11_m'])[i, CORR[j]] * 14, atol=1.0)
    bad = synthetic_heat(tmp_path, meta, z, mismatch=True)
    with pytest.raises(ValueError):
        PF.match_heat_calls(bad, np.asarray(z['ksp11_m']), CORR)


def test_corr_panel_with_heat_camera_and_servo(tmp_path, mpl):
    meta, z = PF.load_trial(synthetic_trial(tmp_path))
    H = synthetic_heat(tmp_path, meta, z)
    cam = (synthetic_camera(), 256)
    cd = PF.corr_data(meta, z, heat=H, camera=cam)
    assert cd['rule'] == 'ksp11_servo_active (index)' and cd['e_src'] == 'trace ksp11_e'
    assert cd['heat'].shape[:2] == (len(z['ksp11_t']), len(CORR)) and cd['J'].shape == (len(z['ksp11_t']), 2, 2)
    assert cd['call_dt'] == H_EXEC
    assert PF.choose_calls(cd, 4) == [0, 8, 16, 24]                           # evenly over the calls with a state
    assert PF.choose_calls(cd, 4, steps=[0, 121, 299]) == [0, 10, 24]
    calls = PF.choose_calls(cd, 4, steps=[0, 120, 192, 288])
    frames = synthetic_frames(z, [int(cd['t'][i]) for i in calls])
    res = PF.fig_corr(meta, z, frames, tmp_path / 'corr', calls=calls, data=cd, keep=True)
    _check_files(res, str(tmp_path / 'corr'))
    for wd in ('single', 'double'):
        c = res['counts'][wd]
        # at t = 192 the end effector sits on the active key state (the plate): zero shift, no arrow
        assert (c['panels'], c['heat'], c['circles'], c['delta'], c['servo'], c['servo_zero']) == (4, 4, 0, 4, 3, 1)
        assert c['kinds'] == ['grasp', 'release', 'grasp', 'release'] and not c['missing_frames']
        assert c['servo_status'] == 'camera Jacobian'
        fig = res['figs'][wd]
        assert len(_gids(fig, 'heat', 'images')) == 4
        assert len(_gids(fig, 'servo', 'patches')) == 3 and len(_gids(fig, 'delta', 'patches')) == 4
        assert len(_gids(fig, 'e')) == 4
    # the servo arrow = the camera's local affine applied to the commanded displacement
    i = calls[1]
    v = cd['J'][i] @ (cd['shift'][i, :2] * 0.05 * H_EXEC)
    rows = PF.rows_of_steps(z, cd['t'][i:i + 1])
    p0 = np.asarray(z['eef_pos'])[rows[0]]
    d = np.r_[cd['shift'][i, :2] * 0.05 * H_EXEC, 0.0]
    exact = PF.project_points(cam[0], p0 + d) - PF.project_points(cam[0], p0)
    assert np.linalg.norm(v - exact) < 0.1 * max(np.linalg.norm(exact), 1.0)


def test_corr_panel_without_heat_e_or_servo(tmp_path, mpl):
    meta, z = PF.load_trial(synthetic_trial(tmp_path, servo=False, e_key=False))
    cam = (synthetic_camera(), 256)
    cd = PF.corr_data(meta, z, camera=cam)
    assert cd['rule'] == 'largest kappa' and cd['e_src'] == 'camera projection of eef_pos' and cd['shift'] is None
    rows = PF.rows_of_steps(z, cd['t'])
    want, _ = PF.corr_of_pixel(PF.project_points(cam[0], np.asarray(z['eef_pos'])[rows]))
    assert np.allclose(cd['e'], want)
    calls = PF.choose_calls(cd, 3)
    res = PF.fig_corr(meta, z, synthetic_frames(z, [int(cd['t'][i]) for i in calls[:2]]), tmp_path / 'corr2',
                      calls=calls, data=cd, keep=True)
    c = res['counts']['single']
    assert (c['heat'], c['circles'], c['delta'], c['servo']) == (0, 3, 3, 0) and c['servo_status'] == 'absent'
    assert c['missing_frames'] == [int(cd['t'][calls[2]])]
    assert len(_gids(res['figs']['double'], 'm_circle', 'patches')) == 3
    # servo keys without a camera: no e (no ksp11_e), no arrow, said so
    meta3, z3 = PF.load_trial(synthetic_trial(tmp_path, e_key=False, name='init_001'))
    cd3 = PF.corr_data(meta3, z3)
    assert cd3['e'] is None and cd3['J'] is None
    r3 = PF.fig_corr(meta3, z3, {}, None, data=cd3, widths='single')
    assert r3['counts']['single']['servo_status'].startswith('skipped') and r3['counts']['single']['delta'] == 0
    with pytest.raises(ValueError):
        PF.corr_data(meta, {k: v for k, v in z.items() if k != 'ksp11_m'})


def test_geometry_matches_ksp11_spatial_and_trace():
    SP = pytest.importorskip('ksp11.spatial')
    TR = pytest.importorskip('ksp11.trace')
    assert tuple(PF.TRACE_KIND_NAMES) == tuple(TR.KIND_NAMES)
    assert PF.crop_box() == SP.center_crop_box() == (212, 6)
    xy = np.random.default_rng(2).uniform(-0.1, 1.1, size=(50, 2))
    assert np.allclose(PF.pixel_of_corr(xy), SP.pixel_of_corr_coords(xy, corr_px=1))
    px = np.random.default_rng(3).uniform(-10, 266, size=(50, 2))
    a, ia = PF.corr_of_pixel(px)
    b, ib = SP.ee_coords(px)
    assert np.allclose(a, b) and np.array_equal(ia, ib)
    P = synthetic_camera()
    pts = np.random.default_rng(4).uniform([-0.4, -0.3, 0.8], [0.2, 0.3, 1.2], size=(20, 3))
    assert np.allclose(PF.project_points(P, pts), SP.project_ee(pts, P), equal_nan=True)
    x0, x1 = PF.corr_extent()
    assert np.allclose([x0, x1], [6 * 256 / 224, 218 * 256 / 224])


def test_camera_jacobian_and_loader(tmp_path):
    A = np.array([[200.0, -50.0, 10.0, 128.0], [30.0, 180.0, -40.0, 100.0], [0, 0, 0, 1.0], [0, 0, 0, 1.0]])
    assert np.allclose(PF.camera_jacobian_xy(A, [0.1, -0.2, 0.9]), A[:2, :2])     # affine camera: exactly its matrix
    path = tmp_path / 'cam.npz'
    with open(path, 'wb') as f:
        np.savez(f, cam_agentview=synthetic_camera(), image_size=np.asarray(256))
    P, size = PF.load_camera(path)
    assert size == 256 and np.allclose(P, synthetic_camera())
    with pytest.raises(FileNotFoundError):
        PF.load_camera(tmp_path / 'nope.npz')


# ================================================================================================ data generation
def synthetic_demo(key, T, shift=(0.0, 0.0), meta=None):
    P = synthetic_camera()
    ee = eef_path(np.linspace(0, 300, T))
    frames = {}
    for s in sorted(set(range(0, T, 40)) | {T - 1}):
        img = np.full((128, 128, 3), (205, 180, 140), np.uint8)
        u, v = PF.project_points(P, OBJ['bowl'] + [shift[0], shift[1], 0.0]) / 2.0
        img[max(0, int(v) - 4):int(v) + 4, max(0, int(u) - 4):int(u) + 4] = (30, 30, 30)
        frames[s] = img
    return dict(key=key, T=T, frames=frames, ee_pos=ee, aug_meta=meta, aug_name=(meta or {}).get('aug_name'))


def aug_meta(mode='relational'):
    return dict(task='t', src_demo='demo_3', mode=mode, distance=0.05, draw=0, delta=[0.035, -0.036, 0.0],
                demo_key='demo_100301', aug_name='demo_3_aug01', direction='toward',
                relocated=['akita_black_bowl_1'] + (['plate_1'] if mode == 'relational' else []),
                subtasks=[dict(k=0, start=0, grasp=40, release=90, obj='akita_black_bowl_1', landmark='plate_1'),
                          dict(k=1, start=91, grasp=110, release=140, obj='cream_cheese_1', landmark=None)])


def test_aug_caption_and_anchors():
    cap = PF.aug_caption(aug_meta())
    assert cap.startswith('relocated akita_black_bowl_1 + plate_1 by 5 cm (Δx = +3.5 cm, Δy = -3.6 cm)')
    assert 'toward the robot' in cap and 'relational (object + landmark)' in cap
    assert PF.aug_caption(dict(distance=0.08, mode='independent')) == 'relocated the object by 8 cm, independent'
    ee = np.arange(150 * 3, dtype=float).reshape(150, 3)
    an = PF.aug_anchors(aug_meta(), ee)
    assert [k for k, _ in an] == ['object', 'landmark'] and np.allclose(an[0][1], ee[40]) and np.allclose(an[1][1], ee[90])
    assert [k for k, _ in PF.aug_anchors(aug_meta('independent'), ee)] == ['object']
    assert PF.aug_anchors({}, ee) == [] and PF.aug_anchors(aug_meta(), None) == []


def test_aug_figure(tmp_path, mpl):
    src = synthetic_demo('demo_3', 150)
    child = synthetic_demo('demo_100301', 190, shift=(0.035, -0.036), meta=aug_meta())
    res = PF.fig_aug(src, child, tmp_path / 'aug', camera=(synthetic_camera(), 256), keep=True)
    _check_files(res, str(tmp_path / 'aug'))
    # the object pair in the zoom inset (its arrow legible); the far landmark on the frame, its 10 px arrow drawn only
    # where it is >= 3 pt long: 1.4 pt at 1 column (6 frames of 0.49 in), 3.1 pt at 2 columns (6 frames of 1.1 in)
    for wd, (n_arrow, n_short) in (('single', (1, 1)), ('double', (2, 0))):
        c = res['counts'][wd]
        assert c['cols'] == ['0', '40', '80', '120', '160', 'end'] and c['blank'] == ['Source:160']
        assert (c['arrows'], c['arrows_too_short'], c['rings'], c['zoom']) == (n_arrow, n_short, 4, 2)
        fig = res['figs'][wd]
        assert len(_gids(fig, 'arrow:object', 'patches')) == 1
        assert len(_gids(fig, 'arrow:landmark', 'patches')) == n_arrow - 1
        assert len(_gids(fig, 'zoom_box', 'patches')) == 2
        assert any('by 5 cm' in ' '.join(t.get_text().split()) for ax in fig.axes for t in ax.texts)
    plain = PF.fig_aug(src, child, None, max_cols=4, widths='single')
    assert plain['counts']['single']['cols'] == ['0', '80', '160', 'end'] and plain['counts']['single']['arrows'] == 0
    ind = PF.fig_aug(src, synthetic_demo('demo_100301', 190, meta=aug_meta('independent')), None, widths='double',
                     camera=(synthetic_camera(), 256), zoom=False)
    assert (ind['counts']['double']['zoom'], ind['counts']['double']['rings']) == (0, 2)


def test_read_demo_hdf5_and_aug_cli(tmp_path, mpl):
    h5py = pytest.importorskip('h5py')
    src_p, child_p = tmp_path / 'src.hdf5', tmp_path / 'child.hdf5'
    fr = np.zeros((90, 32, 32, 3), np.uint8)
    fr[:, 0] = 255                                                             # stored upside down: row 0 = bottom
    for path, key, T, meta in ((src_p, 'demo_3', 90, None), (child_p, 'demo_100301', 90, aug_meta())):
        with h5py.File(path, 'w') as f:
            g = f.create_group(f'data/{key}')
            g.create_dataset('obs/agentview_rgb_256', data=fr[:T])
            g.create_dataset('obs/ee_pos', data=eef_path(np.linspace(0, 300, T)))
            g.create_dataset('actions', data=np.zeros((T, 7)))
            if meta is not None:
                g.attrs['aug_meta'] = json.dumps(meta)
                g.attrs['aug_name'] = meta['aug_name']
    d = PF.read_demo(child_p, 'demo_100301', every=40)
    assert d['T'] == 90 and sorted(d['frames']) == [0, 40, 80, 89] and d['image_key'] == 'agentview_rgb_256'
    assert (d['frames'][0][-1] == 255).all() and (d['frames'][0][0] == 0).all()   # flipped upright
    assert d['aug_meta']['distance'] == 0.05 and d['aug_name'] == 'demo_3_aug01'
    assert PF.find_aug_key(child_p, 'demo_3_aug01') == 'demo_100301'
    cam = tmp_path / 'cam.npz'
    with open(cam, 'wb') as f:
        np.savez(f, cam_agentview=synthetic_camera(), image_size=np.asarray(256))
    res = PF.main(['aug', '--src', str(src_p), '--child', str(child_p), '--aug-name', 'demo_3_aug01', '--camera',
                   str(cam), '--out', str(tmp_path / 'aug'), '--width', 'single'])
    assert res['counts']['single']['arrows'] == 1 and res['counts']['single']['zoom'] == 2 and len(res['files']) == 2


# ================================================================================================ CLI
def test_cli_results_and_corr(tmp_path, mpl, capsys):
    cells = tmp_path / 'cells.json'
    cells.write_text(json.dumps(synthetic_cells()))
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(synthetic_split()))
    r = PF.main(['reloc', '--cells', str(cells), '--out', str(tmp_path / 'r'), '--width', 'single',
                 '--label', 'run_v13=v13 (2 ep)', '--style', 'run_bpp_aug=bpp'])
    assert len(r['files']) == 2 and r['counts']['single']['independent']['lines'] == 3
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out['cmd'] == 'reloc' and 'figs' not in out
    r = PF.main(['direction', '--split', str(split), '--out', str(tmp_path / 'd'), '--width', 'double', '--no-ci'])
    assert r['counts']['double']['8cm']['bars'] == 3
    r = PF.main(['tempo', '--cells', str(cells), '--out', str(tmp_path / 't'), '--runs', 'run_l2_aug'])
    assert r['counts']['single']['bars'] == 5 and len(r['files']) == 4
    trial = synthetic_trial(tmp_path)
    meta, z = PF.load_trial(trial)
    heat = tmp_path / 'heat_calls.npz'
    synthetic_heat(tmp_path, meta, z)
    cam = tmp_path / 'cam.npz'
    with open(cam, 'wb') as f:
        np.savez(f, cam_agentview=synthetic_camera(), image_size=np.asarray(256))
    steps = [0, 120, 168, 288]
    fr = synthetic_frames(z, steps)
    cache = tmp_path / 'frames.npz'
    np.savez_compressed(cache, steps=np.asarray(steps), frames=np.stack([fr[s] for s in steps]))
    r = PF.main(['corr', '--trial', str(trial), '--frames-cache', str(cache), '--heat', str(heat), '--camera', str(cam),
                 '--steps', *map(str, steps), '--out', str(tmp_path / 'c'), '--width', 'single'])
    c = r['counts']['single']
    assert c['steps'] == steps and c['heat'] == 4 and c['servo'] == 3 and not c['missing_frames']   # t = 168: zero
    assert r['trial']['task'] == 'task' and r['trial']['success'] is True
    with pytest.raises(SystemExit):                                            # no frames source for other steps
        PF.main(['corr', '--trial', str(trial), '--steps', '60', '--out', str(tmp_path / 'c2')])
