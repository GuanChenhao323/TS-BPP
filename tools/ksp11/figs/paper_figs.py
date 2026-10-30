#!/usr/bin/env python3
"""Paper figures for TS-BPP / KSP v11 (CVPR 2027; brief M9): results figures from the cells / split JSONs and the
method panels from the eval traces. matplotlib only, without pyplot (every figure is a matplotlib.figure.Figure, so no
backend or display is needed); numpy; h5py only in the HDF5 readers. The method panels' frame readers (prompt frames:
h5py; current frames: an exact simulator replay of the logged actions) are tools/ksp11/viz_method.py's, imported by
file path; the panels themselves read the same per-call trace keys as viz_method.py / viz_heat.py.

Every figure is written at both CVPR widths: 1 column (3.25 in) -> STEM_1col.{pdf,png} and 2 columns (6.875 in) ->
STEM_2col.{pdf,png} (--width single | double for one). Fonts are Times-like serif (Times New Roman / Nimbus Roman /
TeX Gyre Termes / Liberation Serif, else STIX, which ships with matplotlib), math in STIX, embedded in the PDF as
Type 42 / CID fonts (no Type 3). Colours are colour-blind safe: Okabe-Ito for the models, Paul Tol "bright" for the
key-state kinds, perceptual colour maps (magma / inferno). Each model family keeps its colour in every figure: BPP
grey, M0_tempo orange, L2 sky blue, ours (L2-aug) dark blue, v13 green. A no-aug variant is dashed / hollow, the w1
ablation dotted / hatched.

Subcommands (= functions):
  reloc      fig_reloc       success vs displacement {0 (clean), 3, 5, 8 (, 10)} cm in two panels (independent,
                             relational): one line per run with its task-stratified bootstrap 95 % CI as a band (cells
                             JSON), and the no-aug 7-ep references REF_NOAUG_7EP dashed on the independent panel
  direction  fig_direction   grouped bars at 5 / 8 cm: toward / sideways / away, one bar per run (split JSON), with
                             binomial Wilson 95 % CI whiskers (the split JSON carries n and the rate only)
  tempo      fig_tempo       grouped bars pause_long / speed_0.5 / mixed / retry / P2, one bar per run with its CI
                             (cells JSON); a missing cell is a blank slot
  progress   fig_progress    method panel (a): the prompt strip (the frame of every prompt chunk), the policy's
                             attention over the prompt chunks per call (heat map), the world-layer progress p_t on the
                             chunk axis and the sub-task completions; optionally a second trial (e.g. BPP) below
  corr       fig_corr        method panel (d): the current frame at K policy calls with the active key state's matcher
                             heat (eval_heat.py's heat_calls.npz) or its soft-argmax m (circle ~ kappa), the end
                             effector e, the arrow Delta = m - e and, when the trace has it, the servo shift
  aug        fig_aug         data generation: a source demo's frames every 40 steps (top) and one relocation-augmented
                             child (bottom), the displacement annotated (gen_aug_demos.py's aug_meta)

usage:
  paper_figs.py reloc     --cells CELLS.json [CELLS.json ...] --out STEM [--runs RUN ...] [--label RUN=TEXT ...]
                          [--style RUN=KEY ...] [--no-refs] [--width single|double|both]
  paper_figs.py direction --split SPLIT.json --out STEM [--runs ...] [--distances 0.05 0.08] [--mode ind|rel] [--no-ci]
  paper_figs.py tempo     --cells CELLS.json [...] --out STEM [--runs ...] [--conditions pause_long speed_0.5 mixed retry P2]
  paper_figs.py progress  --trial T.json (--data256 ROOT | --prompt-h5 FILE) --out STEM [--compare T2.json
                          --compare-label BPP] [--label TEXT] [--strip-every K] [--mark-candidates]
  paper_figs.py corr      --trial T.json (--bpp-root BPP and/or --frames-cache F.npz) --out STEM [--heat heat_calls.npz]
                          [--camera CAM.npz] [--n-calls 4 | --steps S ...] [--cand C] [--servo-gain G]
  paper_figs.py aug       --src SRC.hdf5 [--src-key demo_K] --child CHILD.hdf5 (--child-key demo_N | --aug-name NAME)
                          --out STEM [--every 40] [--camera CAM.npz] [--no-zoom] [--aug-meta META.json | --manifest M.json]
progress / corr read frames the way viz_method.py does (HDF5 prompt frames; an exact replay for the current frames:
PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT). Every choice that depends on a trace key, a data path or a
convention is marked FABLE-REVIEW.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import json
import math
import re
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent

# ================================================================================================ style
WIDTHS = {'single': 3.25, 'double': 6.875}          # CVPR \columnwidth / \textwidth (inches)
WIDTH_TAGS = {'single': '1col', 'double': '2col'}
SERIF = ['Times New Roman', 'Times', 'Nimbus Roman', 'Nimbus Roman No9 L', 'TeX Gyre Termes', 'Liberation Serif',
         'STIXGeneral', 'DejaVu Serif']               # Times-like first; STIXGeneral ships with matplotlib
RC = {
    'font.family': 'serif', 'font.serif': SERIF, 'mathtext.fontset': 'stix',
    'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'axes.labelpad': 2.0, 'axes.titlepad': 3.0, 'lines.linewidth': 1.2, 'lines.markersize': 3.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 2.0,
    'legend.columnspacing': 1.0, 'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.2, 'legend.labelspacing': 0.3,
    'hatch.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
}

PALETTE = dict(bpp='#8C8C8C', m0='#E69F00', l2='#56B4E9', ours='#08519C', v13='#009E73')   # Okabe-Ito (+ a dark blue)
EXTRA_COLORS = ('#D55E00', '#CC79A7', '#000000', '#F0E442')       # Okabe-Ito rest: runs of an unknown family
MODEL_STYLES = {                                                  # dict order = the default order of runs in a figure
    'bpp': dict(color=PALETTE['bpp'], marker='s', ls='--', fill=False, hatch='....', label='BPP'),
    'bpp_aug': dict(color=PALETTE['bpp'], marker='s', ls='-', fill=True, hatch='', label='BPP-aug'),
    'm0': dict(color=PALETTE['m0'], marker='^', ls='--', fill=False, hatch='....', label='M0_tempo'),
    'm0_aug': dict(color=PALETTE['m0'], marker='^', ls='-', fill=True, hatch='', label='M0-aug'),
    'l2': dict(color=PALETTE['l2'], marker='D', ls='--', fill=False, hatch='....', label='L2'),
    'ours_w1': dict(color=PALETTE['ours'], marker='o', ls=':', fill=False, hatch='//////', label='L2-aug w1'),
    'ours': dict(color=PALETTE['ours'], marker='o', ls='-', fill=True, hatch='', label='L2-aug (ours)'),
    'v13': dict(color=PALETTE['v13'], marker='P', ls='-', fill=True, hatch='', label='v13'),
}
STYLE_ORDER = tuple(MODEL_STYLES)
KIND_COLORS = {'grasp': '#EE6677', 'release': '#AA3377', 'transit_start': '#CCBB44', 'transit_end': '#66CCEE',
               'first': '#4477AA', 'last': '#222222', 'random': '#BBBBBB'}     # Paul Tol "bright"
P_COLOR = PALETTE['l2']                     # the progress line p_t (outlined in black)
SERVO_COLOR = PALETTE['v13']                # the servo arrow (outlined in black)

# ================================================================================================ trace conventions
TRACE_KIND_NAMES = ('grasp', 'release', 'transit_start', 'transit_end', 'first', 'last', 'random')  # = ksp11.trace.KIND_NAMES
CHUNK_N = 20                                # frames per prompt chunk (viz_method.py: chunk c shows frame 20 c)
LABEL_FRAME, MODEL_FRAME, CROP_RATIO = 256, 224, 0.95       # = ksp11.spatial (upright label frame, BPP side, CenterCrop)
V13_BACK = 0.25                             # v13 design section 3: the next key state has p_c >= p_t - 0.25
CAMERA_FIELD = 'cam_agentview'              # = ksp11.spatial.CAMERA_FIELD (tools/ksp11/labels.py camera)

# ================================================================================================ results data
REF_NOAUG_7EP = {                           # success (%) at displacement (cm; 0 = clean), independent relocation
    'bpp': {0: 81.8, 3: 69.0, 5: 44.0, 8: 11.2},
    'm0': {0: 79.4, 3: 63.4, 5: 41.6, 8: 11.2},
    'l2': {0: 81.6, 3: 63.6, 5: 36.4, 8: 9.0},
}
REF_SOURCE = ('docs/collaboration/results/K11_RESULTS_TABLE.md section 1: the "7 ep" rows of BPP R1@256 / M0_tempo / L2 '
              '(v10) (clean, reloc 3 cm, reloc 5 cm) and the line under the table "Relocation 8 cm (7 ep, D2c): BPP '
              '11.2, M0 11.2, L2 9.0"; held-out Chain, 500 trials per cell, no relocation augmentation')
CELL_RE = re.compile(r'^reloc_(\d+(?:\.\d+)?)(_rel)?$')    # reloc_<metres>[_rel]
CELL_ALIASES = {'P2': ('P2', 'p2', 'P2_0.08', 'p2_0.08')}  # FABLE-REVIEW: the cells JSON names the P2 8 cm cell 'P2'
DIRECTIONS = ('toward', 'sideways', 'away')
TEMPO_CONDITIONS = ('pause_long', 'speed_0.5', 'mixed', 'retry', 'P2')
RECOVERY_CONDITIONS = ('P2',)
COND_LABELS = {'clean': 'clean', 'pause_long': 'pause\n(long)', 'speed_0.5': 'speed\n×0.5', 'mixed': 'mixed',
               'retry': 'retry', 'P2': 'P2: moved\n8 cm mid-task'}
DIRECTION_LABELS = {'toward': 'toward', 'sideways': 'sideways', 'away': 'away'}


def style_key(run: str) -> Optional[str]:
    """Model family of a run name (FABLE-REVIEW: name heuristics; --style RUN=KEY overrides): 'v13' -> v13; 'bpp' / 'm0'
    / 'l2' with 'aug' -> bpp_aug / m0_aug / ours (a w1 token -> ours_w1), without -> bpp / m0 / l2; k10* / ksp10 (the
    no-aug L2 run k10_chain) -> l2; anything else -> None (an extra colour)."""
    r = str(run).split('/')[0].lower()
    if 'v13' in r:
        return 'v13'
    aug = 'aug' in r
    if 'bpp' in r:
        return 'bpp_aug' if aug else 'bpp'
    if 'm0' in r:
        return 'm0_aug' if aug else 'm0'
    if 'l2' in r:
        if aug and re.search(r'(^|_)w1($|_)', r):
            return 'ours_w1'
        return 'ours' if aug else 'l2'
    if r.startswith('k10') or 'ksp10' in r:
        return 'l2'
    return None


def resolve_styles(runs: Sequence[str], labels: Optional[dict] = None, styles: Optional[dict] = None) -> Dict[str, dict]:
    """{run: style} (colour, marker, ls, fill, hatch, label, key). A second run of the same family gets an extra colour
    and its run name in the label; labels / styles ({run: text} / {run: MODEL_STYLES key}) override."""
    labels, styles = labels or {}, styles or {}
    out, seen = {}, set()
    extra = iter(EXTRA_COLORS)
    for run in runs:
        key = styles.get(run) or style_key(run)
        if key is not None and key not in MODEL_STYLES:
            raise ValueError(f'unknown style {key!r} for {run} (one of {", ".join(MODEL_STYLES)})')
        if key is None:
            st = dict(color=next(extra, '#000000'), marker='v', ls='-', fill=True, hatch='', label=run.split('/')[0])
        else:
            st = dict(MODEL_STYLES[key])
            if key in seen:
                st['color'] = next(extra, '#000000')
                st['label'] = f"{st['label']} ({run.split('/')[0]})"
            seen.add(key)
        st['key'] = key
        if run in labels:
            st['label'] = labels[run]
        out[run] = st
    return out


def order_runs(runs: Sequence[str], styles: Optional[dict] = None) -> List[str]:
    """Baselines first, then ours, v13 last (MODEL_STYLES order); unknown families after them, in the given order."""
    styles = styles or {}

    def rank(item):
        i, run = item
        k = styles.get(run) or style_key(run)
        return (STYLE_ORDER.index(k) if k in STYLE_ORDER else len(STYLE_ORDER), i)
    return [r for _, r in sorted(enumerate(runs), key=rank)]


def load_json_files(paths) -> dict:
    """Merge JSON objects: later files win on a duplicate key; the 'direction' / 'per_task' sub-dicts of split files are
    merged key by key."""
    out: dict = {}
    for p in ([paths] if isinstance(paths, (str, Path)) else list(paths)):
        d = json.loads(Path(p).read_text())
        for k, v in d.items():
            if k in ('direction', 'per_task') and isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k].update(v)
            else:
                out[k] = v
    return out


def run_cell(key: str) -> Tuple[str, str]:
    run, _, cell = str(key).rpartition('/')
    return run, cell


def runs_of(cells: dict) -> List[str]:
    """Runs of a cells dict ({"<run>/<cell>": ...}) in order of first appearance."""
    seen: List[str] = []
    for k in cells:
        run, _ = run_cell(k)
        if run and run not in seen:
            seen.append(run)
    return seen


def _finite(x) -> bool:
    try:
        return x is not None and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def cell_stats(cells: dict, run: str, cell: str):
    """(mean, lo, hi, n) of a cell ({n, mean, lo, hi}; CELL_ALIASES tried); None when missing or the mean is not finite
    (a cell still running)."""
    for name in CELL_ALIASES.get(cell, (cell,)):
        v = cells.get(f'{run}/{name}')
        if isinstance(v, dict) and _finite(v.get('mean')):
            lo, hi, n = v.get('lo'), v.get('hi'), v.get('n')
            return (float(v['mean']), float(lo) if _finite(lo) else None, float(hi) if _finite(hi) else None,
                    int(n) if _finite(n) else None)
    return None


def reloc_cm(cell: str) -> Optional[Tuple[float, bool]]:
    """'reloc_0.05' -> (5.0, False); 'reloc_0.10_rel' -> (10.0, True); anything else -> None."""
    m = CELL_RE.match(str(cell))
    return (round(float(m.group(1)) * 100.0, 1), bool(m.group(2))) if m else None


def reloc_series(cells: dict, run: str, relational: bool) -> List[tuple]:
    """[(cm, mean, lo, hi)] sorted by displacement: the run's reloc cells of one mode plus 'clean' at 0 cm (the clean
    episode is the zero-displacement point of both modes); [] when the run has no reloc cell of that mode."""
    pts: dict = {}
    for key in cells:
        r, cell = run_cell(key)
        parsed = reloc_cm(cell) if r == run else None
        if parsed is None or parsed[1] != relational:
            continue
        s = cell_stats(cells, run, cell)
        if s is not None:
            pts[parsed[0]] = s[:3]
    if not pts:
        return []
    clean = cell_stats(cells, run, 'clean')
    if clean is not None:
        pts.setdefault(0.0, clean[:3])
    return [(x,) + tuple(pts[x]) for x in sorted(pts)]


def wilson(success_pct: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Binomial Wilson score interval (%) of a success rate (%) over n trials."""
    if not n:
        return float('nan'), float('nan')
    p = float(success_pct) / 100.0
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(max(p * (1.0 - p), 0.0) / n + z * z / (4.0 * n * n)) / den
    return 100.0 * (c - h), 100.0 * (c + h)


def direction_index(split: dict) -> Dict[Tuple[str, float, bool], dict]:
    """{(run, cm, relational): {toward / sideways / away / all: {n, success}}} of a split JSON (its 'direction' dict, or
    the direction dict itself)."""
    d = split.get('direction', split) if isinstance(split, dict) else {}
    out = {}
    for key, v in d.items():
        run, cell = run_cell(key)
        parsed = reloc_cm(cell)
        if run and parsed is not None and isinstance(v, dict):
            out[(run, parsed[0], parsed[1])] = v
    return out


def _select_runs(available: Sequence[str], runs: Optional[Sequence[str]], styles: Optional[dict], has_data):
    """--runs (kept in the given order; a run without data is reported, not drawn) or every run with data (ordered)."""
    if runs:
        return [r for r in runs if has_data(r)], [r for r in runs if not has_data(r)]
    return order_runs([r for r in available if has_data(r)], styles), []


# ================================================================================================ rendering
def _widths(widths) -> Tuple[str, ...]:
    if widths in (None, 'both'):
        return ('single', 'double')
    ws = (widths,) if isinstance(widths, str) else tuple(widths)
    bad = [w for w in ws if w not in WIDTHS]
    if bad:
        raise ValueError(f'unknown width(s) {bad} (single | double | both)')
    return ws


@contextlib.contextmanager
def paper_style():
    import matplotlib
    with matplotlib.rc_context(RC):
        yield


def new_figure(w: float, h: float):
    from matplotlib.figure import Figure
    try:
        return Figure(figsize=(w, h), layout='constrained')
    except TypeError:                                   # matplotlib < 3.5
        return Figure(figsize=(w, h), constrained_layout=True)


def save_figure(fig, stem, width: str, dpi: int = 300) -> List[str]:
    """STEM_<1col|2col>.pdf (vector, no creation date) and .png (dpi); the parent directory is created."""
    stem = Path(stem)
    if stem.suffix.lower() in ('.pdf', '.png'):
        stem = stem.with_suffix('')
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ('pdf', 'png'):
        path = stem.parent / f'{stem.name}_{WIDTH_TAGS[width]}.{ext}'
        kw = dict(dpi=dpi)
        if ext == 'pdf':
            kw['metadata'] = {'Creator': 'tools/ksp11/figs/paper_figs.py', 'CreationDate': None}
        fig.savefig(str(path), **kw)
        out.append(str(path))
    return out


def _render(draw, widths, out, keep: bool, dpi: int) -> dict:
    """draw(width) -> (figure, counts) for every width, saved when out is given -> dict(files, counts {width: ...},
    figs {width: Figure} (keep only))."""
    res: dict = dict(files=[], counts={}, figs={})
    with paper_style():
        for wd in _widths(widths):
            fig, counts = draw(wd)
            res['counts'][wd] = counts
            if out is not None:
                res['files'] += save_figure(fig, out, wd, dpi)
            if keep:
                res['figs'][wd] = fig
    return res


def _cmap(name: str):
    import matplotlib
    reg = getattr(matplotlib, 'colormaps', None)
    return reg[name] if reg is not None else matplotlib.cm.get_cmap(name)


def _stroke(width: float = 2.0, color: str = 'black'):
    from matplotlib import patheffects as pe
    return [pe.withStroke(linewidth=width, foreground=color)]


def _line_handle(st: dict):
    from matplotlib.lines import Line2D
    return Line2D([], [], color=st['color'], ls=st['ls'], marker=st['marker'], mfc=st['color'] if st['fill'] else 'white',
                  mec=st['color'], mew=0.8, lw=1.2, ms=3.5)


def _bar_kw(st: dict) -> dict:
    if st['fill']:
        return dict(facecolor=st['color'], edgecolor=st['color'], linewidth=0.5)
    return dict(facecolor='white', edgecolor=st['color'], hatch=st.get('hatch') or None, linewidth=0.8)


def _legend_axis(fig, cell, handles, labels, ncol: int, loc: str = 'center'):
    lax = fig.add_subplot(cell)
    lax.axis('off')
    if handles:
        lax.legend(handles, labels, loc=loc, ncol=max(1, int(ncol)), frameon=False)
    return lax


def _style_axes_grid(ax):
    ax.yaxis.grid(True, color='#E3E3E3', lw=0.4)
    ax.set_axisbelow(True)


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (size, size, 3) (PIL bilinear; nearest-neighbour indexing without PIL)."""
    img = np.asarray(img)
    if img.shape[0] == size and img.shape[1] == size:
        return img
    try:
        from PIL import Image
        res = getattr(Image, 'Resampling', Image).BILINEAR
        return np.asarray(Image.fromarray(np.ascontiguousarray(img.astype(np.uint8))).resize((size, size), res))
    except ImportError:
        yi = (np.arange(size) * img.shape[0] / size).astype(int)
        xi = (np.arange(size) * img.shape[1] / size).astype(int)
        return img[yi][:, xi]


# ================================================================================================ results figures
def fig_reloc(cells: dict, out=None, *, runs=None, labels=None, styles=None, refs=None, show_refs: bool = True,
              widths='both', keep: bool = False, dpi: int = 300) -> dict:
    """Relocation curves: success (%) vs displacement (cm; 0 = clean) in two panels, independent | relational; one line
    per run with its bootstrap CI (cells lo / hi) as a band; the no-aug 7-ep references (refs, default REF_NOAUG_7EP:
    independent only) dashed on the independent panel. A missing cell is a missing point; a run without any reloc cell of
    a mode is skipped in that panel (counts[width][panel]['skipped'])."""
    refs = REF_NOAUG_7EP if refs is None else refs

    def has(run):
        return bool(reloc_series(cells, run, False) or reloc_series(cells, run, True))
    chosen, missing = _select_runs(runs_of(cells), runs, styles, has)
    if not chosen:
        raise ValueError('fig_reloc: no run with a relocation cell')
    st = resolve_styles(chosen, labels, styles)
    series = {(run, rel): reloc_series(cells, run, rel) for run in chosen for rel in (False, True)}
    ref_st = {k: dict(MODEL_STYLES.get(k, dict(color='#000000', marker='x', label=k))) for k in refs}
    ticks = sorted({p[0] for s in series.values() for p in s} | ({float(x) for v in refs.values() for x in v}
                                                                if show_refs else set())) or [0.0, 3.0, 5.0, 8.0]

    def draw(width):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        single = width == 'single'
        fig = new_figure(WIDTHS[width], 2.45 if single else 2.05)
        if single:
            gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.4])
        else:
            gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.6])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1], sharey=ax0, sharex=ax0)    # one displacement axis for both modes
        counts: dict = dict(skipped_runs=list(missing), ticks=list(ticks))
        drawn: List[str] = []
        for ax, rel, name in ((ax0, False, 'independent'), (ax1, True, 'relational')):
            c: dict = dict(lines=0, bands=0, refs=0, points={}, skipped=[])
            for run in chosen:
                pts = series[(run, rel)]
                if not pts:
                    c['skipped'].append(run)
                    continue
                s = st[run]
                x = np.array([p[0] for p in pts], float)
                y = np.array([p[1] for p in pts], float)
                lo = np.array([np.nan if p[2] is None else p[2] for p in pts], float)
                hi = np.array([np.nan if p[3] is None else p[3] for p in pts], float)
                ok = np.isfinite(lo) & np.isfinite(hi)
                if ok.any():
                    ax.fill_between(x, np.where(ok, lo, y), np.where(ok, hi, y), where=ok, color=s['color'], alpha=0.16,
                                    lw=0, zorder=1, gid=f'band:{run}')
                    c['bands'] += 1
                ax.plot(x, y, color=s['color'], ls=s['ls'], marker=s['marker'], mfc=s['color'] if s['fill'] else 'white',
                        mec=s['color'], mew=0.8, lw=1.2, zorder=3, gid=f'model:{run}', label=s['label'])
                c['lines'] += 1
                c['points'][run] = x.tolist()
                if run not in drawn:
                    drawn.append(run)
            if show_refs and not rel:
                for key, vals in refs.items():
                    rs = ref_st[key]
                    xr = np.array(sorted(vals), float)
                    yr = np.array([vals[k] for k in sorted(vals)], float)
                    ax.plot(xr, yr, color=rs['color'], ls=(0, (3.5, 2.0)), lw=0.9, marker=rs['marker'], ms=2.6,
                            mfc='white', mec=rs['color'], mew=0.7, zorder=2, gid=f'ref:{key}')
                    c['refs'] += 1
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{t:g}' for t in ticks])
            ax.set_xlim(min(ticks) - 0.7, max(ticks) + 0.7)
            ax.set_xlabel('Displacement (cm)')
            ax.set_title('Relational' if rel else 'Independent')
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            _style_axes_grid(ax)
            counts[name] = c
        ax0.set_ylabel('Success (%)')
        ax1.tick_params(labelleft=False)
        handles = [_line_handle(st[r]) for r in drawn]
        texts = [st[r]['label'] for r in drawn]
        if show_refs and counts['independent']['refs']:
            for key in refs:
                rs = ref_st[key]
                handles.append(Line2D([], [], color=rs['color'], ls=(0, (3.5, 2.0)), lw=0.9, marker=rs['marker'], ms=2.6,
                                      mfc='white', mec=rs['color'], mew=0.7))
                texts.append(f"{rs['label']} (no aug)")
        handles.append(Patch(facecolor='#777777', alpha=0.3, lw=0))
        texts.append('95 % CI')
        _legend_axis(fig, gs[1, :] if single else gs[0, 2], handles, texts, 3 if single else 1,
                     'center' if single else 'center left')
        return fig, counts
    return _render(draw, widths, out, keep, dpi)


def _nrange(ns) -> str:
    ns = sorted(ns or [])
    if not ns:
        return '?'
    return f'{ns[0]}' if ns[0] == ns[-1] else f'{ns[0]}–{ns[-1]}'


def fig_direction(split: dict, out=None, *, runs=None, distances=(0.05, 0.08), mode: str = 'ind',
                  directions=DIRECTIONS, ci: bool = True, labels=None, styles=None, widths='both', keep: bool = False,
                  dpi: int = 300) -> dict:
    """Direction split: one panel per displacement (distances in metres, as the cell names; values >= 1 are taken as cm),
    groups = directions (toward / sideways / away, n under the label), one bar per run, binomial Wilson 95 % CI whiskers
    (ci; FABLE-REVIEW: not the task-stratified bootstrap of the cells - the split JSON carries n and the rate only). A
    run without the cell is a blank slot (counts[width][panel]['skipped']); a displacement without any data is no
    panel (counts[width]['skipped_panels'])."""
    rel = {'ind': False, 'independent': False, 'rel': True, 'relational': True}[mode]
    idx = direction_index(split)
    cms = [round(float(d), 1) if float(d) >= 1.0 else round(float(d) * 100.0, 1) for d in distances]
    order = []
    for (r, _, _) in idx:
        if r not in order:
            order.append(r)

    def has(run):
        return any((run, cm, rel) in idx for cm in cms)
    chosen, missing = _select_runs(order, runs, styles, has)
    panels = [cm for cm in cms if any((r, cm, rel) in idx for r in chosen)]
    if not panels:
        raise ValueError(f'fig_direction: no direction data for {cms} cm ({"relational" if rel else "independent"})')
    st = resolve_styles(chosen, labels, styles)

    def draw(width):
        from matplotlib.patches import Patch
        single = width == 'single'
        n = len(panels)
        fig = new_figure(WIDTHS[width], 2.25 if single else 1.85)
        if single:
            gs = fig.add_gridspec(2, n, height_ratios=[1.0, 0.3])
        else:
            gs = fig.add_gridspec(1, n + 1, width_ratios=[1.0] * n + [0.55])
        axes = [fig.add_subplot(gs[0, 0])]
        axes += [fig.add_subplot(gs[0, i], sharey=axes[0]) for i in range(1, n)]
        M = len(chosen)
        bw = 0.8 / max(M, 1)
        counts: dict = dict(skipped_runs=list(missing), skipped_panels=[cm for cm in cms if cm not in panels])
        top = 0.0
        eb = None
        for ax, cm in zip(axes, panels):
            c: dict = dict(bars=0, skipped=[], n={})
            for k, run in enumerate(chosen):
                d = idx.get((run, cm, rel))
                if d is None:
                    c['skipped'].append(run)
                    continue
                for g, dn in enumerate(directions):
                    v = d.get(dn)
                    if not isinstance(v, dict) or not _finite(v.get('success')) or not v.get('n'):
                        c['skipped'].append(f'{run}:{dn}')
                        continue
                    x = g + (k - (M - 1) / 2.0) * bw
                    y, nn = float(v['success']), int(v['n'])
                    bc = ax.bar([x], [y], width=bw * 0.88, zorder=2, **_bar_kw(st[run]))
                    for p in bc.patches:
                        p.set_gid(f'bar:{run}:{dn}')
                    c['bars'] += 1
                    c['n'].setdefault(dn, set()).add(nn)
                    top = max(top, y)
                    if ci:
                        lo, hi = wilson(y, nn)
                        eb = ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt='none', ecolor='#333333',
                                         elinewidth=0.6, capsize=1.0, capthick=0.6, zorder=3)
                        top = max(top, hi)
            ax.set_xticks(range(len(directions)))
            ax.set_xticklabels([f"{DIRECTION_LABELS.get(dn, dn)}\n(n = {_nrange(c['n'].get(dn))})" for dn in directions])
            ax.tick_params(axis='x', length=0)
            ax.set_xlim(-0.55, len(directions) - 0.45)
            ax.set_title(f'{cm:g} cm' + (' (relational)' if rel else ''))
            _style_axes_grid(ax)
            c['n'] = {k2: sorted(v2) for k2, v2 in c['n'].items()}
            counts[f'{cm:g}cm'] = c
        axes[0].set_ylim(0, min(100.0, 10.0 * math.ceil((top + 4.0) / 10.0)))
        axes[0].set_ylabel('Success (%)')
        for ax in axes[1:]:
            ax.tick_params(labelleft=False)
        handles = [Patch(**_bar_kw(st[r])) for r in chosen]
        texts = [st[r]['label'] for r in chosen]
        if eb is not None:
            handles.append(eb)
            texts.append('Wilson 95 % CI')
        _legend_axis(fig, gs[1, :] if single else gs[0, n], handles, texts, 3 if single else 1,
                     'center' if single else 'center left')
        return fig, counts
    return _render(draw, widths, out, keep, dpi)


def fig_tempo(cells: dict, out=None, *, runs=None, conditions=TEMPO_CONDITIONS, labels=None, styles=None,
              widths='both', keep: bool = False, dpi: int = 300) -> dict:
    """Tempo + recovery: groups = conditions (default pause_long / speed_0.5 / mixed / retry / P2; a gap and a header
    separate the recovery cell P2 from the prompt-tempo cells), one bar per run with its CI (cells lo / hi). A missing
    cell is a blank slot (counts[width]['blank'])."""
    conditions = tuple(conditions)

    def has(run):
        return any(cell_stats(cells, run, c) is not None for c in conditions)
    chosen, missing = _select_runs(runs_of(cells), runs, styles, has)
    if not chosen:
        raise ValueError(f'fig_tempo: no run with any of {conditions}')
    st = resolve_styles(chosen, labels, styles)
    xs, x, gap_at = [], 0.0, None
    for i, cond in enumerate(conditions):
        if i and cond in RECOVERY_CONDITIONS and conditions[i - 1] not in RECOVERY_CONDITIONS:
            gap_at = i
            x += 0.45
        xs.append(x)
        x += 1.0

    def draw(width):
        from matplotlib.patches import Patch
        single = width == 'single'
        fig = new_figure(WIDTHS[width], 2.2 if single else 1.8)
        if single:
            gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.3])
        else:
            gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.3])
        ax = fig.add_subplot(gs[0, 0])
        M = len(chosen)
        bw = 0.8 / max(M, 1)
        counts: dict = dict(bars=0, blank=[], skipped_runs=list(missing), conditions=list(conditions))
        eb = None
        for k, run in enumerate(chosen):
            for g, cond in enumerate(conditions):
                s = cell_stats(cells, run, cond)
                if s is None:
                    counts['blank'].append(f'{run}:{cond}')
                    continue
                xb = xs[g] + (k - (M - 1) / 2.0) * bw
                bc = ax.bar([xb], [s[0]], width=bw * 0.88, zorder=2, **_bar_kw(st[run]))
                for p in bc.patches:
                    p.set_gid(f'bar:{run}:{cond}')
                counts['bars'] += 1
                if s[1] is not None and s[2] is not None:
                    eb = ax.errorbar([xb], [s[0]], yerr=[[s[0] - s[1]], [s[2] - s[0]]], fmt='none', ecolor='#333333',
                                     elinewidth=0.6, capsize=1.0, capthick=0.6, zorder=3)
        if gap_at is not None:
            xsep = (xs[gap_at - 1] + xs[gap_at]) / 2.0
            ax.axvline(xsep, color='#AAAAAA', lw=0.5, ls=(0, (2, 2)), zorder=1)
            tr = ax.get_xaxis_transform()
            if any(cnd in TEMPO_CONDITIONS and cnd not in RECOVERY_CONDITIONS for cnd in conditions[:gap_at]):
                ax.text((xs[0] + xs[gap_at - 1]) / 2.0, 1.0, 'prompt tempo', transform=tr, ha='center', va='bottom',
                        fontsize=7, color='#444444')
            ax.text((xs[gap_at] + xs[-1]) / 2.0, 1.0, 'recovery', transform=tr, ha='center', va='bottom', fontsize=7,
                    color='#444444')
        ax.set_xticks(xs)
        ax.set_xticklabels([COND_LABELS.get(c, c) for c in conditions])
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel('Success (%)')
        _style_axes_grid(ax)
        handles = [Patch(**_bar_kw(st[r])) for r in chosen] + ([eb] if eb is not None else [])
        texts = [st[r]['label'] for r in chosen] + (['95 % CI'] if eb is not None else [])
        _legend_axis(fig, gs[1, 0] if single else gs[0, 1], handles, texts, 3 if single else 1,
                     'center' if single else 'center left')
        return fig, counts
    return _render(draw, widths, out, keep, dpi)


# ================================================================================================ trace readers
@functools.lru_cache(maxsize=1)
def _viz_method():
    """tools/ksp11/viz_method.py (the executor's trial / frame readers), imported by file path: next to figs/ (repo
    layout) or next to this file (both copied into one tools directory). None when absent."""
    for cand in (HERE.parent / 'viz_method.py', HERE / 'viz_method.py'):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location('ksp11_viz_method_for_paper_figs', str(cand))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def load_trial(path) -> Tuple[dict, dict]:
    """A trial (init_NNN.json + its .npz; either path) -> (meta, arrays) via viz_method.load_trial (own copy without it)."""
    p = Path(path)
    if p.suffix == '.npz':
        p = p.with_suffix('.json')
    vm = _viz_method()
    if vm is not None and hasattr(vm, 'load_trial'):
        return vm.load_trial(p)
    return json.loads(p.read_text()), dict(np.load(p.with_suffix('.npz'), allow_pickle=True))


def chunk_axis_p(kc: dict, n_chunks: int):
    """viz_method.chunk_axis_p: the compiled candidates' (chunk, p) pairs -> (chunks, p) of the monotone envelope."""
    vm = _viz_method()
    if vm is not None and hasattr(vm, 'chunk_axis_p'):
        return vm.chunk_axis_p(kc, n_chunks)
    ch = np.asarray(kc['chunks'], float)
    p = np.asarray(kc['p'], float)
    order = np.argsort(ch)
    ch, p = ch[order], np.maximum.accumulate(p[order])
    ch = np.r_[0.0, ch, n_chunks - 1]
    p = np.r_[0.0, p, p[-1]]
    u, i = np.unique(ch, return_index=True)
    return u, p[i]


def p_to_chunk_axis(p_t, chunk_p) -> np.ndarray:
    """Progress p_t -> the prompt-chunk axis through the compiled per-chunk coordinates p_i (ksp_compiled['p'], the
    RoPE coordinates of L2 = k + rho): monotone envelope of p_i, the mean chunk index of every distinct p_i (a plateau
    -> its centre, as ksp10.eval.attention_figure_data), linear in between, clamped at the ends."""
    cp = np.maximum.accumulate(np.asarray(chunk_p, float).reshape(-1))
    u, inv = np.unique(cp, return_inverse=True)
    idx = np.arange(len(cp), dtype=float)
    centre = np.bincount(inv, weights=idx) / np.bincount(inv)
    return np.interp(np.asarray(p_t, float), u, centre)


def progress_trace(z: dict):
    """(p_t (C,), its policy steps (C,) or None, key) of a trial; None without a world-layer progress (BPP).
    FABLE-REVIEW: ksp10_p_t first (= loc['p_t_used'], the coordinate the L2 decoder aligns with ksp_compiled['p'];
    ksp10.eval.attention_figure_data's order), else ksp9_p_t (viz_method.py's; the same values unless coord_scheme
    ego_world)."""
    for key in ('ksp10_p_t', 'ksp9_p_t'):
        if key in z:
            p = np.asarray(z[key], float).reshape(-1)
            tk = key[:-len('p_t')] + 't'
            t = np.asarray(z[tk]).reshape(-1) if tk in z and len(np.asarray(z[tk]).reshape(-1)) == len(p) else None
            return p, t, key
    return None, None, None


def chunk_frame_index(meta: dict, n_chunks: int, chunk_n: int = CHUNK_N) -> np.ndarray:
    """Prompt frame shown for every prompt chunk: the transform record's chunk frames (meta['transform']['frames'] =
    ChunkedPrompt.frames: exact under pause / speed transforms) else chunk_n * c (viz_method.py's clean-prompt rule)."""
    fr = (meta.get('transform') or {}).get('frames')
    if fr is not None and len(fr) == n_chunks:
        return np.asarray(fr, np.int64)
    return np.arange(n_chunks, dtype=np.int64) * int(chunk_n)


def stage_done_steps(z: dict) -> List[int]:
    """Policy step at which every sub-task predicate is first true (stage_values (T, S), t (T,)); settling rows (t < 0)
    are ignored (FABLE-REVIEW: viz_method.py takes the first true row including the settling rows)."""
    if 'stage_values' not in z or 't' not in z:
        return []
    sv = np.asarray(z['stage_values'], bool)
    tt = np.asarray(z['t']).reshape(-1)
    if sv.ndim != 2 or len(sv) != len(tt):
        return []
    pol = tt >= 0
    out = []
    for j in range(sv.shape[1]):
        hit = np.flatnonzero(sv[:, j] & pol)
        if len(hit):
            out.append(int(tt[hit[0]]))
    return out


def progress_data(meta: dict, z: dict) -> dict:
    """Panel (a) data of one trial: attention A (calls, n_chunks) at the call steps t (attn_t), p_t and its chunk-axis
    image (p_y; ksp_compiled['p'] when it has one entry per chunk, else viz_method.chunk_axis_p of the ksp11 candidates),
    the sub-task completions, the prompt frame of every chunk and the candidates (chunk, kind)."""
    if 'attn_chunks' not in z:
        raise ValueError('trial has no attn_chunks (evaluate with --log-attention)')
    A = np.asarray(z['attn_chunks'], float)
    if A.ndim != 2 or not len(A):
        raise ValueError(f'attn_chunks must be (calls, n_chunks), got {A.shape}')
    n = int(A.shape[1])
    t = np.asarray(z['attn_t'], float).reshape(-1) if 'attn_t' in z else np.arange(len(A), dtype=float)
    if len(t) != len(A):
        raise ValueError(f'attn_t has {len(t)} entries for {len(A)} calls')
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    dt = dt if dt > 0 else 1.0
    comp = meta.get('ksp_compiled') or {}
    kc = comp.get('ksp11') or {}
    p, pt, src = progress_trace(z)
    if p is not None and pt is None:
        pt = t if len(t) == len(p) else t[0] + dt * np.arange(len(p))
    cp = comp.get('p')
    chunk_p = np.asarray(cp, float).reshape(-1) if cp is not None and len(cp) == n else None
    p_y, p_map = None, None
    if p is not None:
        if chunk_p is not None:
            p_y, p_map = p_to_chunk_axis(p, chunk_p), 'ksp_compiled.p'
        elif kc.get('chunks') and kc.get('p') is not None and len(kc['p']) == len(kc['chunks']):
            chs, pv = chunk_axis_p(kc, n)
            p_y, p_map = np.interp(p, pv, chs), 'ksp11 candidates (viz_method.chunk_axis_p)'
    tt = np.asarray(z['t']).reshape(-1) if 't' in z else np.zeros(0)
    t_max = max(float(tt.max()) + 1.0 if len(tt) else 0.0, float(t[-1] + dt))
    cands = [(int(c), str(k)) for c, k in zip(kc.get('chunks') or [], kc.get('kinds') or [])]
    return dict(A=A, t=t, dt=dt, n=n, p=p, p_t=pt, p_y=p_y, p_src=src, p_map=p_map, chunk_p=chunk_p,
                stage_done=stage_done_steps(z), frame_idx=chunk_frame_index(meta, n), cands=cands, t_max=t_max,
                success=meta.get('success'))


def trial_caption(meta: dict, path=None) -> dict:
    """What a caption needs: task (from the trial path's directory), init, condition, relocation applied, success."""
    task = Path(path).parent.name.replace('_demo', '') if path is not None else meta.get('task_uid')
    rel = meta.get('relocation') or {}
    return dict(task=task, init=meta.get('init_index'), condition=meta.get('condition'),
                relocated=bool(rel.get('applied')) if isinstance(rel, dict) else None, success=meta.get('success'),
                prompt=meta.get('prompt_episode_uid'))


# ---------------------------------------------------------------------------------------------- geometry (pure)
def crop_box(model: int = MODEL_FRAME, crop_ratio: float = CROP_RATIO, crop_size: Optional[int] = None):
    """(side, offset) of BPP's eval CenterCrop = ksp11.spatial.center_crop_box -> (212, 6) for 224 / 0.95."""
    side = int(int(model) * float(crop_ratio)) if crop_size is None else int(crop_size)
    return side, int(round((int(model) - side) / 2.0))


def pixel_of_corr(xy, crop_size: Optional[int] = None, src: int = LABEL_FRAME, model: int = MODEL_FRAME) -> np.ndarray:
    """Normalised corr coordinates (..., 2) in [0, 1) of the centre-cropped corr frame (the frame of ksp11_m / ksp11_e;
    patch centres (j + 0.5) / G) -> upright `src` label-frame pixels (u col, v row) = ksp11.spatial.pixel_of_corr_coords
    (corr_px = 1). FABLE-REVIEW: viz_method.py draws m * 256 (the crop ignored, <= 7 px off at the border)."""
    side, off = crop_box(model, CROP_RATIO, crop_size)
    return (np.asarray(xy, float) * float(side) + off) * (float(src) / float(model))


def corr_of_pixel(px, crop_size: Optional[int] = None, src: int = LABEL_FRAME, model: int = MODEL_FRAME):
    """Inverse of pixel_of_corr = ksp11.spatial.ee_coords: (x_n (..., 2), inside the crop (...,))."""
    side, off = crop_box(model, CROP_RATIO, crop_size)
    xn = (np.asarray(px, float) * (float(model) / float(src)) - off) / float(side)
    with np.errstate(invalid='ignore'):
        inside = np.isfinite(xn).all(-1) & (xn >= 0.0).all(-1) & (xn < 1.0).all(-1)
    return xn, inside


def corr_extent(crop_size: Optional[int] = None) -> Tuple[float, float]:
    """Label-frame pixel span [x0, x1] of the corr grid (the heat map's imshow extent: (x0, x1, x1, x0))."""
    a = pixel_of_corr(np.zeros(2), crop_size)
    b = pixel_of_corr(np.ones(2), crop_size)
    return float(a[0]), float(b[0])


def load_camera(path) -> Tuple[np.ndarray, int]:
    """The constant agentview camera (tools/ksp11/labels.py camera; the encoder's corr_camera, e.g.
    $AUD/k11_labels/cam_agentview_chain.npz) -> (P (4, 4) world -> homogeneous pixel of the upright frame, image_size);
    the checks of ksp11.spatial.load_camera."""
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f'camera {str(path)!r}: no such file')
    with np.load(p, allow_pickle=False) as z:
        if CAMERA_FIELD not in z.files:
            raise ValueError(f'camera {p}: no {CAMERA_FIELD!r} (fields {sorted(z.files)})')
        P = np.asarray(z[CAMERA_FIELD], np.float64)
        size = int(np.asarray(z['image_size']).reshape(-1)[0]) if 'image_size' in z.files else LABEL_FRAME
    if P.shape != (4, 4) or not np.isfinite(P).all() or size <= 0:
        raise ValueError(f'camera {p}: {CAMERA_FIELD} must be a finite (4, 4) matrix and image_size > 0')
    return P, size


def project_points(P, xyz) -> np.ndarray:
    """World points (..., 3) -> pixels (..., 2) (x / z, y / z of P [p, 1]; the upright frame) = ksp11.spatial.project_ee;
    NaN behind the camera."""
    p = np.asarray(xyz, float)
    M = np.asarray(P, float)
    h = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ M.T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = h[..., :2] / h[..., 2:3]
        ok = np.isfinite(uv).all(-1) & (h[..., 2] > 0)
    return np.where(ok[..., None], uv, np.nan)


def camera_jacobian_xy(P, p_world, h: float = 1e-3) -> np.ndarray:
    """(2, 2) d(u, v) / d(x, y) (pixels per metre) of the projection at a world point (central differences): the local
    affine map from a horizontal world displacement to the image plane."""
    p = np.asarray(p_world, float).reshape(3)
    J = np.zeros((2, 2))
    for k in range(2):
        e = np.zeros(3)
        e[k] = h
        J[:, k] = (project_points(P, p + e) - project_points(P, p - e)) / (2.0 * h)
    return J


# ---------------------------------------------------------------------------------------------- panel (d) data
def rows_of_steps(z: dict, steps) -> Optional[np.ndarray]:
    """Per-step row of every policy step (the first row with t == step, else the last policy row before it); None
    without the per-step t."""
    if 't' not in z:
        return None
    tt = np.asarray(z['t']).reshape(-1)
    out = []
    for s in np.asarray(steps).reshape(-1):
        hit = np.flatnonzero(tt == s)
        if len(hit):
            out.append(int(hit[0]))
            continue
        before = np.flatnonzero((tt >= 0) & (tt <= s))
        out.append(int(before[-1]) if len(before) else int(np.argmax(tt >= 0)))
    return np.asarray(out, np.int64)


def _v13_pick(kinds, p_c, kap_i, finite_i, p_t_i, closed_i) -> int:
    want = 'release' if closed_i else 'grasp'
    ok = [j for j in range(len(kinds)) if kinds[j] == want and finite_i[j] and p_c[j] >= p_t_i - V13_BACK]
    if not ok:
        return -1
    pmin = min(p_c[j] for j in ok)
    near = [j for j in ok if p_c[j] - pmin <= 1e-6]
    return int(max(near, key=lambda j: kap_i[j] if np.isfinite(kap_i[j]) else -np.inf))


def resolve_active(z: dict, kinds: Sequence[str], m: np.ndarray, kappa: np.ndarray, *, p_c=None, p_t=None,
                   cand: Optional[int] = None) -> Tuple[np.ndarray, str]:
    """(calls,) candidate index of the active key state per call (-1 = none; the trace's candidate axis = ksp11_m's
    axis 1, aligned with ksp11_kind / ksp_compiled['ksp11']['kinds']) and the rule used. FABLE-REVIEW (M7's v13 keys
    are not merged yet):
      cand given -> that candidate;
      ksp11_servo_active integer (calls,) -> the index (-1 = none); a float array of whole numbers with a negative /
        NaN entry or a value > 1 is read the same way, a float 0 / 1 array as the flag below;
      ksp11_servo_active (calls, C) weights / mask -> its argmax (none where every entry is <= 0);
      ksp11_servo_closed (calls,) (+ a boolean ksp11_servo_active flag blanking the inactive calls) -> the v13 rule
        reconstructed: closed -> the next release, open -> the next grasp (kind match, p_c >= p_t - 0.25, the
        smallest p_c, ties -> the largest kappa);
      otherwise (v11 / v12) the explicit candidate with the largest finite kappa.
    Calls without a finite m for the chosen candidate -> -1."""
    C, Cn = kappa.shape
    finite = np.isfinite(m).all(-1) & np.isfinite(kappa)
    if cand is not None:
        if not 0 <= int(cand) < Cn:
            raise ValueError(f'--cand {cand}: the trace has {Cn} candidates')
        return np.where(finite[:, int(cand)], int(cand), -1).astype(np.int64), f'fixed candidate {int(cand)}'
    flag = None
    a = z.get('ksp11_servo_active')
    if a is not None:
        a = np.asarray(a)
        if a.ndim == 1 and len(a) == C and a.dtype.kind == 'f':
            fin = np.isfinite(a)
            if np.all(a[fin] == np.round(a[fin])) and (not fin.all() or (a < 0).any() or (a > 1).any()):
                a = np.where(fin, a, -1).astype(np.int64)      # an index stored as float (NaN / -1 = none)
            else:
                a = a > 0.5                                    # a 0 / 1 activity flag stored as float
        if a.ndim == 1 and len(a) == C and a.dtype.kind in 'iu':
            act = np.where((a >= 0) & (a < Cn), a, -1).astype(np.int64)
            act = np.where(act >= 0, act, -1)
            ok = np.array([act[i] >= 0 and finite[i, act[i]] for i in range(C)])
            return np.where(ok, act, -1), 'ksp11_servo_active (index)'
        if a.ndim == 2 and a.shape == (C, Cn):
            w = np.where(np.isfinite(a.astype(float)), a.astype(float), -np.inf)
            idx = np.argmax(w, 1)
            has = (w > 0).any(1) & finite[np.arange(C), idx]
            return np.where(has, idx, -1).astype(np.int64), 'ksp11_servo_active (weights over candidates)'
        if a.ndim == 1 and len(a) == C and a.dtype.kind == 'b':
            flag = a.astype(bool)
    closed = z.get('ksp11_servo_closed')
    if closed is not None and p_c is not None and p_t is not None:
        closed = np.asarray(closed).reshape(-1).astype(bool)
        if len(closed) == C and len(p_t) == C:
            act = np.array([_v13_pick(kinds, p_c, kappa[i], finite[i], float(p_t[i]), bool(closed[i]))
                            for i in range(C)], np.int64)
            if flag is not None:
                act = np.where(flag, act, -1)
            return act, 'v13 rule reconstructed (ksp11_servo_closed, p_t, p_c)'
    kap = np.where(finite, kappa, -np.inf)
    idx = np.argmax(kap, 1)
    act = np.where(np.isfinite(kap[np.arange(C), idx]), idx, -1).astype(np.int64)
    if flag is not None:
        act = np.where(flag, act, -1)
    return act, 'largest kappa'


def match_heat_calls(H: dict, m_log: np.ndarray, corr_cands: Sequence[int], atol: float = 1e-5) -> List[int]:
    """viz_heat.py's matching: the recorded correspond calls of heat_calls.npz (eval_heat.py, --n-envs 1) with the
    explicit-candidate count C_e, in order; every policy call -> the next recorded call whose m_soft equals the logged
    ksp11_m[:, corr_cands] (NaN-equal, atol) - robust to the wrist calls and to other trials in the same file."""
    cc = [int(c) for c in corr_cands]
    if not cc:
        raise ValueError('the trial has no explicit candidates (ksp_compiled.ksp11.corr_cands)')
    q = H['q']
    pool = [i for i in range(len(q)) if np.asarray(q[i]).ndim == 3 and np.asarray(q[i]).shape[1] == len(cc)]
    idx, pos = [], 0
    for t in range(len(m_log)):
        want = np.asarray(m_log[t], float)[cc]
        hit = None
        while pos < len(pool):
            i = pool[pos]
            pos += 1
            if np.allclose(np.asarray(H['m_soft'][i], float)[0], want, atol=atol, equal_nan=True):
                hit = i
                break
        if hit is None:
            raise ValueError(f'call {t}: no recorded correspond call matches the logged ksp11_m (a heat file of another '
                             f'eval, or not --n-envs 1?)')
        idx.append(hit)
    return idx


def heat_maps(H: dict, idx: Sequence[int]) -> np.ndarray:
    """(calls, C_e, G, G) dual-softmax match distribution p = q / kappa (kappa = sum_u q_u) of the matched calls."""
    out = []
    for i in idx:
        q = np.asarray(H['q'][i], float)[0]
        G = int(np.asarray(H['grid'][i]).reshape(-1)[0])
        p = q / np.clip(q.sum(-1, keepdims=True), 1e-12, None)
        out.append(p.reshape(len(p), G, G))
    return np.stack(out)


def corr_data(meta: dict, z: dict, *, heat: Optional[dict] = None, camera=None, cand: Optional[int] = None) -> dict:
    """Panel (d) data of one trial: call steps, m / kappa per candidate, kinds, the active candidate per call
    (resolve_active), the end effector e per call (normalised corr coordinates; ksp11_e / ksp11_e_valid, else the camera
    projection of the logged eef_pos at the call's row), the servo shift (ksp11_servo_shift) and the camera's image
    Jacobian at the end effector (servo arrow), the matched heat maps (heat = the loaded heat_calls.npz)."""
    for k in ('ksp11_t', 'ksp11_m', 'ksp11_kappa'):
        if k not in z:
            raise ValueError(f'trial has no {k} (a ksp11 slow-path trace is needed: --policy-kind ksp11, slow on)')
    kc = (meta.get('ksp_compiled') or {}).get('ksp11') or {}
    t = np.asarray(z['ksp11_t']).reshape(-1).astype(np.int64)
    m = np.asarray(z['ksp11_m'], float)
    kap = np.asarray(z['ksp11_kappa'], float)
    C, Cn = kap.shape
    if m.shape != (C, Cn, 2) or len(t) != C:
        raise ValueError(f'ksp11_m {m.shape} / ksp11_kappa {kap.shape} / ksp11_t {t.shape} do not agree')
    kinds = [str(k) for k in (kc.get('kinds') or [])]
    if len(kinds) != Cn:
        codes = np.asarray(z.get('ksp11_kind', []), np.int64).reshape(-1)
        kinds = ([TRACE_KIND_NAMES[c] if 0 <= c < len(TRACE_KIND_NAMES) else 'random' for c in codes]
                 if len(codes) == Cn else ['random'] * Cn)
    p_c = np.asarray(kc['p'], float) if kc.get('p') is not None and len(kc['p']) == Cn else None
    p, pt, _ = progress_trace(z)
    p_calls = None
    if p is not None:
        p_calls = p if len(p) == C else (np.interp(t, pt, p) if pt is not None else None)
    active, rule = resolve_active(z, kinds, m, kap, p_c=p_c, p_t=p_calls, cand=cand)
    rows = rows_of_steps(z, t)
    eef = np.asarray(z['eef_pos'], float)[rows] if 'eef_pos' in z and rows is not None else None
    P = size = None
    if camera is not None:
        P, size = camera
    e = e_ok = e_src = None
    if 'ksp11_e' in z:
        e = np.asarray(z['ksp11_e'], float).reshape(C, 2)
        e_ok = (np.asarray(z['ksp11_e_valid'], bool).reshape(-1) if 'ksp11_e_valid' in z else np.ones(C, bool))
        e_ok = e_ok & np.isfinite(e).all(-1)
        e_src = 'trace ksp11_e'
    elif P is not None and eef is not None:
        px = project_points(P, eef) * (float(LABEL_FRAME) / float(size))
        e, _ = corr_of_pixel(px)
        e_ok = np.isfinite(e).all(-1)
        e_src = 'camera projection of eef_pos'
    shift = np.asarray(z['ksp11_servo_shift'], float).reshape(C, -1) if 'ksp11_servo_shift' in z else None
    J = None
    if shift is not None and P is not None and eef is not None:
        J = np.stack([camera_jacobian_xy(P, q) for q in eef]) * (float(LABEL_FRAME) / float(size))
    cc = [int(c) for c in (kc.get('corr_cands') or [])]
    hm = heat_maps(heat, match_heat_calls(heat, m, cc)) if heat is not None else None
    call_dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    return dict(t=t, m=m, kappa=kap, kinds=kinds, active=active, rule=rule, e=e, e_ok=e_ok, e_src=e_src, shift=shift,
                J=J, heat=hm, corr_cands=cc, call_dt=max(call_dt, 1.0))


def choose_calls(cd: dict, n_calls: int = 4, steps=None) -> List[int]:
    """Call indices to draw: the calls nearest to `steps` (env steps) or n_calls evenly spaced over the calls with an
    active key state (all calls when none has one)."""
    t = cd['t']
    if steps:
        out = []
        for s in steps:
            i = int(np.argmin(np.abs(t - int(s))))
            if i not in out:
                out.append(i)
        return out
    ok = np.flatnonzero(cd['active'] >= 0)
    if not len(ok):
        ok = np.arange(len(t))
    sel = np.unique(np.linspace(0, len(ok) - 1, max(1, min(int(n_calls), len(ok)))).round().astype(int))
    return [int(ok[i]) for i in sel]


def _heat_rgba(h, alpha_max: float = 0.8) -> np.ndarray:
    """(G, G) map -> RGBA (inferno, alpha ~ value as viz_heat.overlay; a uniform map -> faint)."""
    h = np.asarray(h, float)
    span = float(np.ptp(h))
    hn = (h - h.min()) / span if span > 1e-12 else np.zeros_like(h)
    rgba = _cmap('inferno')(hn)
    rgba[..., 3] = np.clip(hn * 1.1, 0.0, alpha_max) if span > 1e-3 * max(float(h.max()), 1e-12) else 0.12
    return rgba


# ================================================================================================ method panels
def _attention_heat(ax, d: dict, label: str, vmax: float, t_max: float, with_p: bool = True):
    A, t, dt = d['A'], d['t'], d['dt']
    xe = np.r_[t, t[-1] + dt].astype(float)
    ye = np.arange(d['n'] + 1, dtype=float) - 0.5
    mesh = ax.pcolormesh(xe, ye, A.T, cmap=_cmap('magma'), vmin=0.0, vmax=vmax, shading='flat', rasterized=True)
    mesh.set_gid('attention')
    xc = (xe[:-1] + xe[1:]) / 2.0
    ax.plot(xc, A.argmax(1), ls='none', marker='o', ms=1.7, mfc='white', mec='black', mew=0.3, zorder=4, gid='argmax')
    drew_p = False
    if with_p and d['p_y'] is not None:
        ax.plot(np.asarray(d['p_t'], float) + dt / 2.0, d['p_y'], color=P_COLOR, lw=1.2, zorder=5, gid='p_t',
                path_effects=_stroke(2.4))
        drew_p = True
    for s in d['stage_done']:
        ax.axvline(s, color='white', lw=0.8, ls=(0, (3.0, 2.0)), zorder=3, gid='stage_done', path_effects=_stroke(1.8))
    ax.set_xlim(0, t_max)
    ax.set_ylim(-0.5, d['n'] - 0.5)
    step = max(1, int(round(d['n'] / 6.0)))
    ax.set_yticks(list(range(0, d['n'], step)))
    ax.set_ylabel('Prompt chunk')
    ax.text(0.006, 0.955, label, transform=ax.transAxes, ha='left', va='top', color='white', fontsize=7,
            fontweight='bold', path_effects=_stroke(1.6), zorder=6)
    return mesh, drew_p


def fig_progress(meta: dict, z: dict, prompt_frames, out=None, *, compare=None, label: str = 'ours',
                 compare_label: str = 'BPP', strip_every: Optional[int] = None, mark_candidates: bool = False,
                 widths='both', keep: bool = False, dpi: int = 300) -> dict:
    """Method panel (a) of one trial (meta, z = load_trial(...)): the prompt strip (prompt_frames (T, H, W, 3) upright,
    e.g. viz_method.prompt_frames; the frame of chunk c = chunk_frame_index), the policy's attention over the prompt
    chunks per call (attn_chunks heat map; white dots = argmax), the world-layer progress p_t on the chunk axis
    (progress_data) and the sub-task completions (dashes); compare = (meta, z) of a second trial (e.g. BPP on the same
    task / init) drawn below on the same colour scale. strip_every: show every k-th chunk (default: <= 8 thumbnails at
    1 column, <= 16 at 2); mark_candidates: border the ksp11 candidate chunks in their kind colour."""
    d = progress_data(meta, z)
    d2 = progress_data(*compare) if compare is not None else None
    pf = prompt_frames
    if pf is None or not len(pf):
        raise ValueError('fig_progress: no prompt frames')
    vmax = max(float(np.nanmax(d['A'])), float(np.nanmax(d2['A'])) if d2 is not None else 0.0)
    vmax = vmax if vmax > 0 else 1.0
    t_max = max(d['t_max'], d2['t_max'] if d2 is not None else 0.0)

    def draw(width):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
        single = width == 'single'
        W = WIDTHS[width]
        n = d['n']
        max_show = 8 if single else 16
        every = int(strip_every) if strip_every else max(1, math.ceil(n / max_show))
        show = list(range(0, n, every))
        TH, GAP = 96, 8
        strip = np.full((TH, len(show) * (TH + GAP) - GAP, 3), 255, np.uint8)
        for i, c in enumerate(show):
            fi = int(np.clip(d['frame_idx'][c], 0, len(pf) - 1))
            strip[:, i * (TH + GAP): i * (TH + GAP) + TH] = _resize(np.asarray(pf[fi])[..., :3], TH)
        n_heat = 2 if d2 is not None else 1
        ax_w = W - (0.45 if single else 0.5)
        strip_h = ax_w * TH / strip.shape[1] + (0.26 if d['chunk_p'] is not None else 0.16)
        heat_h = 1.0 if single else 1.1
        leg_h = 0.5 if single else 0.34
        fig = new_figure(W, strip_h + n_heat * heat_h + leg_h)
        gs = fig.add_gridspec(2 + n_heat, 1, height_ratios=[strip_h] + [heat_h] * n_heat + [leg_h])
        ax_s = fig.add_subplot(gs[0, 0])
        ax_s.imshow(strip, interpolation='bilinear')
        ax_s.set_xticks([i * (TH + GAP) + (TH - 1) / 2.0 for i in range(len(show))])
        if d['chunk_p'] is not None:
            ax_s.set_xticklabels([f"c{c}\n{d['chunk_p'][c]:.2f}" for c in show], fontsize=6)
        else:
            ax_s.set_xticklabels([f'c{c}' for c in show], fontsize=6)
        ax_s.tick_params(length=0, pad=1)
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(False)
        n_marked = 0
        if mark_candidates:
            for ch, kind in d['cands']:
                if ch in show:
                    i = show.index(ch)
                    ax_s.add_patch(Rectangle((i * (TH + GAP) - 0.5, -0.5), TH, TH, fill=False, lw=1.3,
                                             ec=KIND_COLORS.get(kind, '#000000'), gid=f'cand:{kind}'))
                    n_marked += 1
        ax_h = fig.add_subplot(gs[1, 0])
        mesh, drew_p = _attention_heat(ax_h, d, label, vmax, t_max)
        last = ax_h
        drew_p2 = False
        if d2 is not None:
            ax_h2 = fig.add_subplot(gs[2, 0], sharex=ax_h)
            _, drew_p2 = _attention_heat(ax_h2, d2, compare_label, vmax, t_max)
            ax_h.tick_params(labelbottom=False)
            last = ax_h2
        last.set_xlabel('Env step')
        handles = [Line2D([], [], ls='none', marker='o', ms=3, mfc='white', mec='black', mew=0.4)]
        texts = ['attention argmax']
        if drew_p or drew_p2:
            handles.append(Line2D([], [], color=P_COLOR, lw=1.2, path_effects=_stroke(2.4)))
            texts.append('progress $p_t$ (chunk axis)')
        if d['stage_done'] or (d2 is not None and d2['stage_done']):
            handles.append(Line2D([], [], color='white', lw=0.8, ls=(0, (3.0, 2.0)), path_effects=_stroke(1.8)))
            texts.append('sub-task completed')
        lax = fig.add_subplot(gs[-1, 0])
        lax.axis('off')
        lax.legend(handles, texts, loc='center left', ncol=1 if single else 3, frameon=False,
                   bbox_to_anchor=(0.0, 0.5))
        # the colour bar as an inset of the legend row: outside the layout solver (a thin gridspec row collapses it)
        cax = lax.inset_axes([0.64, 0.58, 0.34, 0.2] if single else [0.74, 0.58, 0.25, 0.22])
        cb = fig.colorbar(mesh, cax=cax, orientation='horizontal')
        cb.set_label('Attention', fontsize=6.5, labelpad=1)
        cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
        cb.outline.set_linewidth(0.4)
        counts = dict(n_chunks=n, strip=show, heat_rows=n_heat, calls=int(len(d['t'])), p_line=drew_p,
                      p_src=d['p_src'], p_map=d['p_map'], stage_done=d['stage_done'], candidates_marked=n_marked,
                      compare_p_line=drew_p2)
        return fig, counts
    return _render(draw, widths, out, keep, dpi)


def fig_corr(meta: dict, z: dict, frames: Optional[dict], out=None, *, heat: Optional[dict] = None, camera=None,
             cand: Optional[int] = None, calls: Optional[Sequence[int]] = None, n_calls: int = 4, steps=None,
             servo_m_per_unit: float = 0.05, servo_steps: Optional[float] = None, servo_gain: float = 1.0,
             data: Optional[dict] = None, widths='both', keep: bool = False, dpi: int = 300) -> dict:
    """Method panel (d): the current frame at K policy calls (frames {env step: upright (H, W, 3)}, e.g.
    viz_method.replay_frames at cd['t'][calls]) with the active key state (corr_data / resolve_active): its matcher heat
    on the corr crop (heat = np.load(heat_calls.npz)) and m (+), else m as a circle of radius ~ kappa; the end
    effector e (x); the arrow Delta = m - e (white); and, when the trace has ksp11_servo_shift and a camera is given,
    the servo shift as a green arrow from e: FABLE-REVIEW approximation - the shift's dims 0, 1 are the normalised
    OSC position command (dx, dy in the world / robot-base axes), taken as raw units (BPP's normaliser assumed the
    identity on them) x servo_m_per_unit (0.05 m: OSC output_max) x servo_steps (default: the call spacing = the
    executed action steps per call) = the commanded extra displacement over one executed chunk, mapped by the
    camera's local affine (image Jacobian at the logged end effector); servo_gain only lengthens the drawn arrow (it
    is printed in the legend when != 1)."""
    cd = data if data is not None else corr_data(meta, z, heat=heat, camera=camera, cand=cand)
    calls = list(calls) if calls is not None else choose_calls(cd, n_calls, steps)
    if not calls:
        raise ValueError('fig_corr: no call to draw')
    frames = frames or {}
    n_steps = float(servo_steps) if servo_steps else float(cd['call_dt'])
    gain = float(servo_gain)
    x0, x1 = corr_extent()

    def draw(width):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, FancyArrowPatch
        single = width == 'single'
        K = len(calls)
        ncol = K if (not single or K <= 3) else int(math.ceil(K / 2.0))
        nrow = int(math.ceil(K / float(ncol)))
        W = WIDTHS[width]
        cell = (W - 0.08) / ncol
        leg_h = 0.42 if single else 0.3
        fig = new_figure(W, nrow * (cell + 0.17) + leg_h)
        gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[cell] * nrow + [leg_h])
        S = float(LABEL_FRAME)
        pt_per_px = cell * 72.0 / S

        def head(length_px):                         # arrow head ~ its length (a short arrow is not all head)
            return float(np.clip(0.45 * length_px * pt_per_px, 2.5, 7.0))
        c: dict = dict(panels=K, steps=[], kinds=[], heat=0, circles=0, delta=0, servo=0, servo_zero=0,
                       missing_frames=[], rule=cd['rule'], e_src=cd['e_src'],
                       servo_status='absent' if cd['shift'] is None else (
                           'camera Jacobian' if cd['J'] is not None else 'skipped: no camera / eef_pos'))
        kinds_seen: List[str] = []
        for k, i in enumerate(calls):
            ax = fig.add_subplot(gs[k // ncol, k % ncol])
            step = int(cd['t'][i])
            c['steps'].append(step)
            img = frames.get(step)
            if img is not None:
                ax.imshow(np.asarray(img)[..., :3], extent=(0, S, S, 0), interpolation='bilinear')
            else:
                ax.set_facecolor('#EEEEEE')
                ax.text(S / 2, S / 2, 'no frame', ha='center', va='center', fontsize=6, color='#777777')
                c['missing_frames'].append(step)
            a = int(cd['active'][i])
            kind = cd['kinds'][a] if a >= 0 else None
            c['kinds'].append(kind)
            col = KIND_COLORS.get(kind, '#000000')
            m_ok = a >= 0 and bool(np.isfinite(cd['m'][i, a]).all())
            mx = my = None
            if m_ok:
                mx, my = pixel_of_corr(cd['m'][i, a])
                if kind not in kinds_seen:
                    kinds_seen.append(kind)
                j = cd['corr_cands'].index(a) if cd['heat'] is not None and a in cd['corr_cands'] else None
                if j is not None:
                    ax.imshow(_heat_rgba(cd['heat'][i, j]), extent=(x0, x1, x1, x0), interpolation='bilinear',
                              zorder=2, gid='heat')
                    ax.plot([mx], [my], marker='+', ms=7, mew=1.6, color=col, zorder=5, gid='m',
                            path_effects=_stroke(2.8, 'white'))
                    c['heat'] += 1
                else:
                    kap = float(np.clip(cd['kappa'][i, a], 0.0, 1.0))
                    ax.add_patch(Circle((mx, my), 5.0 + 40.0 * kap, fill=False, ec=col, lw=1.4, zorder=5,
                                        gid='m_circle', path_effects=_stroke(2.4, 'white')))
                    ax.plot([mx], [my], marker='o', ms=1.8, color=col, zorder=5, gid='m')
                    c['circles'] += 1
            e_ok = cd['e'] is not None and bool(cd['e_ok'][i])
            if e_ok:
                ex, ey = pixel_of_corr(cd['e'][i])
                ax.plot([ex], [ey], ls='none', marker='X', ms=4.2, mfc='white', mec='black', mew=0.5, zorder=7, gid='e')
                if m_ok:
                    ax.add_patch(FancyArrowPatch((ex, ey), (mx, my), arrowstyle='-|>',
                                                 mutation_scale=head(float(np.hypot(mx - ex, my - ey))), lw=1.0,
                                                 color='white', shrinkA=2, shrinkB=2, zorder=6, gid='delta',
                                                 path_effects=_stroke(2.2)))
                    c['delta'] += 1
                if cd['shift'] is not None and cd['J'] is not None:
                    v = gain * (cd['J'][i] @ (cd['shift'][i, :2] * float(servo_m_per_unit) * n_steps))
                    if np.isfinite(v).all() and float(np.hypot(*v)) >= 0.5:
                        ax.add_patch(FancyArrowPatch((ex, ey), (ex + v[0], ey + v[1]), arrowstyle='-|>',
                                                     mutation_scale=head(float(np.hypot(*v))), lw=1.5,
                                                     color=SERVO_COLOR, shrinkA=0, shrinkB=0, zorder=8, gid='servo',
                                                     path_effects=_stroke(2.6)))
                        c['servo'] += 1
                    else:
                        c['servo_zero'] += 1
            ax.set_xlim(0, S)
            ax.set_ylim(S, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
            ttl = f't = {step}' + (f' · {kind.replace("_", " ")}' if kind else '')
            if m_ok and cd['heat'] is None:
                ttl += f' (κ = {float(cd["kappa"][i, a]):.2f})'
            ax.set_title(ttl, fontsize=7, pad=2)
        handles, texts = [], []
        for kd in kinds_seen:
            if c['heat']:
                handles.append(Line2D([], [], ls='none', marker='+', ms=6, mew=1.5, color=KIND_COLORS.get(kd, '#000000')))
            else:
                handles.append(Line2D([], [], ls='none', marker='o', ms=5, mfc='none', mew=1.2,
                                      mec=KIND_COLORS.get(kd, '#000000')))
            texts.append(f"m: {kd.replace('_', ' ')}")
        if c['heat']:
            handles.append(Line2D([], [], ls='none', marker='s', ms=5, mfc=_cmap('inferno')(0.75), mec='none'))
            texts.append('match heat')
            if c['circles']:                        # some panels without a heat map (candidate outside corr_cands)
                handles.append(Line2D([], [], ls='none', marker='o', ms=5, mfc='none', mew=1.2, mec='#555555'))
                texts.append('m without heat (size ∝ κ)')
        if cd['e'] is not None:
            handles.append(Line2D([], [], ls='none', marker='X', ms=4.5, mfc='white', mec='black', mew=0.5))
            texts.append('end effector e')
        if c['delta']:
            handles.append(Line2D([], [], color='white', lw=1.0, marker='>', ms=3.5, path_effects=_stroke(2.2)))
            texts.append('Δ = m − e')
        if c['servo']:
            handles.append(Line2D([], [], color=SERVO_COLOR, lw=1.5, marker='>', ms=3.5, path_effects=_stroke(2.6)))
            texts.append(f'servo shift over {n_steps:g} steps' + (f' (×{gain:g})' if gain != 1.0 else ''))
        _legend_axis(fig, gs[nrow, :], handles, texts, 3 if single else min(len(handles), 6) or 1)
        return fig, c
    res = _render(draw, widths, out, keep, dpi)
    res['calls'] = calls
    return res


# ---------------------------------------------------------------------------------------------- data generation
IMG_KEYS = ('agentview_rgb_256', 'agentview_rgb')


def _attr_str(v):
    return v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)


def read_demo(path, key: str, every: int = 40) -> dict:
    """One demo of a LIBERO-format HDF5 (canonical_256 / canonical_256_aug100, or the 128 files): its frames every
    `every` steps and the last one (obs/agentview_rgb_256, else obs/agentview_rgb; stored upside down -> flipped, as
    viz_method.prompt_frames / gen_aug_demos.grid_png), obs/ee_pos (T, 3) and the gen_aug_demos.py attributes aug_meta
    (JSON) / aug_name (render256.py copies every attribute into the 256 files)."""
    import h5py
    with h5py.File(str(path), 'r') as f:
        if 'data' not in f or key not in f['data']:
            raise KeyError(f'{path}: no data/{key}')
        g = f['data'][key]
        obs = g['obs']
        ik = next((k for k in IMG_KEYS if k in obs), None)
        if ik is None:
            raise KeyError(f'{path}:{key}: none of {IMG_KEYS} in obs')
        ds = obs[ik]
        T = int(ds.shape[0])
        steps = sorted(set(range(0, T, max(1, int(every)))) | {T - 1})
        frames = {s: np.asarray(ds[s])[::-1].copy() for s in steps}
        ee = np.asarray(obs['ee_pos'], float) if 'ee_pos' in obs else None
        attrs = {k: _attr_str(g.attrs[k]) for k in ('aug_meta', 'aug_name') if k in g.attrs}
    meta = json.loads(attrs['aug_meta']) if 'aug_meta' in attrs else None
    return dict(path=str(path), key=key, T=T, frames=frames, ee_pos=ee, image_key=ik, aug_meta=meta,
                aug_name=attrs.get('aug_name'))


def find_aug_key(path, aug_name: str) -> str:
    """The demo key of the child whose aug_name attribute is aug_name (e.g. demo_3_aug01 -> demo_100301)."""
    import h5py
    with h5py.File(str(path), 'r') as f:
        for k, g in f['data'].items():
            if 'aug_name' in g.attrs and _attr_str(g.attrs['aug_name']) == aug_name:
                return k
    raise KeyError(f'{path}: no demo with aug_name {aug_name!r}')


def aug_meta_from_manifest(manifest, key: str) -> Optional[dict]:
    """The manifest episode of a child (gen_aug_demos.write_task: aug_name / aug_distance / aug_mode / aug_of) as an
    aug_meta-like dict (distance, mode, src_demo, aug_name); None when absent."""
    m = json.loads(Path(manifest).read_text())
    for ep in m.get('episodes', []):
        if ep.get('demo_key') == key:
            return dict(distance=ep.get('aug_distance'), mode=ep.get('aug_mode'), src_demo=ep.get('aug_of'),
                        aug_name=ep.get('aug_name'))
    return None


def aug_caption(meta: dict) -> str:
    """'relocated <objects> by 5 cm (dx = +3.5, dy = -3.6 cm), toward the robot, independent' from an aug_meta."""
    meta = meta or {}
    parts = []
    moved = meta.get('relocated') or []
    d = meta.get('distance', meta.get('aug_distance'))
    head = 'relocated ' + (' + '.join(str(o) for o in moved) if moved else 'the object')
    if _finite(d):
        head += f' by {100.0 * float(d):g} cm'
    delta = meta.get('delta')
    if delta is not None and len(delta) >= 2 and all(_finite(v) for v in delta[:2]):
        head += f' (Δx = {100.0 * float(delta[0]):+.1f} cm, Δy = {100.0 * float(delta[1]):+.1f} cm)'
    parts.append(head)
    dirn = meta.get('direction')
    if dirn:
        parts.append({'toward': 'toward the robot', 'away': 'away from the robot'}.get(dirn, str(dirn)))
    mode = meta.get('mode', meta.get('aug_mode'))
    if mode:
        parts.append(str(mode) + (' (object + landmark)' if mode == 'relational' else ''))
    return ', '.join(parts)


def aug_anchors(meta: dict, src_ee) -> List[Tuple[str, np.ndarray]]:
    """World points of what was moved, from the SOURCE demo (FABLE-REVIEW approximation): the relocated subtask's
    object = the source end effector at its grasp step (aug_meta.subtasks), its landmark (relational) = at its release
    step; [] without subtasks / ee_pos."""
    if not meta or src_ee is None:
        return []
    subs = [s for s in (meta.get('subtasks') or []) if s.get('obj')]
    moved = meta.get('relocated') or []
    st1 = next((s for s in subs if moved and s['obj'] == moved[0]), subs[0] if subs else None)
    if st1 is None or st1.get('grasp') is None:
        return []
    T = len(src_ee)
    out = [('object', np.asarray(src_ee[int(np.clip(st1['grasp'], 0, T - 1))], float))]
    if meta.get('mode') == 'relational' and st1.get('landmark') and st1.get('release') is not None:
        out.append(('landmark', np.asarray(src_ee[int(np.clip(st1['release'], 0, T - 1))], float)))
    return out


def _zoom_window(a0, a1, ext: float, pad: float = 12.0, min_half: float = 18.0):
    """Square window (centre (2,), half side) around an old / new position pair (label pixels), inside [0, ext]."""
    pts = np.stack([np.asarray(a0, float), np.asarray(a1, float)])
    half = min(max(min_half, 0.5 * float(np.ptp(pts, 0).max()) + pad), ext / 2.0)
    return np.clip(pts.mean(0), half, ext - half), half


def _inset_corner(points, ext: float, size: float = 0.48) -> Tuple[float, float]:
    """Axes-fraction origin of the inset corner that covers the fewest of `points` (label pixels: the annotated old /
    new positions and the zoom box's corners), the farthest from their mean on a tie."""
    pts = np.asarray(points, float).reshape(-1, 2)
    best = None
    for x0 in (0.5, 0.02):
        for y0 in (0.5, 0.02):
            u0, u1 = x0 * ext, (x0 + size) * ext
            v0, v1 = (1.0 - y0 - size) * ext, (1.0 - y0) * ext          # image rows grow downwards
            n_in = int(((pts[:, 0] >= u0) & (pts[:, 0] <= u1) & (pts[:, 1] >= v0) & (pts[:, 1] <= v1)).sum())
            dist = float(np.hypot((u0 + u1) / 2.0 - pts[:, 0].mean(), (v0 + v1) / 2.0 - pts[:, 1].mean()))
            if best is None or (n_in, -dist) < best[0]:
                best = ((n_in, -dist), (x0, y0))
    return best[1]


def fig_aug(src: dict, child: dict, out=None, *, meta: Optional[dict] = None, camera=None, every: int = 40,
            max_cols: Optional[int] = None, zoom: bool = True, widths='both', keep: bool = False, dpi: int = 300) -> dict:
    """Data generation figure: src / child = read_demo(...) dicts (frames {step: upright image}, T, ee_pos, key);
    columns = steps 0, every, 2 every, ... (thinned evenly to at most max_cols - 1, default 6 / 10 columns at 1 / 2
    columns width) + each demo's last frame; the source on top, the child below (blank where a demo has ended); a
    caption line with the displacement (aug_caption(meta), meta default child['aug_meta']). With camera (load_camera)
    the moved object (and its landmark, relational) is located on the t = 0 frames (aug_anchors + delta, projected).
    A 3-8 cm move is only ~6-17 px of a 256 frame, too small to see at thumbnail size, so zoom (default) adds an inset
    over the same window on both rows, around the object: the source's ring marks where it was, the child's dashed
    ring the old place, its solid ring the new one and the arrow between them. A pair outside the window (a far
    landmark) or zoom False -> rings on the frame itself, the arrow only when >= 3 pt long (else
    counts['arrows_too_short'])."""
    meta = meta if meta is not None else (child.get('aug_meta') or {})
    T_max = max(int(src['T']), int(child['T']))
    all_steps = list(range(0, T_max, max(1, int(every))))
    delta = np.asarray((meta or {}).get('delta') or [np.nan] * 3, float).reshape(-1)[:3]
    pairs = []
    if camera is not None and np.isfinite(delta).all():
        P = camera[0]
        for kind, p0 in aug_anchors(meta, src.get('ee_pos')):
            a0, a1 = project_points(P, p0), project_points(P, p0 + delta)
            if np.isfinite(a0).all() and np.isfinite(a1).all():
                pairs.append((kind, a0, a1))

    def draw(width):
        from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
        single = width == 'single'
        mc = int(max_cols) if max_cols else (6 if single else 10)
        steps = list(all_steps)
        if len(steps) > mc - 1:
            sel = np.unique(np.linspace(0, len(steps) - 1, max(1, mc - 1)).round().astype(int))
            steps = [steps[i] for i in sel]
        cols: List = steps + ['end']
        ncol = len(cols)
        W = WIDTHS[width]
        cell = (W - 0.3) / ncol
        cap_h = 0.34 if single else 0.24
        fig = new_figure(W, 2 * (cell + 0.15) + cap_h)
        gs = fig.add_gridspec(3, ncol, height_ratios=[cell, cell, cap_h])
        S = float(camera[1]) if camera is not None else None
        thumb = 160 if single else 192                      # display resolution of the strip frames (PDF size)
        c: dict = dict(cols=[str(x) for x in cols], arrows=0, arrows_too_short=0, rings=0, zoom=0, blank=[],
                       caption=aug_caption(meta))
        for r, (demo, name) in enumerate(((src, 'Source'), (child, 'Augmented'))):
            for j, col in enumerate(cols):
                ax = fig.add_subplot(gs[r, j])
                step = int(demo['T']) - 1 if col == 'end' else int(col)
                img = demo['frames'].get(step) if step < int(demo['T']) else None
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(img is not None)
                    sp.set_linewidth(0.5)
                if j == 0:
                    ax.set_ylabel(name)
                if img is None:
                    c['blank'].append(f'{name}:{col}')
                    ax.set_facecolor('white')
                    continue
                img = np.asarray(img)[..., :3]
                ext = S if S is not None else float(img.shape[1])
                small = _resize(img, thumb) if img.shape[0] > thumb else img
                ax.imshow(small, extent=(0, ext, ext, 0), interpolation='bilinear')
                ax.set_xlim(0, ext)
                ax.set_ylim(ext, 0)
                ax.set_title(f't = {step}' if col != 'end' else f'end (t = {step})', fontsize=6.5, pad=2)
                if col != 0 or not pairs:
                    continue
                ins = win = None
                if zoom:
                    win = _zoom_window(pairs[0][1], pairs[0][2], ext)
                    (wx, wy), half = win
                    marks = [q for _, a0, a1 in pairs for q in (a0, a1)]
                    marks += [(wx + sx * half, wy + sy * half) for sx in (-1, 1) for sy in (-1, 1)]
                    ins = ax.inset_axes(list(_inset_corner(marks, ext)) + [0.48, 0.48])
                    ins.imshow(img, extent=(0, ext, ext, 0), interpolation='bilinear')
                    ins.set_xlim(wx - half, wx + half)
                    ins.set_ylim(wy + half, wy - half)
                    ins.set_xticks([])
                    ins.set_yticks([])
                    for sp in ins.spines.values():
                        sp.set_visible(True)
                        sp.set_linewidth(0.7)
                        sp.set_edgecolor('white')
                    ins.set_gid('zoom')
                    ax.add_patch(Rectangle((wx - half, wy - half), 2 * half, 2 * half, fill=False, lw=0.6, ec='white',
                                           zorder=4, gid='zoom_box'))
                    c['zoom'] += 1
                for kind, a0, a1 in pairs:
                    inside = win is not None and all(float(np.abs(q - win[0]).max()) <= win[1] for q in (a0, a1))
                    tgt = ins if inside else ax
                    span_px, span_in = (2.0 * win[1], 0.48 * cell) if inside else (ext, cell)
                    rad = 0.35 * win[1] if inside else 0.03 * ext
                    pt_per_px = span_in * 72.0 / span_px
                    colr = '#D55E00' if kind == 'object' else '#CC79A7'
                    if r == 0:
                        tgt.add_patch(Circle(tuple(a0), rad, fill=False, ec=colr, lw=1.1, zorder=4, gid=f'ring:{kind}',
                                             path_effects=_stroke(2.0, 'white')))
                        c['rings'] += 1
                        continue
                    tgt.add_patch(Circle(tuple(a0), rad, fill=False, ec=colr, lw=0.9, ls=(0, (2.0, 1.5)), zorder=4,
                                         gid=f'ring_old:{kind}'))
                    tgt.add_patch(Circle(tuple(a1), rad, fill=False, ec=colr, lw=1.1, zorder=4, gid=f'ring:{kind}',
                                         path_effects=_stroke(2.0, 'white')))
                    c['rings'] += 1
                    length = float(np.hypot(*(np.asarray(a1) - np.asarray(a0)))) * pt_per_px
                    if length >= 3.0:
                        tgt.add_patch(FancyArrowPatch(tuple(a0), tuple(a1), arrowstyle='-|>', lw=1.0, color=colr,
                                                      mutation_scale=float(np.clip(0.45 * length, 2.5, 6.0)),
                                                      shrinkA=0, shrinkB=0, zorder=5, gid=f'arrow:{kind}',
                                                      path_effects=_stroke(1.8, 'white')))
                        c['arrows'] += 1
                    else:
                        c['arrows_too_short'] += 1
        cax = fig.add_subplot(gs[2, :])
        cax.axis('off')
        name = (meta or {}).get('aug_name') or child.get('aug_name') or child.get('key')
        txt = f"Augmented {name} of {src.get('key')}: {c['caption']}"
        cax.text(0.5, 0.5, '\n'.join(textwrap.wrap(txt, 78 if single else 150)), ha='center', va='center',
                 fontsize=6.5, transform=cax.transAxes)
        return fig, c
    return _render(draw, widths, out, keep, dpi)


# ================================================================================================ CLI
def _kv(items, what: str) -> dict:
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit(f'--{what} {it!r}: expected RUN=VALUE')
        k, v = it.split('=', 1)
        out[k] = v
    return out


def read_prompt_frames(path, meta: dict) -> np.ndarray:
    """viz_method.prompt_frames from a given prompt HDF5 (no search under --data256): the demo of
    meta['prompt_episode_uid'] (repo::rel/path.hdf5::demo_k), agentview_rgb_256 else agentview_rgb, flipped upright."""
    import h5py
    key = str(meta['prompt_episode_uid']).split('::')[-1]
    with h5py.File(str(path), 'r') as f:
        g = f['data'][key]['obs']
        k = 'agentview_rgb_256' if 'agentview_rgb_256' in g else 'agentview_rgb'
        fr = np.asarray(g[k])
    return fr[:, ::-1]


def _frames_for_calls(args, meta, z, steps) -> dict:
    """{step: frame}: --frames-cache when it holds every step, else viz_method.replay_frames (saved to the cache)."""
    steps = [int(s) for s in steps]
    cache = Path(args.frames_cache) if args.frames_cache else None
    have: dict = {}
    if cache is not None and cache.is_file():
        with np.load(cache) as c:
            have = {int(s): np.asarray(f) for s, f in zip(c['steps'], c['frames'])}
        if all(s in have for s in steps):
            return have
    if not args.bpp_root:
        if have:
            return have
        raise SystemExit('corr: current frames need --bpp-root (exact replay) or a --frames-cache holding the steps')
    vm = _viz_method()
    if vm is None or not hasattr(vm, 'replay_frames'):
        raise SystemExit('corr: tools/ksp11/viz_method.py not found next to figs/ (needed for the replay)')
    got = vm.replay_frames(meta, z, steps, args.bpp_root, str(Path(args.trial).with_suffix('.json')))
    have.update({int(k): np.asarray(v) for k, v in got.items()})
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        ks = sorted(have)
        np.savez_compressed(cache, steps=np.asarray(ks, np.int64), frames=np.stack([have[k] for k in ks]))
    return have


def _cmd_reloc(a):
    return fig_reloc(load_json_files(a.cells), a.out, runs=a.runs, labels=_kv(a.label, 'label'),
                     styles=_kv(a.style, 'style'), show_refs=not a.no_refs, widths=a.width, dpi=a.dpi)


def _cmd_direction(a):
    return fig_direction(load_json_files(a.split), a.out, runs=a.runs, distances=a.distances, mode=a.mode,
                         ci=not a.no_ci, labels=_kv(a.label, 'label'), styles=_kv(a.style, 'style'), widths=a.width,
                         dpi=a.dpi)


def _cmd_tempo(a):
    return fig_tempo(load_json_files(a.cells), a.out, runs=a.runs, conditions=a.conditions,
                     labels=_kv(a.label, 'label'), styles=_kv(a.style, 'style'), widths=a.width, dpi=a.dpi)


def _cmd_progress(a):
    meta, z = load_trial(a.trial)
    if a.prompt_h5:
        pf = read_prompt_frames(a.prompt_h5, meta)
    elif a.data256:
        vm = _viz_method()
        if vm is None:
            raise SystemExit('progress: tools/ksp11/viz_method.py not found (or pass --prompt-h5)')
        pf = vm.prompt_frames(meta, a.data256)
    else:
        raise SystemExit('progress: --data256 ROOT or --prompt-h5 FILE')
    compare = load_trial(a.compare) if a.compare else None
    res = fig_progress(meta, z, pf, a.out, compare=compare, label=a.label, compare_label=a.compare_label,
                       strip_every=a.strip_every, mark_candidates=a.mark_candidates, widths=a.width, dpi=a.dpi)
    res['trial'] = trial_caption(meta, a.trial)
    return res


def _cmd_corr(a):
    meta, z = load_trial(a.trial)
    heat = dict(np.load(a.heat, allow_pickle=True)) if a.heat else None
    camera = load_camera(a.camera) if a.camera else None
    try:
        cd = corr_data(meta, z, heat=heat, camera=camera, cand=a.cand)
    except ValueError as exc:
        raise SystemExit(f'corr: {exc}')
    calls = choose_calls(cd, a.n_calls, a.steps)
    frames = _frames_for_calls(a, meta, z, [cd['t'][i] for i in calls])
    res = fig_corr(meta, z, frames, a.out, calls=calls, data=cd, servo_m_per_unit=a.servo_m_per_unit,
                   servo_steps=a.servo_steps, servo_gain=a.servo_gain, widths=a.width, dpi=a.dpi)
    res['trial'] = trial_caption(meta, a.trial)
    return res


def _cmd_aug(a):
    key = a.child_key or (find_aug_key(a.child, a.aug_name) if a.aug_name else None)
    if not key:
        raise SystemExit('aug: --child-key or --aug-name')
    child = read_demo(a.child, key, every=a.every)
    meta = None
    if a.aug_meta:
        meta = json.loads(Path(a.aug_meta).read_text())
    elif child['aug_meta'] is not None:
        meta = child['aug_meta']
    else:
        man = Path(a.manifest) if a.manifest else Path(str(a.child) + '.manifest.json')
        meta = aug_meta_from_manifest(man, key) if man.is_file() else None
    if meta is None:
        raise SystemExit(f'aug: no aug_meta for {a.child}:{key} (attrs, --aug-meta or --manifest)')
    src_key = a.src_key or meta.get('src_demo')
    if not src_key:
        raise SystemExit('aug: --src-key (the aug_meta names no src_demo)')
    src = read_demo(a.src, src_key, every=a.every)
    camera = load_camera(a.camera) if a.camera else None
    return fig_aug(src, child, a.out, meta=meta, camera=camera, every=a.every, max_cols=a.max_cols,
                   zoom=not a.no_zoom, widths=a.width,
                   dpi=a.dpi)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    sub.required = True

    def common(p):
        p.add_argument('--out', required=True, help='output stem: STEM_1col.{pdf,png} / STEM_2col.{pdf,png}')
        p.add_argument('--width', choices=['single', 'double', 'both'], default='both')
        p.add_argument('--dpi', type=int, default=300)

    def runs(p):
        p.add_argument('--runs', nargs='+', help='runs to draw, in this order (default: every run with data)')
        p.add_argument('--label', action='append', metavar='RUN=TEXT', help='legend label of a run (repeatable)')
        p.add_argument('--style', action='append', metavar='RUN=KEY', help=f'model style ({", ".join(MODEL_STYLES)})')

    p = sub.add_parser('reloc', help='relocation curves (independent | relational)')
    p.add_argument('--cells', nargs='+', required=True)
    p.add_argument('--no-refs', action='store_true', help='without the no-aug 7-ep references')
    runs(p)
    common(p)
    p.set_defaults(fn=_cmd_reloc)
    p = sub.add_parser('direction', help='direction split bars')
    p.add_argument('--split', nargs='+', required=True)
    p.add_argument('--distances', type=float, nargs='+', default=[0.05, 0.08])
    p.add_argument('--mode', choices=['ind', 'rel'], default='ind')
    p.add_argument('--no-ci', action='store_true')
    runs(p)
    common(p)
    p.set_defaults(fn=_cmd_direction)
    p = sub.add_parser('tempo', help='tempo + recovery bars')
    p.add_argument('--cells', nargs='+', required=True)
    p.add_argument('--conditions', nargs='+', default=list(TEMPO_CONDITIONS))
    runs(p)
    common(p)
    p.set_defaults(fn=_cmd_tempo)
    p = sub.add_parser('progress', help='method panel (a)')
    p.add_argument('--trial', required=True, help='trial json (or npz) of an --log-attention eval')
    p.add_argument('--data256', help='root searched for the prompt HDF5 (viz_method.prompt_frames)')
    p.add_argument('--prompt-h5', help='the prompt HDF5 itself (faster than --data256)')
    p.add_argument('--compare', help='a second trial drawn below (e.g. BPP, same task / init)')
    p.add_argument('--label', default='ours')
    p.add_argument('--compare-label', default='BPP')
    p.add_argument('--strip-every', type=int)
    p.add_argument('--mark-candidates', action='store_true')
    common(p)
    p.set_defaults(fn=_cmd_progress)
    p = sub.add_parser('corr', help='method panel (d)')
    p.add_argument('--trial', required=True)
    p.add_argument('--bpp-root', help='BPP root for the exact replay of the current frames (viz_method.replay_frames)')
    p.add_argument('--frames-cache', help='npz (steps, frames) of replayed frames: read when it has the steps, else written')
    p.add_argument('--heat', help="eval_heat.py's heat_calls.npz of the same eval (--n-envs 1)")
    p.add_argument('--camera', help='corr camera npz (cam_agentview): e without ksp11_e, and the servo arrow')
    p.add_argument('--n-calls', type=int, default=4)
    p.add_argument('--steps', type=int, nargs='+', help='env steps to show (nearest calls)')
    p.add_argument('--cand', type=int, help='draw this candidate index at every call instead of the active one')
    p.add_argument('--servo-m-per-unit', type=float, default=0.05)
    p.add_argument('--servo-steps', type=float, help='default: the call spacing (executed action steps per call)')
    p.add_argument('--servo-gain', type=float, default=1.0, help='display multiplier of the servo arrow (in the legend)')
    common(p)
    p.set_defaults(fn=_cmd_corr)
    p = sub.add_parser('aug', help='data generation strip')
    p.add_argument('--src', required=True)
    p.add_argument('--src-key', help="default: the child's aug_meta src_demo")
    p.add_argument('--child', required=True)
    p.add_argument('--child-key')
    p.add_argument('--aug-name')
    p.add_argument('--aug-meta', help='aug_meta JSON file (default: the child HDF5 attrs, then the manifest)')
    p.add_argument('--manifest', help='default: CHILD.hdf5.manifest.json')
    p.add_argument('--every', type=int, default=40)
    p.add_argument('--max-cols', type=int)
    p.add_argument('--camera', help='corr camera npz (cam_agentview): locate the moved object on the t = 0 frames')
    p.add_argument('--no-zoom', action='store_true', help='no zoom inset of the moved object')
    common(p)
    p.set_defaults(fn=_cmd_aug)
    return ap


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray, set, tuple)):
        return list(o.tolist() if isinstance(o, np.ndarray) else o)
    return str(o)


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    res = args.fn(args)
    summary = {k: v for k, v in res.items() if k != 'figs'}
    summary['cmd'] = args.cmd
    print(json.dumps(summary, default=_json_default))
    return res


__all__ = ['WIDTHS', 'RC', 'PALETTE', 'MODEL_STYLES', 'KIND_COLORS', 'TRACE_KIND_NAMES', 'REF_NOAUG_7EP', 'REF_SOURCE',
           'style_key', 'resolve_styles', 'order_runs', 'load_json_files', 'cell_stats', 'reloc_cm', 'reloc_series',
           'wilson', 'direction_index', 'fig_reloc', 'fig_direction', 'fig_tempo', 'load_trial', 'progress_data',
           'p_to_chunk_axis', 'chunk_frame_index', 'stage_done_steps', 'pixel_of_corr', 'corr_of_pixel', 'load_camera',
           'project_points', 'camera_jacobian_xy', 'resolve_active', 'match_heat_calls', 'heat_maps', 'corr_data',
           'choose_calls', 'fig_progress', 'fig_corr', 'read_demo', 'aug_caption', 'aug_anchors', 'fig_aug', 'main']


if __name__ == '__main__':
    main()
