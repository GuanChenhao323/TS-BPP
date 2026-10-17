"""KSP v10 eval summaries, gate rule, gate / figure / recovery tools on synthetic eval_run artifacts (numpy only)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ksp10 import eval as E
from ksp10 import gates as G

ROOT = Path(__file__).resolve().parents[3]


def tool(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(C=4, B=2, L=6):
    out = []
    for c in range(C):
        at = np.zeros((B, L, 3), np.float32)
        at[..., 0], at[..., 1], at[..., 2] = 0.2, 0.7, 0.1
        out.append(dict(ksp10_p_t=np.array([0.1 * c, 1.0 + 0.1 * c]), ksp10_static=np.array([c % 2 == 0, True]),
                        ksp10_K=3, ksp10_attn_type=at))
    return out


def test_summarize_and_trace_summary():
    arr = E.summarize_trace10([0, 12, 24, 36], rows(), 1)
    assert arr['p_t'].shape == (4,) and arr['static'].all() and arr['attn_type'].shape == (4, 6, 3)
    assert np.allclose(arr['p_t'], [1.0, 1.1, 1.2, 1.3])
    ins = np.array([0, 1, 1, 0, 0], bool)
    attn = np.tile(np.array([0.1, 0.2, 0.2, 0.1, 0.1]), (4, 1))
    s = E.trace_summary10(arr, inserted=ins, attn_chunks=attn)
    assert s['K'] == 3 and s['static_frac'] == 1.0 and s['p_t_back_steps'] == 0
    assert s['attn_mass_last'] == dict(sink=0.2, chunk=0.7, event=0.1) and np.isclose(s['inserted_mass'], 0.4 / 0.7)
    assert E.inserted_mass(attn, np.zeros(5, bool)) is None and E.inserted_mass(None, ins) is None
    assert E.p_at_step(arr, 20) == pytest.approx(1.1)
    no_attn = [dict(r, ksp10_attn_type=None) for r in rows()]
    assert 'attn_type' not in E.summarize_trace10([0, 12, 24, 36], no_attn, 0)


def test_attention_figure_data_maps_p_t_to_the_chunk_axis():
    meta = dict(trial_id='t/init_000', policy_kind='ksp10', success=True, prompt_inserted_chunks=[0, 0, 1, 1, 0],
                ksp_compiled=dict(p=[0.0, 0.0, 0.0, 0.5, 1.0], k=[0, 0, 0, 0, 1]), perturbation=dict(trigger_step=24))
    arrays = dict(attn_chunks=np.random.default_rng(0).random((3, 5)), attn_t=np.array([0, 12, 24]),
                  attn_sink=np.array([0.1, 0.1, 0.1]), ksp10_p_t=np.array([0.0, 0.45, 1.0]),
                  ksp10_t=np.array([0, 12, 24]))
    d = E.attention_figure_data(meta, arrays)
    assert d['p_t_on_chunk_axis'] == [1.0, 3.0, 4.0] and len(d['attn']) == 5 and d['perturbation'] == 24
    with pytest.raises(ValueError):
        E.attention_figure_data(meta, {})
    bpp = E.attention_figure_data(dict(meta, ksp_compiled=None), {k: v for k, v in arrays.items() if 'ksp10' not in k})
    assert bpp['p_t'] is None and bpp['p_t_on_chunk_axis'] is None


def test_ladder_decision_rules():
    r = lambda c, p=None, s=None: {'clean': c, 'pause_long': c if p is None else p, 'speed_0.5': c if s is None else s}  # noqa: E731
    d = G.ladder_decision(dict(L1=r(50), L2=r(59), L3=r(58.2), L4=r(60.4)))
    assert d['rule'] == 'a' and d['main'] == 'L4' and d['start_phase2']
    d = G.ladder_decision(dict(L1=r(50), L2=r(59), L3=r(58.0), L4=r(57.9)))
    assert d['rule'] == 'a' and d['main'] == 'L3'
    d = G.ladder_decision(dict(L1=r(60), L2=r(58.5), L3=r(57), L4=r(56)))
    assert d['rule'] == 'b' and d['main'] == 'L2'
    d = G.ladder_decision(dict(L1=r(55), L2=r(54.5), L3=r(57.9, 50), L4=r(52)))
    assert d['rule'] == 'c' and d['best'] == 'L3' and d['tempo_ok'] is False and not d['start_phase2']
    d = G.ladder_decision(dict(L1=r(40), L2=r(53.9), L3=r(50), L4=r(52)))
    assert d['rule'] == 'd'
    # hybrid rows (free names) are MAIN candidates like L3 / L4 (spec §14, 2026-10-17)
    d = G.ladder_decision(dict(L1=r(56), L2=r(59), L3=r(52), L4=r(50), H_rope=r(60.8), H_bias=r(58.5)))
    assert d['rule'] == 'a' and d['main'] == 'H_rope' and d['best'] == 'H_rope'
    d = G.ladder_decision(dict(L1=r(61), L3=r(52), H_bias=r(58.0)))
    assert d['rule'] == 'a' and d['main'] == 'H_bias' and d['best'] == 'L1'
    d = G.ladder_decision(dict(L1=r(57), L3=r(52), H_rope=r(55)))
    assert d['rule'] == 'c' and d['best'] == 'L1'
    assert G.is_main_candidate('H_rope') and G.is_main_candidate('L3') and not G.is_main_candidate('L1')
    g = G.gate_row(dict(clean=58.0, pause_long=55.5, **{'speed_0.5': 56.0}, step_time_ratio=1.3))
    assert g['clean_ge_pass_line'] and g['tempo_within_3'] and not g['step_time_ok'] and not g['step_time_engineering_flag']


def _fake_eval(d: Path, success, ksp10=True, inserted=False):
    (d / 'trials' / 'task_a').mkdir(parents=True)
    n = len(success)
    (d / 'summary.json').write_text(json.dumps(dict(overall=dict(mean=float(np.mean(success)), lo=0.4, hi=0.6, n=n),
                                                    per_task={'x/task_a_demo.hdf5': dict(mean=float(np.mean(success)))})))
    for i, s in enumerate(success):
        meta = dict(trial_id=f'task_a/init_{i:03d}', success=bool(s), perturbation=dict(triggered=True, trigger_step=40,
                                                                                     kind='P4'))
        if ksp10:
            meta['ksp10_summary'] = dict(attn_mass_last=dict(sink=0.1, chunk=0.8, event=0.1),
                                         attn_mass_mean=dict(sink=0.2, chunk=0.7, event=0.1),
                                         inserted_mass=0.05 if inserted else None)
            meta.update(ksp10_p_at_perturbation=1.0, ksp10_K=3, ksp9_p_at_perturbation=0.0, ksp9_K=2)
        (d / 'trials' / 'task_a' / f'init_{i:03d}.json').write_text(json.dumps(meta))
        sv = np.zeros((10, 2), bool)
        sv[5:, 0] = i % 4 != 0
        np.savez(d / 'trials' / 'task_a' / f'init_{i:03d}.npz', stage_values=sv, phase=np.ones(10))


def test_gate_tool_run_and_ladder(tmp_path):
    gb = tool('tools/ksp10/k10_gate_b.py', 'k10_gate_b_test')
    for cond, succ in (('clean', [1, 1, 0, 1, 1, 0, 1, 1]), ('pause', [1, 0, 0, 1, 1, 0, 1, 1]),
                       ('speed', [1, 1, 0, 1, 0, 0, 1, 1])):
        _fake_eval(tmp_path / cond, succ, inserted=cond == 'pause')
    for d, med, gpu in (('inf', 0.12, 'A100'), ('inf_bpp', 0.1, 'A100')):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'inference_times.json').write_text(json.dumps(dict(median_s=med, gpu=gpu)))
    out = tmp_path / 'gb'
    gb.main(['run', '--name', 'L3', '--out', str(out), '--clean-eval', str(tmp_path / 'clean'), '--pause-eval',
             str(tmp_path / 'pause'), '--speed-eval', str(tmp_path / 'speed'), '--infer-eval', str(tmp_path / 'inf'),
             '--bpp-infer-eval', str(tmp_path / 'inf_bpp')])
    st = json.loads((out / 'k10_gate_b_L3.json').read_text())
    assert st['clean'] == 75.0 and st['first_subtask'] == 0.75 and np.isclose(st['step_time_ratio'], 1.2)
    assert np.isclose(st['success_given_first'], 4 / 6) and st['inserted_mass'] == 0.05
    assert st['attn_mass_last'] == dict(sink=0.1, chunk=0.8, event=0.1) and st['gate']['clean_ge_pass_line']
    for k in ('L1', 'L2', 'L4'):
        (out / f'k10_gate_b_{k}.json').write_text(json.dumps(dict(st, name=k, clean=50.0)))
    gb.main(['ladder', '--out', str(out)] + [f'--row={k}={out}/k10_gate_b_{k}.json' for k in ('L1', 'L2', 'L3', 'L4')])
    lad = json.loads((out / 'k10_ladder.json').read_text())
    assert lad['decision']['rule'] == 'a' and lad['decision']['main'] == 'L3' and 'M0_tempo' in lad['table']
    (out / 'k10_gate_b_H_rope.json').write_text(json.dumps(dict(st, name='H_rope', clean=80.0)))
    gb.main(['ladder', '--out', str(out), '--row', f'H_rope={out}/k10_gate_b_H_rope.json']
            + [f'--row={k}={out}/k10_gate_b_{k}.json' for k in ('L1', 'L2', 'L3', 'L4')])
    lad = json.loads((out / 'k10_ladder.json').read_text())
    assert lad['decision']['main'] == 'H_rope' and '| H_rope | 80.0' in lad['table']


def test_recovery_curve_reads_ksp10_keys(tmp_path):
    rc = tool('tools/ksp9/k9_recovery_curve.py', 'k9_recovery_curve_test')
    _fake_eval(tmp_path / 'p4', [1, 0, 1, 1])
    meta = json.loads((tmp_path / 'p4' / 'trials' / 'task_a' / 'init_000.json').read_text())
    pt = rc.trial_points(meta)
    assert pt['progress'] == 0.5                                       # ksp10_p 1.0 / (ksp10_K 3 - 1)
    v9 = {k: v for k, v in meta.items() if not k.startswith('ksp10_')}
    assert rc.trial_points(v9)['progress'] == 0.0                      # v9 keys still work
