"""KSP v7.2 Phase-0 data checks on real data (SSH_RUNBOOK_KSP7 P0.3 a-d). Reads a PREPARED run directory
(tools/ksp7/train_ksp7.py without --worker) and never trains.

  a. 5 training batches of ksp7.data.KSP7CrossEpisodeBatchedByTaskDataset built exactly like the native workspace
     (inside ksp7.workspace.ksp7_workspace_scope): n, event frames, F, prompt obs shapes/dtypes/ranges, ksp7_query,
     ksp_warp_attempts; image strips of 2 prompts (first / event / post frames marked, gripper command plotted).
  b. the last partial chunk's padded action steps are zeros (identity and warped prompts).
  c. ksp7.eval_prompt.DEFAULT_PLAN == ksp7.data.DEFAULT_PLAN; the identity eval prompt (ksp.eval PromptSource +
     ksp7.eval_prompt.build_ksp7_prompt) equals the training prompt (dataset item path, warp off) for the same demo,
     with an alignment diagnostic (action / low-dim mean abs error by step shift) when it does not.
  d. Combination held-out test tasks vs training tasks of the selection (task UID / language / file stem).

Usage (server, CPU is enough):
  python tools/ksp7/checks/k7_p0_data_checks.py --run RUN_DIR --out OUT_DIR [--test-manifest-glob GLOB]
Writes OUT_DIR/k7_p0_data_checks.json and OUT_DIR/prompt_strip_*.png; exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

DEFAULT_TEST_GLOB = ('/data/guanchenhao/ts_bpp/data/canonical/libero_gen_spatial_combination_hdf5/demonstration_data/'
                     'libero_spatial_selected_combinations_view/*.hdf5.manifest.json')


def _np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _desc(x):
    a = _np(x)
    out = dict(shape=list(a.shape), dtype=str(a.dtype))
    if a.size and a.dtype != object:
        out.update(min=float(a.min()), max=float(a.max()))
    return out


def build(cfg, run_dir):
    """Query dataset, prompt dataset and the KSP7 batched dataset exactly like TrainPolicyWorkspace.run."""
    import hydra
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace
    from ksp7.data import DEFAULT_PLAN, DEFAULT_WARP, KSP7CrossEpisodeBatchedByTaskDataset
    from ksp7.workspace import ksp7_workspace_scope

    warp = dict(DEFAULT_WARP)
    user = OmegaConf.select(cfg, 'ksp_data.warp', default=None)
    if user is not None:
        warp.update(OmegaConf.to_container(user, resolve=True))
    plan = dict(DEFAULT_PLAN)
    user = OmegaConf.select(cfg, 'ksp_data.plan', default=None)
    if user is not None:
        plan.update(OmegaConf.to_container(user, resolve=True))
    KSP7CrossEpisodeBatchedByTaskDataset.warp_config = warp
    KSP7CrossEpisodeBatchedByTaskDataset.plan_config = plan
    fake = SimpleNamespace(_ksp_world_size=1, model=SimpleNamespace(ksp_total_train_steps='n/a'))
    scope = ksp7_workspace_scope(fake)
    scope.__enter__()
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    split = dataset.get_training_split_info()
    pcfg = OmegaConf.to_container(cfg.task.dataset, resolve=True)
    pcfg.update(only_prompt=True, training_split_info=split, replay_buffer=dataset.replay_buffer, dataset_path=None)
    prompt_dataset = hydra.utils.instantiate(pcfg)
    dataset.set_ignore_prompt(True)
    loader_cfg = {**OmegaConf.to_container(cfg.dataloader, resolve=True), 'collate_fn': collate_prompts}
    cls = native_workspace.BatchedByTaskDataset
    if cls is not KSP7CrossEpisodeBatchedByTaskDataset:
        raise AssertionError(f'workspace scope did not install the KSP7 dataset ({cls})')
    batched = cls(dataset, loader_cfg, cfg.task.shape_meta, cfg.training.group_dataloader_by_task.balanced,
                  prompt_dataset)
    return dict(dataset=dataset, prompt_dataset=prompt_dataset, batched=batched, warp=warp, plan=plan, scope=scope)


def check_a(env, out_dir, n_batches=5, seed=0):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    batched = env['batched']
    order = np.random.default_rng(seed).permutation(len(batched))[:n_batches]
    rows, strips = [], []
    for i in order:
        batch = batched[int(i)]
        prompt = batch['obs']['prompt']
        meta = prompt['metadata']
        n = int(_np(meta['ksp7_n']).reshape(-1)[0])
        ev = _np(meta['ksp7_event_index']).reshape(-1)
        obs = {k: _desc(v) for k, v in prompt['obs'].items()}
        F = {k: v['shape'][1] for k, v in obs.items()}
        q = batch['ksp7_query']
        row = dict(index=int(i), task_name=str(batch['metadata'].get('task_name')), n=n,
                   n_event_frames=int((ev >= 0).sum()), F=F, prompt_action=_desc(prompt['action']),
                   prompt_obs=obs, query_obs={k: _desc(v) for k, v in batch['obs'].items() if k != 'prompt'},
                   query_action=_desc(batch['action']),
                   ksp7_query_t=_np(q['t']).astype(int).tolist(), ksp7_query_episode=_np(q['episode']).astype(int).tolist(),
                   prompt_episode=int(_np(meta['episode_indices']).reshape(-1)[0]),
                   ksp_warp_attempts=int(_np(meta['ksp_warp_attempts']).reshape(-1)[0]),
                   ksp7_post_index=_np(meta['ksp7_post_index']).reshape(-1).astype(int).tolist(),
                   ksp7_event_index=ev.astype(int).tolist())
        # frames are unique since 2026-10-12: events landing on an existing frame reuse it, so F <= n + events (+1)
        new_ev = len({int(x) for x in ev if x >= n})
        f_ok = all(f == n + new_ev or f == n + new_ev + 1 for f in F.values())
        row['ok'] = bool(f_ok and row['prompt_action']['shape'] == [1, n * 20, 10]
                         and row['prompt_episode'] not in row['ksp7_query_episode'])
        rows.append(row)
        print(json.dumps({k: row[k] for k in ('index', 'task_name', 'n', 'n_event_frames', 'F', 'ksp_warp_attempts',
                                              'prompt_episode', 'ok')}), flush=True)
        print('  prompt obs', json.dumps(obs), flush=True)
        print('  query t', row['ksp7_query_t'][:8], '... episode', sorted(set(row['ksp7_query_episode'])), flush=True)
    return rows


def _rgb_keys(obs):
    return [k for k, v in obs.items() if _np(v).ndim == 5]


def save_strip(prompt_np, plan, path, title):
    """Image strip: chunk first frames (row per camera), event frames marked; gripper command with frames marked."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    obs = prompt_np['obs']
    keys = _rgb_keys(obs)
    fs = np.asarray(plan.frame_steps)
    n = plan.n
    order = np.argsort(fs, kind='stable')
    show = order[: min(len(order), 24)]
    fig = plt.figure(figsize=(1.3 * len(show) + 1, 1.4 * len(keys) + 2.4))
    gs = fig.add_gridspec(len(keys) + 1, len(show), height_ratios=[1] * len(keys) + [1.6])
    post = set(int(x) for x in plan.post_index)
    for r, key in enumerate(keys):
        imgs = _np(obs[key])[0]
        for c, j in enumerate(show):
            ax = fig.add_subplot(gs[r, c])
            img = imgs[j]
            img = np.transpose(img, (1, 2, 0)) if img.shape[0] in (1, 3) else img
            img = img.astype(np.float32)
            if img.max() > 1.5:
                img = img / 255.0
            ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([]), ax.set_yticks([])
            kind = 'first' if j < n else ('event' if j < n + int((plan.event_steps >= 0).sum()) else 'last')
            color = {'first': 'tab:blue', 'event': 'tab:red', 'last': 'tab:gray'}[kind]
            for s in ax.spines.values():
                s.set_edgecolor(color), s.set_linewidth(3 if j in post else 1.5)
            if r == 0:
                ax.set_title(f't={int(fs[j])}\n{kind}{"*" if j in post else ""}', fontsize=6)
            if c == 0:
                ax.set_ylabel(key, fontsize=6)
    ax = fig.add_subplot(gs[len(keys), :])
    acts = plan.chunk_actions.reshape(-1, plan.chunk_actions.shape[-1])
    T = int(np.max(fs)) + 1
    ax.plot(np.arange(len(acts)), acts[:, 9], 'k-', lw=1, label='gripper cmd (a[9])')
    ax.plot(np.arange(len(acts)), np.linalg.norm(acts[:, :3], axis=1), color='tab:green', lw=0.8, label='|a[:3]|')
    for s in plan.first_steps:
        ax.axvline(s, color='tab:blue', lw=0.4, alpha=0.5)
    for s in plan.event_steps[plan.event_steps >= 0]:
        ax.axvline(s, color='tab:red', lw=1.2)
    ax.axvline(T - 1, color='tab:gray', lw=0.8, ls='--')
    ax.set_xlabel('step (blue: chunk first frames, red: event frames, *: post frame of a chunk)', fontsize=7)
    ax.legend(fontsize=6, loc='upper right')
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def check_b(env, out_dir, n_prompts=6, seed=0):
    """Padded steps of the last chunk are zeros; also the real steps equal the (warped) raw actions."""
    from ksp.data import timewarp as tw
    from ksp.data.ksp_batching import segment_raw_actions
    from ksp7.data import ksp7_prompt
    from ksp7.prompt_plan import plan_prompt
    sampler = env['prompt_dataset'].sampler
    plan_cfg = env['plan']
    warp = env['warp']
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(sampler.prompt_indices), size=min(n_prompts, len(sampler.prompt_indices)), replace=False)
    rows, strips = [], []
    for k, idx in enumerate(idxs):
        task_idx = int(sampler.prompt_indices[int(idx)])
        raw = segment_raw_actions(sampler, task_idx)
        for mode in ('identity', 'warp'):
            if mode == 'identity':
                spec_fn, expect = None, raw
            else:
                wseed = int(rng.integers(0, 2 ** 31 - 1))
                captured = {}

                def spec_fn(T, _s=wseed, _c=captured):
                    r = np.random.default_rng(_s)
                    spec = tw.sample_warp_spec(T, r, n_segments=tuple(warp['n_segments']),
                                               speed_range=tuple(warp['speed_range']), pause_prob=warp['pause_prob'],
                                               n_pauses=tuple(warp['n_pauses']), pause_seconds=tuple(warp['pause_seconds']),
                                               control_hz=warp['control_hz'], offset_max=warp['offset_max'])
                    _c['spec'] = spec
                    return spec
                expect = None
            item = ksp7_prompt(sampler, int(idx), spec_fn=spec_fn, plan_cfg=plan_cfg)['prompt']
            act = np.asarray(item['action'])
            if mode == 'warp':
                attempts = int(item['metadata']['ksp_warp_attempts'][0])
                if attempts > 0:
                    expect, _ = tw.warp_actions(raw, captured['spec'])
                else:
                    expect = raw
            T = len(expect)
            n = int(item['metadata']['ksp7_n'][0])
            pad = act[T:]
            row = dict(prompt_index=int(idx), task_idx=task_idx, mode=mode, T=T, n=n, n_pad_steps=int(len(pad)),
                       pad_all_zero=bool(np.all(pad == 0)), real_steps_equal=bool(np.allclose(act[:T], expect, atol=1e-6)),
                       n_ok=bool(n == int(np.ceil(T / 20)) and act.shape[0] == n * 20))
            row['ok'] = row['pad_all_zero'] and row['real_steps_equal'] and row['n_ok']
            rows.append(row)
            print('b', json.dumps(row), flush=True)
            if k < 2:
                plan = plan_prompt(expect, chunk=int(plan_cfg['chunk']), gripper_threshold=plan_cfg['gripper_threshold'],
                                   dwell_ratio=plan_cfg['dwell_ratio'], event_offset=int(plan_cfg['event_offset']),
                                   use_events=bool(plan_cfg['use_events']))
                prompt_np = dict(obs={kk: _np(v)[None] for kk, v in item['obs'].items()})
                p = Path(out_dir) / f'prompt_strip_{k}_{mode}.png'
                save_strip(prompt_np, plan, p, f'prompt index {int(idx)} task_idx {task_idx} ({mode}); T={T} n={n} '
                                               f'events={int((plan.event_steps >= 0).sum())}')
                strips.append(str(p))
                # event frames must sit at gripper sign changes (+offset) or dwells
                g = expect[:, 9]
                ev = [dict(step=int(s), gripper_before=float(g[max(0, s - int(plan_cfg['event_offset']) - 1)]),
                           gripper_at=float(g[s]), speed=float(np.linalg.norm(expect[s, :3])))
                      for s in plan.event_steps[plan.event_steps >= 0]]
                row['events'] = ev
    return rows, strips


def _plan(actions, cfg):
    from ksp7.prompt_plan import plan_prompt
    return plan_prompt(actions, chunk=int(cfg['chunk']), gripper_threshold=cfg['gripper_threshold'],
                       dwell_ratio=cfg['dwell_ratio'], event_offset=int(cfg['event_offset']),
                       use_events=bool(cfg['use_events']))


def check_c(env, run_dir, n_demos=3, time_protocol='r1_post_action'):
    from omegaconf import OmegaConf
    from ksp.eval import prompt_transforms as pt
    from ksp.eval.libero_rollout import PromptSource
    from ksp7 import eval_prompt as ep
    from ksp7.data import DEFAULT_PLAN as TRAIN_PLAN, ksp7_prompt
    out = dict(time_protocol=time_protocol, default_plan_equal=dict(TRAIN_PLAN) == ep.DEFAULT_PLAN, train_plan=dict(TRAIN_PLAN), eval_plan=ep.DEFAULT_PLAN)
    sampler = env['prompt_dataset'].sampler
    rb = env['prompt_dataset'].replay_buffer
    uids = list(rb.meta['episode_uids'])
    sel = json.loads((Path(run_dir) / 'selection.json').read_text())
    shape_meta = OmegaConf.load(Path(run_dir) / 'resolved_config.yaml').task.shape_meta   # DictConfig, as eval_run
    rows = []
    tmp = tempfile.mkdtemp(prefix='k7p0c_', dir='/data/guanchenhao/ts_bpp/tmp')
    for mpath in sel['manifest_paths'][:n_demos]:
        record = json.loads(Path(mpath).read_text())
        src = PromptSource(record, shape_meta, roles=('train',), cache_dir=tmp, time_protocol=time_protocol)
        try:
            pidx = 0
            euid = src.episode_uid(pidx)
            matches = [i for i, t in enumerate(sampler.prompt_indices)
                       if uids[int(sampler.task_to_episode_idxs[int(t)])] == euid]
            if not matches:
                rows.append(dict(manifest=mpath, episode_uid=euid, ok=False, error='episode not in training prompt view'))
                continue
            # training prompt through the dataset item path (image post-processing included), warp off
            batched = env['batched']
            saved = batched.warp_config
            batched.warp_config = dict(saved or {}, p_warp=0.0)
            try:
                train = batched._prompt_item(int(matches[0]))
            finally:
                batched.warp_config = saved
            train = {k: (dict((kk, _np(vv)) for kk, vv in v.items()) if isinstance(v, dict) else _np(v))
                     for k, v in train.items()}
            raw_train = ksp7_prompt(sampler, matches[0], spec_fn=None, plan_cfg=env['plan'])['prompt']
            eval_raw = src.raw_actions(pidx)
            from ksp.data.ksp_batching import segment_raw_actions
            train_raw = segment_raw_actions(sampler, int(sampler.prompt_indices[matches[0]]))
            align = dict(T_train=int(len(train_raw)), T_eval=int(len(eval_raw)))
            if len(train_raw) == len(eval_raw):
                d = np.abs(train_raw - eval_raw)
                align.update(max_abs=float(d.max()), mean_abs=float(d.mean()),
                             per_dim_max=[round(float(x), 5) for x in d.max(0)],
                             n_steps_differ=int((d.max(1) > 1e-6).sum()))
            shifts = {}
            for s in range(-3, 4):
                a, b = (train_raw[s:], eval_raw[:len(eval_raw) - s]) if s >= 0 else (train_raw[:s], eval_raw[-s:])
                m = min(len(a), len(b))
                shifts[s] = float(np.abs(a[:m] - b[:m]).mean())
            align['mean_abs_by_shift(train[t+s] vs eval[t])'] = shifts
            for key in ('ee_pos', 'gripper_states'):
                try:
                    tr = _np(raw_train['obs'][key]); ev = src.raw_lowdim(pidx, key)
                    fs = np.asarray(_plan(train_raw, env['plan']).frame_steps)
                    align[f'{key}_frame_shift_mean_abs'] = {s: float(np.abs(tr - ev[np.clip(fs + s, 0, len(ev) - 1)]).mean())
                                                            for s in range(-2, 3)}
                except Exception as exc:  # diagnostic only
                    align[f'{key}_frame_shift_error'] = repr(exc)
            cp = pt.chunk_identity(eval_raw)
            evp, plan, info = ep.build_ksp7_prompt(cp, [src.accessor(pidx)], env['plan'])
            row = dict(manifest=Path(mpath).name, episode_uid=euid, n=int(plan.n), F=int(info['n_frames']), alignment=align)
            row['action_equal'] = bool(np.allclose(evp['action'][0], np.asarray(train['action']), atol=1e-6))
            row['metadata_equal'] = {k: bool(np.array_equal(np.asarray(evp['metadata'][k]).reshape(-1),
                                                            np.asarray(train['metadata'][k]).reshape(-1)))
                                     for k in ('ksp7_n', 'ksp7_post_index', 'ksp7_event_index')}
            row['changepoint_close'] = bool(np.allclose(np.asarray(evp['metadata']['ksp7_changepoint']).reshape(-1),
                                                        np.asarray(train['metadata']['ksp7_changepoint']).reshape(-1), atol=1e-5))
            row['obs'] = {}
            for k, v in evp['obs'].items():
                tv = _np(train['obs'][k])
                ev_ = np.asarray(v)[0]
                same_shape = list(tv.shape) == list(ev_.shape)
                row['obs'][k] = dict(train=_desc(tv), eval=_desc(ev_), shape_equal=same_shape,
                                     max_abs_diff=float(np.abs(tv.astype(np.float64) - ev_.astype(np.float64)).max())
                                     if same_shape else None)
            row['ok'] = bool(row['action_equal'] and all(row['metadata_equal'].values()) and row['changepoint_close']
                             and all(o['shape_equal'] and o['max_abs_diff'] <= 1e-5 for o in row['obs'].values()))
            rows.append(row)
            print('c', json.dumps(row), flush=True)
        finally:
            src.close()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    out['identity_rows'] = rows
    out['ok'] = bool(out['default_plan_equal'] and rows and all(r['ok'] for r in rows))
    return out


def _norm(text):
    return re.sub(r'[^a-z0-9]+', ' ', str(text).lower()).strip()


def _stem(uid):
    return Path(str(uid).split('::')[-1]).name.replace('.hdf5', '').replace('_demo', '')


def check_d(run_dir, test_glob):
    sel = json.loads((Path(run_dir) / 'selection.json').read_text())
    train = []
    for m in sel['manifest_paths']:
        r = json.loads(Path(m).read_text())
        train.append(dict(task_uid=r['task_uid'], language=r.get('language'), stem=_stem(r['task_uid']), split=r['split']))
    tests = []
    for m in sorted(glob.glob(test_glob)):
        r = json.loads(Path(m).read_text())
        tests.append(dict(task_uid=r['task_uid'], language=r.get('language'), stem=_stem(r['task_uid']), split=r['split']))
    t_uid = {t['task_uid'] for t in train}
    t_lang = {_norm(t['language']): t for t in train}
    t_stem = {t['stem']: t for t in train}
    overlap = []
    for t in tests:
        hit = dict(test_task=t['stem'], test_language=t['language'], uid_overlap=t['task_uid'] in t_uid,
                   language_overlap=_norm(t['language']) in t_lang, stem_overlap=t['stem'] in t_stem)
        if hit['language_overlap']:
            hit['train_task_same_language'] = t_lang[_norm(t['language'])]['stem']
        if hit['stem_overlap']:
            hit['train_task_same_stem'] = t_stem[t['stem']]['task_uid']
        overlap.append(hit)
    flagged = [h for h in overlap if h['uid_overlap'] or h['language_overlap'] or h['stem_overlap']]
    return dict(n_train_tasks=len(train), n_test_tasks=len(tests), test_splits=sorted({t['split'] for t in tests}),
                train_splits=sorted({t['split'] for t in train}), per_test_task=overlap, overlapping=flagged)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True, help='prepared KSP7 run directory (resolved_config.yaml)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--test-manifest-glob', default=DEFAULT_TEST_GLOB)
    ap.add_argument('--skip', default='', help='comma list of checks to skip (a,b,c,d)')
    ap.add_argument('--c-time-protocol', default='r1_post_action', choices=['r0_native', 'r1_post_action'],
                    help='eval prompt time domain for check c (KSP7 eval default: r1_post_action)')
    args = ap.parse_args()
    from omegaconf import OmegaConf
    args.out.mkdir(parents=True, exist_ok=True)
    skip = set(filter(None, args.skip.split(',')))
    result = dict(run=str(args.run))
    if 'd' not in skip:
        result['d'] = check_d(args.run, args.test_manifest_glob)
        print('d', json.dumps(result['d']['overlapping']), flush=True)
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build(cfg, args.run)
    try:
        result['warp_config'] = env['warp']
        result['plan_config'] = env['plan']
        if 'a' not in skip:
            result['a'] = check_a(env, args.out)
        if 'b' not in skip:
            result['b'], result['strips'] = check_b(env, args.out)
        if 'c' not in skip:
            result['c'] = check_c(env, args.run, time_protocol=args.c_time_protocol)
    finally:
        env['scope'].__exit__(None, None, None)
    ok = dict(a=all(r['ok'] for r in result.get('a', [])), b=all(r['ok'] for r in result.get('b', [])),
              c=result.get('c', {}).get('ok', True))
    result['ok'] = ok
    (args.out / 'k7_p0_data_checks.json').write_text(json.dumps(result, indent=1, default=str))
    print('RESULT', json.dumps(ok), flush=True)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == '__main__':
    main()
