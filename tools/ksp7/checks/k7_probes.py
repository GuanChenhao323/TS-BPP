"""K7 Phase 1b collapse probes (SSH_RUNBOOK_KSP7 Phase 1b; design/v7_3_critique_fable.md section 4). Diagnostics only.

Subcommands
  clip  --run R1_RUN --out OUT          per-task mean agentview first-frame CLIP CLS (frozen vit_base_patch16_clip_224.openai)
                                        of the training tasks, cosine neighbour table, BDDL init-layout flag
  pa    --run TRAIN_RUN --ckpt CKPT --clip CLIP_JSON [--kind ksp7] --out OUT   prompt-condition sensitivity
                                        (P-a / P-d on BPP; the same conditions on a KSP7 checkpoint as a supplement)
  pb    --run TRAIN_RUN --ckpt CKPT --out OUT                      KSP7 forced one-hot windows (P-b)
  pc    --run TRAIN_RUN --ckpt CKPT --out OUT                      KSP7 stage-2 IRLS weight maps / residuals / theta (P-c)

Common protocol: 200 TRAINING batches (fixed numpy seed for task / prompt / query choice; prompt warp off), policy in
eval mode with the checkpoint's saved weights (BPP saves the EMA-copied weights as 'model'), bf16 autocast as in
training. Per batch the diffusion noise, the input perturbation and the timesteps are drawn once from a seeded
generator and reused for every condition, so loss differences come only from the condition. Per-sample losses are
kept; Delta = mean(L_cond) / mean(L_true) - 1 per group with a 95 % bootstrap CI over batches (prompt shared in a batch).
Groups: all; query phase t/T < 0.4 vs >= 0.4; diffusion timestep in the lowest 20 % vs the rest.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools', 'tools/ksp7/checks'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))
# K7_IMPL=<dir with ksp7/, ksp/, tsbpp/>: load the model code a checkpoint was trained with (e.g. a run's frozen
# run_sources/<run>/implementation, or a copy with the P-b' hook) instead of the repository's current code
import os as _os
if _os.environ.get('K7_IMPL'):
    sys.path.insert(0, _os.environ['K7_IMPL'])

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
GRAD_ON = False
PROGRESS = 1.0           # --progress: encoder progress for KSP7 probes (P-a': the checkpoint's training progress)
FIX_TAU = False          # with --progress: tau pinned to the TRAINING schedule at PROGRESS (v7.3 code used 1.0 in eval)
LIVE_SCAFFOLD = False    # --live-scaffold: the scaffold reads keys as in training with p_drop = 0 (P-a')
WINDOW = 'posterior'     # --window (P-a''): 'posterior' = hindsight q from the future actions; 'prior' = read(..., actions=None)


def _nograd():
    import contextlib
    import torch
    return contextlib.nullcontext() if GRAD_ON else torch.no_grad()
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
EARLY = 0.4
LOW_T_FRAC = 0.2


# ------------------------------------------------------------------------------------------------- utilities
def to_dev(x, device):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_dev(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_dev(v, device) for v in x)
    return x


def boot_ratio(cond, true, groups, n_boot=2000, seed=0):
    """cond/true: per-sample losses, groups: per-sample batch id. ratio of means - 1 with a batch-cluster bootstrap."""
    cond, true, groups = np.asarray(cond, float), np.asarray(true, float), np.asarray(groups)
    if len(cond) == 0:
        return dict(n=0)
    ids = np.unique(groups)
    sc = np.array([cond[groups == g].sum() for g in ids])
    st = np.array([true[groups == g].sum() for g in ids])
    est = sc.sum() / st.sum() - 1.0
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        bs.append(sc[pick].sum() / st[pick].sum() - 1.0)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(n=int(len(cond)), batches=int(len(ids)), delta=round(float(est), 5), lo=round(float(lo), 5),
                hi=round(float(hi), 5))


def split_groups(phase, ts, n_t):
    low = ts < LOW_T_FRAC * n_t
    early = phase < EARLY
    return dict(all=np.ones_like(early), early=early, late=~early, low_t=low, high_t=~low,
                early_low_t=early & low, early_high_t=early & ~low, late_low_t=~early & low, late_high_t=~early & ~low)


def task_stem(task_uid):
    return Path(str(task_uid).split('::')[-1]).name.replace('.hdf5', '').replace('_demo', '')


# ------------------------------------------------------------------------------------------------- data
def build_bpp(cfg):
    """R1 query/prompt views + tsbpp CrossEpisodeBatchedByTaskDataset inside shared_prompt_batch_scope (as the R1
    workspace); the scope stays open (returned ExitStack)."""
    import hydra
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from tsbpp import cross_episode_batching as r1
    stack = contextlib.ExitStack()
    stack.enter_context(r1.shared_prompt_batch_scope())
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    pcfg = OmegaConf.to_container(cfg.task.dataset, resolve=True)
    pcfg.update(only_prompt=True, training_split_info=dataset.get_training_split_info(),
                replay_buffer=dataset.replay_buffer, dataset_path=None)
    prompt_dataset = hydra.utils.instantiate(pcfg)
    dataset.set_ignore_prompt(True)
    loader_cfg = {**OmegaConf.to_container(cfg.dataloader, resolve=True), 'collate_fn': collate_prompts}
    bd = r1.CrossEpisodeBatchedByTaskDataset(dataset, loader_cfg, cfg.task.shape_meta,
                                             cfg.training.group_dataloader_by_task.balanced, prompt_dataset)
    return dict(batched=bd, dataset=dataset, prompt_dataset=prompt_dataset, stack=stack, kind='bpp')


def build_ksp7(cfg, run):
    import k7_p0_data_checks as C
    env = C.build(cfg, run)
    env['batched'].warp_config = dict(env['batched'].warp_config or {}, p_warp=0.0)   # warp off
    stack = contextlib.ExitStack()
    stack.callback(env['scope'].__exit__, None, None, None)
    env.update(stack=stack, kind='ksp7')
    return env


def task_tables(bd):
    """task_name -> task_uid, and task_uid -> task_name, from the batching plans."""
    uids = np.asarray(bd.dataset.replay_buffer.meta['task_uids'])
    name_to_uid = {}
    for name, (qi, qe, pi, pe) in bd._plans.items():
        name_to_uid[name] = str(uids[qe[0]])
    return name_to_uid, {u: n for n, u in name_to_uid.items()}


def prompt_item(env, pidx):
    from behavior_prompting.common.pytorch_util import add_batch_dim
    bd = env['batched']
    if env['kind'] == 'ksp7':
        return add_batch_dim(bd._prompt_item(int(pidx)))
    return add_batch_dim(bd.prompt_dataset[int(pidx)]['obs']['prompt'])


def query_batch(env, task_name, prompt_choice, seed):
    """Query rows of `task_name` excluding the prompt's episode (R1 rule), via _TaggedSubset, torch-seeded shuffle.
    Returns (batch without prompt, t (B,), T (B,), episode (B,))."""
    import torch
    from torch.utils.data import DataLoader
    from tsbpp import cross_episode_batching as r1
    from ksp.data.ksp_batching import _TaggedSubset
    bd = env['batched']
    qi, qe, pi, pe = bd._plans[task_name]
    prompt_uid = bd._episode_uids[pe[prompt_choice]]
    eligible = qi[~(bd._episode_uids == prompt_uid)[qe]]
    torch.manual_seed(seed)
    token = r1._query_batch_read.set(True)
    try:
        batch = next(iter(DataLoader(_TaggedSubset(bd.dataset, eligible.tolist()), **bd.dataloader_config)))
    finally:
        r1._query_batch_read.reset(token)
    rows = batch['metadata']['ksp_query_index']
    rows = rows.tolist() if hasattr(rows, 'tolist') else list(rows)
    trip = np.asarray([bd._query_indices[r][:3] for r in rows], dtype=np.int64)
    rb = bd.dataset.replay_buffer
    T = np.asarray(rb.task_lengths)[trip[:, 2]].astype(np.int64)
    return batch, trip[:, 0], T, trip[:, 1]


def sample_plan(env, n_batches, seed, clip=None):
    """Deterministic list of (task_name, true prompt choice, query seed) + condition prompt indices."""
    bd = env['batched']
    rng = np.random.default_rng(seed)
    names = sorted(bd._plans)
    plan = []
    for b in range(n_batches):
        name = names[int(rng.integers(len(names)))]
        qi, qe, pi, pe = bd._plans[name]
        c = int(rng.integers(len(pi)))
        rec = dict(task=name, choice=c, prompt_idx=int(pi[c]), query_seed=int(rng.integers(2 ** 31 - 1)))
        others = [j for j in range(len(pi)) if bd._episode_uids[pe[j]] != bd._episode_uids[pe[c]]]
        rec['same_task_other_demo'] = int(pi[others[int(rng.integers(len(others)))]]) if others else None
        if clip is not None:
            uid = clip['name_to_uid'][name]
            nb = clip['neighbour'][uid]
            nb_name = clip['uid_to_name'][nb]
            npi = bd._plans[nb_name][2]
            rec['same_scene_other_goal'] = int(npi[int(rng.integers(len(npi)))])
            rec['neighbour_task'] = task_stem(nb)
            far = clip['far'][uid]
            fu = far[int(rng.integers(len(far)))]
            fpi = bd._plans[clip['uid_to_name'][fu]][2]
            rec['other_scene'] = int(fpi[int(rng.integers(len(fpi)))])
            rec['far_task'] = task_stem(fu)
        plan.append(rec)
    return plan


def fixed_noise(shape, n_t, input_pertub, device, seed):
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    noise = torch.randn(shape, generator=g)
    extra = torch.randn(shape, generator=g)
    ts = torch.randint(0, n_t, (shape[0],), generator=g).long()
    return noise.to(device), (noise + input_pertub * extra).to(device), ts.to(device)


LEGACY_V75 = False         # --legacy-v75: checkpoint trained with v7.5 code (C0, C0-full)
# buffers added after v7.5 (v7.6 budget); absent from v7.5 checkpoints and unused at inference -> filled with their init
V75_MISSING_BUFFERS = ('budget_lambda', 'budget_rho_ema')


def _load_legacy_v75(ckpt):
    import dill
    import hydra
    import torch
    payload = torch.load(str(ckpt), map_location='cpu', pickle_module=dill)
    cfg, states = payload['cfg'], payload['state_dicts']
    target = str(cfg.model.get('_target_', ''))
    if not target.startswith('ksp7.'):
        raise ValueError(f'--legacy-v75 expects a ksp7 checkpoint, got {target!r}')
    policy = hydra.utils.instantiate(cfg.model)
    sd = dict(states['model'])
    missing = sorted(set(policy.state_dict()) - set(sd))
    if any(k not in V75_MISSING_BUFFERS for k in missing):
        raise ValueError(f'--legacy-v75: unexpected missing keys {missing}')
    fresh = policy.state_dict()
    sd.update({k: fresh[k] for k in missing})
    keys = policy.load_state_dict(sd, strict=True)
    info = dict(kind='ksp7', state_key='model', model_target=target, legacy_v75=True, filled_buffers=missing,
                strict_loading=dict(missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys)),
                checkpoint_task=str(cfg.task.name))
    return policy, info


def load(kind, ckpt, bpp_root):
    import torch
    from ksp.eval.libero_rollout import load_policy
    if LEGACY_V75 and kind == 'ksp7':
        policy, info = _load_legacy_v75(ckpt)
        policy.eval().cuda()
        return policy, info
    policy, cfg, info = load_policy(kind, ckpt, bpp_root, state_key='model')
    policy.eval().cuda()
    return policy, info


# ------------------------------------------------------------------------------------------------- clip
def cmd_clip(args):
    import h5py
    import timm
    import torch
    import torch.nn.functional as F
    sel = json.loads((args.run / 'selection.json').read_text())
    train_uids = set(sel['train_episode_uids'])
    model = timm.create_model('vit_base_patch16_clip_224.openai', pretrained=True).eval().cuda()
    mean = torch.tensor(CLIP_MEAN, device='cuda').view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device='cuda').view(1, 3, 1, 1)
    feats, layouts, langs = {}, {}, {}
    bddl_root = Path(args.bpp_root) / 'behavior_prompting/train_network/env/libero/bddl_files'
    for m in sel['manifest_paths']:
        rec = json.loads(Path(m).read_text())
        uid = rec['task_uid']
        langs[uid] = rec.get('language')
        keys = [e['demo_key'] for e in rec['episodes'] if e['episode_uid'] in train_uids]
        imgs = []
        with h5py.File(rec['canonical_path'], 'r') as h:
            for k in keys:
                imgs.append(np.asarray(h[f'data/{k}/obs/agentview_rgb'][0]))
        x = torch.from_numpy(np.stack(imgs)).cuda().permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
        with torch.no_grad():
            cls = model.forward_features((x - mean) / std)[:, 0]
        feats[uid] = F.normalize(cls.float().mean(0), dim=0).cpu().numpy()
        view = Path(uid.split('::')[-1]).parent.name
        bddl = bddl_root / view / (task_stem(uid) + '.bddl')
        txt = bddl.read_text() if bddl.exists() else ''
        layouts[uid] = _init_block(txt) if txt else None
    uids = sorted(feats)
    M = np.stack([feats[u] for u in uids])
    S = M @ M.T
    neighbour, far, rows = {}, {}, []
    for i, u in enumerate(uids):
        order = [j for j in np.argsort(-S[i]) if j != i]
        nb = uids[order[0]]
        neighbour[u] = nb
        far[u] = [uids[j] for j in order[20:]]
        rows.append(dict(task=task_stem(u), neighbour=task_stem(nb), cos=round(float(S[i, order[0]]), 4),
                         init_layout_differs=(layouts[u] is None or layouts[nb] is None or layouts[u] != layouts[nb]),
                         layout_missing=layouts[u] is None or layouts[nb] is None,
                         cos_rank21=round(float(S[i, order[20]]), 4)))
    out = dict(model='vit_base_patch16_clip_224.openai', n_tasks=len(uids), neighbour=neighbour, far=far, pairs=rows,
               n_layout_differs=int(sum(r['init_layout_differs'] for r in rows)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['task'][:70]:70s} -> {r['neighbour'][:70]:70s} cos={r['cos']} layout_differs={r['init_layout_differs']}")
    print('layout differs for', out['n_layout_differs'], 'of', len(rows), 'pairs')


def _init_block(txt):
    i = txt.find('(:init')
    if i < 0:
        return None
    depth, j = 0, i
    for j in range(i, len(txt)):
        depth += txt[j] == '('
        depth -= txt[j] == ')'
        if depth == 0:
            break
    return re.sub(r'\s+', ' ', txt[i:j + 1]).strip()


# ------------------------------------------------------------------------------------------------- P-a / P-d
def bpp_losses(policy, batch, noise, noisy_noise, ts):
    import torch
    import torch.nn.functional as F
    from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt
    with _nograd(), torch.autocast('cuda', dtype=torch.bfloat16):
        nobs = normalize_obs_with_optional_prompt(batch['obs'], policy.normalizer)
        nact = policy.normalizer['action'].normalize(batch['action'])
        cond, _ = policy.obs_encoder(nobs)
        noisy = policy.noise_scheduler.add_noise(nact, noisy_noise, ts)
        pred = policy.model(noisy, ts, local_cond=None, global_cond=cond)
    target = noise if policy.noise_scheduler.config.prediction_type == 'epsilon' else nact
    return F.mse_loss(pred.float(), target.float(), reduction='none').reshape(pred.shape[0], -1).mean(1).detach().cpu().numpy()


def cmd_pa(args):
    from omegaconf import OmegaConf
    clip = json.loads(args.clip.read_text())
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run) if args.kind == 'ksp7' else build_bpp(cfg)
    try:
        name_to_uid, uid_to_name = task_tables(env['batched'])
        clip['name_to_uid'], clip['uid_to_name'] = name_to_uid, uid_to_name
        policy, info = load(args.kind, args.ckpt, args.bpp_root)
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, clip)
        conds = ['true', 'same_task_other_demo', 'same_scene_other_goal', 'other_scene']
        L = {c: [] for c in conds}
        meta = dict(phase=[], ts=[], batch=[])
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            for c in conds:
                pidx = rec['prompt_idx'] if c == 'true' else rec[c]
                obs = dict(batch['obs'])
                obs['prompt'] = to_dev(prompt_item(env, pidx), 'cuda')
                if args.kind == 'ksp7':
                    comp, nact, current, _ = ksp7_prepare(policy, dict(batch, obs=obs))
                    L[c].append(ksp7_losses(policy, comp, nact, current, noise, nn_, ts, done_ok_for(policy, t, T))[0])
                else:
                    L[c].append(bpp_losses(policy, dict(batch, obs=obs), noise, nn_, ts))
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds), flush=True)
        summarize(args, L, meta, n_t, plan, info, 'true')
    finally:
        env['stack'].close()


def _resample_time(x, n_dst, step=1):
    """x (1, n_src * step, ...) -> (1, n_dst * step, ...) by uniform chunk-index resampling (round(linspace))."""
    import torch
    n_src = x.shape[1] // step
    idx = torch.round(torch.linspace(0, n_src - 1, n_dst, device=x.device)).long()
    if step == 1:
        return x[:, idx]
    y = x[:, :n_src * step].reshape(x.shape[0], n_src, step, *x.shape[2:])[:, idx]
    return y.reshape(x.shape[0], n_dst * step, *x.shape[2:])


def mix_prompt(base, donor, parts, chunk=20):
    """BPP prompt dict = `base` with the components in `parts` ({'proprio', 'images', 'actions'}) taken from `donor`,
    time-resampled to the base length (chunk index for actions, frame index for observations). Metadata from base."""
    out = dict(base)
    out['obs'] = dict(base['obs'])
    for k, v in base['obs'].items():
        is_img = v.ndim >= 5
        if ('images' in parts and is_img) or ('proprio' in parts and not is_img):
            out['obs'][k] = _resample_time(donor['obs'][k], v.shape[1]).to(v.dtype)
    if 'actions' in parts:
        a = base['action']
        if a.ndim == 4:                                   # BPP native prompt: (1, n, chunk, 10), already chunked
            out['action'] = _resample_time(donor['action'], a.shape[1]).to(a.dtype)
        else:                                             # flat (1, n * chunk, 10)
            out['action'] = _resample_time(donor['action'], a.shape[1] // chunk, chunk).to(a.dtype)
    return out


def cmd_pe(args):
    """D1 / P-e (BPP): which prompt component carries the goal. Conditions relative to the same-scene / other-goal
    neighbour prompt: full swap; swap ONLY proprio / images / actions (others true); keep ONLY proprio / images / actions
    (others from the neighbour); current-pose shuffle (ee_pos / ee_ori of the current obs permuted across the batch)."""
    import torch
    from omegaconf import OmegaConf
    clip = json.loads(args.clip.read_text())
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_bpp(cfg)
    try:
        name_to_uid, uid_to_name = task_tables(env['batched'])
        clip['name_to_uid'], clip['uid_to_name'] = name_to_uid, uid_to_name
        policy, info = load('bpp', args.ckpt, args.bpp_root)
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, clip)
        comps = ('proprio', 'images', 'actions')
        conds = ['true', 'full_swap'] + [f'swap_only_{c}' for c in comps] + [f'keep_only_{c}' for c in comps] + ['pose_shuffle']
        L = {c: [] for c in conds}
        meta = dict(phase=[], ts=[], batch=[])
        shapes = None
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            tp = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            nb = to_dev(prompt_item(env, rec['same_scene_other_goal']), 'cuda')
            if shapes is None:
                shapes = {k: list(v.shape) for k, v in tp['obs'].items()}
                shapes['action'] = list(tp['action'].shape)
                print('prompt shapes', json.dumps(shapes), flush=True)
            prompts = dict(true=tp, full_swap=nb)
            for c in comps:
                prompts[f'swap_only_{c}'] = mix_prompt(tp, nb, {c})
                prompts[f'keep_only_{c}'] = mix_prompt(nb, tp, {c})
            g = torch.Generator(device='cpu').manual_seed(args.seed * 7919 + b)
            perm = torch.randperm(batch['action'].shape[0], generator=g).to('cuda')
            for c in conds:
                obs = dict(batch['obs'])
                if c == 'pose_shuffle':
                    for k in list(obs):
                        if k in ('ee_pos', 'ee_ori') or k.endswith('ee_pos') or k.endswith('ee_ori'):
                            obs[k] = obs[k][perm]
                    obs['prompt'] = tp
                else:
                    obs['prompt'] = prompts[c]
                L[c].append(bpp_losses(policy, dict(batch, obs=obs), noise, nn_, ts))
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds), flush=True)
        summarize(args, L, meta, n_t, plan, info, 'true', dict(prompt_shapes=shapes, resample='uniform chunk index'))
    finally:
        env['stack'].close()


def summarize(args, L, meta, n_t, plan, info, ref, extra=None):
    phase = np.concatenate(meta['phase'])
    ts = np.concatenate(meta['ts'])
    bid = np.concatenate(meta['batch'])
    groups = split_groups(phase, ts, n_t)
    Lc = {c: np.concatenate(v) for c, v in L.items()}
    res = dict(ckpt=str(args.ckpt), run=str(args.run), batches=len(plan), samples=int(len(phase)),
               probe_modes=dict(progress=PROGRESS, fix_tau=FIX_TAU, live_scaffold=LIVE_SCAFFOLD, grad_on=GRAD_ON,
                                window=WINDOW),
               phase_range=[float(phase.min()), float(phase.max())], early_frac=float((phase < EARLY).mean()),
               load_info=info, mean_loss={c: float(v.mean()) for c, v in Lc.items()}, delta={})
    for c in Lc:
        if c == ref:
            continue
        res['delta'][c] = {g: boot_ratio(Lc[c][m], Lc[ref][m], bid[m]) for g, m in groups.items()}
    if extra:
        res.update(extra)
    res['plan_head'] = plan[:10]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=str))
    np.savez_compressed(args.out.with_suffix('.npz'), phase=phase, ts=ts, batch=bid, **{f'L_{c}': v for c, v in Lc.items()})
    for c, d in res['delta'].items():
        print(c, json.dumps({g: (v.get('delta'), v.get('lo'), v.get('hi')) for g, v in d.items()}))


# ------------------------------------------------------------------------------------------------- P-b
def _apply_probe_modes(enc):
    """--progress / --live-scaffold (P-a'): applied once per encoder instance; diagnostics only."""
    if getattr(enc, '_probe_modes_applied', False):
        return
    if FIX_TAU:
        mod = sys.modules[type(enc).__module__]
        c = enc.cfg
        tau_val = float(mod._lin(PROGRESS, c['tau_ramp'][0], c['tau_ramp'][1], 1.0, c['tau_end']))
        enc.tau = lambda: tau_val                      # instance attribute shadows the method (v7.3 eval read 1.0)
        enc._probe_tau = tau_val
    if LIVE_SCAFFOLD:
        sc = getattr(enc, 'scaffold', None)
        if sc is None:
            raise ValueError('--live-scaffold: this encoder has no scaffold')
        orig = sc.forward
        sc.forward = lambda cur, keys, valid, p_drop, training: orig(cur, keys, valid, 0.0, True)
    enc._probe_modes_applied = True


def ksp7_prepare(policy, batch):
    import torch
    enc = policy.obs_encoder
    enc.progress = PROGRESS
    _apply_probe_modes(enc)
    obs = dict(batch['obs'])
    prompt = obs.pop('prompt')
    with _nograd(), torch.autocast('cuda', dtype=torch.bfloat16):
        comp = enc.compile_prompt(policy._prep_prompt(prompt))
        nact = policy.normalizer['action'].normalize(batch['action'])
        current = enc.encode_current(obs)
    return comp, nact, current, prompt


def done_ok_for(policy, t, T):
    """v7.3 F3 training rule (None for v7.2 or when the mask is off): DONE admissible iff t >= T - done_margin."""
    import inspect
    import torch
    c = getattr(policy, 'ksp7_train_cfg', {}) or {}
    if 'done_ok' not in inspect.signature(policy.obs_encoder.read).parameters or not c.get('done_mask', False):
        return None
    t, T = torch.as_tensor(t, device='cuda'), torch.as_tensor(T, device='cuda')
    return t >= (T - float(c['done_margin']))


def ksp7_losses(policy, comp, nact, current, noise, noisy_noise, ts, done_ok=None):
    import torch
    import torch.nn.functional as F
    enc = policy.obs_encoder
    kw = {} if done_ok is None else dict(done_ok=done_ok)
    with _nograd(), torch.autocast('cuda', dtype=torch.bfloat16):
        acts = None if WINDOW == 'prior' else nact        # P-a'' prior window: no hindsight (q = None -> w = p)
        cond, aux = enc.read(None, comp, actions=acts, mode='train', current=current, **kw)
        noisy = policy.noise_scheduler.add_noise(nact, noisy_noise, ts)
        pred = policy.model(noisy, ts, local_cond=None, global_cond=cond)
    target = noise if policy.noise_scheduler.config.prediction_type == 'epsilon' else nact
    loss = F.mse_loss(pred.float(), target.float(), reduction='none').reshape(pred.shape[0], -1).mean(1)
    return loss.detach().cpu().numpy(), aux


def prompt_post_times(prompt, plan_cfg):
    """Normalised post-frame time of every prompt chunk from the raw prompt actions (zero-padded tail removed)."""
    from ksp7.prompt_plan import plan_prompt
    a = prompt['action'][0].float().cpu().numpy()
    nz = np.flatnonzero(np.abs(a).sum(1) > 0)
    T = int(nz[-1]) + 1
    p = plan_prompt(a[:T], chunk=int(plan_cfg['chunk']), gripper_threshold=plan_cfg['gripper_threshold'],
                    dwell_ratio=plan_cfg['dwell_ratio'], event_offset=int(plan_cfg['event_offset']),
                    use_events=bool(plan_cfg['use_events']))
    return p.post_steps / max(T - 1, 1), p


def cmd_pb(args):
    import torch
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    try:
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        enc = policy.obs_encoder
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed)
        original = enc._window_source
        if args.mix_true and not hasattr(enc, 'probe_mix_window'):
            raise ValueError("--mix-true needs an encoder with the P-b' hook `probe_mix_window` (v7.3.1, or K7_IMPL copy)")
        L = dict(true=[], forced_min=[], forced_max=[], forced_mean=[])
        meta = dict(phase=[], ts=[], batch=[])
        spread, early_rows, per_batch = [], [], []
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            batch['obs']['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            comp, nact, current, prompt = ksp7_prepare(policy, batch)
            dok = done_ok_for(policy, t, T)
            l_true, aux = ksp7_losses(policy, comp, nact, current, noise, nn_, ts, dok)
            if args.mix_true:                                  # P-b': progress / ego mixture fixed at the true window
                enc.probe_mix_window = aux['wt'].detach().float()
            n = comp['n']
            keep = comp['keep'].bool().cpu().numpy()
            kept = np.flatnonzero(keep)
            forced = {}
            for k in list(kept) + [n]:                       # every kept key, then DONE (index n)
                def src(p, q, mode, ranks, z, valid, _k=int(k)):
                    oh = torch.zeros_like(p, dtype=torch.float32)
                    oh[:, _k] = 1.0
                    shift = torch.ones(p.shape[0], 1, device=p.device)
                    nxt = enc._shifted_window(oh, ranks, z, valid, shift)
                    return oh, oh, nxt
                enc._window_source = src
                try:
                    forced[int(k)], _ = ksp7_losses(policy, comp, nact, current, noise, nn_, ts, dok)
                finally:
                    enc._window_source = original
            enc.probe_mix_window = None
            F_ = np.stack([forced[k] for k in forced])        # (K+1, B)
            keys = list(forced)
            sp = (F_.max(0) - F_.min(0)) / np.maximum(F_.mean(0), 1e-8)
            spread.append(sp)
            L['true'].append(l_true)
            L['forced_min'].append(F_.min(0))
            L['forced_max'].append(F_.max(0))
            L['forced_mean'].append(F_.mean(0))
            ph = t / np.maximum(T, 1)
            meta['phase'].append(ph)
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            post_t, pplan = prompt_post_times(prompt, env['plan'])
            if pplan.n != n:
                raise AssertionError(f'prompt plan n {pplan.n} != compiled n {n}')
            argmin_key = np.asarray(keys)[F_.argmin(0)]
            for i in np.flatnonzero(ph < EARLY):
                after = [k for k in kept if post_t[k] >= ph[i]]
                nearest = min(after, key=lambda k: post_t[k] - ph[i]) if after else n
                early_rows.append(dict(batch=b, phase=float(ph[i]), argmin=int(argmin_key[i]), nearest=int(nearest),
                                       argmin_is_done=bool(argmin_key[i] == n), nearest_is_done=bool(nearest == n),
                                       match=bool(argmin_key[i] == nearest)))
            q_arg = aux['q'].argmax(1).cpu().numpy() if aux.get('q') is not None else None
            per_batch.append(dict(batch=b, n=int(n), K=int(len(kept)), spread_mean=float(sp.mean()),
                                  loss_true=float(l_true.mean()), forced_by_key={str(k): float(forced[k].mean()) for k in keys},
                                  q_argmax_counts=None if q_arg is None else np.bincount(q_arg, minlength=n + 1).tolist()))
            if b % 20 == 0:
                print(f"batch {b}: n={n} K={len(kept)} spread={sp.mean():.4f} true={l_true.mean():.4f} "
                      f"forced[min/max]={F_.min(0).mean():.4f}/{F_.max(0).mean():.4f}", flush=True)
        sp_all = np.concatenate(spread)
        phase = np.concatenate(meta['phase'])
        bid = np.concatenate(meta['batch'])
        ts_all = np.concatenate(meta['ts'])
        groups = split_groups(phase, ts_all, n_t)
        sp_stats = {}
        for g, m in groups.items():
            v = sp_all[m]
            ids = np.unique(bid[m])
            rng = np.random.default_rng(0)
            bm = [np.mean(np.concatenate([v[bid[m] == i] for i in rng.choice(ids, len(ids))])) for _ in range(1000)]
            sp_stats[g] = dict(n=int(m.sum()), mean=round(float(v.mean()), 5), median=round(float(np.median(v)), 5),
                               lo=round(float(np.quantile(bm, 0.025)), 5), hi=round(float(np.quantile(bm, 0.975)), 5))
        er = early_rows
        early = dict(n=len(er), match_rate=float(np.mean([r['match'] for r in er])) if er else None,
                     argmin_done_rate=float(np.mean([r['argmin_is_done'] for r in er])) if er else None,
                     nearest_done_rate=float(np.mean([r['nearest_is_done'] for r in er])) if er else None)
        extra = dict(spread=sp_stats, early_key=early, per_batch=per_batch, mix_true=bool(args.mix_true))
        summarize(args, L, meta, n_t, plan, info, 'true', extra)
        print('spread', json.dumps(sp_stats))
        print('early', json.dumps(early))
    finally:
        env['stack'].close()


# ------------------------------------------------------------------------------------------------- P-c
def cmd_pc(args):
    import torch
    import ksp7.modules as km
    from omegaconf import OmegaConf
    from ksp7.geometry import grid_coords, similarity_apply
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    captured = []
    orig_fit = km.fit_similarity_irls

    def fit(mu, w0, coords, lam, sigma, steps):
        theta, w = orig_fit(mu, w0, coords, lam, sigma, steps)
        captured.append(dict(mu=mu.detach().float(), w0=w0.detach().float(), w=w.detach().float(),
                             theta=theta.detach().float()))
        return theta, w
    km.fit_similarity_irls = fit
    try:
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        enc = policy.obs_encoder
        if enc.stage != 2:
            raise ValueError('P-c needs a stage-2 checkpoint')
        g = int(enc.cfg['grid'])
        coords = grid_coords(g).cuda()
        cams = list(enc.rgb_keys)
        acc = {k: dict(w=np.zeros(g * g), w_share=np.zeros(g * g), w0=np.zeros(g * g), delta=np.zeros(g * g),
                       resid=np.zeros(g * g), count=0, theta=[]) for k in cams}
        overlays = {k: [] for k in cams}
        plan = sample_plan(env, args.batches, args.seed)
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            batch['obs']['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            captured.clear()
            comp, nact, current, prompt = ksp7_prepare(policy, batch)
            dok = done_ok_for(policy, t, T)
            with _nograd(), torch.autocast('cuda', dtype=torch.bfloat16):
                enc.read(None, comp, actions=nact, mode='train', current=current, **({} if dok is None else dict(done_ok=dok)))
            if len(captured) != len(cams):
                raise AssertionError(f'expected {len(cams)} IRLS fits per read, got {len(captured)}')
            keep = comp['keep'].bool()
            for k, cap in zip(cams, captured):                  # _relations_all iterates rgb_keys in order
                w = cap['w'][:, keep]                          # (B, K, 49)
                w0 = cap['w0'][:, keep]
                mu = cap['mu'][:, keep]
                th = cap['theta'][:, keep]
                delta = (mu - coords).norm(dim=-1)
                resid = (mu - similarity_apply(th, coords)).norm(dim=-1)
                a = acc[k]
                a['w'] += w.sum((0, 1)).cpu().numpy()
                a['w_share'] += (w / w.sum(-1, keepdim=True).clamp_min(1e-8)).sum((0, 1)).cpu().numpy()
                a['w0'] += w0.sum((0, 1)).cpu().numpy()
                a['delta'] += delta.sum((0, 1)).cpu().numpy()
                a['resid'] += resid.sum((0, 1)).cpu().numpy()
                a['count'] += int(w.shape[0] * w.shape[1])
                tt = th.reshape(-1, 4).cpu().numpy()
                a['theta'].append(tt[np.random.default_rng(b).choice(len(tt), min(64, len(tt)), replace=False)])
                if len(overlays[k]) < 4 and b % 25 == 0:
                    img = batch['obs'][k][0, -1].float().cpu().numpy()
                    overlays[k].append(dict(img=img, w=w[0, 0].cpu().numpy(), d=(mu[0, 0] - coords).cpu().numpy(),
                                            batch=b, task=task_stem(rec['task'])))
            if b % 20 == 0:
                print(f'batch {b} done', flush=True)
        out = dict(ckpt=str(args.ckpt), batches=len(plan), grid=g, cameras={})
        sm = getattr(enc, 'static_map', None)              # v7.3 F4 attached-cell map (EMA), rows = rgb_keys order
        if sm is not None:
            smn = sm.float().cpu().numpy().reshape(len(cams), g, g)
            out['static_map'] = {k: dict(map=smn[i].round(3).tolist(), mean=round(float(smn[i].mean()), 4),
                                         bottom_two_rows=round(float(smn[i][g - 2:].mean()), 4),
                                         bottom_centre_3x3=round(float(smn[i][g - 3:, (g - 3) // 2:(g + 3) // 2].mean()), 4))
                                 for i, k in enumerate(cams)}
        for k in cams:
            a = acc[k]
            c = max(a['count'], 1)
            th = np.concatenate(a['theta'])
            scale = np.sqrt(th[:, 0] ** 2 + th[:, 1] ** 2)
            rot = np.degrees(np.arctan2(th[:, 1], th[:, 0]))
            share = (a['w_share'] / c).reshape(g, g)
            out['cameras'][k] = dict(
                pairs=a['count'], weight_mean=(a['w'] / c).reshape(g, g).round(4).tolist(),
                weight_share=share.round(4).tolist(), w0_mean=(a['w0'] / c).reshape(g, g).round(4).tolist(),
                delta_mean=(a['delta'] / c).reshape(g, g).round(4).tolist(),
                resid_mean=(a['resid'] / c).reshape(g, g).round(4).tolist(),
                share_bottom_centre_3x3=round(float(share[g - 3:, (g - 3) // 2:(g + 3) // 2].sum()), 4),
                share_bottom_two_rows=round(float(share[g - 2:].sum()), 4),
                theta=dict(scale=_q(scale), rot_deg=_q(rot), tx=_q(th[:, 2]), ty=_q(th[:, 3])))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
        _plot_pc(out, overlays, args.out.with_suffix('.png'))
        for k, v in out['cameras'].items():
            print(k, 'share bottom-centre 3x3', v['share_bottom_centre_3x3'], 'bottom two rows', v['share_bottom_two_rows'],
                  'theta', json.dumps(v['theta']))
    finally:
        km.fit_similarity_irls = orig_fit
        env['stack'].close()


def _q(x):
    x = np.asarray(x, float)
    return dict(mean=round(float(x.mean()), 4), std=round(float(x.std()), 4),
                p05=round(float(np.quantile(x, 0.05)), 4), p50=round(float(np.quantile(x, 0.5)), 4),
                p95=round(float(np.quantile(x, 0.95)), 4))


def _plot_pc(out, overlays, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cams = list(out['cameras'])
    g = out['grid']
    fig, axes = plt.subplots(len(cams), 7, figsize=(21, 3.2 * len(cams)))
    for r, k in enumerate(cams):
        v = out['cameras'][k]
        for c, (name, key) in enumerate([('IRLS weight share', 'weight_share'), ('|delta|', 'delta_mean'),
                                         ('|residual|', 'resid_mean')]):
            ax = axes[r, c]
            im = ax.imshow(np.asarray(v[key]), cmap='viridis')
            ax.set_title(f'{k}: {name}', fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.046)
            ax.set_xticks([]), ax.set_yticks([])
        for c in range(4):
            ax = axes[r, 3 + c]
            ax.set_xticks([]), ax.set_yticks([])
            if c >= len(overlays[k]):
                continue
            o = overlays[k][c]
            img = o['img']
            img = np.transpose(img, (1, 2, 0)) if img.shape[0] in (1, 3) else img
            img = img / 255.0 if img.max() > 1.5 else img
            ax.imshow(np.clip(img, 0, 1), extent=(-1, 1, 1, -1))
            ax.imshow(o['w'].reshape(g, g), cmap='magma', alpha=0.45, extent=(-1, 1, 1, -1))
            cc = (np.arange(g) + 0.5) / g * 2 - 1
            xx, yy = np.meshgrid(cc, cc)
            ax.quiver(xx, yy, o['d'][:, 0].reshape(g, g), o['d'][:, 1].reshape(g, g), color='cyan',
                      angles='xy', scale_units='xy', scale=1, width=0.006)
            ax.set_title(f"batch {o['batch']} key 0\n{o['task'][:40]}", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- main
# ------------------------------------------------------------------------------------------------- v7.7 round 4 T1/T2/T4
def _drop_keys(comp, mask):
    """comp with the chunks in `mask` (n,) bool dropped (keep False, z 0, ranks recomputed); the last kept key stays."""
    import torch
    keep = comp['keep'].reshape(-1).bool()
    last = int(torch.nonzero(keep).max()) if bool(keep.any()) else keep.numel() - 1
    m = mask.clone()
    m[last] = False
    out = dict(comp)
    out['keep'] = keep & ~m
    out['z'] = comp['z'] * (~m).to(comp['z'].dtype)
    out['ranks'] = torch.cumsum(out['z'], dim=0)
    return out


def cmd_pdrop(args):
    """T1 + T2 (Fable round 4 §8.2) on a KSP7 checkpoint: per-key drop (each kept key except the last, in turn),
    drop all event keys, drop all non-event keys, goal only (every key except the last dropped); with --clip also the
    same-scene-other-goal swap for the full and goal-only reads (share of the goal read carried by the goal group)."""
    import torch
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    clip = json.loads(args.clip.read_text()) if args.clip else None
    try:
        if clip is not None:
            clip['name_to_uid'], clip['uid_to_name'] = task_tables(env['batched'])
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, clip)
        conds = ['true', 'drop_key_mean', 'drop_key_max', 'drop_events', 'drop_nonevents', 'goal_only']
        if clip is not None:
            conds += ['swap_full', 'swap_goal_only']
        L = {c: [] for c in conds}
        meta = dict(phase=[], ts=[], batch=[])
        per_key = []
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            dok = done_ok_for(policy, t, T)
            obs = dict(batch['obs'])
            obs['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            comp, nact, current, praw = ksp7_prepare(policy, dict(batch, obs=obs))
            run = lambda c_: ksp7_losses(policy, c_, nact, current, noise, nn_, ts, dok)[0]
            l_true = run(comp)
            keep = comp['keep'].reshape(-1).bool()
            n = keep.numel()
            ev = (torch.as_tensor(praw['metadata']['ksp7_event_index']).reshape(-1) >= 0).to(keep.device)
            idx = torch.nonzero(keep).reshape(-1).tolist()
            drops = []
            for i in idx[:-1]:
                m = torch.zeros(n, dtype=torch.bool, device=keep.device)
                m[i] = True
                li = run(_drop_keys(comp, m))
                drops.append(li)
                per_key.append(dict(batch=b, key=i, n=n, rel=i / max(n - 1, 1), event=bool(ev[i]),
                                    delta=float(li.mean() / max(l_true.mean(), 1e-12) - 1.0)))
            D = np.stack(drops) if drops else l_true[None]
            L['true'].append(l_true)
            L['drop_key_mean'].append(D.mean(0))
            L['drop_key_max'].append(D.max(0))
            L['drop_events'].append(run(_drop_keys(comp, ev & keep)))
            L['drop_nonevents'].append(run(_drop_keys(comp, ~ev & keep)))
            goal = _drop_keys(comp, keep.clone())
            L['goal_only'].append(run(goal))
            if clip is not None:
                obs_s = dict(batch['obs'])
                obs_s['prompt'] = to_dev(prompt_item(env, rec['same_scene_other_goal']), 'cuda')
                comp_s, _, _, _ = ksp7_prepare(policy, dict(batch, obs=obs_s))
                L['swap_full'].append(run(comp_s))
                L['swap_goal_only'].append(run(_drop_keys(comp_s, comp_s['keep'].reshape(-1).bool().clone())))
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds), flush=True)
        pk = per_key
        extra = dict(per_key_summary=dict(
            keys=len(pk),
            mean_delta=float(np.mean([r['delta'] for r in pk])) if pk else None,
            event_mean_delta=float(np.mean([r['delta'] for r in pk if r['event']])) if any(r['event'] for r in pk) else None,
            nonevent_mean_delta=float(np.mean([r['delta'] for r in pk if not r['event']])) if any(not r['event'] for r in pk) else None,
            frac_keys_delta_gt_1pct=float(np.mean([r['delta'] > 0.01 for r in pk])) if pk else None),
            per_key=pk[:2000])
        if clip is not None:
            Lc = {c: np.concatenate(v) for c, v in L.items()}
            d_full = Lc['swap_full'].mean() / Lc['true'].mean() - 1.0
            d_goal = Lc['swap_goal_only'].mean() / Lc['goal_only'].mean() - 1.0
            extra['goal_read_share'] = dict(delta_full=float(d_full), delta_goal_only=float(d_goal),
                                            share=float(d_goal / d_full) if d_full != 0 else None)
        summarize(args, L, meta, n_t, plan, info, 'true', extra)
    finally:
        env['stack'].close()


def cmd_peq(args):
    """G-a L_fit (held-out): per training prompt, ONE fresh random similarity per camera (seeded per prompt, never seen in
    training) applied to the prompt's post frames; L_fit = |theta_hat - theta_T|_1 and L_corr from the encoder's own
    L_eq code (_equivariance), policy in eval mode, no gradient."""
    import torch
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    try:
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        enc = policy.obs_encoder
        enc.progress = PROGRESS
        if not hasattr(enc, '_equivariance'):
            raise ValueError('peq needs an encoder with L_eq (v7.6+)')
        bd = env['batched']
        pidxs = [int(p_) for name in sorted(bd._plans) for p_ in bd._plans[name][2]]
        rng = np.random.default_rng(args.seed)
        pidxs = sorted(rng.choice(pidxs, size=min(args.batches, len(pidxs)), replace=False).tolist())
        rows = []
        for i, pidx in enumerate(pidxs):
            prompt = policy._prep_prompt(to_dev(prompt_item(env, pidx), 'cuda'))
            post_idx = torch.as_tensor(prompt['metadata']['ksp7_post_index']).reshape(-1).long().cuda()
            torch.manual_seed(1_000_003 * (args.seed + 1) + pidx)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                out = enc._equivariance(prompt['obs'], post_idx)
            rows.append(dict(prompt=pidx, n=int(post_idx.numel()), l_fit=float(out['l_eq_fit']),
                             l_corr=float(out['l_eq_corr'])))
        f = np.array([r['l_fit'] for r in rows]); c = np.array([r['l_corr'] for r in rows])
        bs = [f[rng.integers(0, len(f), len(f))].mean() for _ in range(2000)]
        res = dict(ckpt=str(args.ckpt), prompts=len(rows), load_info=info, l_fit_mean=float(f.mean()),
                   l_fit_ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                   l_fit_median=float(np.median(f)), l_corr_mean=float(c.mean()), rows=rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=str))
    finally:
        env['stack'].close()


def cmd_survivor(args):
    """T4: per training prompt, which chunks the checkpoint's gate keeps in evaluation (and, if it keeps one, which):
    event / first / last / relative position, log alpha margin top1 - top2."""
    import torch
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    try:
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        enc = policy.obs_encoder
        enc.progress = PROGRESS
        bd = env['batched']
        rows = []
        for name in sorted(bd._plans):
            for pidx in bd._plans[name][2]:
                prompt = to_dev(prompt_item(env, int(pidx)), 'cuda')
                with _nograd(), torch.autocast('cuda', dtype=torch.bfloat16):
                    comp = enc.compile_prompt(policy._prep_prompt(prompt))
                keep = comp['keep'].reshape(-1).bool().cpu()
                la = comp['log_alpha'].reshape(-1).float().cpu()
                n = keep.numel()
                ev = (torch.as_tensor(prompt['metadata']['ksp7_event_index']).reshape(-1) >= 0).cpu()
                top = la.topk(min(2, n)).values
                kept = torch.nonzero(keep).reshape(-1).tolist()
                rows.append(dict(task=name, prompt=int(pidx), n=n, kept=kept, kept_frac=len(kept) / n,
                                 kept_events=int((keep & ev).sum()), events=int(ev.sum()),
                                 top1=int(la.argmax()), top1_event=bool(ev[int(la.argmax())]),
                                 top1_rel=int(la.argmax()) / max(n - 1, 1), top1_is_last=int(la.argmax()) == n - 1,
                                 top1_is_first=int(la.argmax()) == 0,
                                 margin=float(top[0] - top[1]) if n > 1 else None,
                                 log_alpha_range=[float(la.min()), float(la.max())]))
        R = rows
        res = dict(ckpt=str(args.ckpt), prompts=len(R), load_info=info,
                   kept_frac_mean=float(np.mean([r['kept_frac'] for r in R])),
                   top1_event_rate=float(np.mean([r['top1_event'] for r in R])),
                   event_base_rate=float(np.sum([r['events'] for r in R]) / max(1, np.sum([r['n'] for r in R]))),
                   top1_last_rate=float(np.mean([r['top1_is_last'] for r in R])),
                   top1_first_rate=float(np.mean([r['top1_is_first'] for r in R])),
                   top1_rel_hist=np.histogram([r['top1_rel'] for r in R], bins=5, range=(0, 1))[0].tolist(),
                   margin_median=float(np.median([r['margin'] for r in R if r['margin'] is not None])),
                   rows=R)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=str))
    finally:
        env['stack'].close()


# ------------------------------------------------------------------------------------------------- round 5 T6 / T7
V75_ENC_DEFAULTS = dict(goal_unbiased=False, eq_enable=False, gate_mode='hc', rec_enable=False)


def load_ksp7_ckpt(ckpt, bpp_root, legacy_v75):
    """Load one KSP7 checkpoint with (legacy_v75=True) or without the v7.5 encoder defaults, restoring the module
    defaults afterwards, so two checkpoints of different code generations can be compared in one process."""
    import ksp7.encoder as _E
    global LEGACY_V75
    saved, old = dict(_E.DEFAULT_KSP7), LEGACY_V75
    try:
        LEGACY_V75 = bool(legacy_v75)
        if legacy_v75:
            _E.DEFAULT_KSP7.update(V75_ENC_DEFAULTS)
        return load('ksp7', ckpt, bpp_root)
    finally:
        _E.DEFAULT_KSP7.clear()
        _E.DEFAULT_KSP7.update(saved)
        LEGACY_V75 = old


def cmd_pmatch(args):
    """T7 (Fable round 5 §9.3): two KSP7 checkpoints on the SAME batches, prompts and noise: all-sample / cell loss of
    --ckpt ('test') vs --ref-ckpt ('ref'), each read with its own kept set; with --clip also each model's
    same-scene-other-goal swap Δ_ss. --window selects the posterior or prior window (run both)."""
    import torch
    from omegaconf import OmegaConf
    if args.legacy_v75:
        raise ValueError('pmatch: use --test-legacy-v75 / --ref-legacy-v75 (per checkpoint), not --legacy-v75')
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    clip = json.loads(args.clip.read_text()) if args.clip else None
    try:
        if clip is not None:
            clip['name_to_uid'], clip['uid_to_name'] = task_tables(env['batched'])
        pol = {'ref': load_ksp7_ckpt(args.ref_ckpt, args.bpp_root, args.ref_legacy_v75),
               'test': load_ksp7_ckpt(args.ckpt, args.bpp_root, args.test_legacy_v75)}
        info = {k: v[1] for k, v in pol.items()}
        pol = {k: v[0] for k, v in pol.items()}
        n_t = int(pol['ref'].noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, clip)
        conds = ['ref', 'test'] + (['ref_swap', 'test_swap'] if clip is not None else [])
        L = {c: [] for c in conds}
        kept = {'ref': [], 'test': []}
        goal_kept = {'ref': [], 'test': []}
        single = {'ref': [], 'test': []}      # relative position of the survivor when a model keeps one key
        meta = dict(phase=[], ts=[], batch=[])
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(pol['ref'].input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            for name, P_ in pol.items():
                dok = done_ok_for(P_, t, T)
                obs = dict(batch['obs'])
                obs['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
                comp, nact, current, _ = ksp7_prepare(P_, dict(batch, obs=obs))
                L[name].append(ksp7_losses(P_, comp, nact, current, noise, nn_, ts, dok)[0])
                kept[name].append(float(comp['keep'].float().mean()))
                kp_ = comp['keep'].reshape(-1).bool()
                goal_kept[name].append(bool(kp_[-1]))                # is the goal (last chunk) among the kept keys?
                if int(kp_.sum()) == 1:
                    single[name].append(int(torch.nonzero(kp_).reshape(-1)[0]) / max(kp_.numel() - 1, 1))
                if clip is not None:
                    obs_s = dict(batch['obs'])
                    obs_s['prompt'] = to_dev(prompt_item(env, rec['same_scene_other_goal']), 'cuda')
                    comp_s, _, _, _ = ksp7_prepare(P_, dict(batch, obs=obs_s))
                    L[name + '_swap'].append(ksp7_losses(P_, comp_s, nact, current, noise, nn_, ts, dok)[0])
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds), flush=True)
        extra = dict(load_info_models=info, kept_frac={k: float(np.mean(v)) for k, v in kept.items()},
                     goal_kept_rate={k: float(np.mean(v)) for k, v in goal_kept.items()},
                     single_key_rel_pos={k: (float(np.mean(v)) if v else None) for k, v in single.items()},
                     ref_ckpt=str(args.ref_ckpt))
        if clip is not None:
            phase = np.concatenate(meta['phase'])
            tsa = np.concatenate(meta['ts'])
            bid = np.concatenate(meta['batch'])
            groups = split_groups(phase, tsa, n_t)
            Lc = {c: np.concatenate(v) for c, v in L.items()}
            extra['delta_ss'] = {m: {g: boot_ratio(Lc[m + '_swap'][g_], Lc[m][g_], bid[g_]) for g, g_ in groups.items()}
                                 for m in ('ref', 'test')}
        summarize(args, L, meta, n_t, plan, info, 'ref', extra)
    finally:
        env['stack'].close()


def cmd_psubset(args):
    """T6 (Fable round 5 §9.3): action loss (and with --clip the goal read Δ_ss) with FIXED key subsets of equal size
    ceil(rho n) (+ the last chunk): random x5, uniform, events_first, nonevents_first, lrec_greedy (--greedy-sets from
    rec_oracle.py) and, on the first --greedy-batches batches, the greedy action-loss-optimal subset (upper bound)."""
    import torch
    from omegaconf import OmegaConf
    from ksp7.prompt_plan import subset_mask
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    clip = json.loads(args.clip.read_text()) if args.clip else None
    greedy_sets = json.loads(args.greedy_sets.read_text())['greedy_sets'] if args.greedy_sets else None
    rules = ['uniform', 'events_first', 'nonevents_first'] + [f'random{r}' for r in range(5)]
    if greedy_sets is not None:
        rules.append('lrec_greedy')
    try:
        if clip is not None:
            clip['name_to_uid'], clip['uid_to_name'] = task_tables(env['batched'])
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, clip)
        conds = ['true', 'goal_only'] + rules
        if clip is not None:
            conds += ['swap_true'] + [f'swap_{r}' for r in rules]
        L = {c: [] for c in conds}
        meta = dict(phase=[], ts=[], batch=[])
        greedy_rows = []

        def masks_for(comp_, praw_, pidx_, bseed):
            keep_ = comp_['keep'].reshape(-1).bool()
            n_ = keep_.numel()
            ev_ = (torch.as_tensor(praw_['metadata']['ksp7_event_index']).reshape(-1) >= 0).cpu().numpy()
            k_ = int(math.ceil(args.rho * n_))
            out = {}
            for r in rules:
                rng = np.random.default_rng(bseed * 31 + (int(r[6:]) if r.startswith('random') else 0))
                if r.startswith('random'):
                    m_ = subset_mask('random', n_, ev_, k_, rng)
                elif r == 'lrec_greedy':
                    m_ = subset_mask('greedy', n_, ev_, k_, rng, greedy=greedy_sets.get(str(int(pidx_)), []))
                else:
                    m_ = subset_mask(r, n_, ev_, k_, rng)
                out[r] = keep_ & ~torch.as_tensor(m_, device=keep_.device)        # chunks to DROP
            return out, keep_, k_

        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            dok = done_ok_for(policy, t, T)
            obs = dict(batch['obs'])
            obs['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            comp, nact, current, praw = ksp7_prepare(policy, dict(batch, obs=obs))
            run = lambda c_: ksp7_losses(policy, c_, nact, current, noise, nn_, ts, dok)[0]
            l_true = run(comp)
            L['true'].append(l_true)
            drops, keep, k = masks_for(comp, praw, rec['prompt_idx'], b)
            L['goal_only'].append(run(_drop_keys(comp, keep.clone())))
            for r, m_ in drops.items():
                L[r].append(run(_drop_keys(comp, m_)))
            if clip is not None:
                obs_s = dict(batch['obs'])
                obs_s['prompt'] = to_dev(prompt_item(env, rec['same_scene_other_goal']), 'cuda')
                comp_s, _, _, praw_s = ksp7_prepare(policy, dict(batch, obs=obs_s))
                L['swap_true'].append(run(comp_s))
                drops_s, _, _ = masks_for(comp_s, praw_s, rec['same_scene_other_goal'], b + 7919)
                for r, m_ in drops_s.items():
                    L['swap_' + r].append(run(_drop_keys(comp_s, m_)))
            if b < args.greedy_batches:
                # forward selection of the action-loss-optimal subset of size k (upper bound for this batch)
                n = keep.numel()
                chosen = {n - 1}
                cand = [int(i) for i in torch.nonzero(keep).reshape(-1).tolist() if int(i) != n - 1]
                best_l = None
                while len(chosen) < k and cand:
                    scores = []
                    for i in cand:
                        sel = torch.zeros(n, dtype=torch.bool, device=keep.device)
                        sel[list(chosen | {i})] = True
                        scores.append(float(run(_drop_keys(comp, keep & ~sel)).mean()))
                    j = int(np.argmin(scores))
                    best_l = scores[j]
                    chosen.add(cand.pop(j))
                rnd = float(np.mean([L[f'random{r}'][-1].mean() for r in range(5)]))
                greedy_rows.append(dict(batch=b, n=n, k=k, chosen=sorted(chosen), true=float(l_true.mean()),
                                        greedy=best_l, random_mean=rnd,
                                        greedy_ratio=(best_l / float(l_true.mean()) - 1.0) if best_l else None,
                                        random_ratio=rnd / float(l_true.mean()) - 1.0))
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds[:2 + len(rules)]), flush=True)
        Lc = {c: np.concatenate(v) for c, v in L.items()}
        rnd_all = np.mean([Lc[f'random{r}'] for r in range(5)], axis=0)
        extra = dict(rho=args.rho, subsets=rules,
                     vs_random={r: float(Lc[r].mean() / rnd_all.mean() - 1.0) for r in rules if not r.startswith('random')},
                     random_vs_true=float(rnd_all.mean() / Lc['true'].mean() - 1.0),
                     greedy_action=greedy_rows)
        if clip is not None:
            d_true = Lc['swap_true'].mean() / Lc['true'].mean() - 1.0
            extra['delta_ss'] = {'full': float(d_true)}
            for r in rules:
                extra['delta_ss'][r] = float(Lc['swap_' + r].mean() / Lc[r].mean() - 1.0)
        summarize(args, L, meta, n_t, plan, info, 'true', extra)
    finally:
        env['stack'].close()


def _all_keys(comp):
    """comp with every chunk kept (z = 1); for v7.7 checkpoints whose evaluation keep is already the learned subset."""
    import torch
    out = dict(comp)
    n = comp['keep'].numel()
    out['keep'] = torch.ones(n, dtype=torch.bool, device=comp['keep'].device)
    out['z'] = torch.ones_like(comp['z'])
    out['ranks'] = torch.cumsum(out['z'], dim=0)
    return out


def cmd_pown(args):
    """G-b' (2b) (Fable round 6 §10): on a budgeted (v7.7) checkpoint, its OWN learned kept set vs random sets of the
    same size (+ last chunk) vs the greedy action-loss-optimal set (first --greedy-batches batches), all from the same
    all-keys compile; plus Jaccard(learned, greedy) and the learned set's event / bend recall."""
    import torch
    from omegaconf import OmegaConf
    from ksp7.prompt_plan import bend_mask
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build_ksp7(cfg, args.run)
    try:
        policy, info = load('ksp7', args.ckpt, args.bpp_root)
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        plan = sample_plan(env, args.batches, args.seed, None)
        conds = ['learned', 'all'] + [f'random{r}' for r in range(5)]
        L = {c: [] for c in conds}
        meta = dict(phase=[], ts=[], batch=[])
        rows, rec_ev, rec_bd, kept_fr = [], [], [], []
        for b, rec in enumerate(plan):
            batch, t, T, ep = query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch = to_dev(batch, 'cuda')
            noise, nn_, ts = fixed_noise(tuple(batch['action'].shape), n_t, float(policy.input_pertub), 'cuda',
                                         args.seed * 100003 + b)
            dok = done_ok_for(policy, t, T)
            obs = dict(batch['obs'])
            obs['prompt'] = to_dev(prompt_item(env, rec['prompt_idx']), 'cuda')
            comp, nact, current, praw = ksp7_prepare(policy, dict(batch, obs=obs))
            run = lambda c_: ksp7_losses(policy, c_, nact, current, noise, nn_, ts, dok)[0]
            learned = comp['keep'].reshape(-1).bool()
            full = _all_keys(comp)
            n, k = learned.numel(), int(learned.sum())
            kept_fr.append(k / n)
            L['learned'].append(run(_drop_keys(full, ~learned)))
            L['all'].append(run(full))
            rng = np.random.default_rng(b)
            for r in range(5):
                sel = torch.zeros(n, dtype=torch.bool, device=learned.device)
                sel[-1] = True
                if k > 1:
                    sel[torch.as_tensor(rng.choice(n - 1, size=k - 1, replace=False), device=sel.device)] = True
                L[f'random{r}'].append(run(_drop_keys(full, ~sel)))
            ev = (torch.as_tensor(praw['metadata']['ksp7_event_index']).reshape(-1) >= 0).cpu()
            bd = torch.as_tensor(bend_mask(praw['action'][0].float().cpu().numpy().reshape(n, -1, 10)))
            lc = learned.cpu()
            if int(ev.sum()):
                rec_ev.append(float((lc & ev).sum()) / float(ev.sum()))
            if int(bd.sum()):
                rec_bd.append(float((lc & bd).sum()) / float(bd.sum()))
            if b < args.greedy_batches:
                chosen, cand, best_l = {n - 1}, list(range(n - 1)), None
                while len(chosen) < k and cand:
                    scores = []
                    for i in cand:
                        sel = torch.zeros(n, dtype=torch.bool, device=learned.device)
                        sel[list(chosen | {i})] = True
                        scores.append(float(run(_drop_keys(full, ~sel)).mean()))
                    j = int(np.argmin(scores))
                    best_l = scores[j]
                    chosen.add(cand.pop(j))
                ls = set(torch.nonzero(lc).reshape(-1).tolist())
                rows.append(dict(batch=b, n=n, k=k, learned=sorted(ls), greedy=sorted(chosen),
                                 jaccard=len(ls & chosen) / max(1, len(ls | chosen)),
                                 all=float(L['all'][-1].mean()), learned_loss=float(L['learned'][-1].mean()),
                                 greedy_loss=best_l,
                                 random_loss=float(np.mean([L[f'random{r}'][-1].mean() for r in range(5)]))))
            meta['phase'].append(t / np.maximum(T, 1))
            meta['ts'].append(ts.cpu().numpy())
            meta['batch'].append(np.full(len(t), b))
            if b % 20 == 0:
                print(f'batch {b}: ' + ' '.join(f'{c}={L[c][-1].mean():.4f}' for c in conds[:3]), flush=True)
        Lc = {c: np.concatenate(v) for c, v in L.items()}
        rnd = np.mean([Lc[f'random{r}'] for r in range(5)], axis=0)
        g = [r for r in rows if r['greedy_loss'] is not None]
        extra = dict(kept_frac=float(np.mean(kept_fr)),
                     learned_vs_random=float(Lc['learned'].mean() / rnd.mean() - 1.0),
                     learned_vs_all=float(Lc['learned'].mean() / Lc['all'].mean() - 1.0),
                     random_vs_all=float(rnd.mean() / Lc['all'].mean() - 1.0),
                     greedy_batches=dict(n=len(g),
                                         learned_vs_greedy=float(np.mean([r['learned_loss'] / r['greedy_loss'] - 1 for r in g])) if g else None,
                                         random_vs_greedy=float(np.mean([r['random_loss'] / r['greedy_loss'] - 1 for r in g])) if g else None,
                                         jaccard=float(np.mean([r['jaccard'] for r in g])) if g else None),
                     event_recall=float(np.mean(rec_ev)) if rec_ev else None,
                     bend_recall=float(np.mean(rec_bd)) if rec_bd else None, greedy_rows=rows)
        summarize(args, L, meta, n_t, plan, info, 'learned', extra)
    finally:
        env['stack'].close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('clip', 'pa', 'pb', 'pc', 'pe', 'pdrop', 'survivor',
                                         'pmatch', 'psubset', 'pown', 'peq'))
    ap.add_argument('--run', type=Path, required=True, help='training run dir (resolved_config.yaml, selection.json)')
    ap.add_argument('--ckpt', type=Path)
    ap.add_argument('--kind', default='bpp', choices=('bpp', 'ksp7'), help='pa only: checkpoint family')
    ap.add_argument('--clip', type=Path, help='pa (required) / pdrop (optional, adds the goal-read share): output of clip')
    ap.add_argument('--bpp-root', type=Path, default=Path('/home/guanchenhao/BPP'))
    ap.add_argument('--batches', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mix-true', action='store_true', help="pb only: P-b' (probe_mix_window = true-window weights)")
    ap.add_argument('--grad-on', action='store_true',
                    help='run the model forwards with autograd enabled (no backward): disables inference fast paths')
    ap.add_argument('--progress', type=float,
                    help="KSP7 probes: encoder progress (P-a': the checkpoint's training progress, e.g. 0.154 at 2 epochs); "
                         'also pins tau to the training schedule at that progress')
    ap.add_argument('--window', choices=('posterior', 'prior'), default='posterior',
                    help="KSP7 pa: P-a'' window source; prior = read(..., actions=None). The loss target is unchanged; "
                         'leak = L_prior / L_posterior - 1 from the two npz files (same batches and noise)')
    ap.add_argument('--live-scaffold', action='store_true',
                    help="KSP7 probes (P-a'): scaffold reads keys as in training with p_drop = 0")
    ap.add_argument('--legacy-v75', action='store_true',
                    help='checkpoint trained with v7.5 code (C0, C0-full): rebuild with the v7.5 encoder defaults')
    ap.add_argument('--ref-ckpt', type=Path, help='pmatch: reference checkpoint (same batches / noise as --ckpt)')
    ap.add_argument('--test-legacy-v75', action='store_true', help='pmatch: --ckpt is a v7.5 checkpoint')
    ap.add_argument('--ref-legacy-v75', action='store_true', help='pmatch: --ref-ckpt is a v7.5 checkpoint')
    ap.add_argument('--rho', type=float, default=0.4, help='psubset: subset size ceil(rho n) (+ last chunk)')
    ap.add_argument('--greedy-sets', type=Path, help='psubset: rec_oracle.py output with greedy_sets (lrec_greedy)')
    ap.add_argument('--greedy-batches', type=int, default=10, help='psubset: batches with the greedy action subset')
    args = ap.parse_args()
    if args.legacy_v75:
        import ksp7.encoder as _E
        global LEGACY_V75
        LEGACY_V75 = True
        _E.DEFAULT_KSP7.update(goal_unbiased=False, eq_enable=False, gate_mode='hc', rec_enable=False)
    global GRAD_ON, PROGRESS, FIX_TAU, LIVE_SCAFFOLD, WINDOW
    if args.grad_on:
        GRAD_ON = True
    if args.progress is not None:
        PROGRESS, FIX_TAU = float(args.progress), True
    LIVE_SCAFFOLD = bool(args.live_scaffold)
    WINDOW = args.window
    {'clip': cmd_clip, 'pa': cmd_pa, 'pb': cmd_pb, 'pc': cmd_pc, 'pe': cmd_pe, 'pdrop': cmd_pdrop,
     'survivor': cmd_survivor, 'pmatch': cmd_pmatch, 'psubset': cmd_psubset, 'pown': cmd_pown, 'peq': cmd_peq}[args.cmd](args)


if __name__ == '__main__':
    main()
