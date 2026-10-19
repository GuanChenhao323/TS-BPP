"""P7 / spec §3.5 regressions of the v11 code path (brief §8, runbook Phase 1e Phase 0 item 2: either failing = STOP).

(a) --check l2   ksp11_l2_regression. The v11 policy of a prepared `ksp11_chain` run (slow on, gate_init zero, fresh
    init, seed 0) against the ksp10 L2 policy of a prepared `ksp10_L2_B_pooled` run (the twin), with IDENTICAL weights
    on every shared key: seed 0 -> the L2 policy (hydra) -> warm start from --stage0-checkpoint with the ksp10 rule
    (ksp10.workspace.warm_start_ksp10) -> its state dict into the v11 policy (strict=False; missing keys must be exactly
    obs_encoder.ksp11_* + the U-Net cond tensors whose shape grew, nothing unexpected) -> every grown U-Net cond Linear
    (BPP ConditionalResidualBlock1D.cond_encoder = [Mish, Linear(dsed + global_cond, C), Rearrange]; the Linear input is
    cat([diffusion-step embedding (dsed), global cond]), step-embedding columns FIRST) gets the L2 tensor in its first
    dsed + cond_layout()['l2'] columns; the remaining columns keep their init (they multiply Mish(0) = 0 at fresh init).
    N fixed batches through the v11 batches (build_data11: ksp11.data.KSP11Dataset, every prompt carries the ksp11_kf
    block); the L2 policy gets a deep copy without metadata['ksp11_kf']. Per batch, fp32 and bf16 autocast:
      eval mode   global cond of both, captured at KSP9Policy.diffusion_loss(cond, batch) during compute_loss (the
                  exact training path: KSP11Policy._with_keyframes + KSP10Policy's world / mask / raw-action inputs):
                  the first cond_layout()['l2'] dims vs the L2 cond (max-abs relative to max |cond|), the slow +
                  explicit dims EXACTLY zero (torch.equal; max |.| reported)
      train mode  compute_loss under identical torch RNG (manual_seed(7) before each): loss relative difference, the
                  same cond comparison (dropout / augmentation draws: the slow path has its own RNG stream), and the
                  global RNG stream after the step equal (CPU + CUDA); the encoder's slow-path diagnostics (_slow_diag)
      step time   compute_loss of both (train mode, bf16 autocast, no grad, not a logged step), median of 3 after 1
                  warm-up, same device -> step_time_ratio = v11 / L2 (reported, not a pass criterion)
(b) --check bpp  ksp11_bpp_regression = k10_regression through the ksp11 class: the native BPP R1 policy (targets
    swapped back, ksp11 / ksp11_train keys dropped) and the KSP11Policy of a prepared `ksp11_bpp_regression` run (every
    v10 switch off, slow off) with the same weights (an R1 checkpoint or a shared random init; strict load after adding
    ksp_step - the only key the ksp11 class may add with slow off); global cond (eval) and loss (train, identical RNG).
Tolerances (spec §3.5): fp32 1e-6, bf16 2e-2 (relative; --tol-fp32 / --tol-bf16 override, recorded in the JSON).

Usage (server, 1 GPU; the run directories only need resolved_config.yaml, i.e. the preparation step of the launchers):
  python tools/ksp11/checks/k11_regression.py --check l2 --run PREPARED_KSP11_CHAIN_RUN \
      --l2-run PREPARED_KSP10_L2_B_POOLED_RUN [--stage0-checkpoint STAGE0.ckpt] --out OUT_DIR [--batches 3] \
      [--device cuda:0]
  python tools/ksp11/checks/k11_regression.py --check bpp --run PREPARED_KSP11_BPP_REGRESSION_RUN \
      [--r1-checkpoint R1_latest.ckpt] --out OUT_DIR [--batches 3] [--device cuda:0]
  python tools/ksp11/checks/k11_regression.py [--check both] --run PREPARED_KSP11_CHAIN_RUN \
      --l2-run PREPARED_KSP10_L2_B_POOLED_RUN --bpp-run PREPARED_KSP11_BPP_REGRESSION_RUN \
      [--stage0-checkpoint STAGE0.ckpt] [--r1-checkpoint R1_latest.ckpt] --out OUT_DIR [--batches 3] [--device cuda:0]
Preparation (CPU): tools/ksp11/train_ksp11.py --config ksp11_chain (+ --init-checkpoint STAGE0.ckpt),
  tools/ksp10/train_ksp10.py --config ksp10_L2_B_pooled (same flags, the twin), tools/ksp11/train_ksp11.py --config
  ksp11_bpp_regression (no init); see docs/collaboration/worklog/2026-10-18_opus_ksp11.md section C2.
Writes OUT_DIR/k11_regression.json (passed, per-batch rows, strict-load report, cond_layout, switches) and prints it.
Exit code 1 if any check fails (a check that raises is recorded with its traceback and fails).
Choices made by Opus (C2) are marked FABLE-REVIEW.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

TOL = dict(fp32=1e-6, bf16=2e-2)                 # spec §3.5 / k10_regression
MODES = ('fp32', 'bf16')
BATCH_SEED0 = 100                                # torch.manual_seed(100 + i) before batch i (k9 / k10_regression)
LOSS_SEED = 7                                    # torch.manual_seed(7) before every compute_loss (k9 / k10_regression)
INIT_SEED = 0                      # FABLE-REVIEW: torch.manual_seed(0) before EACH policy's hydra instantiation
TOTAL_STEPS = 1000                 # ksp_total_train_steps of both policies (as k10_regression)
LOG_EVERY_COMPARE = 1              # FABLE-REVIEW: every compared train step is a logged step (_slow_diag recorded)
LOG_EVERY_TIMING = 10 ** 9         # FABLE-REVIEW: timed steps are never logged / profiled (steady-state steps)
TIMING_WARMUP, TIMING_REPEATS = 1, 3   # step time: median of 3 after 1 warm-up (C2 assignment)
TIMING_MODE = 'bf16'               # FABLE-REVIEW: step time in the training precision (bf16 autocast) only
KF_META = 'ksp11_kf'                             # = ksp11.policy.KF_META (that module imports torch)
KSP11_POLICY, KSP11_ENCODER = 'ksp11.policy.KSP11Policy', 'ksp11.policy.KSP11ObsEncoder'
KSP10_POLICY, KSP10_ENCODER = 'ksp10.policy.KSP10Policy', 'ksp10.policy.KSP10ObsEncoder'
NATIVE_POLICY = 'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy'
NATIVE_ENCODER = 'behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptObsEncoder'
COND_LINEAR_SUFFIX = '.cond_encoder.1.weight'    # ConditionalResidualBlock1D.cond_encoder[1] = Linear(dsed + cond, C)
EXPECTED_EXTRA_BPP = ('ksp_step',)               # FABLE-REVIEW: the only key KSP11Policy adds to BPP R1 with slow off
KSP_TRAIN_KEYS = ('ksp11_train', 'ksp10_train', 'ksp9_train')
KSP_ENCODER_KEYS = ('ksp11', 'ksp10', 'ksp9')


# ------------------------------------------------------------------------------------------------ pure helpers (CPU)
def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _json(x):
    """json.dumps default: numpy / torch scalars and arrays -> python, anything else -> str."""
    if hasattr(x, 'item') and getattr(x, 'ndim', None) == 0:
        return x.item()
    if hasattr(x, 'tolist'):
        return x.tolist()
    return str(x)


def shape_of(v):
    """Shape of a tensor / array as a tuple of ints; None for non-tensor state entries (BPP stores
    _extra_training_split_info, a dict, in the policy state dict - never shape-compared, as ksp10.warmstart)."""
    return tuple(int(s) for s in v.shape) if hasattr(v, 'shape') else None


def flat(d, prefix: str = '') -> dict:
    """Nested dicts -> {dotted key: leaf}."""
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(flat(v, key + '.'))
        else:
            out[key] = v
    return out


def dict_diff(a: dict, b: dict) -> list:
    """Dotted keys whose leaves differ (or exist on one side only)."""
    fa, fb = flat(a), flat(b)
    miss = object()
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, miss) != fb.get(k, miss))


def native_model_config11(model_cfg: dict) -> dict:
    """KSP11Policy config -> the native BPP R1 policy config (k10_regression.native_model_config with the ksp11 keys:
    the policy / encoder targets swapped back, the ksp11 / ksp11_train entries (and any ksp10 / ksp9 ones) dropped)."""
    cfg = dict(model_cfg)
    cfg['_target_'] = NATIVE_POLICY
    enc = dict(cfg['obs_encoder'])
    enc['_target_'] = NATIVE_ENCODER
    for k in KSP_ENCODER_KEYS:
        enc.pop(k, None)
    cfg['obs_encoder'] = enc
    for k in KSP_TRAIN_KEYS:
        cfg.pop(k, None)
    return cfg


def model_core(model_cfg: dict) -> dict:
    """The policy config without the KSP-specific entries (targets, ksp9 / ksp10 / ksp11 encoder dicts, train dicts):
    the v11 run and its L2 twin must agree on it (same official protocol: U-Net, scheduler, tokenizer, decoder)."""
    cfg = native_model_config11(model_cfg)
    cfg.pop('_target_', None)
    cfg['obs_encoder'] = {k: v for k, v in cfg['obs_encoder'].items() if k != '_target_'}
    return cfg


def cond_column_plan(shapes_l2: dict, shapes_v11: dict, layout: dict, dsed: int) -> dict:
    """Pure (shape tuples): the tensors whose shape differs between the L2 and the v11 policy must be EXACTLY the U-Net
    cond Linear weights (model.*.cond_encoder.1.weight, every one of them), (C, dsed + l2) -> (C, dsed + l2 + slow +
    explicit). The L2 tensor goes into the first dsed + l2 columns: [0, dsed) = diffusion-step embedding (BPP
    concatenates it BEFORE the global cond), [dsed, dsed + l2) = the L2 cond; [dsed + l2, ...) = the new slow /
    explicit columns (kept: they multiply Mish(0) = 0 while tanh(a_1) = tanh(a_2) = 0).
    -> dict(reshaped, n_cond_linear, columns, problems)."""
    l2w = int(layout['l2'])
    extra = int(layout['slow']) + int(layout['explicit'])
    problems = []
    reshaped = sorted(k for k in shapes_l2 if k in shapes_v11 and shapes_l2[k] is not None
                      and shapes_v11[k] is not None and shapes_l2[k] != shapes_v11[k])
    cond_keys = sorted(k for k in shapes_v11 if k.startswith('model.') and k.endswith(COND_LINEAR_SUFFIX))
    for k in reshaped:
        a, b = shapes_l2[k], shapes_v11[k]
        if not (k.startswith('model.') and k.endswith(COND_LINEAR_SUFFIX)):
            problems.append(f'{k}: shape {list(a)} -> {list(b)} outside the U-Net cond Linear layers')
        elif len(a) != 2 or len(b) != 2 or a[0] != b[0]:
            problems.append(f'{k}: {list(a)} -> {list(b)} is not a column growth of a 2-D weight')
        elif a[1] != dsed + l2w or b[1] != dsed + l2w + extra:
            problems.append(f'{k}: in_features {a[1]} -> {b[1]}; expected dsed + l2 = {dsed + l2w} -> '
                            f'dsed + l2 + slow + explicit = {dsed + l2w + extra}')
    if not cond_keys:
        problems.append(f'no U-Net cond Linear layer (model.*{COND_LINEAR_SUFFIX}) in the v11 policy')
    if extra and reshaped and set(cond_keys) - set(reshaped):
        problems.append(f'U-Net cond Linear layers that did not grow: {sorted(set(cond_keys) - set(reshaped))[:10]}')
    if extra and not reshaped:
        problems.append('slow + explicit > 0 but no U-Net tensor changed shape')
    if not extra and reshaped:
        problems.append(f'slow pathway off but U-Net tensors changed shape: {reshaped[:10]}')
    return dict(reshaped=reshaped, n_cond_linear=len(cond_keys),
                columns=dict(step_embed=[0, int(dsed)], l2=[int(dsed), int(dsed) + l2w],
                             new=[int(dsed) + l2w, int(dsed) + l2w + extra]), problems=problems)


def load_key_report(missing, unexpected, v11_keys, reshaped) -> dict:
    """Audit of the L2 state dict loaded into the v11 policy with strict=False (the reshaped tensors removed first):
    missing = exactly the v11 modules (obs_encoder.ksp11_*: slow pathway + frozen backbone) + the reshaped U-Net cond
    tensors; unexpected = empty."""
    miss, want, v11 = set(missing), set(v11_keys) | set(reshaped), set(v11_keys)
    problems = []
    if unexpected:
        problems.append(f'unexpected keys: {sorted(unexpected)[:10]}')
    if miss - want:
        problems.append(f'missing keys that are neither obs_encoder.ksp11_* nor reshaped U-Net cond tensors: '
                        f'{sorted(miss - want)[:10]}')
    if want - miss:
        problems.append(f'keys expected to stay missing were loaded from the L2 state: {sorted(want - miss)[:10]}')
    if not v11:
        problems.append('the v11 policy has no obs_encoder.ksp11_* keys (slow pathway not built?)')
    return dict(n_missing=len(miss), n_missing_ksp11=len(miss & v11), missing_reshaped=sorted(miss & set(reshaped)),
                missing_other=sorted(miss - want), unexpected=sorted(unexpected), problems=problems)


def bpp_key_report(native_keys, model_keys, expected_extra=EXPECTED_EXTRA_BPP) -> dict:
    """Keys the ksp11 class (slow off) has beyond BPP R1: exactly `expected_extra`; nothing of R1 may be lacking."""
    extra = sorted(set(model_keys) - set(native_keys))
    lacking = sorted(set(native_keys) - set(model_keys))
    problems = []
    if extra != sorted(expected_extra):
        problems.append(f'ksp11 keys beyond BPP R1 {extra[:10]} != expected {sorted(expected_extra)}')
    if lacking:
        problems.append(f'BPP R1 keys the ksp11 policy lacks: {lacking[:10]}')
    return dict(extra=extra, lacking=lacking, expected_extra=sorted(expected_extra), problems=problems)


def without_keyframes(batch: dict) -> dict:
    """Deep copy of a v11 batch without prompt metadata['ksp11_kf'] (the L2 policy's batch; no tensor is shared)."""
    out = copy.deepcopy(batch)
    meta = ((out.get('obs') or {}).get('prompt') or {}).get('metadata')
    if not isinstance(meta, dict) or KF_META not in meta:
        raise ValueError(f'the v11 batch has no prompt metadata {KF_META!r} (KSP11Dataset with slow on adds it)')
    meta.pop(KF_META)
    return out


def summarize_rows(rows: list, keys) -> dict:
    """max over rows of each numeric key (None entries skipped)."""
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        out[f'max_{k}'] = max(vals) if vals else None
    return out


# ------------------------------------------------------------------------------------------------ server helpers
def load_cfg(run: Path):
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)      # the official configs use ${eval:...}
    path = Path(run) / 'resolved_config.yaml'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found (prepare the run with its launcher first)')
    return OmegaConf.load(path)


def container(cfg, key: str):
    from omegaconf import OmegaConf
    node = OmegaConf.select(cfg, key, default=None)
    return None if node is None else (OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node)


def build_data11(cfg):
    """tools/ksp9/checks/k9_regression.build_data with the v11 batches: KSP11Dataset (ksp11.data) with data_config =
    ksp11.workspace.data_config(cfg) (DEFAULT_DATA9 + cfg.ksp9_data + the 'ksp11' entry from the resolved encoder
    config), exactly what KSP11TrainPolicyWorkspace.run trains on: with slow on every prompt carries
    metadata['ksp11_kf']. -> (dataset, batched, scope); the caller exits the scope (ksp9_workspace_scope: one at a
    time)."""
    from types import SimpleNamespace

    import hydra
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from ksp9.workspace import ksp9_workspace_scope
    from ksp11.data import KSP11Dataset
    from ksp11.workspace import data_config

    KSP11Dataset.data_config = data_config(cfg)
    fake = SimpleNamespace(_ksp_world_size=1, model=SimpleNamespace(ksp_total_train_steps='n/a'))
    scope = ksp9_workspace_scope(fake)
    scope.__enter__()
    try:
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        split = dataset.get_training_split_info()
        pcfg = OmegaConf.to_container(cfg.task.dataset, resolve=True)
        pcfg.update(only_prompt=True, training_split_info=split, replay_buffer=dataset.replay_buffer, dataset_path=None)
        prompt_dataset = hydra.utils.instantiate(pcfg)
        dataset.set_ignore_prompt(True)
        loader_cfg = {**OmegaConf.to_container(cfg.dataloader, resolve=True), 'collate_fn': collate_prompts}
        batched = KSP11Dataset(dataset, loader_cfg, cfg.task.shape_meta, cfg.training.group_dataloader_by_task.balanced,
                               prompt_dataset)
    except BaseException:
        scope.__exit__(None, None, None)
        raise
    return dataset, batched, scope


def _ctx(mode: str, dev):
    import torch
    if mode == 'bf16':
        return torch.autocast(dev.type, dtype=torch.bfloat16)
    return torch.autocast(dev.type, enabled=False)


def _sync(dev) -> None:
    import torch
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def _empty(dev) -> None:
    import torch
    if dev.type == 'cuda':
        torch.cuda.empty_cache()


def rel(a, b) -> float:
    """max |a - b| / max |a| (k10_regression)."""
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-12))


def rng_probe(dev) -> list:
    """The next draws of the global CPU (+ CUDA) stream: equal after both steps <=> the v11 step consumed exactly L2's
    random numbers (the slow path draws from its own stream, KSP11ObsEncoder._slow_rng)."""
    import torch
    out = [torch.rand(4)]
    if dev.type == 'cuda':
        out.append(torch.rand(4, device=dev).cpu())
    return out


def capture_cond(policy, store: dict, name: str) -> None:
    """Record the U-Net global cond where KSP9Policy.compute_loss hands it to diffusion_loss(cond, batch): the exact
    training code path of KSP10Policy / KSP11Policy.compute_loss (no replicated input preparation).  # FABLE-REVIEW"""
    orig = policy.diffusion_loss

    def diffusion_loss(cond, batch):
        store[name] = cond.detach().clone()
        return orig(cond, batch)
    policy.diffusion_loss = diffusion_loss


def compare_conds(c_l2, c_v11, l2w: int, extra: int, tol: float, tail_zero: bool = True) -> dict:
    """L2 cond (B, l2) vs v11 cond (B, l2 + extra): the first l2 dims (max-abs relative), the rest exactly 0 (gate_init
    zero) or only finite (zero_weight: Z / R are non-zero and enter through zero U-Net columns, checked separately)."""
    import torch
    shape_ok = (c_l2.dim() == 2 and c_v11.dim() == 2 and c_l2.shape[0] == c_v11.shape[0]
                and int(c_l2.shape[1]) == l2w and int(c_v11.shape[1]) == l2w + extra)
    out = dict(cond_shape=list(c_v11.shape), l2_cond_shape=list(c_l2.shape), shape_ok=bool(shape_ok))
    if not shape_ok:
        return dict(out, cond_rel_maxabs=None, slow_explicit_maxabs=None, slow_explicit_exact_zero=False, ok=False)
    tail = c_v11[:, l2w:]
    rc = rel(c_l2, c_v11[:, :l2w])
    exact = bool(torch.equal(tail, torch.zeros_like(tail)))
    mx = float(tail.float().abs().max()) if tail.numel() else 0.0
    tail_ok = exact if tail_zero else bool(torch.isfinite(tail).all())
    return dict(out, cond_rel_maxabs=rc, slow_explicit_maxabs=mx, slow_explicit_exact_zero=exact,
                ok=bool(rc <= tol and tail_ok))


def time_loss(policy, make_batch, dev, mode: str) -> list:
    """Wall time of compute_loss (no grad, the policy's current train / eval mode): TIMING_WARMUP + TIMING_REPEATS
    calls, the batch built outside the timed region; -> the TIMING_REPEATS times (s)."""
    import torch
    out = []
    for j in range(TIMING_WARMUP + TIMING_REPEATS):
        b = make_batch()
        torch.manual_seed(LOSS_SEED)
        _sync(dev)
        t0 = time.perf_counter()
        with _ctx(mode, dev), torch.no_grad():
            float(policy.compute_loss(b))
        _sync(dev)
        if j >= TIMING_WARMUP:
            out.append(time.perf_counter() - t0)
        del b
        _empty(dev)
    return out


def torch_info(dev) -> dict:
    import torch
    info = dict(torch=torch.__version__, device=str(dev), tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
                tf32_cudnn=bool(torch.backends.cudnn.allow_tf32), cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
    if dev.type == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(dev)
    return info


# ------------------------------------------------------------------------------------------------ (a) l2
def check_l2(args, run: Path, l2_run: Path, out: Path) -> dict:
    import hydra
    import torch
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    from ksp9 import workspace as W9
    from ksp10 import config as C10
    from ksp11 import config as C11
    from ksp11.policy import KSP11_PREFIX

    rec = dict(check='l2', run=str(run), l2_run=str(l2_run),
               stage0_checkpoint=str(args.stage0_checkpoint) if args.stage0_checkpoint else None, passed=False,
               problems=[])
    problems = rec['problems']
    cfg, l2cfg = load_cfg(run), load_cfg(l2_run)
    rec['run_init_checkpoint'] = container(cfg, 'ksp9_init.checkpoint')
    rec['l2_run_init_checkpoint'] = container(l2cfg, 'ksp9_init.checkpoint')
    # ---- the two prepared runs: v11 with slow on + zero gates, and an L2 twin with the same fast path / protocol
    for c, key, want in ((cfg, 'model._target_', KSP11_POLICY), (cfg, 'model.obs_encoder._target_', KSP11_ENCODER),
                         (l2cfg, 'model._target_', KSP10_POLICY), (l2cfg, 'model.obs_encoder._target_', KSP10_ENCODER)):
        got = container(c, key)
        if got != want:
            problems.append(f'{"run" if c is cfg else "l2-run"} {key} = {got!r}, expected {want!r}')
    if problems:
        return rec
    enc11 = C11.resolve(container(cfg, 'model.obs_encoder.ksp11'))
    enc10 = C10.resolve(container(l2cfg, 'model.obs_encoder.ksp10'))
    view = C11.ksp10_view(enc11)
    rec.update(switches=C11.switches(enc11), ksp10_switches=C10.switches(enc10))
    zero_weight = C11.zero_init_new_cond(enc11)
    if not C11.slow_enabled(enc11) or not (C11.gates_learnable(enc11) or zero_weight):
        problems.append(f"P7 holds for slow: on with gate_init: zero_weight / zero (ksp11_chain); the run has slow "
                        f"{enc11['slow']!r}, gate_init {enc11['gate_init']!r}")
    # FABLE-REVIEW: the twin must have the same fast path, policy / U-Net config, shape_meta and data protocol
    twin = dict(fast_path=sorted(k for k in set(view) | set(enc10) if view.get(k) != enc10.get(k)),
                model_core=dict_diff(model_core(container(cfg, 'model')), model_core(container(l2cfg, 'model'))),
                shape_meta=dict_diff(container(cfg, 'task.shape_meta'), container(l2cfg, 'task.shape_meta')),
                ksp9_data=dict_diff(container(cfg, 'ksp9_data'), container(l2cfg, 'ksp9_data')))
    rec['twin_differences'] = twin
    for what, keys in twin.items():
        if keys:
            problems.append(f'the L2 twin differs from the v11 run in {what}: {keys[:10]}')
    if args.stage0_checkpoint and rec['run_init_checkpoint'] not in (None, str(args.stage0_checkpoint)):
        rec['note_init'] = 'the v11 run was prepared with a different --init-checkpoint (not used here)'
    if problems:
        return rec
    # ---- the two policies with identical shared weights
    torch.manual_seed(INIT_SEED)
    p2 = hydra.utils.instantiate(l2cfg.model)
    if args.stage0_checkpoint:
        from ksp10.workspace import warm_start_ksp10
        ws = warm_start_ksp10(p2, args.stage0_checkpoint)
        rec['l2_warm_start'] = dict({k: ws.get(k) for k in ('checkpoint', 'checkpoint_sha256', 'source_world_proj',
                                                            'dropped_task_pe', 'reshaped_reinitialised',
                                                            'new_ksp10_keys', 'world_vit_source', 'unexpected',
                                                            'source_stage')}, n_missing=len(ws.get('missing') or []))
    torch.manual_seed(INIT_SEED)
    p11 = hydra.utils.instantiate(cfg.model)
    enc = p11.obs_encoder
    layout = {k: int(v) for k, v in p11.cond_layout().items()}
    l2w, extra = layout['l2'], layout['slow'] + layout['explicit']
    dsed = int(p11.model.diffusion_step_encoder[1].in_features)
    rec.update(cond_layout=layout, dsed=dsed, cond_dim=dict(l2=int(p2.obs_feature_dim), v11=int(p11.obs_feature_dim)))
    if int(p2.obs_feature_dim) != l2w or int(p11.obs_feature_dim) != l2w + extra:
        problems.append(f'U-Net global cond dims L2 {int(p2.obs_feature_dim)} / v11 {int(p11.obs_feature_dim)} do not '
                        f'match cond_layout {layout}')
    sd2, sd11 = p2.state_dict(), p11.state_dict()
    plan = cond_column_plan({k: shape_of(v) for k, v in sd2.items()}, {k: shape_of(v) for k, v in sd11.items()},
                            layout, dsed)
    problems.extend(plan['problems'])
    reshaped = plan['reshaped']
    keys = p11.load_state_dict({k: v for k, v in sd2.items() if k not in set(reshaped)}, strict=False)
    v11_keys = [k for k in sd11 if k.startswith('obs_encoder.' + KSP11_PREFIX)]
    report = load_key_report(keys.missing_keys, keys.unexpected_keys, v11_keys, reshaped)
    problems.extend(report.pop('problems'))
    rec['strict_load'] = dict(report, reshaped={k: [list(shape_of(sd2[k])), list(shape_of(sd11[k]))] for k in reshaped},
                              columns=plan['columns'], n_cond_linear=plan['n_cond_linear'])
    if problems:
        return rec
    params = dict(p11.named_parameters())
    with torch.no_grad():
        for k in reshaped:
            w = sd2[k]
            dst = params[k]
            dst[:, :w.shape[1]].copy_(w.to(dst.dtype))
            if not torch.equal(dst[:, :w.shape[1]], w.to(dst.dtype)):
                problems.append(f'{k}: the L2 columns did not copy exactly')
    if args.stage0_checkpoint:
        # FABLE-REVIEW: the post-load steps of the real v11 warm start (ksp11.workspace.warm_start_ksp11)
        p11._ksp_step_host = None
        for name, p in p11.named_parameters():
            p.requires_grad_(W9.stage1_trainable(name))
        enc.set_stage(1)
    g1, g2 = (float(x) for x in enc.ksp11_slow.gammas())
    sp = enc.ksp11_spatial
    rec.update(gates_at_start=[g1, g2], spatial_backbone=dict(name=sp.name, weights_file=sp.weights_file,
                                                              weights_loaded=bool(sp.weights_loaded)),
               n_ksp11_parameters=len(enc.ksp11_parameter_names()))
    if zero_weight:                                    # Fable 2026-10-19: P7 through zero U-Net cond columns
        new_cols = {k: float(v[:, v.shape[1] - extra:].abs().max()) for k, v in p11.state_dict().items()
                    if k.startswith('model.') and k.endswith(COND_LINEAR_SUFFIX)}
        rec.update(new_cond_columns_maxabs=max(new_cols.values()) if new_cols else None,
                   n_zeroed_cond_layers=int(getattr(p11, 'ksp11_zeroed_cond_layers', 0)))
        if not new_cols or any(x != 0.0 for x in new_cols.values()):
            problems.append(f'zero_weight: the new U-Net cond columns are not exactly 0 at the start: '
                            f'{ {k: x for k, x in new_cols.items() if x != 0.0} }')
    elif g1 != 0.0 or g2 != 0.0:
        problems.append(f'tanh(a_1), tanh(a_2) = {g1}, {g2} at the start (P7 needs 0, 0)')
    if not sp.weights_loaded:
        problems.append(f'the frozen spatial backbone has no weights (resolved spatial_weights = '
                        f"{enc11['spatial_weights']!r}; set it / $KSP11_SPATIAL_WEIGHTS and re-prepare)")
    if problems:
        return rec
    # ---- fixed batches through the v11 batches
    dev = torch.device(args.device)
    rec['torch'] = torch_info(dev)
    dataset, batched, scope = build_data11(cfg)
    try:
        normalizer = dataset.get_normalizer()
        for name, p in (('l2', p2), ('v11', p11)):
            p.set_normalizer(normalizer)
            p.ksp_total_train_steps = TOTAL_STEPS
            p.ksp9_train_cfg['log_every'] = LOG_EVERY_COMPARE
            p.ksp9_train_cfg['log_path'] = str(out / f'k11_regression_train_log_{name}.jsonl')
            p.to(dev)
        conds: dict = {}
        capture_cond(p2, conds, 'l2')
        capture_cond(p11, conds, 'v11')
        rows, timing, times = [], [], dict(l2=[], v11=[])
        for i in range(int(args.batches)):
            torch.manual_seed(BATCH_SEED0 + i)
            raw11 = batched[i]
            raw2 = without_keyframes(raw11)

            def fresh11(src=raw11):                    # a new device copy per call: no tensor is shared / reused
                return move_batch_to_device(copy.deepcopy(src), dev)

            def fresh2(src=raw2):
                return move_batch_to_device(copy.deepcopy(src), dev)
            for mode in MODES:
                tol = float(args.tol_fp32 if mode == 'fp32' else args.tol_bf16)
                # (1) global cond, eval mode (deterministic transforms, no dropout)
                p2.eval()
                p11.eval()
                conds.clear()
                with _ctx(mode, dev), torch.no_grad():
                    torch.manual_seed(LOSS_SEED)
                    p2.compute_loss(fresh2())
                    torch.manual_seed(LOSS_SEED)
                    p11.compute_loss(fresh11())
                ev = compare_conds(conds['l2'], conds['v11'], l2w, extra, tol, tail_zero=not zero_weight)
                _empty(dev)
                # (2) loss, train mode, identical torch RNG (+ the train-mode cond and the RNG stream after the step)
                p2.train()
                p11.train()
                conds.clear()
                with _ctx(mode, dev), torch.no_grad():
                    torch.manual_seed(LOSS_SEED)
                    la = float(p2.compute_loss(fresh2()))
                    ra = rng_probe(dev)
                    _empty(dev)
                    torch.manual_seed(LOSS_SEED)
                    lb = float(p11.compute_loss(fresh11()))
                    rb = rng_probe(dev)
                    _empty(dev)
                diag = dict(getattr(enc, '_slow_diag', None) or {})          # the v11 train step's diagnostics
                diag.update({f'ksp11_t_{k}': v for k, v in (getattr(enc, '_t_slow', None) or {}).items()})
                tr = compare_conds(conds['l2'], conds['v11'], l2w, extra, tol, tail_zero=not zero_weight)
                rl = abs(la - lb) / max(abs(la), 1e-12)
                rng_equal = len(ra) == len(rb) and all(bool(torch.equal(x, y)) for x, y in zip(ra, rb))
                # pass = eval cond + loss (spec §3.5) AND the train-mode cond + RNG stream (P7 RNG isolation)
                passed = bool(ev['ok'] and tr['ok'] and rl <= tol and rng_equal)                   # FABLE-REVIEW
                rows.append(dict(batch=i, mode=mode, tol=tol, cond_rel_maxabs=ev['cond_rel_maxabs'],
                                 slow_explicit_maxabs=ev['slow_explicit_maxabs'],
                                 slow_explicit_exact_zero=ev['slow_explicit_exact_zero'], cond_shape=ev['cond_shape'],
                                 l2_cond_shape=ev['l2_cond_shape'], train_cond_rel_maxabs=tr['cond_rel_maxabs'],
                                 train_slow_explicit_maxabs=tr['slow_explicit_maxabs'],
                                 train_slow_explicit_exact_zero=tr['slow_explicit_exact_zero'], l2_loss=la,
                                 ksp11_loss=lb, loss_rel_diff=rl, rng_stream_equal=rng_equal, slow_diag=diag,
                                 pass_=passed))
                conds.clear()
            # (3) step time: train mode, training precision, not a logged / profiled step, same device
            for p in (p2, p11):
                p.ksp9_train_cfg['log_every'] = LOG_EVERY_TIMING
            p2.train()
            p11.train()
            t2 = time_loss(p2, fresh2, dev, TIMING_MODE)
            t11 = time_loss(p11, fresh11, dev, TIMING_MODE)
            for p in (p2, p11):
                p.ksp9_train_cfg['log_every'] = LOG_EVERY_COMPARE
            times['l2'] += t2
            times['v11'] += t11
            timing.append(dict(batch=i, l2_step_s=t2, ksp11_step_s=t11,
                               step_time_ratio=statistics.median(t11) / statistics.median(t2)))
            _empty(dev)
    finally:
        scope.__exit__(None, None, None)
    m2, m11 = statistics.median(times['l2']), statistics.median(times['v11'])
    rec.update(rows=rows, **summarize_rows(rows, ('cond_rel_maxabs', 'slow_explicit_maxabs', 'train_cond_rel_maxabs',
                                                  'train_slow_explicit_maxabs', 'loss_rel_diff')),
               all_slow_explicit_exact_zero=all(r['slow_explicit_exact_zero'] and r['train_slow_explicit_exact_zero']
                                                for r in rows),
               all_rng_stream_equal=all(r['rng_stream_equal'] for r in rows),
               step_time=dict(l2_median_s=m2, v11_median_s=m11, n=len(times['l2']), per_batch=timing,
                              protocol=f'compute_loss, train mode, {TIMING_MODE} autocast, no grad, not a logged '
                                       f'step, median of {TIMING_REPEATS} after {TIMING_WARMUP} warm-up per batch, '
                                       'same device'),
               step_time_ratio=m11 / m2,
               train_cfg=dict(ksp_total_train_steps=TOTAL_STEPS, log_every_compare=LOG_EVERY_COMPARE,
                              log_every_timing=LOG_EVERY_TIMING))
    rec['passed'] = bool(rows) and all(r['pass_'] for r in rows) and not problems
    return rec


# ------------------------------------------------------------------------------------------------ (b) bpp
def check_bpp(args, run: Path, out: Path) -> dict:
    import dill
    import hydra
    import torch
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt
    from ksp9.policy import strip_ksp9
    from ksp10 import config as C10
    from ksp11 import config as C11

    rec = dict(check='bpp', run=str(run), r1_checkpoint=str(args.r1_checkpoint) if args.r1_checkpoint else None,
               passed=False, problems=[])
    problems = rec['problems']
    cfg = load_cfg(run)
    for key, want in (('model._target_', KSP11_POLICY), ('model.obs_encoder._target_', KSP11_ENCODER)):
        got = container(cfg, key)
        if got != want:
            problems.append(f'run {key} = {got!r}, expected {want!r}')
    if problems:
        return rec
    enc_cfg = C11.resolve(container(cfg, 'model.obs_encoder.ksp11'))
    rec['switches'] = C11.switches(enc_cfg)
    if not C10.is_bpp_equivalent(C11.ksp10_view(enc_cfg)) or C11.slow_enabled(enc_cfg):
        problems.append('the prepared run is not the ksp11_bpp_regression configuration (v10 switches off, slow off)')
        return rec
    torch.manual_seed(INIT_SEED)
    native = hydra.utils.instantiate(native_model_config11(container(cfg, 'model')))
    model = hydra.utils.instantiate(cfg.model)
    if args.r1_checkpoint:
        payload = torch.load(str(args.r1_checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
        sds = payload['state_dicts']                  # EMA weights when present (k10_regression); per-epoch EMA files
        rec['r1_state_key'] = 'ema_model' if 'ema_model' in sds else 'model'          # hold only 'ema_model'
        native.load_state_dict(sds[rec['r1_state_key']], strict=True)
        del payload, sds
    enc = model.obs_encoder
    layout = {k: int(v) for k, v in model.cond_layout().items()}
    rec['cond_layout'] = layout
    # EXEC-FIX: the normalizer buffers exist on the ksp11 model only after set_normalizer (below); the R1 checkpoint loaded
    # into native carries them, so they were reported as lacking. They are data statistics, verified by the strict load.
    _nn = lambda ks: [k for k in ks if not k.startswith('normalizer.')]
    keyrep = bpp_key_report(_nn(native.state_dict().keys()), _nn(model.state_dict().keys()))
    problems.extend(keyrep.pop('problems'))
    if enc.slow or enc.ksp11_slow is not None or enc.ksp11_spatial is not None or enc.ksp11_parameter_names():
        problems.append('slow off but the ksp11 encoder built slow-pathway modules')
    if layout['slow'] or layout['explicit'] or int(model.obs_feature_dim) != int(native.obs_feature_dim):
        problems.append(f"cond dims differ: ksp11 {int(model.obs_feature_dim)} {layout} vs BPP R1 "
                        f'{int(native.obs_feature_dim)}')
    rec['extra_keys'] = keyrep
    if problems:
        return rec
    keys = model.load_state_dict({**native.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long)}, strict=True)
    rec['strict_load'] = dict(missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys))
    model.ksp_total_train_steps = TOTAL_STEPS
    model.ksp9_train_cfg['log_path'] = str(out / 'k11_regression_train_log_bpp.jsonl')
    dev = torch.device(args.device)
    rec['torch'] = torch_info(dev)
    dataset, batched, scope = build_data11(cfg)       # FABLE-REVIEW: the ksp11 batches (slow off: = the ksp9 batches)
    try:
        normalizer = dataset.get_normalizer()
        native.set_normalizer(normalizer)
        model.set_normalizer(normalizer)
        native.to(dev)
        model.to(dev)
        rows = []
        for i in range(int(args.batches)):
            torch.manual_seed(BATCH_SEED0 + i)
            raw = batched[i]

            def fresh(src=raw):                        # a new device copy per call (k10 shared one batch object)
                return move_batch_to_device(copy.deepcopy(src), dev)
            for mode in MODES:
                tol = float(args.tol_fp32 if mode == 'fp32' else args.tol_bf16)
                # (a) global cond, eval mode (on-device native normalizer, as k10_regression)
                native.eval()
                model.eval()
                with _ctx(mode, dev), torch.no_grad():
                    nobs = normalize_obs_with_optional_prompt(strip_ksp9(fresh())['obs'], native.normalizer)
                    ca, _ = native.obs_encoder(nobs)
                    nobs = normalize_obs_with_optional_prompt(strip_ksp9(fresh())['obs'], native.normalizer)
                    cb = model.obs_encoder.forward_train(nobs)[0]
                del nobs
                same_shape = tuple(ca.shape) == tuple(cb.shape)
                rc = rel(ca, cb) if same_shape else None
                # (b) loss, train mode, identical RNG
                native.train()
                model.train()
                with _ctx(mode, dev), torch.no_grad():
                    torch.manual_seed(LOSS_SEED)
                    la = float(native.compute_loss(strip_ksp9(fresh())))
                    _empty(dev)
                    torch.manual_seed(LOSS_SEED)
                    lb = float(model.compute_loss(fresh()))
                    _empty(dev)
                rl = abs(la - lb) / max(abs(la), 1e-12)
                passed = bool(same_shape and rc <= tol and rl <= tol)
                rows.append(dict(batch=i, mode=mode, tol=tol, cond_rel_maxabs=rc, cond_shape=list(ca.shape),
                                 ksp11_cond_shape=list(cb.shape), native_loss=la, ksp11_loss=lb, loss_rel_diff=rl,
                                 pass_=passed))
            _empty(dev)
    finally:
        scope.__exit__(None, None, None)
    rec.update(rows=rows, **summarize_rows(rows, ('cond_rel_maxabs', 'loss_rel_diff')))
    rec['passed'] = bool(rows) and all(r['pass_'] for r in rows) and not problems
    return rec


# ------------------------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', choices=('l2', 'bpp', 'both'), default='both')
    ap.add_argument('--run', type=Path, help='l2 / both: the prepared ksp11_chain run; bpp: the prepared '
                                             'ksp11_bpp_regression run (or --bpp-run)')
    ap.add_argument('--l2-run', type=Path, help='l2 / both: the prepared ksp10_L2_B_pooled run (the twin)')
    ap.add_argument('--bpp-run', type=Path,                       # FABLE-REVIEW: --check both needs two v11 runs
                    help='both (or bpp): the prepared ksp11_bpp_regression run')
    ap.add_argument('--stage0-checkpoint', type=Path,
                    help='l2: the Stage 0 checkpoint the L2 policy is warm-started from (else a shared fresh init)')
    ap.add_argument('--r1-checkpoint', type=Path, help='bpp: R1 checkpoint (else both models share a random init)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batches', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    # FABLE-REVIEW: override flags (defaults = spec §3.5), recorded in the JSON
    ap.add_argument('--tol-fp32', type=float, default=TOL['fp32'], help='relative tolerance in fp32 (spec: 1e-6)')
    ap.add_argument('--tol-bf16', type=float, default=TOL['bf16'], help='relative tolerance under bf16 autocast (2e-2)')
    return ap


def resolve_args(ap: argparse.ArgumentParser, argv=None):
    """Parsed args + the (check, run) list; usage errors exit 2 (argparse)."""
    args = ap.parse_args(argv)
    if args.batches < 1:
        ap.error('--batches must be >= 1')
    plan = []
    if args.check in ('l2', 'both'):
        if args.run is None or args.l2_run is None:
            ap.error(f'--check {args.check} needs --run (the ksp11_chain run) and --l2-run (the ksp10_L2_B_pooled run)')
        plan.append(('l2', args.run))
    if args.check == 'both':
        if args.bpp_run is None:
            ap.error('--check both needs --bpp-run (the ksp11_bpp_regression run)')
        plan.append(('bpp', args.bpp_run))
    if args.check == 'bpp':
        run = args.bpp_run or args.run
        if run is None:
            ap.error('--check bpp needs --run (or --bpp-run): the ksp11_bpp_regression run')
        plan.append(('bpp', run))
    return args, plan


def main(argv=None):
    ap = build_parser()
    args, plan = resolve_args(ap, argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rec = dict(created_utc=utc(), command=sys.argv if argv is None else ['k11_regression.py', *argv],
               checks=[name for name, _ in plan], batches=int(args.batches), device=args.device,
               tolerances=dict(fp32=float(args.tol_fp32), bf16=float(args.tol_bf16)))
    for name, run in plan:
        try:
            if name == 'l2':
                sub = check_l2(args, run, args.l2_run, args.out)
            else:
                sub = check_bpp(args, run, args.out)
        except Exception as exc:                  # recorded: the JSON always tells which check failed and why
            sub = dict(check=name, run=str(run), passed=False, error=f'{type(exc).__name__}: {exc}',
                       traceback=traceback.format_exc())
        rec[name] = sub
        gc.collect()                              # free the check's policies before the next one
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    rec['passed'] = all(bool(rec[name].get('passed')) for name, _ in plan)
    text = json.dumps(rec, indent=2, default=_json)
    (args.out / 'k11_regression.json').write_text(text + '\n')
    print(text)
    sys.exit(0 if rec['passed'] else 1)


if __name__ == '__main__':
    main()
