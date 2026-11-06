"""KSP v11 workspace (server only): the ksp9 workspace (R1 shared-prompt batches, prompt tempo augmentation, world images,
per-rank step count, per-epoch EMA checkpoints, profiler cleanup) with the v11 batches (ksp11.data.KSP11Dataset: the
ksp11_kf key-frame block on every prompt) and the Stage 0 -> v11 warm start.

Warm start (init: stage0, `ksp9_init.checkpoint`): as ksp10.workspace.warm_start_ksp10 with the v11 key policy
(ksp11.warmstart.check_ksp11_keys): missing obs_encoder.ksp10_* / ksp11_slow.* / ksp11_spatial.* (new modules; the
frozen DINO backbone keeps the weights of its LOCAL file, it never comes from the Stage 0 checkpoint), the fixed world
head, and the U-Net cond tensors whose shape grew (fresh init; they were never trained in Stage 0). Recorded in
warm_start.json. After the warm start every parameter except BPP's dummies / the normaliser is trainable again and
set_stage(1) re-freezes the HSMM, the comparator, the world ViT copy and the DINO backbone.

Data config (KSP11Dataset.data_config, set in run()): ksp9.data.DEFAULT_DATA9 updated with cfg.ksp9_data, plus
'ksp11' = ksp11.data.ksp11_data_entry of the resolved encoder config (cfg.model.obs_encoder.ksp11: kf_grip_delta,
kf_random, kf_wrist, world_key, wrist_key, n_kf_max, slow; v11.1b kf_event_rule, kf_grip_open_frac, kf_grip_min_dwell,
corr_rest_window, corr_rest_eps) - one source of truth for the event detection the encoder's candidate builder expects.

EMA keep (M16, storage hygiene, no method change): after ksp9 has written checkpoints/epoch_XXXX_ema.ckpt, the main
process prunes the older per-epoch EMA files (prune_epoch_ema) when cfg.ksp11_ema_keep_last is not None, keeping the
cfg.ksp11_ema_keep_last newest epochs plus cfg.ksp11_ema_keep_epochs; receipt checkpoints/ema_prune_receipt.json.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace

from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace

from ksp9 import workspace as W9
from ksp9.data import DEFAULT_DATA9
from ksp9.workspace import KSP9TrainPolicyWorkspace, ksp9_workspace_scope

from . import config as C
from .data import ksp11_data_entry
from .warmstart import check_ksp11_keys, new_key_counts, split_warm_start_keys


def warm_start_ksp11(policy, checkpoint) -> dict:
    import hashlib
    from pathlib import Path

    import dill
    import torch
    payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
    state = W9.stage1_init_state(payload['state_dicts']['model'])
    model_state = policy.state_dict()
    state, dropped_pe = W9.drop_unused_task_pe(state, set(model_state.keys()))
    state, reshaped = split_warm_start_keys(state, model_state)
    source_proj = OmegaConf.select(payload['cfg'], 'model.obs_encoder.ksp9.world_proj', default='learned_v90')
    keys = policy.load_state_dict(state, strict=False)
    check_ksp11_keys(keys.missing_keys, keys.unexpected_keys, reshaped, source_proj)
    policy._ksp_step_host = None
    for name, p in policy.named_parameters():
        p.requires_grad_(W9.stage1_trainable(name))
    policy.obs_encoder.set_stage(1)                      # HSMM, comparator, world ViT copy, DINO backbone frozen again
    h = hashlib.sha256()
    with Path(checkpoint).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    enc = policy.obs_encoder
    sp = getattr(enc, 'ksp11_spatial', None)
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=h.hexdigest(), source_world_proj=source_proj,
                dropped_task_pe=dropped_pe, reshaped_reinitialised=reshaped, new_keys=new_key_counts(keys.missing_keys),
                new_ksp10_keys=new_key_counts(keys.missing_keys)['ksp10'],            # the ksp10 report's field
                world_vit_source=getattr(enc, 'world_vit_source', None),
                world_vit_hash=getattr(enc, 'world_vit_hash', None),
                spatial_backbone=None if sp is None else dict(name=sp.name, weights_file=sp.weights_file,
                                                              weights_loaded=bool(sp.weights_loaded)),
                cond_layout=enc.cond_layout(),
                missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys),
                source_stage=OmegaConf.select(payload['cfg'], 'model.ksp9_train.stage', default=None))


EMA_NAME_PATTERN = r'epoch_(\d{4})_ema\.ckpt'
EMA_PRUNE_RECEIPT = 'ema_prune_receipt.json'


def prune_epoch_ema(checkpoints_dir, *, newest_epoch, keep_last, keep_epochs=()) -> dict:
    """M16 storage hygiene: delete the older per-epoch EMA checkpoints of checkpoints_dir once the newest is written.

    Only files named exactly epoch_NNNN_ema.ckpt directly in checkpoints_dir are considered (never .tmp<pid> partials,
    latest.ckpt, training_state/ or anything outside the directory). Safety gate: epoch_{newest_epoch:04d}_ema.ckpt must
    exist with size > 0, else nothing is deleted (reason 'newest EMA missing'). keep_last None = keep all (no-op);
    an int >= 1 keeps the keep_last highest epoch numbers; keep_epochs are always kept, and so is newest_epoch itself.
    The receipt checkpoints_dir/ema_prune_receipt.json is (over)written on EVERY call, including the keep_last None
    no-op and the safety-gate refusal; the returned dict is the receipt."""
    import datetime
    import json
    import re
    from pathlib import Path

    if keep_last is not None and (isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1):
        raise ValueError(f'keep_last must be None or an int >= 1, got {keep_last!r}')
    keep_epochs = list(keep_epochs or ())
    for e in keep_epochs:
        if isinstance(e, bool) or not isinstance(e, int):
            raise ValueError(f'keep_epochs must be ints, got {e!r}')
    if isinstance(newest_epoch, bool) or not isinstance(newest_epoch, int):
        raise ValueError(f'newest_epoch must be an int, got {newest_epoch!r}')
    keep_epochs = sorted(set(keep_epochs))
    d = Path(checkpoints_dir)
    pattern = re.compile(EMA_NAME_PATTERN)
    present = {}
    if d.is_dir():
        for p in d.iterdir():
            m = pattern.fullmatch(p.name)
            if m and p.is_file() and not p.is_symlink():
                present[int(m.group(1))] = p
    newest = d / f'epoch_{int(newest_epoch):04d}_ema.ckpt'
    deleted, reason = [], None
    if keep_last is None:
        kept, reason = sorted(present), 'keep_last None: keep all'
    elif not (newest.is_file() and newest.stat().st_size > 0):
        kept, reason = sorted(present), 'newest EMA missing'
    else:
        keep = set(sorted(present, reverse=True)[:keep_last]) | set(keep_epochs) | {int(newest_epoch)}
        kept = sorted(e for e in present if e in keep)
        for e in sorted(present):
            if e not in keep:
                present[e].unlink()
                deleted.append(e)
    receipt = dict(newest_epoch=int(newest_epoch), keep_last=keep_last, keep_epochs=keep_epochs, kept=kept,
                   deleted=deleted, reason=reason,
                   utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    if d.is_dir():
        tmp = d / (EMA_PRUNE_RECEIPT + '.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(d / EMA_PRUNE_RECEIPT)
    return receipt


def data_config(cfg) -> dict:
    """KSP11Dataset.data_config of a run config (see the module docstring)."""
    data = dict(DEFAULT_DATA9)
    user = OmegaConf.select(cfg, 'ksp9_data', default=None)
    if user is not None:
        user = OmegaConf.to_container(user, resolve=True)
        aug = dict(data['aug'])
        aug.update(user.pop('aug', None) or {})
        data.update(user)
        data['aug'] = aug
    enc = OmegaConf.select(cfg, 'model.obs_encoder.ksp11', default=None)
    enc = C.resolve(OmegaConf.to_container(enc, resolve=True) if enc is not None else {})
    data['ksp11'] = ksp11_data_entry(enc)          # v11.1b: + the event rule and the next-rest label parameters
    return data


class KSP11TrainPolicyWorkspace(KSP9TrainPolicyWorkspace):
    ksp_warm_start_report = None

    def __init__(self, cfg, output_dir=None):
        # the ksp9 / ksp10 __init__ would warm-start with their key rules: skip them, keep everything else
        ResumableCrossEpisodeTrainPolicyWorkspace.__init__(self, cfg, output_dir=output_dir)
        init = OmegaConf.select(cfg, 'ksp9_init.checkpoint', default=None)
        if init and not OmegaConf.select(cfg, 'training_state.from_state'):
            self.ksp_warm_start_report = warm_start_ksp11(self.model, init)

    def on_training_epoch_end(self, *, accelerator, ema_model, checkpoint_managers):
        """ksp9's per-epoch EMA save, then (M16, cfg.ksp11_ema_keep_last not None, main process only) prune_epoch_ema
        on checkpoints/. Pruning never fails training: any exception is logged as a warning. No barrier: the other
        ranks never read the EMA files."""
        stop = super().on_training_epoch_end(accelerator=accelerator, ema_model=ema_model,
                                             checkpoint_managers=checkpoint_managers)
        keep_last = OmegaConf.select(self.cfg, 'ksp11_ema_keep_last', default=None)
        if (accelerator.is_main_process and bool(OmegaConf.select(self.cfg, 'ksp9_save_epoch_ema', default=True))
                and keep_last is not None):
            try:
                from pathlib import Path
                keep_epochs = OmegaConf.select(self.cfg, 'ksp11_ema_keep_epochs', default=[]) or []
                prune_epoch_ema(Path(self.output_dir) / 'checkpoints', newest_epoch=int(self.epoch),
                                keep_last=int(keep_last), keep_epochs=[int(e) for e in keep_epochs])
            except Exception as exc:                   # noqa: BLE001 - storage hygiene must never stop training
                import logging
                logging.getLogger(__name__).warning('ksp11 EMA prune failed (training continues): %r', exc)
        return stop

    def run(self):
        import os
        from .data import KSP11Dataset                  # ksp11.data (the v11 batches)
        self._ksp_world_size = int(os.environ.get('WORLD_SIZE', '1'))
        KSP11Dataset.data_config = data_config(self.cfg)
        expected = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        if OmegaConf.select(self.cfg, 'task.dataset._target_') != expected:
            raise ValueError(f'KSP11 workspace requires dataset _target_={expected}')
        if self.cfg.training_state.from_state:
            self._resume_preflight(self._ksp_world_size)
        try:
            with ksp9_workspace_scope(self):            # scheduler capture + R1 scope; the ksp9 batches replaced below
                native_workspace.BatchedByTaskDataset = KSP11Dataset      # restored by the scope's finally
                return native_workspace.TrainPolicyWorkspace.run(self)
        finally:
            policy = getattr(self.model, 'module', self.model)
            if hasattr(policy, 'remove_profile_hooks'):
                policy.remove_profile_hooks()


__all__ = ['KSP11TrainPolicyWorkspace', 'warm_start_ksp11', 'data_config', 'prune_epoch_ema']
