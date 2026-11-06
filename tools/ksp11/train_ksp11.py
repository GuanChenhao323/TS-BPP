"""Prepare and run one KSP v11 run on LIBERO-Gen from a config in implementation/ksp11/configs/ (adaptation of
tools/ksp10/train_ksp10.py to the ksp11 policy / dataset / config).

Same data, split (R1 low-data selection), shared-prompt batching (no self-pairing), official epochs / optimizer / batch /
EMA / bf16 / cosine warm-up and seed (0) as the BPP R1 baseline and the ksp10 runs. Differences are the model
(ksp11.policy: the L2 fast path + the v11 slow pathway) and the ksp11 workspace (ksp11.data.KSP11Dataset batches with the
ksp11_kf key-frame block; the Stage 0 -> v11 warm start); Stage 1 loss = L_diff only. In-training rollouts are disabled;
the EMA weights of every epoch are saved (checkpoints/epoch_XXXX_ema.ckpt) and the checkpoint is selected OFFLINE by
unseen_test_mean_score with tools/ksp/eval_run.py (BPP / PACE rule).
slow: on - the frozen spatial backbone's weights file (timm format) is pinned at preparation: --spatial-weights, else
the config's spatial_weights, else $KSP11_SPATIAL_WEIGHTS (a file, or a directory holding model.safetensors /
pytorch_model.bin) -> its absolute path in the resolved config, its sha256 in preparation.json and the training-state
protocol. A path naming the other DINO family than spatial_backbone is refused.
v11.2 readout_offset on (ksp11_chain_aux_v112): the CONSTANT agentview camera is pinned the same way - --corr-camera,
else the yaml's corr_camera against the working directory -> its absolute path in the resolved config, its sha256 in
preparation.json and the training-state protocol (tools/ksp11/labels.py camera --root LABELS --out FILE writes it).
v13 (ksp11_chain_aux_v13 / _R0): the camera is pinned whenever the encoder needs the end effector (readout_offset on OR
servo_residual on); the v13 yamls keep readout_offset off and ship the same relative placeholder.
M16 EMA keep: --ema-keep-last N|all (default 1) and --ema-keep-epochs E1,E2 (default none) are PREPARATION flags ->
cfg.ksp11_ema_keep_last / cfg.ksp11_ema_keep_epochs in resolved_config.yaml (+ preparation.json). The worker (and a
--resume-state resume) reloads that sha-pinned file, so the prepared values apply after a resume too; the flags given to
--worker are ignored. Both keys are part of the epoch_resume configuration identity (fixed for the life of a run).
M17 storage budget: --storage-budget off|GB (1..400), else $KSP11_STORAGE_BUDGET (same syntax; the per-host setting,
e.g. off on the Volcano NAS hosts), else 400 (default: the guard stays on) is a PREPARATION setting ->
cfg.training_state.storage_budget (None for off = no tsbpp.epoch_resume.check_state_storage_budget check; else
root=runs dir, total=GB*1e9, reserve=16 GB) + preparation.json storage_budget / storage_budget_source. The worker (and a
--resume-state resume) reloads the sha-pinned resolved_config.yaml, so the prepared budget holds for the run's life.

Usage (preparation, CPU):
  python tools/ksp11/train_ksp11.py --config ksp11_chain --suite chain --out RUN_DIR \
      --bpp-root $BPP_ROOT --plan PLAN.json --sidecar SIDECAR.json --data-root $DATA256 [--world-size 6] \
      --init-checkpoint STAGE0.ckpt [--stop-after-epoch 2] [--spatial-weights WEIGHTS] \
      [--labels-root LABELS] [--corr-camera CAMERA.npz]
      [--aug-root CANONICAL_AUG [--aug-256-root CANONICAL_256_AUG] [--aug-labels-root LABELS_AUG]
       [--aug-query-frac 0.5] [--aug-prompt-frac 0.5]]       (relocation-aug episodes, runbook addition b)
  python tools/ksp11/train_ksp11.py --config ksp11_bpp_regression --suite chain --out RUN_DIR ... (no init)
Stage 0 is ksp9's (tools/ksp9/train_ksp9.py --config ksp9_stage0); v11 only starts from it.
Worker (one per rank, launched with accelerate like R1):
  python tools/ksp11/train_ksp11.py --worker --out RUN_DIR
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / 'implementation' / 'ksp11' / 'configs'


def _load_train_ksp():
    import importlib.util
    path = REPO / 'tools' / 'ksp' / 'train_ksp.py'
    spec = importlib.util.spec_from_file_location('ksp_train_launcher_k11', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tk = _load_train_ksp()
_paths_for_import, sha, utc, worker, write_json = _tk._paths_for_import, _tk.sha, _tk.utc, _tk.worker, _tk.write_json

KSP11_WORKSPACE = 'ksp11.workspace.KSP11TrainPolicyWorkspace'
KSP11_POLICY = 'ksp11.policy.KSP11Policy'
KSP11_ENCODER = 'ksp11.policy.KSP11ObsEncoder'
WEIGHTS_ENV = 'KSP11_SPATIAL_WEIGHTS'
STORAGE_BUDGET_ENV = 'KSP11_STORAGE_BUDGET'
STORAGE_BUDGET_DEFAULT_GB = 400
STORAGE_BUDGET_RESERVE_BYTES = 16_000_000_000
# = ksp11.spatial.WEIGHT_FILES (that module imports torch; the launcher must not)
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'open_clip_pytorch_model.bin')
BACKBONE_FAMILY = dict(dinov3_b16='dinov3', dinov2_b14='dinov2')


def load_run_config(name_or_path) -> dict:
    import yaml
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f'{name_or_path}.yaml'
    cfg = yaml.safe_load(p.read_text())
    for key in ('name', 'stage', 'encoder', 'train', 'data'):
        if key not in cfg:
            raise ValueError(f'{p}: missing key {key}')
    cfg['_path'] = str(p)
    return cfg


def apply_checkpoint_policy(cfg):
    """As tools/ksp7/train_ksp7.py: rollouts/validation off -> monitor train_loss (no top-k manager, no
    UnboundLocalError), latest.ckpt + per-epoch EMA checkpoints are written."""
    cfg.checkpoint.topk.monitor_key = 'train_loss'
    cfg.checkpoint.topk.mode = 'min'
    cfg.checkpoint.topk.k = 1


def check_run_config(run: dict, args) -> None:
    """ksp10's launcher rules on the ksp10 view of the v11 config (BPP regression: R1 batch stream, no init; world
    branch: Stage 0 init, masks, world image, query masks) + the yaml's suite must be --suite."""
    _paths_for_import(REPO)
    from ksp10 import config as C10
    from ksp11 import config as C
    enc = C.resolve(run['encoder'])
    train = C.resolve_train(run['train'])
    C.check_encoder_train(enc, train)            # v15 (brief M13): servo_dir delta / servo_weight, servo_shift off / lr
    if int(run['stage']) != int(train['stage']):
        raise ValueError('config stage and train.stage differ')
    suite = getattr(args, 'suite', None)
    if run.get('suite') and suite and run['suite'] != suite:
        # a Combination run of a Chain config would silently take the Chain epochs / init rule  # FABLE-REVIEW
        raise ValueError(f"{run['name']} is a {run['suite']} config but --suite {suite} was given (use the "
                         f"{suite} copy of the config)")
    data = run['data']
    view = C.ksp10_view(enc)
    if C10.is_bpp_equivalent(view):
        if C.slow_enabled(enc):
            raise ValueError('the BPP regression has no slow pathway (slow: off)')
        if data.get('partner') or data.get('masks') or float((data.get('aug') or {}).get('p_aug', 0.5)) > 0:
            raise ValueError('ksp11_bpp_regression must reproduce the R1 batch stream: no augmentation / partner / masks')
        if args.init_checkpoint:
            raise ValueError('the BPP regression trains from scratch (as bpp_r1_regression)')
        return
    if not C10.world_branch_needed(view):
        return
    if run.get('init') == 'stage0' and not args.init_checkpoint and not args.allow_no_init:
        raise ValueError(f"{run['name']} starts from a Stage 0 checkpoint: pass --init-checkpoint "
                         "(or --allow-no-init for a plumbing smoke)")
    if enc['world_mask'] == 'on' and not data.get('masks'):
        raise ValueError('the world branch needs data.masks (world images / robot masks from ksp9.data)')
    if data.get('world_image', 'invisible') != enc['world_image']:
        raise ValueError('data.world_image and encoder.world_image differ')
    if C10.query_localisation_needed(view) and not data.get('query_masks'):
        raise ValueError('p_t / w_t of the query rows need data.query_masks (current world images)')


def spatial_weights_file(path) -> Optional[Path]:
    """A file -> itself; a directory -> its first WEIGHT_FILES entry (as ksp11.spatial.resolve_weights); else None."""
    q = Path(str(path)).expanduser()
    if q.is_dir():
        for name in WEIGHT_FILES:
            if (q / name).is_file():
                return (q / name).resolve()
        return None
    return q.resolve() if q.is_file() else None


def pin_spatial_weights(encoder: dict, cli=None, env: Optional[str] = None) -> dict:
    """The frozen backbone's weights of a slow: on run -> dict(path, sha256, bytes, source, backbone); {} for slow: off.
    The first non-empty source decides: --spatial-weights, encoder.spatial_weights, $KSP11_SPATIAL_WEIGHTS (a source
    that names no file is an error, it never falls through to the next one). A path naming the other DINO family
    (dinov2 for dinov3_b16 or vice versa) is refused: $KSP11_SPATIAL_WEIGHTS holds the DINOv3 file, ksp11_dinov2 needs
    --spatial-weights <the DINOv2 file>.                                                             # FABLE-REVIEW"""
    _paths_for_import(REPO)
    from ksp11 import config as C
    enc = C.resolve(encoder)
    if not C.slow_enabled(enc):
        return {}
    env = os.environ.get(WEIGHTS_ENV, '') if env is None else env
    for source, value in (('--spatial-weights', cli), ('encoder.spatial_weights', enc.get('spatial_weights')),
                          (f'${WEIGHTS_ENV}', env)):
        if value is None or not str(value).strip():
            continue
        f = spatial_weights_file(str(value).strip())
        if f is None:
            raise FileNotFoundError(f'{source} = {str(value)!r}: no weights file there (a file, or a directory with '
                                    f'one of {WEIGHT_FILES})')
        family = BACKBONE_FAMILY[enc['spatial_backbone']]
        other = [v for v in BACKBONE_FAMILY.values() if v != family]
        low = str(f).lower()
        if any(o in low for o in other) and family not in low:
            raise ValueError(f"{source} = {f} looks like {other[0]} weights but spatial_backbone is "
                             f"{enc['spatial_backbone']}: pass --spatial-weights <the {family} file>")
        return dict(path=str(f), sha256=sha(f), bytes=int(f.stat().st_size), source=source,
                    backbone=enc['spatial_backbone'])
    raise ValueError('slow: on needs the frozen spatial backbone weights: --spatial-weights, encoder.spatial_weights '
                     f'or ${WEIGHTS_ENV} (timm vit_base_patch16_dinov3.lvd1689m / vit_base_patch14_dinov2.lvd142m)')


LABELS_ROOT_KEY9 = 'ksp11_labels_root'      # = ksp11.data.LABELS_ROOT_KEY9 (cfg.ksp9_data key; that module imports torch)


def _labels_module():
    """tools/ksp11/labels.py by path (implementation/ksp11 shadows tools/ksp11 as the package name `ksp11`)."""
    import importlib.util
    name = 'ksp11_labels'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / 'labels.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def labels_plumbing(cli, run: dict, train_episode_uids) -> dict:
    """v11.1 --labels-root (agent D): the simulator label root of the auxiliary correspondence loss -> dict(path
    (absolute), source, n_episodes) for cfg.ksp9_data.ksp11_labels_root, {} without labels. The root is the flag, else
    the yaml's data.ksp11_labels_root (both and different: error). Every training episode must resolve to a label file
    (tools/ksp11/labels.py rules; a FileNotFoundError names the missing uids) - a missing file would otherwise stop the
    run at its first batch of that task. encoder corr: learned_aux (spec §2.9) without labels is an error.
                                                                                                    # FABLE-REVIEW"""
    yaml_root = (run.get('data') or {}).get(LABELS_ROOT_KEY9)
    if cli is not None and yaml_root is not None and Path(str(yaml_root)).resolve() != Path(str(cli)).resolve():
        raise ValueError(f'--labels-root {cli} and data.{LABELS_ROOT_KEY9} {yaml_root} differ')
    root = cli if cli is not None else yaml_root
    if root is None:
        if (run.get('encoder') or {}).get('corr') == 'learned_aux':
            raise ValueError(f"{run.get('name')}: corr: learned_aux needs the simulator labels (--labels-root ROOT; "
                             'tools/ksp11/labels.py check --root ROOT)')
        return {}
    root = Path(str(root)).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'--labels-root {root} is not a directory')
    uids = [str(u) for u in train_episode_uids]
    missing = _labels_module().LabelStore(root).missing(uids)
    if missing:
        raise FileNotFoundError(f'--labels-root {root}: {len(missing)} of {len(uids)} training episodes have no label '
                                f'file (e.g. {missing[:5]}); tools/ksp11/labels.py check --root {root}')
    return dict(path=str(root), source='--labels-root' if cli is not None else f'data.{LABELS_ROOT_KEY9}',
                n_episodes=len(uids))


def pin_corr_camera(encoder: dict, cli=None) -> dict:
    """v11.2 readout_offset on: the CONSTANT agentview camera file (tools/ksp11/labels.py camera) -> dict(path (absolute),
    sha256, bytes, source, image_size) for cfg.model.obs_encoder.ksp11.corr_camera; {} when readout_offset is off (after
    resolve: corr: learned forces it off). The source is --corr-camera, else the yaml's encoder.corr_camera (a relative
    path is taken against the working directory: ksp11_chain_aux_v112 ships the placeholder labels/cam_agentview.npz).
    The file must be a corr_camera npz (labels.read_camera: a finite cam_agentview (4, 4)); --corr-camera with
    readout_offset off is an error (a camera that nothing would read).                              # FABLE-REVIEW
    v13 (brief M7): pinned whenever the encoder needs the end effector e (ksp11.config.ee_needed: readout_offset on OR
    servo_residual on - ksp11_chain_aux_v13 has readout_offset off and the v13 servo)."""
    _paths_for_import(REPO)
    from ksp11 import config as C
    user = dict(encoder)
    if cli is not None:
        user['corr_camera'] = str(cli)
    enc = C.resolve(user)                             # readout_offset / servo v13 on without any camera: ValueError here
    if not C.ee_needed(enc):
        if cli is not None:
            raise ValueError('--corr-camera needs encoder readout_offset: on or servo_residual: on (corr: learned forces '
                             'both off)')
        return {}
    source = '--corr-camera' if cli is not None else 'encoder.corr_camera'
    p = Path(str(enc['corr_camera'])).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"{source} = {str(enc['corr_camera'])!r}: no such file ({p.resolve()}); write it with "
                                'tools/ksp11/labels.py camera --root LABELS --out FILE and pass --corr-camera FILE')
    _, size = _labels_module().read_camera(p)        # ValueError: not a corr_camera file
    f = p.resolve()
    return dict(path=str(f), sha256=sha(f), bytes=int(f.stat().st_size), source=source, image_size=int(size))


# EXEC-FIX aug plumbing (Fable 2026-10-20 b): the relocation-aug helpers live in tools/ksp/aug_data.py (shared with
# tools/ksp9/train_ksp9.py); every name is re-exported here unchanged
def _load_aug_data():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ksp_aug_data_k11', REPO / 'tools' / 'ksp' / 'aug_data.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_aug = _load_aug_data()
(AUG_DEFAULT_QUERY_FRAC, AUG_DEFAULT_PROMPT_FRAC, AUG_CANONICAL_ROOT, AUG_HELDOUT_VIEW, AUG_KIND, AUG_LABELS_ROOT_KEY9,
 AUG_IMAGE_MAP_KEY9, AUG_TIME_EVIDENCE_TYPE, AUG_TIME_SCHEMA) = (
    _aug.AUG_DEFAULT_QUERY_FRAC, _aug.AUG_DEFAULT_PROMPT_FRAC, _aug.AUG_CANONICAL_ROOT, _aug.AUG_HELDOUT_VIEW,
    _aug.AUG_KIND, _aug.AUG_LABELS_ROOT_KEY9, _aug.AUG_IMAGE_MAP_KEY9, _aug.AUG_TIME_EVIDENCE_TYPE, _aug.AUG_TIME_SCHEMA)
aug_time_convention, aug_plumbing, write_aug_files = _aug.aug_time_convention, _aug.aug_plumbing, _aug.write_aug_files
aug_protocol, apply_aug = _aug.aug_protocol, _aug.apply_aug

def prepare(args):
    _paths_for_import(REPO)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from train_bpp_formal import selection_from_snapshot

    run = load_run_config(args.config)
    check_run_config(run, args)
    if args.out.exists():
        raise ValueError('Require a new run directory')
    encoder = dict(run['encoder'])
    weights = pin_spatial_weights(encoder, args.spatial_weights)
    if weights:
        encoder['spatial_weights'] = weights['path']
    camera = pin_corr_camera(encoder, getattr(args, 'corr_camera', None))         # v11.2 readout_offset
    if camera:
        encoder['corr_camera'] = camera['path']
    selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    labels = labels_plumbing(getattr(args, 'labels_root', None), run, selected['train_episode_uids'])
    aug = aug_plumbing(args, run, selected, labels)     # EXEC-FIX aug plumbing (Fable 2026-10-20 b): {} = no-op
    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    tr = dict(run.get('training') or {})
    with open_dict(cfg):
        cfg._target_ = KSP11_WORKSPACE
        cfg.exp_name = args.out.name
        cfg.logging.mode = 'disabled'
        cfg.logging.name = args.out.name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.training.val_every = -1
        if tr.get('num_epochs'):
            cfg.training.num_epochs = int(tr['num_epochs'])
        if tr.get('max_train_steps'):
            cfg.training.max_train_steps = int(tr['max_train_steps'])
        if args.epochs:
            cfg.training.num_epochs = args.epochs
        if args.smoke_steps:
            cfg.training.max_train_steps = args.smoke_steps
        cfg.training.seed = args.seed
        if run.get('dataloader', {}).get('batch_size'):
            cfg.dataloader.batch_size = int(run['dataloader']['batch_size'])
        apply_checkpoint_policy(cfg)
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = True
        cfg.checkpoint.save_last_snapshot = False
        data = cfg.task.dataset
        data._target_ = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = selected[key]
        data.role = 'train'
        data.use_cache = False
        data.val_ratio = 0.0
        data.cache_dir = str(args.out / 'forbidden_replay_cache')
        cfg.model._target_ = KSP11_POLICY
        cfg.model.obs_encoder._target_ = KSP11_ENCODER
        cfg.model.obs_encoder.ksp11 = encoder
        train = dict(run['train'])
        train.setdefault('log_every', 10 if (args.smoke_steps or args.stop_after_epoch) else 50)
        if args.smoke_steps:
            train['total_train_steps'] = int(args.smoke_steps) * int(cfg.training.num_epochs)
        cfg.model.ksp11_train = train
        # workspace keys shared with ksp9 (ksp11.workspace subclasses the ksp9 workspace: same data / init / EMA rules;
        # the ksp11_kf sub-config of the dataset is derived from cfg.model.obs_encoder.ksp11 there)
        data9 = dict(run['data'])
        if labels:                              # v11.1: KSP11Dataset reads cfg9['ksp11_labels_root'] (ksp11.data)
            data9[LABELS_ROOT_KEY9] = labels['path']
        cfg.ksp9_data = data9
        cfg.ksp9_init = dict(checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None)
        cfg.ksp9_save_epoch_ema = True
        # M16: prune the older per-epoch EMA files once the newest is written (ksp11.workspace.prune_epoch_ema)
        ema_keep_last = getattr(args, 'ema_keep_last', 1)
        ema_keep_epochs = list(getattr(args, 'ema_keep_epochs', None) or [])
        cfg.ksp11_ema_keep_last = ema_keep_last
        cfg.ksp11_ema_keep_epochs = ema_keep_epochs
        # M17: per-host / CLI storage budget (runs dir only; datasets on the NAS exceed 400 GB); 'off' -> None = no check
        storage_budget_spec, storage_budget_source = resolve_storage_budget(
            getattr(args, 'storage_budget', None), os.environ.get(STORAGE_BUDGET_ENV))
        cfg.training_state = dict(from_state=None, stop_after_epoch=args.stop_after_epoch, save_every=1,
            save_final=True, keep_last=1,
            storage_budget=storage_budget_entry(storage_budget_spec, args.out.parent),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True, default=str).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          official_config_tree_sha256=official.provenance['config_tree_sha256'],
                          ksp_variant=run['name']))

    frozen = REPO / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'tests')
    for sub in ('tsbpp', 'ksp', 'ksp7', 'ksp9', 'ksp10', 'ksp11'):
        shutil.copytree(REPO / 'implementation' / sub, frozen / 'implementation' / sub, ignore=ignore)
    (frozen / 'tools').mkdir()
    shutil.copy2(REPO / 'tools/train_bpp_formal.py', frozen / 'tools/train_bpp_formal.py')
    for sub in ('ksp', 'ksp9', 'ksp10', 'ksp11'):
        shutil.copytree(REPO / 'tools' / sub, frozen / 'tools' / sub, ignore=ignore)
    receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')
        if args.init_checkpoint:
            cfg.training_state.protocol['init_checkpoint_sha256'] = sha(args.init_checkpoint)
        if weights:
            cfg.training_state.protocol['spatial_weights_sha256'] = weights['sha256']
        if camera:
            cfg.training_state.protocol['corr_camera_sha256'] = camera['sha256']

    args.out.mkdir(parents=True, exist_ok=False)
    aug_written = write_aug_files(aug, args.out) if aug else {}   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
    apply_aug(cfg, aug, aug_written)
    OmegaConf.save(cfg, args.out / 'resolved_config.yaml')
    write_json(args.out / 'selection.json', selected)
    import yaml
    libero = args.bpp_root / 'deps/LIBERO/libero/libero'
    native_env = args.bpp_root / 'behavior_prompting/train_network/env/libero'
    (args.out / 'libero_config').mkdir()
    (args.out / 'libero_config/config.yaml').write_text(yaml.safe_dump(dict(
        benchmark_root=str(libero), assets=str(libero / 'assets'), bddl_files=str(native_env / 'bddl_files'),
        init_states=str(native_env / 'init_files'), datasets=str(args.data_root))))
    write_json(args.out / 'preparation.json', dict(
        status='prepared_not_started', created_utc=utc(), variant=run['name'], config=run['_path'], suite=args.suite,
        family='ksp11', world_size=args.world_size, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv, epochs=int(cfg.training.num_epochs),
        lr=float(cfg.optimizer.lr), seed=args.seed, encoder=encoder, train=train, data=run['data'],
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        spatial_weights=weights or None, labels=labels or None, corr_camera=camera or None,
        ema_keep_last=ema_keep_last, ema_keep_epochs=ema_keep_epochs,
        storage_budget=storage_budget_spec, storage_budget_source=storage_budget_source,
        task_count=len(selected['task_uids']),
        notes=['From the Stage 0 run (ksp11_bpp_regression: from scratch); R1 low-data protocol, official '
               'epochs/optimizer/seed', 'Checkpoint selection: per-epoch EMA, offline by unseen_test_mean_score',
               'Frozen spatial backbone weights pinned (path + sha256) when slow: on'],
        **({'aug': aug_protocol(aug, aug_written)} if aug else {})))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                          config=run['name'], epochs=int(cfg.training.num_epochs),
                          spatial_weights=(weights or {}).get('path'),
                          **({'aug': dict(counts=aug['counts'], n_aug_episodes=aug['n_aug_episodes'],
                                          aug_query_frac=aug['aug_query_frac'],
                                          aug_prompt_frac=aug['aug_prompt_frac'])} if aug else {})), indent=2))


def parse_ema_keep_last(value):
    """--ema-keep-last: a positive int, or 'all' -> None (keep every per-epoch EMA, the pre-M16 behaviour)."""
    s = str(value).strip().lower()
    if s == 'all':
        return None
    try:
        n = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--ema-keep-last must be a positive int or 'all', got {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"--ema-keep-last must be a positive int or 'all', got {value!r}")
    return n


def parse_ema_keep_epochs(value):
    """--ema-keep-epochs: comma-separated epoch numbers always kept ('2,7' -> [2, 7]; '' -> [])."""
    out = []
    for part in str(value or '').split(','):
        part = part.strip()
        if not part:
            continue
        try:
            n = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f'--ema-keep-epochs must be comma-separated ints, got {value!r}') from None
        if n < 0:
            raise argparse.ArgumentTypeError(f'--ema-keep-epochs: negative epoch {n}')
        out.append(n)
    return sorted(set(out))


def parse_storage_budget(value):
    """--storage-budget / $KSP11_STORAGE_BUDGET: 'off' (any case) -> 'off'; else an int of GB in 1..400 (the guard
    itself refuses a limit above 400 GB, so it is refused here at preparation time)."""
    s = str(value).strip()
    if s.lower() == 'off':
        return 'off'
    try:
        n = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"storage budget must be 'off' or an int of GB in 1..400, got {value!r}") from None
    if not 1 <= n <= STORAGE_BUDGET_DEFAULT_GB:
        raise argparse.ArgumentTypeError(f"storage budget must be 'off' or an int of GB in 1..400, got {value!r}")
    return n


def resolve_storage_budget(cli_value, env_value):
    """-> (spec, source): the CLI value (already parsed or raw) -> 'cli'; else a non-empty $KSP11_STORAGE_BUDGET -> 'env';
    else 400 -> 'default'. An invalid env (or raw CLI) value raises argparse.ArgumentTypeError."""
    if cli_value is not None:
        return parse_storage_budget(cli_value), 'cli'
    if env_value is not None and str(env_value).strip():
        return parse_storage_budget(env_value), 'env'
    return STORAGE_BUDGET_DEFAULT_GB, 'default'


def storage_budget_entry(spec, runs_root):
    """cfg.training_state.storage_budget for a resolved spec: None for 'off' (check_state_storage_budget skips), else
    the runs-dir budget of spec GB with the 16 GB reserve."""
    if spec == 'off':
        return None
    return dict(root=str(runs_root), total_bytes=int(spec) * 1_000_000_000, reserve_bytes=STORAGE_BUDGET_RESERVE_BYTES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--config', default='ksp11_chain', help='name in implementation/ksp11/configs or a yaml path')
    parser.add_argument('--suite', choices=('combination', 'chain'))
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/data/guanchenhao/ts_bpp/data/canonical_256'))
    parser.add_argument('--world-size', type=int, default=6)
    parser.add_argument('--epochs', type=int, help='override the official epochs (smoke only)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init-checkpoint', type=Path, help='Stage 1: the Stage 0 checkpoint (latest.ckpt)')
    parser.add_argument('--allow-no-init', action='store_true', help='plumbing smoke: Stage 1 without Stage 0')
    parser.add_argument('--smoke-steps', type=int, help='cap optimizer steps per epoch (COMPRESSED schedule; plumbing only)')
    parser.add_argument('--stop-after-epoch', type=int, help='REAL schedule, stop (and save) after this epoch (G-b smoke: 2)')
    parser.add_argument('--spatial-weights', type=Path,
                        help=f'slow: on - frozen backbone weights file / directory (default: the config, else ${WEIGHTS_ENV})')
    parser.add_argument('--labels-root', type=Path, default=None,
                        help='v11.1 corr: learned_aux - simulator label root (tools/ksp11/labels.py layout; every training '
                             f'episode must have a file) -> cfg.ksp9_data.{LABELS_ROOT_KEY9} (ksp11_kf obj_* fields + '
                             'batch ksp11_corr_px / ksp11_corr_vis)')
    parser.add_argument('--corr-camera', type=Path, default=None,
                        help='v11.2 readout_offset on / v13 servo_residual on - the constant agentview camera npz '
                             '(tools/ksp11/labels.py camera '
                             '--root LABELS --out FILE) -> encoder corr_camera (absolute path + sha256 pinned); default: '
                             "the yaml's corr_camera against the working directory")
    _aug.add_aug_arguments(parser, labels=True)   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
    parser.add_argument('--ema-keep-last', type=parse_ema_keep_last, default='1',
                        help="M16 (preparation only): keep the N newest per-epoch EMA checkpoints, prune the older ones "
                             "once the newest is written; 'all' keeps every epoch (default 1) -> cfg.ksp11_ema_keep_last")
    parser.add_argument('--ema-keep-epochs', type=parse_ema_keep_epochs, default='',
                        help='M16 (preparation only): comma-separated epochs whose EMA is always kept (e.g. 2,7) -> '
                             'cfg.ksp11_ema_keep_epochs')
    parser.add_argument('--storage-budget', type=parse_storage_budget, default=None,
                        help=f"M17 (preparation only): runs-dir budget for the complete-state save, 'off' or GB in "
                             f"1..400 (default: ${STORAGE_BUDGET_ENV}, else {STORAGE_BUDGET_DEFAULT_GB}) -> "
                             'cfg.training_state.storage_budget')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        worker(args)
    else:
        if not all((args.bpp_root, args.plan, args.sidecar, args.suite)):
            parser.error('Preparation requires --bpp-root --plan --sidecar --suite')
        prepare(args)


if __name__ == '__main__':
    main()
