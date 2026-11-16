"""Prepare and run one KSP v9 (TC-BPP) run on LIBERO-Gen from a config in implementation/ksp9/configs/.

Same data, split (R1 low-data selection), shared-prompt batching (no self-pairing), official epochs / optimizer / batch /
EMA / bf16 / cosine warm-up and seed (0) as the BPP R1 baseline. Differences are the model (ksp9 encoder + policy), the
v9 batch side inputs (partner demo, prompt tempo augmentation, robot masks) and the curriculum. In-training rollouts are
disabled (they would need online masks); the EMA weights of every epoch are saved (checkpoints/epoch_XXXX_ema.ckpt) and
the checkpoint is selected OFFLINE by unseen_test_mean_score with tools/ksp/eval_run.py (BPP / PACE rule).

Usage (preparation, CPU):
  python tools/ksp9/train_ksp9.py --config ksp9_stage0 --suite chain --out RUN_DIR \
      --bpp-root $BPP_ROOT --plan PLAN.json --sidecar SIDECAR.json --data-root $DATA256 [--world-size 6]
  python tools/ksp9/train_ksp9.py --config ksp9_chain --suite chain --out RUN_DIR ... --init-checkpoint STAGE0.ckpt
  ... [--aug-root CANONICAL_AUG [--aug-256-root R] [--aug-query-frac 0.5] [--aug-prompt-frac 0.5]
       [--aug-task-weight W] [--aug-epoch-rows natural] [--aug-normalizer natural]]
      relocation-aug episodes (runbook addition b; tools/ksp/aug_data.py, the same plumbing as tools/ksp11/train_ksp11.py;
      no simulator labels here)
Worker (one per rank, launched with accelerate like R1):
  python tools/ksp9/train_ksp9.py --worker --out RUN_DIR
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import copy
import hashlib
import json
import shutil

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / 'implementation' / 'ksp9' / 'configs'


def _load_train_ksp():
    import importlib.util
    path = REPO / 'tools' / 'ksp' / 'train_ksp.py'
    spec = importlib.util.spec_from_file_location('ksp_train_launcher_k9', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tk = _load_train_ksp()
_paths_for_import, sha, utc, worker, write_json = _tk._paths_for_import, _tk.sha, _tk.utc, _tk.worker, _tk.write_json


# EXEC-FIX aug plumbing (Fable 2026-10-20 b): the relocation-aug helpers shared with tools/ksp11/train_ksp11.py
def _load_aug_data():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ksp_aug_data_k9', REPO / 'tools' / 'ksp' / 'aug_data.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_aug = _load_aug_data()
aug_plumbing, write_aug_files, aug_protocol, apply_aug = (_aug.aug_plumbing, _aug.write_aug_files, _aug.aug_protocol,
                                                          _aug.apply_aug)

KSP9_WORKSPACE = 'ksp9.workspace.KSP9TrainPolicyWorkspace'
KSP9_POLICY = 'ksp9.policy.KSP9Policy'
KSP9_ENCODER = 'ksp9.policy.KSP9ObsEncoder'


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
    from ksp9 import config as C
    enc = C.resolve(run['encoder'])
    train = C.resolve_train(run['train'])
    if int(run['stage']) != int(train['stage']):
        raise ValueError('config stage and train.stage differ')
    if C.is_bpp_degenerate(enc):
        if run['data'].get('partner') or run['data'].get('masks'):
            raise ValueError('degenerate (BPP) configs must not load partner demos or masks')
        if args.init_checkpoint:
            raise ValueError('BPP regression / M0_tempo train from scratch')
    if int(train['stage']) == 1 and run.get('init') == 'stage0' and not args.init_checkpoint and not args.allow_no_init:
        raise ValueError(f"{run['name']} starts from a Stage 0 checkpoint: pass --init-checkpoint "
                         "(or --allow-no-init for a plumbing smoke)")
    if int(train['stage']) == 0 and enc['world_proj'] != 'fixed':
        raise ValueError("v9.1 Stage 0 uses the fixed world head (encoder.world_proj: fixed, spec §14.3.2)")
    if enc['world_mask'] == 'on' and not run['data'].get('masks'):
        raise ValueError('world_mask on needs data.masks')


def prepare(args):
    _paths_for_import(REPO)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_bpp_formal import selection_from_snapshot

    run = load_run_config(args.config)
    check_run_config(run, args)
    if args.out.exists():
        raise ValueError('Require a new run directory')
    selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    aug = aug_plumbing(args, run, selected, {})   # EXEC-FIX aug plumbing (Fable 2026-10-20 b): {} = no-op; no labels
    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    tr = dict(run.get('training') or {})
    with open_dict(cfg):
        cfg._target_ = KSP9_WORKSPACE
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
        cfg.model._target_ = KSP9_POLICY
        cfg.model.obs_encoder._target_ = KSP9_ENCODER
        cfg.model.obs_encoder.ksp9 = dict(run['encoder'])
        train = dict(run['train'])
        train.setdefault('log_every', 10 if (args.smoke_steps or args.stop_after_epoch) else 50)
        if args.smoke_steps:
            train['total_train_steps'] = int(args.smoke_steps) * int(cfg.training.num_epochs)
        cfg.model.ksp9_train = train
        cfg.ksp9_data = dict(run['data'])
        cfg.ksp9_init = dict(checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None)
        cfg.ksp9_save_epoch_ema = True
        cfg.training_state = dict(from_state=None, stop_after_epoch=args.stop_after_epoch, save_every=1,
            save_final=True, keep_last=1, storage_budget=dict(root=str(args.out.parent),   # runs dir only (datasets on the NAS exceed 400 GB)
                total_bytes=400_000_000_000, reserve_bytes=16_000_000_000),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True, default=str).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          official_config_tree_sha256=official.provenance['config_tree_sha256'],
                          ksp_variant=run['name']))

    frozen = REPO / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'tests')
    for sub in ('tsbpp', 'ksp', 'ksp7', 'ksp9'):
        shutil.copytree(REPO / 'implementation' / sub, frozen / 'implementation' / sub, ignore=ignore)
    from tools._snapshot import copy_shared_tools
    copy_shared_tools(REPO, frozen)
    for sub in ('ksp', 'ksp9'):
        shutil.copytree(REPO / 'tools' / sub, frozen / 'tools' / sub, ignore=ignore)
    receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')
        if args.init_checkpoint:
            cfg.training_state.protocol['init_checkpoint_sha256'] = sha(args.init_checkpoint)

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
        family='ksp9', world_size=args.world_size, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv, epochs=int(cfg.training.num_epochs),
        lr=float(cfg.optimizer.lr), seed=args.seed, encoder=run['encoder'], train=train, data=run['data'],
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        task_count=len(selected['task_uids']),
        notes=['From scratch (CLIP-init ViTs as BPP) or from the Stage 0 run; R1 low-data protocol, official '
               'epochs/optimizer/seed', 'Checkpoint selection: per-epoch EMA, offline by unseen_test_mean_score'],
        **({'aug': aug_protocol(aug, aug_written)} if aug else {})))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                          config=run['name'], epochs=int(cfg.training.num_epochs),
                          **({'aug': dict(counts=aug['counts'], n_aug_episodes=aug['n_aug_episodes'],
                                          aug_query_frac=aug['aug_query_frac'], aug_prompt_frac=aug['aug_prompt_frac'],
                                          aug_task_weight=aug['aug_task_weight'])} if aug else {})), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--config', default='ksp9_chain', help='name in implementation/ksp9/configs or a yaml path')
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
    _aug.add_aug_arguments(parser, labels=False)   # EXEC-FIX aug plumbing (Fable 2026-10-20 b): all default None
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
