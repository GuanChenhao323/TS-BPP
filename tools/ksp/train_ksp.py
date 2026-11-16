"""Prepare and run one KSP (or matched BPP control) fine-tuning run on LIBERO-Gen.

Same data, split, shared-prompt batching (no self-pairing) and native training loop as
R1 (tools/trainers/train_bpp_formal.py); differences are explicit and recorded:
  * warm start from a BPP checkpoint (default: the author checkpoint),
  * model / obs-encoder targets and the `ksp` / `ksp_train` settings of the variant,
  * counterfactual prompt time-warp (B1) for every variant except M0,
  * fixed fine-tuning epochs and LR, final-epoch EMA checkpoint (no test-based selection),
  * optional generated EC / detour data, given identically to all variants.

Usage (preparation, CPU):
  python tools/ksp/train_ksp.py --variant A1 --suite chain --out RUN_DIR \
      --bpp-root /home/guanchenhao/BPP --plan PLAN.json --sidecar SIDECAR.json \
      --init-checkpoint AUTHOR_CHAIN.ckpt [--lambda-star 1e-3] [--world-size 6]
Worker (one per rank, e.g. via accelerate launch / torchrun):
  python tools/ksp/train_ksp.py --worker --out RUN_DIR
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
import os
import shutil
import time
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- variants
KSP_ENCODER = 'ksp.model.key_state_encoder.KeyStatePromptObsEncoder'
KSP_POLICY = 'ksp.model.policy.KeyStateDiffusionUnetPolicy'
NATIVE_ENCODER = 'behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptObsEncoder'
NATIVE_POLICY = 'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy'

DENSE = dict(use_gate=False, ordinal_pe=False, use_detail=False, symmetric_reader=False)
A1 = dict(use_gate=True, ordinal_pe=True, use_detail=False, symmetric_reader=False)
VARIANTS = {
    # name: (native?, ksp encoder overrides, warp on?)
    'M0': (True, None, False),                                     # BPP fine-tune, same steps/data
    'M0_tempo': (True, None, True),                                # §K.5c BPP + prompt tempo augmentation (use --r1-protocol)
    'M1': (False, dict(DENSE), True),                              # BPP + pose dropout + time-warp
    'A1': (False, dict(A1), True),                                 # + learned gate + ordinal time
    'A2': (False, dict(A1, use_detail=True), True),                # + detail tokens in memory
    'B': (False, dict(A1, use_detail=True, symmetric_reader=True), True),   # Full KSP
    'A1_absPE': (False, dict(A1, ordinal_pe=False), True),
    'A1_noWarp': (False, dict(A1), False),
    'A1_ratio': (False, dict(A1, gate_pricing='ratio'), True),
    'uniformK': (False, dict(A1, fixed_keep_method='uniform'), True),
    'randomK': (False, dict(A1, fixed_keep_method='random'), True),
    'gripperK': (False, dict(A1, fixed_keep_method='gripper'), True),
    'B_noSym': (False, dict(A1, use_detail=True), True),            # == A2, alias for clarity
    # ---- KSP v5 (design/v5_FINAL_key_belief_prompting.md)
    'K1': (False, dict(A1, use_belief=True), True),                 # A1 + key belief (main model)
    'K1_hist': (False, dict(A1, use_belief=True), True),            # history-trusting: clean beliefs; eval eps=0
    'M1_belief': (False, dict(DENSE, use_belief=True), True),       # chunk-space belief on the dense model
    'arclengthK': (False, dict(A1, fixed_keep_method='arclength'), True),
    'changepointK': (False, dict(A1, fixed_keep_method='changepoint'), True),   # PACE-style action-change cues
}
# per-variant overrides of ksp.data.ksp_batching.DEFAULT_WARP. §K.5c: the tempo-augmented BPP baseline gets an
# augmentation that COVERS the E3 test family (speed 0.5 in range; pauses up to 8 s like pause_long), so it is the
# strongest honest version of "just augment BPP".
VARIANT_WARP = {'M0_tempo': dict(pause_seconds=[0.5, 8.0])}

# synthetic training-belief corruption mix (clean, flat, stale, ahead) for belief variants
BELIEF_DATA = {
    'K1': (0.40, 0.30, 0.15, 0.15),
    'K1_hist': (1.0, 0.0, 0.0, 0.0),
    'M1_belief': (0.40, 0.30, 0.15, 0.15),
}
EPOCHS = dict(chain=3, combination=6)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(tmp, path)


def _paths_for_import(root: Path):
    for p in (root / 'implementation', root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# --------------------------------------------------------------------------- prepare
def prepare(args):
    _paths_for_import(REPO)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_bpp_formal import selection_from_snapshot

    if args.variant not in VARIANTS:
        raise ValueError(f'unknown variant {args.variant}; choose from {sorted(VARIANTS)}')
    if args.out.exists():
        raise ValueError('Require a new run directory')
    native, enc_overrides, warp_on = VARIANTS[args.variant]
    if args.no_warp:
        warp_on = False
    selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    generated = None
    if args.generated_publications:
        from tsbpp.canonical_libero_dataset import extend_selection_with_generated
        publications = [dict(path=str(Path(p)), sha256=sha(p)) for p in args.generated_publications]
        selected, generated = extend_selection_with_generated(selected, publications), True

    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    if args.r1_protocol and args.init_checkpoint:
        raise ValueError('--r1-protocol trains from scratch like R1 (no --init-checkpoint)')
    epochs = args.epochs or (None if args.r1_protocol else EPOCHS[args.suite])
    with open_dict(cfg):
        cfg._target_ = 'ksp.train_workspace.KSPTrainPolicyWorkspace'
        cfg.exp_name = args.out.name
        cfg.logging.mode = 'disabled'
        cfg.logging.name = args.out.name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        if epochs is not None:                     # --r1-protocol: official epochs (Combination 13 / Chain 7)
            cfg.training.num_epochs = epochs
        epochs = int(cfg.training.num_epochs)
        if args.smoke_steps:
            cfg.training.max_train_steps = args.smoke_steps   # smoke only; never a reported run
        cfg.training.seed = args.seed
        if not args.r1_protocol:                   # --r1-protocol: official LR, as R1
            cfg.optimizer.lr = args.lr
        cfg.checkpoint.topk.monitor_key = 'val_loss'
        cfg.checkpoint.topk.mode = 'min'
        cfg.checkpoint.topk.k = 1
        cfg.checkpoint.topk.format_str = 'epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt'
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = True          # final-epoch EMA is the reported model
        cfg.checkpoint.save_last_snapshot = False
        data = cfg.task.dataset
        data._target_ = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = selected[key]
        if generated:
            from tsbpp.canonical_libero_dataset import KSP_SELECTION_DATASET_KEYS
            for key in KSP_SELECTION_DATASET_KEYS:
                data[key] = selected[key]
            if args.prompt_only_prob is not None:
                data['prompt_only_prompt_prob'] = args.prompt_only_prob
        if args.feasibility_sidecar:
            data['feasibility_sidecar_manifest'] = str(args.feasibility_sidecar)
            data['feasibility_sidecar_sha256'] = sha(args.feasibility_sidecar)
        data.role = 'train'
        data.use_cache = False
        data.val_ratio = 0.0
        data.cache_dir = str(args.out / 'forbidden_replay_cache')

        if not native:
            cfg.model._target_ = KSP_POLICY
            cfg.model.obs_encoder._target_ = KSP_ENCODER
            ksp = dict(enc_overrides)
            if args.detail_tokens is not None:
                ksp['detail_tokens'] = args.detail_tokens
            if args.fixed_keep_fraction is not None:
                ksp['fixed_keep_fraction'] = args.fixed_keep_fraction
            if args.belief_center_offset is not None:
                if not ksp.get('use_belief'):
                    raise ValueError('--belief-center-offset applies to belief variants only')
                ksp['belief_center_offset'] = float(args.belief_center_offset)
            cfg.model.obs_encoder.ksp = ksp
            cfg.model.ksp_train = dict(lambda_star=args.lambda_star, log_every=10 if args.smoke_steps else 50)
            if args.smoke_steps:   # run the whole schedule (lambda ramp, beta anneal, hard phase) in the smoke run
                cfg.model.ksp_train['total_train_steps'] = int(args.smoke_steps) * int(epochs)
        else:
            cfg.model._target_ = NATIVE_POLICY
            cfg.model.obs_encoder._target_ = NATIVE_ENCODER
        cfg.ksp_init = dict(checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
                            keep_checkpoint_normalizer=not args.dataset_normalizer)
        # belief data for EVERY variant (identical batches / RNG streams across variants; non-belief
        # models ignore it except for the q0-vs-rho* offset diagnostic); only the mix / EC rule differ
        cfg.ksp_data = dict(warp=dict(VARIANT_WARP.get(args.variant, {}), p_warp=args.p_warp if warp_on else 0.0),
                            belief=dict(enabled=True,
                                        mix=list(BELIEF_DATA.get(args.variant, (0.4, 0.3, 0.15, 0.15))),
                                        ec_rule='state' if args.variant == 'K1_hist' else 'history'))
        cfg.training_state = dict(from_state=None, stop_after_epoch=None, save_every=1,
            save_final=True, keep_last=1, storage_budget=dict(root=str(args.out.parent.parent),
                total_bytes=400_000_000_000, reserve_bytes=16_000_000_000),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True, default=str).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          official_config_tree_sha256=official.provenance['config_tree_sha256'],
                          ksp_variant=args.variant))

    # freeze sources used by workers
    frozen = REPO / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'tests')
    shutil.copytree(REPO / 'implementation/tsbpp', frozen / 'implementation/tsbpp', ignore=ignore)
    shutil.copytree(REPO / 'implementation/ksp', frozen / 'implementation/ksp', ignore=ignore)
    from tools._snapshot import copy_shared_tools
    copy_shared_tools(REPO, frozen)
    shutil.copytree(REPO / 'tools/ksp', frozen / 'tools/ksp', ignore=ignore)
    receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')
        if args.init_checkpoint:
            cfg.training_state.protocol['init_checkpoint_sha256'] = sha(args.init_checkpoint)

    args.out.mkdir(parents=True, exist_ok=False)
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
        status='prepared_not_started', created_utc=utc(), variant=args.variant, suite=args.suite,
        world_size=args.world_size, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv, epochs=epochs,
        lr=float(cfg.optimizer.lr), r1_protocol=bool(args.r1_protocol), lambda_star=None if native else args.lambda_star, warp=warp_on, p_warp=args.p_warp,
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        generated_data=bool(generated), feasibility_sidecar=str(args.feasibility_sidecar) if args.feasibility_sidecar else None,
        task_count=len(selected['task_uids']),
        notes=['Fine-tune protocol (KSP v4 Tier 1); final-epoch EMA latest.ckpt is the reported model',
               'All variants share data, split, prompt pairing, epochs, LR and warm start; differences are listed in VARIANTS',
               'Belief variants (K1, K1_hist, M1_belief) additionally receive synthetic label-free training beliefs '
               '(input only; loss unchanged); mix in ksp_data.belief']))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                          variant=args.variant, epochs=epochs), indent=2))


# --------------------------------------------------------------------------- worker
def run_end_status(epoch, cfg):
    """Status of a run whose workspace returned at `epoch`: 'complete' (all epochs, or a max_train_steps smoke),
    'stopped_after_epoch' (training_state.stop_after_epoch reached, e.g. the Phase 1c 2-epoch smokes), else None
    (returned early: an error). Before this, a deliberate stop_after_epoch stop was reported as a failure."""
    training_state = cfg.get('training_state') if hasattr(cfg, 'get') else None
    stop = training_state.get('stop_after_epoch') if training_state is not None else None
    if epoch == cfg.training.num_epochs or cfg.training.get('max_train_steps'):
        return 'complete'
    if stop is not None and epoch == int(stop):
        return 'stopped_after_epoch'
    return None


def worker(args):
    preparation = json.loads((args.out / 'preparation.json').read_text())
    frozen = Path(preparation['source_root'])
    _paths_for_import(frozen)
    os.environ['LIBERO_CONFIG_PATH'] = str(args.out / 'libero_config')
    os.environ.setdefault('KSP_LOG_DIR', str(args.out))
    import hydra
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4)
    cfg_path = args.out / 'resolved_config.yaml'
    if sha(cfg_path) != preparation['config_sha256']:
        raise ValueError('Prepared config changed')
    cfg = OmegaConf.load(cfg_path)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world != preparation['world_size']:
        raise ValueError(f'World size {world} differs from prepared {preparation["world_size"]}')
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(frozen / relative) != expected:
            raise ValueError(f'Frozen implementation changed: {relative}')
    if args.resume_state:
        cfg.training_state.from_state = str(args.resume_state)
    rank = int(os.environ.get('RANK', '0'))
    record = dict(status='initializing', started_utc=utc(), pid=os.getpid(), rank=rank, world_size=world,
                  variant=preparation['variant'], epochs=cfg.training.num_epochs, completed_epochs=0,
                  config_sha256=sha(cfg_path), command=sys.argv, torch=torch.__version__)
    progress = args.out / f'progress.rank{rank}.json'
    write_json(progress, record)
    try:
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg, output_dir=str(args.out))
        if rank == 0 and workspace.ksp_warm_start_report is not None:
            write_json(args.out / 'warm_start.json', workspace.ksp_warm_start_report)
        last = 0.0

        def observe(module, inputs, output):
            nonlocal last
            if not torch.isfinite(output).all():
                raise RuntimeError('Nonfinite loss')
            now = time.monotonic()
            if now - last >= 30:
                record.update(status='training' if module.training else 'validating', updated_utc=utc(),
                              completed_epochs=workspace.epoch, gradient_steps=workspace.num_grad_steps,
                              global_step=workspace.global_step, observed_loss=float(output.detach()),
                              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                write_json(progress, record)
                last = now

        handle = workspace.model.register_forward_hook(observe)
        workspace.run()
        handle.remove()
        status = run_end_status(workspace.epoch, cfg)
        if status is None:
            raise RuntimeError('Run returned before completing every epoch')
        record.update(status=status, completed_epochs=workspace.epoch,
                      gradient_steps=workspace.num_grad_steps, finished_utc=utc())
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', finished_utc=utc())
        raise
    finally:
        write_json(progress, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--variant', default='B')
    parser.add_argument('--suite', choices=('combination', 'chain'))
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/data/guanchenhao/ts_bpp/data/canonical'))
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--world-size', type=int, default=6)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--lr', type=float, default=1e-5, help='base LR before BPP world-size scaling')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lambda-star', type=float, default=1e-3)
    parser.add_argument('--p-warp', type=float, default=0.5)
    parser.add_argument('--no-warp', action='store_true')
    parser.add_argument('--r1-protocol', action='store_true',
                        help='§K.5c baseline: from scratch with the official epochs and LR (as BPP R1); with M0_tempo '
                             'the only difference from R1 is the online prompt tempo augmentation (--p-warp)')
    parser.add_argument('--detail-tokens', type=int)
    parser.add_argument('--belief-center-offset', type=float,
                        help='keys added to the training belief centre; set ONLY from the W2 offset diagnostic (runbook v5 P3.3)')
    parser.add_argument('--fixed-keep-fraction', type=float)
    parser.add_argument('--generated-publications', nargs='*', help='publication_<mode>.json files (EC/detour)')
    parser.add_argument('--prompt-only-prob', type=float)
    parser.add_argument('--feasibility-sidecar', type=Path)
    parser.add_argument('--smoke-steps', type=int, help='cap optimizer steps per epoch (smoke test only)')
    parser.add_argument('--dataset-normalizer', action='store_true',
                        help='use the dataset normalizer instead of the warm-start checkpoint normalizer')
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if not all((args.bpp_root, args.plan, args.sidecar, args.suite)):
            parser.error('Preparation requires --bpp-root --plan --sidecar --suite')
        prepare(args)
