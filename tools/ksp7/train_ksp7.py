"""Prepare and run one KSP v7.6 run (from scratch, low-data R1 protocol) on LIBERO-Gen.

Same data, split, shared-prompt batching (no self-pairing), official epochs (Combination 13 / Chain 7), official
optimizer and seed (0) as the BPP R1 baseline; differences are the model (ksp7 encoder + policy), the KSP7 prompt
format (event frames, raw chunk actions) and online prompt time-warp. Validation is disabled (the native validation
batches carry BPP-format prompts); the final-epoch EMA (`checkpoints/latest.ckpt`) is the reported model.

Usage (preparation, CPU):
  python tools/ksp7/train_ksp7.py --variant S2 --suite combination --out RUN_DIR \
      --bpp-root /home/guanchenhao/BPP --plan PLAN.json --sidecar SIDECAR.json [--world-size 6]
Worker (one per rank, launched like the R1 runs):
  python tools/ksp7/train_ksp7.py --worker --out RUN_DIR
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


def _load_train_ksp():
    # tools/ksp is not a package (implementation/ksp owns the name `ksp`): load the v4/v5 launcher by path
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'ksp' / 'train_ksp.py'
    spec = importlib.util.spec_from_file_location('ksp_train_launcher', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tk = _load_train_ksp()
_paths_for_import, sha, utc, worker, write_json = _tk._paths_for_import, _tk.sha, _tk.utc, _tk.worker, _tk.write_json

KSP7_WORKSPACE = 'ksp7.workspace.KSP7TrainPolicyWorkspace'
KSP7_POLICY = 'ksp7.policy.KSP7Policy'
KSP7_ENCODER = 'ksp7.encoder.KSP7ObsEncoder'

HC = dict(gate_mode='hc', rec_enable=False)      # the v7.2-v7.6 hard-concrete gate, no reconstructor
NOREC = dict(rec_weight=0.0)
V8_ENC = dict(stage=2, v8=True, use_gate=False, gate_mode='hc', rec_enable=False, goal_unbiased=True, eq_enable=True,
              hard_window=False, gap_noise_p=0.0)
V8_TRAIN = dict(keep_budget=None, use_cf=False, beta_cf=0.0, beta_kl=0.0, flat_start=False, mono_weight=0.0,
                rate_weight=0.0, necessity_weight=0.0, rec_weight=0.0, effect_weight=0.5)
# variant -> (encoder overrides, train overrides, plan overrides)
VARIANTS = {
    'S1': (dict(stage=1), {}, {}),                                   # stage 1 = generic reader (ablation B9)
    'S2': (dict(stage=2), {}, {}),                                   # stage 2 = Relational Gap Reader (main)
    'B1_relation_off': (dict(stage=2, relation_off=True), {}, {}),
    'B2_difference_off': (dict(stage=2, difference_off=True), {}, {}),
    'B3_mlp_prior': (dict(stage=2, mlp_prior=True), {}, {}),
    'B4_window_off': (dict(stage=2, window_off=True), {}, {}),
    'B5_hindsight_off': (dict(stage=2, hindsight_off=True), {}, {}),
    'B6_ego_off': (dict(stage=2, ego_split_off=True), {}, {}),
    'B7_cf_off': (dict(stage=2), dict(use_cf=False), {}),
    'B8_event_off': (dict(stage=2), {}, dict(use_events=False)),
    'B11_changepoint_keys': (dict(stage=2, fixed_keep_method='changepoint'), {}, {}),
    'B12_fine_off': (dict(stage=2, fine_level=False), {}, {}),
    'B13_gate_off': (dict(stage=2, use_gate=False), {}, {}),
    # v7.3 component ablations (docs/collaboration/design/v7_3_spec.md §6)
    'B14_mixture_read': (dict(stage=2, reader_bias=False), {}, {}),          # (i) off: v7.2 convex-mixture read
    'B15_scaffold_off': (dict(stage=2, scaffold=False), {}, {}),             # (iv) off
    'B16_flatstart_off': (dict(stage=2), dict(flat_start=False, mono_weight=0.0, rate_weight=0.0), {}),   # F1 off
    'B17_two_layer': (dict(stage=2, static_layer=False, irls_normalize=False), {}, {}),   # F4 off: v7.2 split
    'B18_necessity_off': (dict(stage=2), dict(necessity_weight=0.0), {}),    # (iii) off
    'B19_adaptive_off': (dict(stage=2), dict(adaptive=False), {}),           # (v) off: fixed compression ramps
    'B20_done_const': (dict(stage=2, done_from_last=False), dict(done_mask=False), {}),   # (ii) + F3 off
    'B21_random_negatives': (dict(stage=2), dict(hard_frac=0.0), {}),        # F2 hard negatives off
    # v7.4 smoke matrix (docs/collaboration/design/v7_4_decision_fable.md §3.2); S1 / S2 above are V6 / V2
    'S2_fresh': (dict(stage=2, prop_gap=False), {}, {}),                     # V1: fresh swaps only, no proprio gap
    'S2_veldrop': (dict(stage=2, vel_dropout=0.3), {}, {}),                  # V3
    'S2_gapdrop': (dict(stage=2, gap_dropout=0.3), {}, {}),                  # V4
    'S1_fresh': (dict(stage=1, prop_gap=False), {}, {}),                     # V5
    'S1_abspose': (dict(stage=1, prop_gap=False, abs_pose_control=True), {}, {}),   # V7 CONTROL ONLY
    'S2_noaux': (dict(stage=2), dict(use_cf=False, necessity_weight=0.0, adaptive=False), {}),   # V9
    'S2_gapmin': (dict(stage=2, prop_gap_tokens=False), {}, {}),             # V10: gamma only in g~ + ego
    'B22_propgap_only': (dict(stage=2, relation_off=True, difference_off=True), {}, {}),   # visual gap off
    # v7.5 matrix (docs/collaboration/design/v7_5_decision_fable.md §4 + §6); S2 = C0 (v7.5 defaults), S1 = C-S1
    'C_B': (dict(stage=2, scaffold=True, scaffold_gp=False), {}, {}),        # scaffold on, keys without gp
    'C_I': (dict(stage=2, scaffold=True, scaffold_gp=True, scaffold_drop_ramp=(0.03, 0.12)), {}, {}),   # transfer test
    'C_H': (dict(stage=2, goal_unbiased=True), {}, {}),                      # H': goal group always visible
    'C_vel': (dict(stage=2, vel_dropout=0.0), {}, {}),                       # explicit x100 velocity on
    'C_veldrop': (dict(stage=2, vel_dropout=0.5), {}, {}),                   # explicit velocity, dropout 0.5
    'C_nec': (dict(stage=2, nec_detach_gap=True), dict(necessity_weight=0.1), {}),   # nec-safe loss
    'B23_goal_only': (dict(stage=2, goal_unbiased=True, window_off=True), {}, {}),   # program vs goal (Chain)
    # v7.6 (docs/collaboration/design/v7_6_decision_fable.md). Since v7.7 the defaults are soft top-k + L_rec, so every
    # v7.6 config pins the old gate explicitly: HC = hard-concrete gate, no reconstructor, no rec loss.
    'S2_v75': (dict(stage=2, goal_unbiased=False, eq_enable=False, **HC), dict(keep_budget=None, **NOREC), {}),   # = C0
    'E_geo': (dict(stage=2, **HC), dict(keep_budget=None, **NOREC), {}),                 # C0 + H' + L_eq (no budget)
    'E_geo_noH': (dict(stage=2, goal_unbiased=False, **HC), dict(keep_budget=None, **NOREC), {}),
    'E_comp_A': (dict(stage=2, **HC), dict(use_floor=0.05, budget_ramp=(0.1, 0.3), budget_mode='dual', **NOREC), {}),
    'E_comp_B': (dict(stage=2, hard_window=True, **HC),
                 dict(use_floor=0.05, budget_ramp=(0.1, 0.3), budget_mode='dual', **NOREC), {}),
    'B24_fixed_price': (dict(stage=2, **HC), dict(keep_budget=None, **NOREC), {}),       # v7.5 lambda* price
    'B25_dual_budget': (dict(stage=2, **HC), dict(budget_mode='dual', **NOREC), {}),     # v7.6 Lagrangian budget
    # v7.6 round 3 (§7)
    'E_geo_noise': (dict(stage=2, gap_noise_p=0.5, **HC), dict(keep_budget=None, **NOREC), {}),   # G-a'
    'S2_nc': (dict(stage=2, **HC), dict(keep_budget=None, **NOREC), {}),                 # r4 §8.4: SOTA line = E_geo config
    'S2_nc_noise': (dict(stage=2, gap_noise_p=0.5, **HC), dict(keep_budget=None, **NOREC), {}),   # S2_nc if G-a' passes
    # v7.7 (Fable round 4, §8.3): S2 / S1 = soft top-k (rho* 0.4) + prompt self-reconstruction L_rec + H' + L_eq
    'E_comp_C': (dict(stage=2), dict(use_floor=0.05, budget_ramp=(0.1, 0.3)), {}),        # smoke schedule, to 6 epochs
    'E_comp_C_hw': (dict(stage=2, hard_window=True), dict(use_floor=0.05, budget_ramp=(0.1, 0.3)), {}),   # G-hw
    'E_comp_C_rec02': (dict(stage=2), dict(use_floor=0.05, budget_ramp=(0.1, 0.3), rec_weight=0.2), {}),   # G-b' (2) miss
    'E_comp_C_ent': (dict(stage=2), dict(use_floor=0.05, budget_ramp=(0.1, 0.3), q_entropy_beta=0.05), {}),   # G-hw fallback
    'S2_budget03': (dict(stage=2, gate_topk_rho=0.3), dict(keep_budget=0.3), {}),
    'S2_budget05': (dict(stage=2, gate_topk_rho=0.5), dict(keep_budget=0.5), {}),
    'B26_rec_off': (dict(stage=2, rec_enable=False), dict(rec_weight=0.0), {}),          # soft top-k without L_rec
    # v8 EKP (design/v8_insight_fable.md; experiments/V8_PLAN.md): effect keys + effect function g + progress j.
    # Ablation (a) "keys = all chunks" = S2_nc; (b) = S8_noprog; (c) history-trusting progress = eval flag --v8-history.
    'S8': (dict(V8_ENC), dict(V8_TRAIN), dict(mode='effect')),
    'S8_path': (dict(V8_ENC, v8_inbound=True), dict(V8_TRAIN), dict(mode='effect')),   # §J arm: inbound path stats
    'S8_noprog': (dict(V8_ENC, v8_window_tau=1e6), dict(V8_TRAIN, effect_weight=0.0), dict(mode='effect')),
    # v8.2 (design/v8_insight_fable.md §M): ONE learned effect function compiles the prompt's candidate changes into keys
    # (a key = a change that persists) and tracks progress; targets from the object-state sidecar (--world-sidecar).
    # S82_rule = the rule-compiled S8 row; S82_nopersist = compile by the change head only (persistence ablation).
    'S82': (dict(V8_ENC, v82=True), dict(V8_TRAIN), dict(mode='world')),
    'S82_nopersist': (dict(V8_ENC, v82=True, v82_compile='change_only'), dict(V8_TRAIN), dict(mode='world')),
    # §K.4 v8.1: pose-anchored keys + arc-length key chunks (tempo/pause invariant by construction)
    'S8_arc': (dict(V8_ENC), dict(V8_TRAIN), dict(mode='effect', effect=dict(anchor='arc'))),
    'S8_path_arc': (dict(V8_ENC, v8_inbound=True), dict(V8_TRAIN), dict(mode='effect', effect=dict(anchor='arc'))),
    'S2_noise': (dict(stage=2, gap_noise_p=0.5), {}, {}),
    'S2_hw': (dict(stage=2, hard_window=True), {}, {}),
    'S2_noise_hw': (dict(stage=2, gap_noise_p=0.5, hard_window=True), {}, {}),
}


def apply_checkpoint_policy(cfg):
    """Validation and rollouts are disabled, so the official top-k monitor (unseen_test_mean_score) is never
    produced and BPP's TrainPolicyWorkspace leaves `checkpoint_every` unassigned (UnboundLocalError at the first
    epoch end). Monitor train_loss: BPP then sets checkpoint_every = 1 and builds no top-k manager, so only
    checkpoints/latest.ckpt (the reported final EMA) is written. No effect on training."""
    cfg.checkpoint.topk.monitor_key = 'train_loss'
    cfg.checkpoint.topk.mode = 'min'
    cfg.checkpoint.topk.k = 1


def prepare(args):
    _paths_for_import(REPO)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_bpp_formal import selection_from_snapshot

    if args.variant not in VARIANTS:
        raise ValueError(f'unknown variant {args.variant}; choose from {sorted(VARIANTS)}')
    if args.out.exists():
        raise ValueError('Require a new run directory')
    enc_over, train_over, plan_over = VARIANTS[args.variant]
    selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    with open_dict(cfg):
        cfg._target_ = KSP7_WORKSPACE
        cfg.exp_name = args.out.name
        cfg.logging.mode = 'disabled'
        cfg.logging.name = args.out.name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.training.val_every = -1                      # native val batches carry BPP-format prompts
        if args.epochs:
            cfg.training.num_epochs = args.epochs
        if args.smoke_steps:
            cfg.training.max_train_steps = args.smoke_steps
        cfg.training.seed = args.seed
        if args.lr is not None:
            cfg.optimizer.lr = args.lr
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

        cfg.model._target_ = KSP7_POLICY
        cfg.model.obs_encoder._target_ = KSP7_ENCODER
        ksp7 = dict(enc_over)
        ksp7['cfg_version'] = 'v7.7'          # without it a run is rebuilt with the pre-v7.7 gate (LEGACY_PRE_V77)
        if args.fixed_keep_fraction is not None:
            ksp7['fixed_keep_fraction'] = args.fixed_keep_fraction
        cfg.model.obs_encoder.ksp7 = ksp7
        train = dict(train_over)
        train['cfg_version'] = 'v7.7'
        train.update(lambda_star=args.lambda_star, log_every=10 if (args.smoke_steps or args.stop_after_epoch) else 50)
        if args.hard_negatives is not None:
            hn = json.loads(Path(args.hard_negatives).read_text())
            train['hard_negatives'] = {k: list(v) for k, v in hn['neighbours'].items()}
        elif float(train.get('hard_frac', 0.7)) > 0 and train.get('use_cf', True) and not args.allow_random_negatives:
            raise ValueError('v7.3 needs --hard-negatives (tools/ksp7/hard_negatives.py); '
                             'pass --allow-random-negatives only for plumbing tests (review L3)')
        if args.smoke_steps:
            train['total_train_steps'] = int(args.smoke_steps) * int(cfg.training.num_epochs)
        cfg.model.ksp7_train = train
        plan = dict(plan_over)
        if plan.get('mode') == 'world':
            if args.world_sidecar is None or not (Path(args.world_sidecar) / 'index.json').exists():
                raise ValueError('v8.2 (plan mode world) needs --world-sidecar DIR (tools/ksp7/gen_k8_world_sidecar.py)')
            plan['world_sidecar'] = str(Path(args.world_sidecar).resolve())
            if args.arc_window_m is None:
                raise ValueError('v8.2 needs --arc-window-m (the suite\'s frozen chunk window, k8_world_stats.py '
                                 'arc_window_m; §M.11)')
            if not 0.0 < float(args.arc_window_m) <= 2.0:
                raise ValueError('--arc-window-m must be a positive path length in m (k8_world_stats arc_window_m)')
            plan['world'] = dict(plan.get('world') or {}, arc_half_m=float(args.arc_window_m) / 2.0)
            if not args.no_warp and float(args.p_warp) > 0:
                raise ValueError('v8.2 variants must be trained with --no-warp')
        if plan.get('mode') == 'effect' and not args.no_warp and float(args.p_warp) > 0:
            # v8 claim: invariance to tempo/pauses WITHOUT training on them -> no prompt time-warp augmentation
            raise ValueError('v8 (effect plan) variants must be trained with --no-warp')
        cfg.ksp_data = dict(warp=dict(p_warp=0.0 if args.no_warp else args.p_warp), plan=plan)
        cfg.training_state = dict(from_state=None, stop_after_epoch=args.stop_after_epoch, save_every=1,
            save_final=True, keep_last=1, storage_budget=dict(root=str(args.out.parent.parent),
                total_bytes=400_000_000_000, reserve_bytes=16_000_000_000),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True, default=str).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          official_config_tree_sha256=official.provenance['config_tree_sha256'],
                          ksp_variant=args.variant))

    frozen = REPO / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'tests')
    for sub in ('tsbpp', 'ksp', 'ksp7'):
        shutil.copytree(REPO / 'implementation' / sub, frozen / 'implementation' / sub, ignore=ignore)
    from tools._snapshot import copy_shared_tools
    copy_shared_tools(REPO, frozen)
    shutil.copytree(REPO / 'tools/ksp', frozen / 'tools/ksp', ignore=ignore)
    shutil.copytree(REPO / 'tools/ksp7', frozen / 'tools/ksp7', ignore=ignore)
    receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')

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
        status='prepared_not_started', created_utc=utc(), variant=args.variant, suite=args.suite, family='ksp7',
        world_size=args.world_size, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv, epochs=int(cfg.training.num_epochs),
        lr=float(cfg.optimizer.lr), seed=args.seed, lambda_star=args.lambda_star, p_warp=0.0 if args.no_warp else args.p_warp,
        encoder=ksp7, train=train, plan=plan, task_count=len(selected['task_uids']),
        notes=['From scratch (CLIP-init ViTs as BPP), R1 low-data protocol, official epochs/optimizer/seed',
               'Reported model: final-epoch EMA latest.ckpt; validation disabled (BPP-format val prompts)']))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                          variant=args.variant, epochs=int(cfg.training.num_epochs)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--variant', default='S2')
    parser.add_argument('--suite', choices=('combination', 'chain'))
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/data/guanchenhao/ts_bpp/data/canonical'))
    parser.add_argument('--world-size', type=int, default=6)
    parser.add_argument('--epochs', type=int, help='override the official epochs (smoke only)')
    parser.add_argument('--lr', type=float, help='override the official base LR (default: official, as R1)')
    parser.add_argument('--seed', type=int, default=0, help='official BPP training seed is 0 (as R1)')
    parser.add_argument('--lambda-star', type=float, default=3e-4)
    parser.add_argument('--p-warp', type=float, default=0.5)
    parser.add_argument('--no-warp', action='store_true')
    parser.add_argument('--world-sidecar', type=Path, help='v8.2: object-state sidecar dir (gen_k8_world_sidecar.py)')
    parser.add_argument('--arc-window-m', type=float, help='v8.2: full path window of a key chunk (k8_world_stats arc_window_m)')
    parser.add_argument('--fixed-keep-fraction', type=float)
    parser.add_argument('--smoke-steps', type=int, help='cap optimizer steps per epoch (COMPRESSED schedule; plumbing only)')
    parser.add_argument('--stop-after-epoch', type=int,
                        help='v7.3 smoke: REAL schedule, stop (and save) after this epoch (Combination ws6: 2 epochs ~ 2950 steps)')
    parser.add_argument('--allow-random-negatives', action='store_true', help='plumbing tests only')
    parser.add_argument('--hard-negatives', type=Path,
                        help='JSON from tools/ksp7/hard_negatives.py (same-scene, other-goal tasks per training task)')
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if not all((args.bpp_root, args.plan, args.sidecar, args.suite)):
            parser.error('Preparation requires --bpp-root --plan --sidecar --suite')
        prepare(args)
