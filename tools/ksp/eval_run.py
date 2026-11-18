#!/usr/bin/env python3
"""Evaluate an author BPP checkpoint, a KSP final-EMA checkpoint or a KSP v7.2 (ksp7) checkpoint on LIBERO-Gen
tasks with prompt transforms, keep-mask pruning, recovery perturbations, wrong-task prompts, attention logging,
KSP7 trace logging (belief / prior / window per call) and the KSP7 key-swap probe.

Paired design: trial key = (task_uid, init_index, prompt_episode_uid). Init i uses benchmark init state
init_states[i] (native unseen-task runner) and native prompt slot (i % prompt_slots) % n_prompts
(the native runner's prompt for env index i with n_envs = prompt_slots = 10). Transforms are seeded per
(seed, task_uid, prompt episode uid); perturbations per (seed, task_uid, init_index, kind), so the same
init/prompt pair receives the same transform/perturbation in every condition.

Outputs (under --out, which must not exist):
    run.json                      configuration, provenance, identity-prompt verification, status
    trials/<task>/init_XXX.json   per-trial record (success, steps, transform, perturbation, events, ...)
    trials/<task>/init_XXX.npz    per-step simulator log (+ attention per policy call, first action chunk,
                                  key belief b / prior-free readout q0 per policy call for belief models,
                                  ksp7_* trace arrays per policy call and key_swap_first_action for ksp7)
    summary.json                  success rates with stratified bootstrap 95% CIs
Never run on import. Server only (torch, robosuite, LIBERO, BPP checkout).
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "implementation", ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from ksp.eval import analysis as an  # noqa: E402
from ksp.eval import oracle_events as oe  # noqa: E402
from ksp.eval import prompt_transforms as pt  # noqa: E402
from ksp.eval import stats as st  # noqa: E402
from ksp.eval.perturbations import PERTURBATIONS, DEFAULT_PARAMS  # noqa: E402


def utc():
    return datetime.now(timezone.utc).isoformat()


def parse_kv(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected key=value, got {item}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def read_records(paths, split):
    """Held-out: the strict reader of tools/evaluation/evaluate_author_bpp.py. Train: verified converter manifests with
    numeric demo ordering (SHA checked when --verify-train-sha)."""
    if split == "test":
        from tools.evaluation.evaluate_author_bpp import read_test_records
        return read_test_records([Path(p) for p in paths])
    records, receipts = [], []
    for path in paths:
        rec = json.loads(Path(path).read_text())
        if rec.get("status") != "success" or not rec.get("verified") or not rec.get("canonical_published"):
            raise ValueError(f"unverified manifest {path}")
        rec["episodes"] = sorted(rec["episodes"], key=lambda e: int(e["demo_key"][5:]))
        records.append(rec)
        receipts.append(dict(manifest=str(path), task_uid=rec["task_uid"]))
    parents = {Path(r.get("canonical_path") or r["canonical"]["path"]).parent.parent for r in records}
    if len(parents) != 1:
        raise ValueError("one invocation must use one suite's demonstration_data root")
    return records, receipts, parents.pop()


def canonical_path(rec):
    return str(rec.get("canonical_path") or rec["canonical"]["path"])


def bddl_for(bpp_root: Path, hdf5: str) -> Path:
    h = Path(hdf5)
    return bpp_root / "behavior_prompting/train_network/env/libero/bddl_files" / h.parent.name / h.name.replace("_demo.hdf5", ".bddl")


BELIEF_MODES = ("filter", "off", "history")
POLICY_KINDS = ("bpp", "ksp", "ksp7", "ksp9", "ksp10")   # ksp10 = a KSP9ObsEncoder subclass: every ksp9 path + ksp10 trace
POLICY_KINDS += ("ksp11",)   # ksp11 = a KSP10ObsEncoder subclass: every ksp10 path + the ksp11_kf prompt block + ksp11 trace


def ksp7_argument_errors(args):
    """Flags that do not apply to --policy-kind ksp7 (or --key-swap without it); None when consistent."""
    kind = getattr(args, "policy_kind", None)
    if kind != "ksp9" and (getattr(args, "ksp9_no_ema", False) or getattr(args, "ksp9_allow_missing_masks", False)):
        return "--ksp9-* flags need --policy-kind ksp9"
    if kind == "ksp9":
        if getattr(args, "batching", "auto") == "native":
            return "ksp9 prompts carry per-prompt robot masks: use --batching by-prompt (default)"
        if getattr(args, "keep_application", "auto") == "override":
            return "keep-mask overrides are not applicable to ksp9 (use --keep-application delete)"
        if getattr(args, "window_source", None) or getattr(args, "ksp7_legacy_v75", False) or getattr(args, "key_swap", False):
            return "--window-source/--ksp7-legacy-v75/--key-swap are ksp7 flags"
        if getattr(args, "belief_mode", None) or getattr(args, "belief_param", None):
            return "--belief-mode/--belief-param are KSP v5 flags"
        return None
    if kind != "ksp7":
        if getattr(args, "window_source", None) or getattr(args, "ksp7_legacy_v75", False):
            return "--window-source/--ksp7-legacy-v75 need --policy-kind ksp7"
        return "--key-swap needs --policy-kind ksp7" if getattr(args, "key_swap", False) else None
    if getattr(args, "keep_application", "auto") == "override":
        return "keep-mask overrides are not applicable to ksp7 (no set_keep_override; use --keep-application delete)"
    if getattr(args, "keep_method", None) == "bpp_attention":
        return "bpp_attention keep is not applicable to ksp7 (BPP cross-attention scores)"
    if getattr(args, "log_attention", False):
        return "--log-attention is not applicable to ksp7 (the prompt is never attended; the ksp7 trace is always logged)"
    if getattr(args, "overlength", None) is not None or getattr(args, "max_prompt_chunks", None):
        return "--overlength/--max-prompt-chunks do not apply to ksp7 (no 50-chunk limit; ranks clamp at 50, n is recorded)"
    if getattr(args, "belief_mode", None) or getattr(args, "belief_param", None):
        return "--belief-mode/--belief-param are KSP v5 flags (ksp7's filter is fixed by the checkpoint)"
    if getattr(args, "batching", "auto") == "native":
        return "ksp7 prompts are single-prompt: use --batching by-prompt (default)"
    if getattr(args, "key_swap", False) and getattr(args, "wrong_task_prompt", False):
        return "--key-swap and --wrong-task-prompt are exclusive"
    return None


def belief_label(mode, params) -> str:
    """'belief-<mode|ckpt>[,k=v...]' for explicitly requested inference-time belief settings ('' if none)."""
    if mode is None and not params:
        return ""
    extra = "".join(f",{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in sorted((params or {}).items()))
    return f"belief-{mode or 'ckpt'}{extra}"


def condition_label(args):
    parts = []
    if args.keep_method:
        parts.append(f"keep-{args.keep_method}-{args.keep_fraction:g}")
    elif args.prompt_transform != "identity":
        parts.append(args.prompt_transform)
    if getattr(args, "overlength", None) == "resample":
        parts.append("resample")
    if args.wrong_task_prompt:
        parts.append("wrongtask")
    if getattr(args, "key_swap", False):
        parts.append("keyswap")
    if args.perturbation != "none":
        parts.append(args.perturbation)
    bl = belief_label(getattr(args, "belief_mode", None), parse_kv(getattr(args, "belief_param", None)))
    if getattr(args, "window_source", None):
        parts.append(f"win_{args.window_source}")
    if getattr(args, "v8_history", False):
        parts.append("v8hist")
    if getattr(args, "v8_window_tau", None) is not None:
        parts.append(f"wtau{args.v8_window_tau:g}")
    if getattr(args, "v8_oracle_progress", False):
        parts.append("oraclej")
    if getattr(args, "v8_window_shift", 0.0):
        parts.append(f"wshift{args.v8_window_shift:+g}")
    if getattr(args, "prompt_pool", "native") == "natural_mess":
        parts.append("natmess")
    label = "+".join(parts) or "clean"
    return f"{label}+{bl}" if bl else label


def load_prompt_assignment(path):
    """--prompt-assignment JSON {task_uid: {init_index: prompt_episode_uid}} (Phase 1d D2b; keys of the inner dict are
    strings or ints). None when no file is given (the native slot rule is used, unchanged)."""
    if path is None:
        return None
    raw = json.loads(Path(path).read_text())
    return {str(t): {int(k): str(v) for k, v in m.items()} for t, m in raw.items()}


def assigned_prompt_index(assignment, task_uid, init_index, uid_to_index):
    """Prompt index of (task_uid, init_index) under an explicit assignment; KeyError names what is missing."""
    if task_uid not in assignment:
        raise KeyError(f"--prompt-assignment has no entry for task {task_uid}")
    m = assignment[task_uid]
    if int(init_index) not in m:
        raise KeyError(f"--prompt-assignment has no prompt for {task_uid} init {init_index}")
    uid = m[int(init_index)]
    if uid not in uid_to_index:
        raise KeyError(f"--prompt-assignment prompt {uid} is not in the prompt pool of {task_uid} (check --prompt-roles)")
    return uid_to_index[uid]


def apply_belief_settings(policy, mode, params) -> dict:
    """policy.obs_encoder.set_belief_filter(mode, **params) once after loading (only when a belief flag was
    given); returns the effective settings recorded in run.json and every trial (None-safe for BPP)."""
    enc = getattr(policy, "obs_encoder", None)
    requested = dict(mode=mode, params=dict(params or {}))
    if mode is not None or params:
        fn = getattr(enc, "set_belief_filter", None)
        if not callable(fn):
            raise ValueError("--belief-mode/--belief-param given but the policy encoder has no set_belief_filter "
                             "(not a KSP v5 KeyStatePromptObsEncoder)")
        cfg = getattr(enc, "ksp_cfg", None)
        if isinstance(cfg, dict) and not cfg.get("use_belief", False):
            raise ValueError("--belief-mode/--belief-param given but the checkpoint was trained without use_belief "
                             "(no belief weights w_l; the filter would never run). Use a K1/K1_hist/M1_belief checkpoint.")
        fn(mode, **dict(params or {}))
    cfg = getattr(enc, "ksp_cfg", None)
    eff = dict(requested=requested, use_belief=bool(isinstance(cfg, dict) and cfg.get("use_belief", False)))
    if eff["use_belief"]:
        try:
            from ksp.model.key_belief import DEFAULT_FILTER
            merged = dict(DEFAULT_FILTER)
        except Exception:  # pragma: no cover
            merged = {}
        merged.update(cfg.get("belief_filter") or {})
        eff.update(eval_mode=cfg.get("belief_eval_mode"), filter=merged,
                   history_kappa_zero=cfg.get("belief_eval_mode") == "history")
    return eff


WORLD_IMAGE_OVERRIDES = ("invisible", "masked_plate")


def apply_world_image_override(encoder, view):
    """--ksp9-world-image (EXEC-FIX, runbook Phase 1e Phase 2 item 3): evaluate a ksp9 / ksp10 / ksp11 checkpoint with
    another world view than the one it was trained with. The view is read from the encoder's ksp9_cfg['world_image'] at
    run time (prompt side: agentview_plate_256 for masked_plate, as for a plate-trained checkpoint; current side: the
    online per-env plate with --ksp9-plate-dilate-px). view None -> no change. -> (checkpoint view, effective view)."""
    before = encoder.ksp9_cfg.get("world_image", "masked")
    if view is None:
        return before, before
    if view not in WORLD_IMAGE_OVERRIDES:
        raise ValueError(f"--ksp9-world-image must be one of {WORLD_IMAGE_OVERRIDES}, got {view!r}")
    encoder.ksp9_cfg["world_image"] = view
    return before, view


def argument_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-kind", choices=POLICY_KINDS, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", help="verified before loading when given (required for --policy-kind bpp)")
    ap.add_argument("--state-key", default="auto", help="state_dicts key; auto = ema_model (ksp, if present) else model")
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, nargs="+", required=True, help="converter manifests, one per task, one suite")
    ap.add_argument("--split", choices=("test", "train"), default="test")
    ap.add_argument("--prompt-roles", nargs="+", help="episode roles used as prompts (default: test / train)")
    ap.add_argument("--task-filter", nargs="*", help="only tasks whose canonical stem contains one of these")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--n-inits", type=int, default=20)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--prompt-slots", type=int, default=10, help="native prompt slot count (native n_envs)")
    ap.add_argument("--prompt-assignment", type=Path,
                    help="JSON {task_uid: {init_index: prompt_episode_uid}}: the prompt of every (task, init) "
                         "(Phase 1d D2b nearest / farthest); default: the native slot rule")
    ap.add_argument("--prompt-pool", choices=("native", "natural_mess"), default="native",
                    help="natural_mess (§K.1): only held-out prompt demos with REAL redundancy (rejected / merged "
                         "contacts or >= 2 s natural dwell, ksp.eval.natural_mess); init i uses messy demo "
                         "(i %% prompt_slots) %% n_messy; tasks without a messy demo are skipped and recorded")
    ap.add_argument("--prompt-time-protocol", choices=["r0_native", "r1_post_action"], default=None,
                    help="time domain of the prompt (obs/action pairing). Default: r1_post_action for ksp7 (its "
                         "training domain), r0_native otherwise. Evaluate BPP R1 with BOTH and report both.")
    ap.add_argument("--seed", type=int, default=2, help="global seed (R0 reference used 2)")
    ap.add_argument("--max-steps", type=int, help="override checkpoint horizon (smoke tests only)")
    ap.add_argument("--batching", choices=("auto", "native", "by-prompt"), default="auto")
    ap.add_argument("--prompt-transform", default="identity", choices=pt.TRANSFORM_NAMES)
    ap.add_argument("--transform-param", action="append", default=[], help="key=value (JSON value)")
    ap.add_argument("--keep-method", choices=pt.KEEP_METHODS)
    ap.add_argument("--keep-fraction", type=float)
    ap.add_argument("--keep-application", choices=("auto", "delete", "override"), default="auto")
    ap.add_argument("--keep-scores", type=Path, help="JSON {episode_uid: [per-chunk score]} for bpp_attention")
    ap.add_argument("--prompt-oracle", type=Path, help="JSON from tools/ksp/eval_oracle_prompts.py")
    ap.add_argument("--perturbation", choices=("none",) + PERTURBATIONS, default="none")
    ap.add_argument("--perturbation-param", action="append", default=[], help="key=value (JSON value)")
    ap.add_argument("--log-attention", action="store_true")
    ap.add_argument("--attention-layer", type=int, default=-1)
    ap.add_argument("--wrong-task-prompt", action="store_true",
                    help="prompt each task with the next task (by sorted task_uid) of --wrong-task-pool")
    ap.add_argument("--wrong-task-pool", type=Path, nargs="+",
                    help="manifests defining the wrong-task derangement (default --manifest); pass the full suite "
                         "when sharding tasks over processes so the mapping does not depend on the shard")
    ap.add_argument("--overlength", choices=pt.OVERLENGTH_MODES,
                    help="prompt longer than the policy's max chunks: skip (default; not_applicable), truncate, "
                         "resample (uniform subsample to exactly the max = fair tempo baseline), error. "
                         "Not applicable to ksp7 (no chunk limit; ranks clamp at 50, n is recorded)")
    ap.add_argument("--key-swap", action="store_true",
                    help="ksp7 only: at the first policy call also predict with a prompt of a DIFFERENT task (the "
                         "--wrong-task-pool derangement, same transform) from the same observation and noise; "
                         "record the change of the first action chunk (the true-prompt rollout is unchanged)")
    ap.add_argument("--belief-mode", choices=BELIEF_MODES,
                    help="KSP v5 inference belief: filter | off (state-only, w=0) | history (kappa=0); "
                         "default: keep the checkpoint's setting")
    ap.add_argument("--belief-param", action="append", default=[],
                    help="key=value (JSON value) for set_belief_filter: p_stay, p_1, p_2, eps, kappa, q_floor, clip")
    ap.add_argument("--max-prompt-chunks", type=int)
    ap.add_argument("--label", help="condition label stored in every trial (default derived from options)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--window-source", choices=("prior", "filter"),
                    help="ksp7 only: test-time window (default: the checkpoint's eval_window; v7.7 'prior', earlier 'filter')")
    ap.add_argument("--v8-history", action="store_true",
                    help="v8 checkpoints: history-trusting progress (running max of j; the PACE-like ablation)")
    ap.add_argument("--v8-window-tau", type=float, default=None,
                    help="v8 diagnosis: override the read-window temperature v8_window_tau at test time (training 0.5; "
                         "1e6 = uniform over all keys, i.e. no progress gating)")
    ap.add_argument("--v8-oracle-progress", action="store_true",
                    help="v8 diagnosis D5: read window from the simulator's true stage progress (not the model's j)")
    ap.add_argument("--v8-window-shift", type=float, default=0.0,
                    help="v8 diagnosis D6: window on j + shift (e.g. +1 / -1)")
    ap.add_argument("--ksp7-legacy-v75", action="store_true",
                    help="ksp7 only: the checkpoint was trained with v7.5 code (C0, C0-full); rebuild with v7.5 defaults")
    ap.add_argument("--relocation", action="store_true",
                    help="v9 object-relocation condition (any policy kind): at reset every movable task object is "
                         "shifted --relocation-param distance_m (default 0.05 m) in a seeded collision-free direction; "
                         "--relocation-param mode=relational: only the grasp target and its landmark, by one shared "
                         "displacement (ksp11.relocation)")
    ap.add_argument("--relocation-param", action="append", default=[], help="key=value (JSON value)")
    ap.add_argument("--ksp9-mask-key", default="agentview_robot_mask",
                    help="ksp9: HDF5 obs key of the prompt robot masks (canonical_256)")
    ap.add_argument("--ksp9-world-key", default="agentview_world_256",
                    help="ksp9 v9.2 (world_image=invisible): HDF5 obs key of the robot-invisible prompt renders "
                         "(tools/data256/render256.py --robot-invisible); missing -> loud fallback to the masks")
    ap.add_argument("--static-dedup", choices=("pixel", "robot"), default=None,
                    help="§16.2.1 baseline: keep at most one chunk per static run of the (transformed) prompt")
    ap.add_argument("--static-dedup-thr", type=float, default=None)
    ap.add_argument("--ksp9-pt-source", choices=("geometric", "oracle"), default="geometric",
                    help="ksp9 §16.2.3: p_t from the geometric localiser or (VALIDATION ONLY) from the object-state "
                         "reference (needs --ksp9-object-sidecar)")
    ap.add_argument("--ksp9-pt-noise", type=float, default=0.0,
                    help="ksp9 §16.2.3: Gaussian noise (std, task-coordinate units) added to p_t, clipped to [0, K-1]")
    ap.add_argument("--ksp9-object-sidecar", default=None, help="object-state sidecar dir (gen_k8_world_sidecar.py)")
    ap.add_argument("--ksp11-knockout", choices=("none", "Z", "R", "both"), default="none",
                    help="ksp11 eval-only knockout (EXEC-FIX, Fable 90a2a23 item 4b): zero the Perceiver Z and / or the explicit "
                         "R slot vectors before the U-Net cond concat (KSP11ObsEncoder.read), nothing else; recorded in "
                         "run.json ksp11.knockout")
    ap.add_argument("--ksp9-plate-dilate-px", type=int, default=7, help="ksp9 world_image masked_plate: mask dilation")
    ap.add_argument("--ksp9-world-image", choices=WORLD_IMAGE_OVERRIDES, default=None,
                    help="ksp9 / ksp10 / ksp11: evaluate with this world view instead of the checkpoint's "
                         "ksp9_cfg['world_image'] (masked_plate = the non-privileged view: prompt key agentview_plate_256 "
                         "+ online per-env plate); recorded in run.json ksp9.world_image_override (default: no override)")
    ap.add_argument("--ksp9-eval-beta", type=float, default=None,
                    help="ksp9 diagnostic (§15.15): fix beta at evaluation (0 = attention bias off)")
    ap.add_argument("--ksp9-hsmm-from", default=None,
                    help="ksp9 diagnostic (§15.15): load the HSMM parameters (obs_encoder.ksp9_plateau.*) of this "
                         "(Stage 0) checkpoint; the world branch and everything else stay the evaluated checkpoint's")
    ap.add_argument("--ksp9-time-inference", action="store_true",
                    help="record the per-control-cycle policy forward time (CUDA-synchronised) -> "
                         "<out>/inference_times.json (k9_gate_b inference step-time criterion)")
    ap.add_argument("--ksp9-world-cache", default=None,
                    help="ksp9 v9.4: world-feature cache root (tools/ksp9/cache_world_features.py) for the PROMPT side; "
                         "the current frames stay online; needs a patch_space: proj model")
    ap.add_argument("--ksp9-mask-flip", choices=("none", "vertical", "both"), default="vertical",
                    help="ksp9: orientation of the online-rendered robot mask (set from tools/ksp9/checks/k9_p0_data_checks.py)")
    ap.add_argument("--ksp9-mask-size", type=int, default=256, help="ksp9: online mask render size (dataset resolution)")
    ap.add_argument("--image-root", help="FROM=TO: read prompt RGB (obs/<key><suffix>) and robot masks from the same "
                                          "relative HDF5 paths under TO (canonical_256) and build the runner on that file")
    ap.add_argument("--image-suffix", default="_256", help="RGB key suffix in the --image-root files")
    ap.add_argument("--ksp9-no-ema", action="store_true", help="ksp9 diagnosis: no test-time EMA of s_k")
    ap.add_argument("--ksp9-allow-missing-masks", action="store_true", help="ksp9 plumbing smoke only: unmasked world images")
    ap.add_argument("--ksp11-labels", type=Path, default=None,
                    help="ksp11 diagnostics: simulator label root (tools/ksp11/labels.py layout) of the PROMPT demos -> "
                         "the trial record's ksp11_kf.labels (obj_idx per event, object positions at the chunk frames) "
                         "and ksp11_obj_names; never a policy input")
    return ap


def main(argv=None, *, dispatch_tasks=None):
    ap = argument_parser()
    args = ap.parse_args(argv)
    # v10: the encoder is a KSP9ObsEncoder subclass -> every ksp9 branch / flag applies; the ksp10 engine adds its trace
    args.ksp10 = args.policy_kind == "ksp10"
    args.policy_kind_requested = args.policy_kind
    if args.ksp10:
        args.policy_kind = "ksp9"
    # v11: the encoder is a KSP10ObsEncoder subclass -> every ksp9 / ksp10 path applies (the ksp10 rules read its
    # ksp10_cfg); the ksp11 engine adds its trace and the prompt carries the ksp11_kf key-frame block
    args.ksp11 = args.policy_kind_requested == "ksp11"
    if args.ksp11:
        args.policy_kind = "ksp9"

    if args.relocation and parse_kv(args.relocation_param).get("mode", "independent") not in ("independent", "relational"):
        ap.error("--relocation-param mode must be independent (default) or relational")
    if args.ksp9_world_image is not None and args.policy_kind != "ksp9":
        ap.error("--ksp9-world-image needs --policy-kind ksp9 / ksp10 / ksp11")

    err = ksp7_argument_errors(args)
    if err:
        ap.error(err)
    if args.ksp11_knockout != "none" and not args.ksp11:
        ap.error("--ksp11-knockout needs --policy-kind ksp11")
    if args.ksp11_labels is not None and not args.ksp11:
        ap.error("--ksp11-labels needs --policy-kind ksp11")
    if args.ksp11_labels is not None and not args.ksp11_labels.is_dir():
        ap.error(f"--ksp11-labels {args.ksp11_labels} is not a directory")
    if args.overlength is None:
        args.overlength = "skip"
    if args.keep_method and args.keep_fraction is None:
        ap.error("--keep-method needs --keep-fraction")
    if args.keep_method and args.prompt_transform != "identity":
        ap.error("--keep-method replaces --prompt-transform (use identity)")
    if args.keep_method == "bpp_attention" and not args.keep_scores:
        ap.error("bpp_attention keep needs --keep-scores")
    if args.policy_kind == "bpp" and not args.checkpoint_sha256:
        ap.error("author BPP checkpoints must be pinned with --checkpoint-sha256")
    if args.n_envs < 1 or args.n_inits < 1 or args.prompt_slots < 1:
        ap.error("positive counts required")
    transform = "keep" if args.keep_method else args.prompt_transform
    tparams = parse_kv(args.transform_param)
    if args.keep_method:
        tparams.update(method=args.keep_method, fraction=args.keep_fraction)
    keep_application = args.keep_application
    if keep_application == "auto":
        keep_application = "override" if args.policy_kind == "ksp" else "delete"   # ksp7 / ksp9: delete (no override API)
    if transform == "keep":
        tparams["application"] = keep_application
    batching = args.batching
    if batching == "auto":
        batching = "by-prompt" if args.policy_kind in ("ksp", "ksp7", "ksp9") else "native"
    if transform == "keep" and keep_application == "override" and batching != "by-prompt":
        ap.error("keep override is per prompt; use --batching by-prompt")
    needs_oracle = transform in ("delete_transit", "delete_event", "swap_transit", "swap_keys") or \
        args.keep_method == "gripper_event"
    if needs_oracle and not args.prompt_oracle:
        ap.error(f"{transform}/{args.keep_method} needs --prompt-oracle")
    pparams = parse_kv(args.perturbation_param)
    bparams = parse_kv(args.belief_param)
    unknown = set(bparams) - {"p_stay", "p_1", "p_2", "eps", "kappa", "q_floor", "clip"}
    if unknown:
        ap.error(f"unknown --belief-param keys {sorted(unknown)}")
    if (args.belief_mode or bparams) and args.policy_kind != "ksp":
        ap.error("--belief-mode/--belief-param need --policy-kind ksp")
    label = args.label or condition_label(args)

    args.out.mkdir(parents=True, exist_ok=False)
    command = sys.argv if argv is None else [str(Path(__file__).resolve()), *argv]
    run = dict(status="starting", command=command, started_utc=utc(), label=label, policy_kind=args.policy_kind_requested,
               checkpoint=str(args.checkpoint), transform=transform, transform_params=tparams,
               keep_application=keep_application if transform == "keep" else None, batching=batching,
               perturbation=args.perturbation, perturbation_params={**DEFAULT_PARAMS.get(args.perturbation, {}), **pparams},
               wrong_task_prompt=args.wrong_task_prompt, n_inits=args.n_inits, n_envs=args.n_envs,
               prompt_slots=args.prompt_slots, seed=args.seed, log_attention=args.log_attention,
               overlength=None if args.policy_kind == "ksp7" else args.overlength, key_swap=bool(args.key_swap),
               belief=dict(requested=dict(mode=args.belief_mode, params=bparams)),
               relocation=dict(enabled=bool(args.relocation), params=parse_kv(args.relocation_param)),
               image_root=args.image_root, image_suffix=args.image_suffix if args.image_root else None,
               native_environment_seed=7, native_prompt_sampler_seed=0, tasks=[])
    run_path = args.out / "run.json"

    def save():
        run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")
    save()
    all_rows = []
    try:
        records, receipts, dataset_root = read_records(args.manifest, args.split)
        if args.task_filter:
            records = [r for r in records if any(f in Path(canonical_path(r)).stem for f in args.task_filter)]
        if not records:
            raise ValueError("no tasks selected")
        run["inputs"] = receipts
        pool = None
        if args.wrong_task_prompt or args.key_swap:
            pool, _, _ = read_records(args.wrong_task_pool or args.manifest, args.split)
            pool = sorted(pool, key=lambda r: r["task_uid"])
            if len(pool) < 2:
                raise ValueError("wrong-task / key-swap prompts need >= 2 tasks in the pool")
            mapping = {r["task_uid"]: pool[(k + 1) % len(pool)]["task_uid"] for k, r in enumerate(pool)}
            run["key_swap_mapping" if args.key_swap else "wrong_task_mapping"] = mapping
        if not args.allow_busy_gpu:
            from tools.checks.check_native_policy import idle_gpu
            run["gpu_before_import"] = idle_gpu(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ.update(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(args.gpu), PYOPENGL_PLATFORM="egl",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline")
        for p in (args.bpp_root, args.bpp_root / "deps/LIBERO"):
            if str(p) not in sys.path:
                sys.path.append(str(p))
        import yaml
        lib = args.bpp_root / "deps/LIBERO/libero/libero"
        native = args.bpp_root / "behavior_prompting/train_network/env/libero"
        config_dir = args.out / "libero_config"
        config_dir.mkdir()
        (config_dir / "config.yaml").write_text(yaml.safe_dump(dict(
            benchmark_root=str(lib), assets=str(lib / "assets"), bddl_files=str(native / "bddl_files"),
            init_states=str(native / "init_files"), datasets=str(dataset_root))))
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)

        import random
        import torch
        from omegaconf import OmegaConf
        from tools.evaluation.evaluate_author_bpp import sha256
        from behavior_prompting.train_network.utils.libero_util import discover_and_register_benchmarks
        from ksp.eval import libero_rollout as lr
        from ksp.eval import libero_state as ls

        torch.set_num_threads(4)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        if args.checkpoint_sha256:
            observed = sha256(args.checkpoint)
            if observed != args.checkpoint_sha256:
                raise ValueError("checkpoint SHA256 differs from --checkpoint-sha256")
            run["checkpoint_sha256"] = observed
        if args.ksp11:
            # v11: load_policy resolves --state-key auto to the EMA weights only for the kinds it knows (and may not be
            # edited); per-epoch ksp11 EMA checkpoints hold ONLY state_dicts['ema_model'] -> resolve it here
            from ksp11 import eval as _k11e
            peek = _k11e.peek_checkpoint(args.checkpoint)
            _k11e.check_target(peek["target"])
            args.state_key, why = _k11e.choose_state_key(args.state_key, peek["state_dicts"])
            run["ksp11_load"] = dict(state_key=args.state_key, reason=why, state_dicts=peek["state_dicts"],
                                     model_target=peek["target"])
            print(f"ksp11: loading state_dicts[{args.state_key!r}] ({why})", flush=True)
        policy, cfg, load_info = lr.load_policy(args.policy_kind_requested, args.checkpoint, args.bpp_root,
                                                state_key=args.state_key, ksp7_legacy_v75=bool(args.ksp7_legacy_v75))
        run["load"] = load_info
        if load_info["strict_loading"]["missing"] or load_info["strict_loading"]["unexpected"]:
            raise ValueError("strict loading reported missing/unexpected keys")
        policy.eval().to("cuda:0")
        if args.policy_kind == "ksp" and not lr.supports_keep_override(policy):
            raise ValueError("KSP policy encoder lacks set_keep_override (expected KeyStatePromptObsEncoder)")
        plan_cfg = None
        if args.policy_kind == "ksp7":
            if not lr.is_ksp7(policy):
                raise ValueError("--policy-kind ksp7 but the policy encoder is not a KSP7ObsEncoder")
            from ksp7 import eval_prompt as ep
            from ksp7.data import DEFAULT_PLAN as TRAIN_DEFAULT_PLAN
            if dict(TRAIN_DEFAULT_PLAN) != ep.DEFAULT_PLAN:
                raise ValueError(f"ksp7.eval_prompt.DEFAULT_PLAN {ep.DEFAULT_PLAN} != ksp7.data.DEFAULT_PLAN {TRAIN_DEFAULT_PLAN}")
            user_plan = OmegaConf.select(cfg, "ksp_data.plan", default=None)
            plan_cfg = ep.resolve_plan_config(OmegaConf.to_container(user_plan, resolve=True) if user_plan is not None else None)
            enc_cfg = dict(getattr(policy.obs_encoder, "cfg", None) or {})
            if args.window_source:
                policy.obs_encoder.eval_window = args.window_source          # round 7 M1: 'prior' | 'filter'
            if args.v8_history:
                if not enc_cfg.get("v8"):
                    raise ValueError("--v8-history needs a v8 checkpoint")
                policy.obs_encoder.v8_history = True                        # v8 E4(c): history-trusting progress
            if args.v8_oracle_progress or args.v8_window_shift:
                if not enc_cfg.get("v8"):
                    raise ValueError("--v8-oracle-progress / --v8-window-shift need a v8 checkpoint")
                policy.obs_encoder.v8_oracle = bool(args.v8_oracle_progress)
                policy.obs_encoder.v8_window_shift = float(args.v8_window_shift)
            if args.v8_window_tau is not None:
                if not enc_cfg.get("v8"):
                    raise ValueError("--v8-window-tau needs a v8 checkpoint")
                policy.obs_encoder.cfg["v8_window_tau"] = float(args.v8_window_tau)
            window_effective = args.window_source or enc_cfg.get("eval_window", "filter")
            run["ksp7"] = dict(plan_config=plan_cfg, stage=enc_cfg.get("stage"), max_rank=enc_cfg.get("max_rank"),
                               window_source=window_effective, legacy_v75=bool(args.ksp7_legacy_v75), v8=bool(enc_cfg.get("v8")),
                               v8_history=bool(args.v8_history), v8_window_tau_override=args.v8_window_tau,
                               v8_oracle_progress=bool(args.v8_oracle_progress), v8_window_shift=args.v8_window_shift,
                               transition=list(policy.transition()) if callable(getattr(policy, "transition", None)) else None)
        infer_times = []
        if args.ksp9_time_inference:
            # §15.15.5: per-control-cycle policy forward (CUDA-synchronised), any policy kind - same runner, same GPU
            # for the v9 and the BPP checkpoint; k9_gate_b compares the medians
            import torch as _torch_t
            _orig_predict = policy.predict_action

            def _timed_predict(obs, *a, **kw):
                if _torch_t.cuda.is_available():
                    _torch_t.cuda.synchronize()
                t_ = time.perf_counter()
                out = _orig_predict(obs, *a, **kw)
                if _torch_t.cuda.is_available():
                    _torch_t.cuda.synchronize()
                infer_times.append(time.perf_counter() - t_)
                return out
            policy.predict_action = _timed_predict
        if args.policy_kind == "ksp9":
            enc9 = policy.obs_encoder
            if not hasattr(enc9, "ksp9_cfg"):
                raise ValueError("--policy-kind ksp9 but the policy encoder is not a KSP9ObsEncoder")
            enc9.use_ema = not args.ksp9_no_ema
            enc9.ksp9_pt_source = args.ksp9_pt_source
            enc9.pt_noise_sigma = float(args.ksp9_pt_noise)
            enc9.pt_noise_seed = int(args.seed)
            enc9.plate_dilate_px = int(args.ksp9_plate_dilate_px)
            world_image_ckpt, _ = apply_world_image_override(enc9, args.ksp9_world_image)   # EXEC-FIX (Phase 2 item 3)
            obj_side = None
            if args.ksp9_pt_source == "oracle":
                if not args.ksp9_object_sidecar:
                    raise SystemExit("--ksp9-pt-source oracle needs --ksp9-object-sidecar")
                from ksp7.world import WorldSidecar
                obj_side = WorldSidecar(args.ksp9_object_sidecar)
            if args.ksp9_hsmm_from:
                # §15.15.4(b) diagnostic: the Stage 0 HSMM parameters in place of the checkpoint's (world branch,
                # content, PE, beta, diffusion head unchanged)
                import dill as _dill
                import torch as _torch
                pay = _torch.load(str(args.ksp9_hsmm_from), map_location="cpu", pickle_module=_dill, weights_only=False)
                sd = pay["state_dicts"].get("model", pay["state_dicts"].get("ema_model"))
                pre = "obs_encoder.ksp9_plateau."
                hs = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
                if not hs:
                    raise SystemExit(f"--ksp9-hsmm-from: no {pre}* parameters in {args.ksp9_hsmm_from}")
                enc9.ksp9_plateau.load_state_dict(hs, strict=True)
            if args.ksp9_eval_beta is not None:
                # §15.15.4(a) diagnostic: beta fixed at evaluation (0 = attention bias off)
                with __import__("torch").no_grad():
                    if float(args.ksp9_eval_beta) == 0.0:
                        enc9.ksp9_beta.frozen = True
                    else:
                        from ksp9.config import softplus_inverse
                        enc9.ksp9_beta.theta.fill_(softplus_inverse(float(args.ksp9_eval_beta)))
            enc9.allow_missing_masks = bool(args.ksp9_allow_missing_masks)
            run["ksp9"] = dict(cfg=dict(enc9.ksp9_cfg), degenerate=bool(enc9.degenerate), ema=enc9.use_ema,
                               mask_key=args.ksp9_mask_key, mask_flip=args.ksp9_mask_flip, mask_size=args.ksp9_mask_size,
                               world_key=args.ksp9_world_key, world_image=enc9.ksp9_cfg.get("world_image", "masked"),
                               world_image_checkpoint=world_image_ckpt, world_image_override=args.ksp9_world_image,
                               beta=enc9.ksp9_beta.value() if hasattr(enc9, "ksp9_beta") else None,
                               world_vit_hash=getattr(enc9, "world_vit_hash", None),
                               world_vit_source=getattr(enc9, "world_vit_source", None),
                               patch_space=enc9.ksp9_cfg.get("patch_space", "full"),
                               eval_beta=args.ksp9_eval_beta, hsmm_from=args.ksp9_hsmm_from,
                               pt_source=args.ksp9_pt_source, pt_noise=float(args.ksp9_pt_noise))
            if args.ksp10:
                if not hasattr(enc9, "ksp10_cfg"):
                    raise ValueError("--policy-kind ksp10 but the policy encoder is not a KSP10ObsEncoder")
                from ksp10 import config as _C10
                run["ksp10"] = dict(switches=_C10.switches(enc9.ksp10_cfg), world_branch=bool(enc9.world_branch),
                                    n_extra_query_tokens=int(enc9.n_extra_query))
            if args.ksp11:
                if not hasattr(enc9, "ksp11_cfg"):
                    raise ValueError("--policy-kind ksp11 but the policy encoder is not a KSP11ObsEncoder")
                from ksp10 import config as _C10
                from ksp11 import config as _C11
                from ksp11 import keyframes as _KF11
                sp11 = getattr(enc9, "ksp11_spatial", None)
                run["ksp11"] = dict(switches=_C11.switches(enc9.ksp11_cfg), ksp10_switches=_C10.switches(enc9.ksp10_cfg),
                                    world_branch=bool(enc9.world_branch), n_extra_query_tokens=int(enc9.n_extra_query),
                                    slow=bool(enc9.slow), wrist_key=getattr(enc9, "wrist_key", None),
                                    cond_layout=enc9.cond_layout() if callable(getattr(enc9, "cond_layout", None)) else None,
                                    n_kf_max=int(_KF11.N_KF_MAX), kf_grip_delta=float(enc9.ksp11_cfg["kf_grip_delta"]),
                                    spatial_backbone=None if sp11 is None else dict(
                                        name=getattr(sp11, "name", None), weights_file=getattr(sp11, "weights_file", None),
                                        weights_loaded=getattr(sp11, "weights_loaded", None)),
                                    # v11.1: the world-view key of the native event frames (at load; the prompt hook
                                    # re-derives it from the encoder's world_image per batch) and the label root
                                    world_view_key=ksp11_world_key(enc9.ksp9_cfg.get("world_image", "masked"),
                                                                   args.ksp9_world_key),
                                    labels_root=None if args.ksp11_labels is None else str(args.ksp11_labels),
                                    knockout=args.ksp11_knockout)
                enc9.ksp11_knockout = args.ksp11_knockout          # EXEC-FIX (Fable 90a2a23 item 4b)
            if args.ksp9_world_cache:
                # FABLE-REVIEW 18: prompt side (cache) and the robot's online rows must share the frozen ViT and the
                # patch space - refuse a cache whose signature differs from the model's
                from ksp9 import world_cache as WC
                man = Path(args.ksp9_world_cache) / "manifest.json"
                if not man.exists():
                    raise SystemExit(f"--ksp9-world-cache: no manifest under {args.ksp9_world_cache}")
                bad = WC.signature_mismatch(json.loads(man.read_text())["signature"], enc9.cache_signature())
                if bad:
                    raise SystemExit(f"--ksp9-world-cache signature differs from the model: {bad}")
                run["ksp9"]["world_cache"] = str(args.ksp9_world_cache)
        if transform == "keep" and keep_application == "override" and not lr.supports_keep_override(policy):
            raise ValueError("keep override requested but the encoder has no set_keep_override")
        args.belief_effective = apply_belief_settings(policy, args.belief_mode, bparams)
        run["belief"] = args.belief_effective
        shape_meta = cfg.shape_meta
        if int(shape_meta["prompt_chunk_n_actions"]) != pt.CHUNK or shape_meta.get("pad_end_prompt_actions") != "zeros" \
                or shape_meta.get("prompt_sample_mode") != "pair":
            raise ValueError("evaluator assumes pair prompts, 20-action chunks and zero end padding (BPP LIBERO)")
        horizon = int(args.max_steps if args.max_steps is not None else cfg.task.env_runner.max_steps)
        exec_h = int(cfg.task.env_runner.exec_action_horizon)
        # ksp7: no chunk limit (ordinal ranks clamp at max_rank; n and K are recorded per trial)
        task_pe = args.policy_kind == "ksp9" and policy.obs_encoder.ksp9_cfg["prompt_pe"] == "task"
        if args.ksp10:                                  # v10: BPP's 50 slots only with rope off + prompt_pe absolute
            from ksp10 import config as _C10
            task_pe = not _C10.uses_absolute_slots(policy.obs_encoder.ksp10_cfg)
        if args.ksp11:                                  # v11: the ksp10 rule on the encoder's ksp10 view (the L2 block)
            from ksp10 import config as _C10
            task_pe = not _C10.uses_absolute_slots(policy.obs_encoder.ksp10_cfg)
        max_chunks = None if (args.policy_kind == "ksp7" or task_pe) else (args.max_prompt_chunks or lr.max_prompt_chunks(policy))
        run.update(torch=torch.__version__, python=sys.version.split()[0], max_steps=horizon,
                   exec_action_horizon=exec_h, max_prompt_chunks=max_chunks, checkpoint_task=str(cfg.task.name))
        discover_and_register_benchmarks()
        oracle = oe.load_prompt_oracle(args.prompt_oracle) if args.prompt_oracle else {}
        keep_scores = json.loads(args.keep_scores.read_text()) if args.keep_scores else {}
        keep_scores = keep_scores.get("scores", keep_scores)
        roles = args.prompt_roles or (["test"] if args.split == "test" else ["train"])
        ptp = args.prompt_time_protocol or ("r1_post_action" if args.policy_kind in ("ksp7", "ksp9") else "r0_native")
        run.update(prompt_time_protocol=ptp)
        cache_dir = args.out / "forbidden-replay-cache"
        save()

        def rollout_task(record, args, label, run, save, all_rows):
            t0 = time.monotonic()
            hdf5 = canonical_path(record)
            stem = Path(hdf5).stem
            bddl = bddl_for(args.bpp_root, hdf5)
            stages = ls.load_execution_steps(bddl) or []
            source = lr.PromptSource(record, shape_meta, roles=roles, cache_dir=cache_dir,
                                              time_protocol=ptp)
            image_root = None
            if args.image_root:
                from ksp9.imagesrc import map_path, swap_rgb_source
                frm, to = args.image_root.split("=", 1)
                image_root = dict({"from": frm, "to": to})
                swap_rgb_source(source.view, [source.sampler], image_root, args.image_suffix)
                source.mask_path = map_path(source.hdf5_path, image_root)
            psource, alt_atoms, prompt_task = source, None, record["task_uid"]
            swap_source = None
            if args.key_swap:
                uids = [r["task_uid"] for r in pool]
                if record["task_uid"] not in uids:
                    raise ValueError("task missing from --wrong-task-pool")
                swap_source = lr.PromptSource(pool[(uids.index(record["task_uid"]) + 1) % len(pool)], shape_meta,
                                              roles=roles, cache_dir=cache_dir,
                                              time_protocol=ptp)
            if args.wrong_task_prompt:
                uids = [r["task_uid"] for r in pool]
                if record["task_uid"] not in uids:
                    raise ValueError("task missing from --wrong-task-pool")
                other = pool[(uids.index(record["task_uid"]) + 1) % len(pool)]
                psource = lr.PromptSource(other, shape_meta, roles=roles, cache_dir=cache_dir,
                                              time_protocol=ptp)
                if image_root is not None:
                    swap_rgb_source(psource.view, [psource.sampler], image_root, args.image_suffix)
                    psource.mask_path = map_path(psource.hdf5_path, image_root)
                alt_atoms = [list(a) for a in ls.goal_atoms_from_bddl(bddl_for(args.bpp_root, canonical_path(other)))]
                prompt_task = other["task_uid"]
            task_info = dict(task_uid=record["task_uid"], canonical=hdf5, stem=stem, bddl=str(bddl), stages=stages,
                             n_prompts=psource.n_prompts, prompt_task_uid=prompt_task, identity_verification={})
            pool_idx = None
            if args.prompt_pool == "natural_mess":
                from ksp.eval.natural_mess import natural_mess_pool
                nm = natural_mess_pool(psource)
                pool_idx = nm["indices"]
                task_info["natural_mess"] = dict(indices=pool_idx, episode_uids=[psource.episode_uid(i) for i in pool_idx],
                                                 records=nm["records"])
                if not pool_idx:
                    task_info["skipped"] = "no natural-mess prompt demo"
                    run["tasks"].append(task_info)
                    for src in {id(x): x for x in (source, psource, swap_source) if x is not None}.values():
                        src.close()
                    save()
                    return
            run["tasks"].append(task_info)
            task_dir = args.out / "trials" / stem
            task_dir.mkdir(parents=True)

            # ---------------- plan trials ----------------
            cp_cache, plans = {}, []
            assignment = load_prompt_assignment(getattr(args, "prompt_assignment", None))
            uid_to_index = ({psource.episode_uid(j): j for j in range(psource.n_prompts)}
                            if assignment is not None else None)
            if assignment is not None:
                task_info["prompt_assignment"] = str(args.prompt_assignment)
            for i in range(args.n_inits):
                pidx = psource.prompt_index_for_init(i, args.prompt_slots)
                if pool_idx is not None:
                    pidx = pool_idx[(i % args.prompt_slots) % len(pool_idx)]
                if assignment is not None:
                    pidx = assigned_prompt_index(assignment, record["task_uid"], i, uid_to_index)
                ep = psource.episode_uid(pidx)
                plan = dict(init_index=i, prompt_index=pidx, prompt_episode_uid=ep, status="ok", reason=None)
                if pidx not in cp_cache:
                    cp_cache[pidx] = build_prompt(psource, pidx, transform, tparams, args, oracle, keep_scores,
                                                  prompt_task)
                cp, err, partner = cp_cache[pidx]
                if pidx not in task_info["identity_verification"]:
                    task_info["identity_verification"][pidx] = psource.verify_identity(pidx)
                if err is not None:
                    plan.update(status="not_applicable", reason=err)
                elif max_chunks is not None and cp.n_chunks > max_chunks:
                    try:
                        cp_used, why = pt.handle_overlength(cp, max_chunks, args.overlength)
                    except pt.TransformNotApplicable as exc:
                        cp_used, why = None, f"not_applicable: {exc}"
                    if cp_used is None:
                        plan.update(status="not_applicable", reason=why)
                    else:
                        cp = cp_used
                plan["cp"], plan["partner"] = cp, partner
                plans.append(plan)
            bad = [v for v in task_info["identity_verification"].values() if max(v.values()) > 1e-6]
            if bad:
                raise ValueError(f"identity prompt differs from the native dataset prompt: {bad[0]}")

            # ---------------- batches ----------------
            ok = [p for p in plans if p["status"] == "ok"]
            if batching == "native":
                batches = [ok[k:k + args.n_envs] for k in range(0, len(ok), args.n_envs)]
            else:
                groups = {}
                for p in ok:
                    groups.setdefault(p["prompt_index"], []).append(p)
                batches = [g[k:k + args.n_envs] for g in groups.values() for k in range(0, len(g), args.n_envs)]
            n_envs = max([len(b) for b in batches], default=1)
            runner = None
            try:
                if batches:
                    build = lr.build_runner
                    if args.policy_kind == "ksp9" or args.relocation:
                        from ksp9 import eval as k9e
                        build = k9e.build_runner           # instrumented env + the relocation condition
                    runner = build(canonical_path=hdf5 if image_root is None else map_path(hdf5, image_root),
                                   shape_meta=shape_meta, out_dir=task_dir,
                                   n_inits=args.n_inits, n_envs=n_envs, max_steps=horizon,
                                   exec_action_horizon=exec_h, render_gpu_device_id=args.gpu,
                                   cache_dir=cache_dir)
                    if args.policy_kind == "ksp9":
                        if args.ksp10:
                            from ksp10 import eval as k10e
                            k9e_engine = k10e.make_engine
                        elif args.ksp11:                   # the ksp10 engine + res['ksp11'] (summarize_trace11)
                            from ksp11 import eval as k11e
                            k9e_engine = k11e.make_engine
                        else:
                            k9e_engine = k9e.make_engine
                        engine = k9e_engine(runner, policy, log_attention=args.log_attention,
                                                 attention_layer=args.attention_layer, mask_size=args.ksp9_mask_size,
                                                 mask_flip=args.ksp9_mask_flip)
                    else:
                        engine = lr.RolloutEngine(runner, policy, log_attention=args.log_attention,
                                                  attention_layer=args.attention_layer)
                for b_idx, batch in enumerate(batches):
                    swap_prompt = swap_n = None
                    if args.policy_kind == "ksp7":
                        p0 = batch[0]
                        prompt_np, _, info = build_ksp7_item(psource, p0["cp"], p0["prompt_index"], p0["partner"], plan_cfg)
                        prompt_batch = lr.ksp7_prompt_to_torch(prompt_np, policy.device)
                        for p in batch:
                            p["ksp7_prompt"] = info
                        if swap_source is not None:
                            swap = build_key_swap(swap_source, p0["init_index"], transform, tparams, args, oracle,
                                                  keep_scores, plan_cfg)
                            for p in batch:
                                p["key_swap"] = swap["record"]
                            if swap["prompt"] is not None:
                                swap_prompt = lr.ksp7_prompt_to_torch(swap["prompt"], policy.device)
                                swap_n = swap["record"]["n_chunks"]
                    elif batching == "by-prompt":
                        items = [psource.build_item(p["cp"], [p["prompt_index"]] + ([p["partner"]] if p["partner"] is not None else []))
                                 for p in batch]
                        prompt_batch = lr.collate_items(items[:1], policy.device)
                        if args.policy_kind == "ksp9":
                            import torch as _torch
                            p0 = batch[0]
                            srcs = [p0["prompt_index"]] + ([p0["partner"]] if p0["partner"] is not None else [])
                            pm = ksp9_prompt_masks(psource, p0["cp"], srcs, args.ksp9_mask_key)
                            policy.obs_encoder.prompt_mask = _torch.as_tensor(pm, device=policy.device)
                            policy.obs_encoder.oracle_prompt = None
                            if args.ksp9_pt_source == "oracle":
                                # §16.2.3 validation only: the prompt demo's object-state track at its chunk frames
                                uid0 = psource.episode_uid(p0["prompt_index"])
                                if uid0 in obj_side and not (np.asarray(p0["cp"].sources) != 0).any():
                                    policy.obs_encoder.oracle_prompt = dict(track=obj_side.track(uid0),
                                                                            frames=np.asarray(p0["cp"].frames))
                            policy.obs_encoder.prompt_world = None
                            if policy.obs_encoder.ksp9_cfg.get("world_image", "masked") in ("invisible", "masked_plate") and \
                                    args.ksp9_world_cache:
                                # §15.13.4: prompt-side world features from the cache (deterministic frames); the
                                # robot's current frames stay online
                                cw = ksp9_prompt_world_cached(psource, p0["cp"], srcs, args.ksp9_world_cache,
                                                              image_root, policy.device)
                                if cw is not None:
                                    policy.obs_encoder.prompt_world = cw
                            if policy.obs_encoder.ksp9_cfg.get("world_image", "masked") in ("invisible", "masked_plate") and \
                                    policy.obs_encoder.prompt_world is None:
                                wk = args.ksp9_world_key
                                if policy.obs_encoder.ksp9_cfg.get("world_image") == "masked_plate" and \
                                        wk == "agentview_world_256":
                                    wk = "agentview_plate_256"            # §16.1.2 non-privileged view
                                pw = ksp9_prompt_world(psource, p0["cp"], srcs, wk)
                                if pw is None:
                                    print(f"WARNING ksp9: world_image=invisible but {args.ksp9_world_key} is missing "
                                          f"in {getattr(psource, 'mask_path', psource.hdf5_path)}: prompt world images "
                                          f"fall back to mask + fill", flush=True)
                                else:
                                    policy.obs_encoder.prompt_world = policy.normalize_world(pw, prompt_side=True)
                            if args.ksp11:                 # v11: + the ksp11_kf key-frame block of the prompt demo
                                wv11 = ksp11_world_key(policy.obs_encoder.ksp9_cfg.get("world_image", "masked"),
                                                       args.ksp9_world_key)
                                prompt_batch, kf_info = ksp11_prompt_keyframes(policy, psource, p0, prompt_batch,
                                                                               shape_meta["prompt_chunk_n_actions"],
                                                                               world_key=wv11,
                                                                               labels=ksp11_label_store(args.ksp11_labels))
                                for p in batch:
                                    p["ksp11_kf"] = kf_info
                    else:
                        items = [psource.build_item(p["cp"], [p["prompt_index"]] + ([p["partner"]] if p["partner"] is not None else []))
                                 for p in batch]
                        items += [items[0]] * (n_envs - len(items))
                        prompt_batch = lr.collate_items(items, policy.device)
                    cfgs = [dict(stages=stages, alt_goal_atoms=alt_atoms,
                                 perturbation=None if args.perturbation == "none" else dict(
                                     kind=args.perturbation, params=pparams,
                                     seed=pt.transform_seed(args.seed, record["task_uid"], p["init_index"], args.perturbation)),
                                 relocation=None if not args.relocation else dict(
                                     parse_kv(args.relocation_param),
                                     seed=pt.transform_seed(args.seed, record["task_uid"], p["init_index"], "relocation"),
                                     **({"task_uid": record["task_uid"]}            # relational mode: landmark from the name
                                        if parse_kv(args.relocation_param).get("mode") == "relational" else {})))
                            for p in batch]
                    keep_override = batch[0]["cp"].keep_mask if (batching == "by-prompt" and args.policy_kind != "ksp7") else None
                    bseed = pt.transform_seed(args.seed, record["task_uid"], "batch",
                                              *[p["init_index"] for p in batch])
                    results = engine.run_batch([p["init_index"] for p in batch], prompt_batch, cfgs,
                                               n_chunks=[p["cp"].n_chunks for p in batch], batch_seed=bseed,
                                               keep_override=keep_override, swap_prompt=swap_prompt,
                                               swap_n_chunks=swap_n)
                    for p, res in zip(batch, results):
                        all_rows.append(write_trial(task_dir, record, p, res, args, label, transform, oracle,
                                                    psource, stages, prompt_task))
                    run["status"] = "running"
                    save()
            finally:
                if runner is not None:
                    runner.close()
            for p in plans:
                if p["status"] != "ok":
                    all_rows.append(write_trial(task_dir, record, p, None, args, label, transform, oracle,
                                                psource, stages, prompt_task))
            source.close()
            if psource is not source:
                psource.close()
            if swap_source is not None:
                swap_source.close()
            task_info["elapsed_seconds"] = time.monotonic() - t0
            save()

        if dispatch_tasks is None:
            for record in records:
                rollout_task(record, args, label, run, save, all_rows)
        else:
            dispatch_tasks(records, args, json.loads(run_path.read_text()), rollout_task)
        if cache_dir.exists():
            raise RuntimeError("unexpected replay cache directory was created")
        if dispatch_tasks is not None:
            run["status"] = "success"
            return
        summary = summarize(all_rows, label, args.n_boot)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.ksp9_time_inference and infer_times:
            import torch as _torch_t
            arr = np.asarray(infer_times[5:] if len(infer_times) > 10 else infer_times)    # drop warm-up calls
            (args.out / "inference_times.json").write_text(json.dumps(dict(
                n=int(len(arr)), median_s=float(np.median(arr)), mean_s=float(arr.mean()), p90_s=float(np.percentile(arr, 90)),
                gpu=_torch_t.cuda.get_device_name(0) if _torch_t.cuda.is_available() else "cpu",
                n_envs=int(getattr(args, "n_envs", 0) or 0), policy_kind=args.policy_kind), indent=1) + "\n")
        run.update(status="success", summary=summary["overall"])
    except Exception as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
    finally:
        run["finished_utc"] = utc()
        save()
        print(json.dumps({k: run.get(k) for k in ("status", "label", "summary", "error")}, default=str), flush=True)


def build_prompt(psource, pidx, transform, tparams, args, oracle, keep_scores, task_uid):
    """-> (ChunkedPrompt or None, error or None, partner prompt index or None)."""
    ep = psource.episode_uid(pidx)
    actions = psource.raw_actions(pidx)
    seed = pt.transform_seed(args.seed, task_uid, ep)
    rec = oracle.get(ep)
    events = rec.get("event_steps") if rec else None
    if transform == "keep" and tparams.get("method") == "gripper_event":
        events = rec.get("gripper_event_steps") if rec else None
    partner = None
    other_actions = other_events = None
    if transform in ("swap_transit", "swap_keys"):
        if psource.n_prompts < 2:
            return None, "surgery needs >= 2 prompt demos", None
        partner = (pidx + 1) % psource.n_prompts
        other_actions = psource.raw_actions(partner)
        orec = oracle.get(psource.episode_uid(partner))
        other_events = orec.get("event_steps") if orec else None
    scores = None
    if transform == "keep" and tparams.get("method") == "bpp_attention":
        scores = keep_scores.get(ep)
        scores = None if scores is None else np.asarray(scores, dtype=np.float64)
    try:
        cp = pt.apply_transform(transform, actions, seed=seed, params=tparams, event_steps=events,
                                other_actions=other_actions, other_event_steps=other_events, keep_scores=scores)
    except pt.TransformNotApplicable as exc:
        return None, f"not_applicable: {exc}", partner
    if getattr(args, "static_dedup", None):
        # §16.2.1 baseline: de-duplicate the FINAL prompt's static chunks (after the tempo transform)
        from ksp9 import baselines as BL
        imgs = None
        if args.static_dedup == "pixel":
            srcs = [pidx] + ([partner] if partner is not None else [])
            acc = [psource.accessor(i) for i in srcs]
            key = "agentview_rgb"
            imgs = np.stack([acc[int(sv)]([int(f)])[key][0] for sv, f in zip(np.asarray(cp.sources), np.asarray(cp.frames))])
        cp = BL.dedup_static(cp, args.static_dedup, images=imgs, thr=args.static_dedup_thr)
    return cp, None, partner


def ksp11_world_key(world_image, ksp9_world_key):
    """v11.1: the HDF5 world-view key of the prompt's native event frames = the key of its 1 Hz world view (the ksp9
    prompt-world rule of the rollout loop): world_image invisible -> --ksp9-world-key; masked_plate -> the plate renders
    (agentview_plate_256 for the default key); masked (no world renders) -> None (has_world False).   # FABLE-REVIEW"""
    if world_image not in ("invisible", "masked_plate"):
        return None
    if world_image == "masked_plate" and ksp9_world_key == "agentview_world_256":
        return "agentview_plate_256"
    return ksp9_world_key


_K11_LABEL_STORES = {}


def ksp11_label_store(root):
    """One tools/ksp11/labels.LabelStore per --ksp11-labels root (None -> None)."""
    if root is None:
        return None
    key = str(root)
    if key not in _K11_LABEL_STORES:
        from ksp11 import eval as k11e
        _K11_LABEL_STORES[key] = k11e.labels_module().LabelStore(root)
    return _K11_LABEL_STORES[key]


def ksp11_prompt_keyframes(policy, psource, plan, prompt_batch, chunk_n, world_key=None, labels=None):
    """--policy-kind ksp11: the finalised prompt dict + metadata['ksp11_kf'] (ksp11.eval.attach_keyframes: gripper
    events of the plan's prompt demo on its full-rate width, the native frames through the rollout's own prompt accessor
    (canonical_256 with --image-root), src_map of the plan's final ChunkedPrompt (transform / dedup / overlength
    applied), seed sha256(prompt episode uid)) -> (prompt dict, JSON record of the block). Slow pathway off (= L2): the
    prompt unchanged and None (the encoder never reads the block).
    v11.1: world_key (ksp11_world_key) -> agentview_world / has_world from the prompt HDF5 at the event steps
    (ksp9_prompt_world on the primary demo; None = no world view); labels (ksp11_label_store; --ksp11-labels) -> the
    record's 'labels' (ksp11.eval.label_record), NEVER the policy's input (assert_no_label_inputs on the prompt).
                                                                                                    # FABLE-REVIEW"""
    enc = policy.obs_encoder
    if not getattr(enc, "slow", False):
        return prompt_batch, None
    from types import SimpleNamespace
    from ksp11 import eval as k11e
    pidx = int(plan["prompt_index"])
    read_world = None
    if world_key:
        def read_world(steps):
            s = np.asarray(steps, np.int64).reshape(-1)
            one = SimpleNamespace(sources=np.zeros(len(s), np.int64), frames=s)     # the primary demo at its steps
            return ksp9_prompt_world(psource, one, [pidx], world_key)
    out = k11e.attach_keyframes(prompt_batch, k11e.source_accessor(psource, pidx), chunk_n=int(chunk_n),
                                delta=float(enc.ksp11_cfg["kf_grip_delta"]), prompt_uid=str(plan["prompt_episode_uid"]),
                                transform_cp=plan["cp"], world_key=enc.world_key, wrist_key=enc.wrist_key,
                                read_wrist=bool(getattr(enc, "wrist_on", True)), read_world=read_world)
    k11e.assert_no_label_inputs(out)
    blk = out["metadata"][k11e.KF_META]
    info = k11e.kf_summary(blk)
    info["world_key"] = world_key
    if labels is not None:
        lab = labels.load(str(plan["prompt_episode_uid"]))
        info["labels"] = k11e.label_record(lab, blk, k11e.prompt_chunk_frames(int(info["n_chunks"]), plan["cp"],
                                                                              int(chunk_n)))
    return out, info


def ksp9_prompt_masks(psource, cp, srcs, mask_key):
    """(n, h, w) uint8 robot masks of the prompt chunk frames, read from the canonical HDF5 at the SOURCE frames
    (r1_post_action: logical frame t = stored observation t; r0_native: identity)."""
    import h5py
    out = []
    with h5py.File(getattr(psource, "mask_path", psource.hdf5_path), "r") as f:
        for src, frame in zip(np.asarray(cp.sources, np.int64), np.asarray(cp.frames, np.int64)):
            m = np.asarray(f[f"data/{psource.demo_key(srcs[int(src)])}/obs/{mask_key}"][int(frame)])
            out.append((m[..., 0] if m.ndim == 3 else m) > 0)
    from ksp9.data import mask_to_image_orientation        # prompt images come upright through the BPP loader
    return mask_to_image_orientation(np.stack(out).astype(np.uint8))


def ksp9_prompt_world_cached(psource, cp, srcs, cache_root, image_root, device):
    """§15.13.4: CachedWorld of the prompt chunk frames from the world-feature cache, or None (loud) when missing."""
    import h5py
    import torch
    from ksp9 import world_cache as WC
    from ksp9.policy import CachedWorld, signature_digest
    src_file = getattr(psource, "mask_path", psource.hdf5_path)
    if isinstance(image_root, dict):
        root_256 = image_root.get("to")
    elif isinstance(image_root, str) and "=" in image_root:
        root_256 = image_root.split("=", 1)[1]
    else:
        root_256 = None
    path = WC.cache_path(src_file, root_256 or str(Path(src_file).parent), cache_root)
    sig = WC.read_signature(path) if path.exists() else None
    if sig is None:
        print(f"WARNING ksp9: no world-feature cache file {path}: prompt world features online", flush=True)
        return None
    Ws, Wps = [], []
    with h5py.File(path, "r") as f:
        for src, frame in zip(np.asarray(cp.sources, np.int64), np.asarray(cp.frames, np.int64)):
            W, Wp = WC.read_frames(f, psource.demo_key(srcs[int(src)]), [int(frame)])
            Ws.append(W[0]); Wps.append(Wp[0])
    return CachedWorld(torch.as_tensor(np.stack(Ws), device=device), torch.as_tensor(np.stack(Wps), device=device),
                       torch.as_tensor(signature_digest(sig)))


def ksp9_prompt_world(psource, cp, srcs, world_key):
    """v9.2: (n, 3, h, w) uint8 robot-invisible renders of the prompt chunk frames (same file / frames / flip as the
    masks), or None when the key is missing."""
    import h5py
    out = []
    with h5py.File(getattr(psource, "mask_path", psource.hdf5_path), "r") as f:
        for src, frame in zip(np.asarray(cp.sources, np.int64), np.asarray(cp.frames, np.int64)):
            key = f"data/{psource.demo_key(srcs[int(src)])}/obs/{world_key}"
            if key not in f:
                return None
            out.append(np.asarray(f[key][int(frame)]))
    from ksp9.data import mask_to_image_orientation
    return mask_to_image_orientation(np.stack(out).astype(np.uint8).transpose(0, 3, 1, 2))


def build_ksp7_item(psource, cp, pidx, partner, plan_cfg):
    """KSP7 prompt (numpy, batch 1) for a transformed ChunkedPrompt: full-rate (warped) actions -> plan_prompt ->
    observations of the planned frames at their mapped source frames via the runner accessor(s)."""
    from ksp7 import eval_prompt as ep
    srcs = [pidx] + ([partner] if partner is not None else [])
    accessors = [psource.accessor(i) for i in srcs]
    lowdim = None
    if (plan_cfg or {}).get("mode", "chunk") == "effect":       # v8: effect keys need full-rate ee pose
        lowdim = [{k: psource.raw_lowdim(i, k) for k in ("ee_pos", "ee_ori")} for i in srcs]
    prompt, plan, info = ep.build_ksp7_prompt(cp, accessors, plan_cfg, lowdim=lowdim)
    tidx = int(psource.task_indices[pidx])
    prompt["metadata"]["task_indices"] = np.array([[tidx]])
    prompt["metadata"]["episode_indices"] = np.array([[int(psource.sampler.task_to_episode_idxs[tidx])]])
    return prompt, plan, info


def build_key_swap(swap_source, init_index, transform, tparams, args, oracle, keep_scores, plan_cfg):
    """Key-swap prompt for one batch: the other task's prompt for this init slot, same transform (seeded by the other
    task / episode). -> dict(record (JSON), prompt (numpy ksp7 dict or None when not applicable))."""
    sidx = swap_source.prompt_index_for_init(init_index, args.prompt_slots)
    rec = dict(swap_task_uid=swap_source.task_uid, swap_prompt_index=int(sidx),
               swap_prompt_episode_uid=swap_source.episode_uid(sidx), status="ok", reason=None)
    cp, err, partner = build_prompt(swap_source, sidx, transform, tparams, args, oracle, keep_scores, swap_source.task_uid)
    if err is not None:
        rec.update(status="not_applicable", reason=err)
        return dict(record=rec, prompt=None)
    prompt, _, info = build_ksp7_item(swap_source, cp, sidx, partner, plan_cfg)
    rec.update(n_chunks=int(cp.n_chunks), n_frames=info["n_frames"], n_event_frames=info["n_event_frames"])
    return dict(record=rec, prompt=prompt)


def write_trial(task_dir, record, plan, res, args, label, transform, oracle, psource, stages, prompt_task):
    i = plan["init_index"]
    trial_id = f"{task_dir.name}/init_{i:03d}"
    meta = dict(trial_id=trial_id, condition=label, task_uid=record["task_uid"], init_index=i,
                prompt_index=plan["prompt_index"], prompt_episode_uid=plan["prompt_episode_uid"],
                prompt_task_uid=prompt_task, wrong_task_prompt=bool(args.wrong_task_prompt), status=plan["status"],
                reason=plan["reason"], stages=stages, policy_kind=getattr(args, "policy_kind_requested", args.policy_kind),
                seed=args.seed)
    if getattr(args, "belief_effective", None) is not None:
        meta["belief_settings"] = args.belief_effective
    if plan.get("ksp7_prompt") is not None:
        meta["ksp7_prompt"] = plan["ksp7_prompt"]
    if plan.get("key_swap") is not None:
        meta["key_swap"] = dict(plan["key_swap"])
    if plan.get("ksp11_kf") is not None:
        meta["ksp11_kf"] = plan["ksp11_kf"]
        if (plan["ksp11_kf"].get("labels") or {}).get("obj_names") is not None:      # v11.1 --ksp11-labels
            meta["ksp11_obj_names"] = list(plan["ksp11_kf"]["labels"]["obj_names"])
    cp = plan.get("cp")
    if cp is not None:
        meta["transform"] = pt.transform_record(cp)
        if cp.step_frames is not None:
            from ksp9.augment import inserted_chunk_mask
            meta["prompt_inserted_chunks"] = inserted_chunk_mask(cp).astype(int).tolist()   # v9 figure 1
        rec = oracle.get(plan["prompt_episode_uid"])
        if rec:
            masks = [oe.event_mask(rec["event_steps"], rec["n_chunks"])]
            if plan.get("partner") is not None:
                prec = oracle.get(psource.episode_uid(plan["partner"]))
                masks.append(oe.event_mask(prec["event_steps"], prec["n_chunks"]) if prec else np.zeros(0, bool))
            meta["prompt_event_mask"] = pt.output_event_mask(cp, masks).astype(int).tolist()
            meta["prompt_oracle"] = {k: rec.get(k) for k in ("n_chunks", "event_chunks", "gripper_event_chunks",
                                                               "stage_completion_steps", "stage_segments_chunks", "stages")}
            if transform == "keep":
                n0 = int(cp.meta.get("n_original_chunks", rec["n_chunks"]))
                km = np.zeros(n0, bool)
                km[np.asarray(cp.meta.get("kept_chunks", []), dtype=np.int64)] = True
                meta["keep_event_recall"] = oe.event_recall(km, rec["event_steps"])
                meta["keep_gripper_event_recall"] = oe.event_recall(km, rec.get("gripper_event_steps", []))
    if res is None:
        (task_dir / f"init_{i:03d}.json").write_text(json.dumps(meta, indent=2, default=_json) + "\n")
        return meta
    log = res["log"] or {}
    arrays = dict(log.get("arrays") or {})
    describe = log.get("describe") or {}
    phase = np.asarray(arrays.get("phase", []))
    steps = int((phase == 1).sum()) if len(phase) else res["env_steps_total"]
    meta.update(success=bool(res["success"]), max_reward=res["max_reward"], steps=steps,
                timeout=not res["success"], perturbation=log.get("perturbation"),
                predicate_errors=log.get("errors"), ksp_compiled=res.get("ksp_compiled"), **describe)
    if meta.get("alt_goal_atoms") and "alt_goal_values" in arrays and len(arrays["alt_goal_values"]):
        alt = np.asarray(arrays["alt_goal_values"], bool)
        meta["prompt_task_goal_reached"] = bool(alt.all(axis=1).any())
        meta["prompt_task_goal_at_end"] = bool(alt[-1].all())
    if res.get("ksp_compiled") and meta.get("prompt_oracle"):
        kc = res["ksp_compiled"]
        if kc.get("keep"):
            meta["ksp_keep_event_recall"] = oe.event_recall(np.asarray(kc["keep"], bool), oracle[plan["prompt_episode_uid"]]["event_steps"])
    pert = log.get("perturbation")
    if pert and pert.get("applied") and "stage_values" in arrays and stages:
        from ksp.eval.perturbations import next_unsatisfied_sequence
        rows = np.flatnonzero(phase == 1)
        tvals = np.asarray(arrays["t"])[rows]
        start = int(np.searchsorted(tvals, pert["trigger_step"]))
        meta["next_unsatisfied_sequence"] = next_unsatisfied_sequence(np.asarray(arrays["stage_values"])[rows], stages, start)
    if "attn_chunks" in res:
        meta["attention_summary"] = attention_summary(res, meta)
        arrays.update(attn_t=res["attn_t"], attn_chunks=res["attn_chunks"], attn_sink=res["attn_sink"])
        if "ksp_readout_chunks" in res:
            arrays["ksp_readout_chunks"] = res["ksp_readout_chunks"]
    if res.get("belief") is not None:
        bel = res["belief"]
        meta["belief_summary"] = belief_summary(bel, meta)
        arrays.update({f"belief_{k}": np.asarray(v) for k, v in bel.items() if k in BELIEF_ARRAY_KEYS})
    if res.get("ksp7") is not None:
        k7 = res["ksp7"]
        meta["ksp7_summary"] = ksp7_summary(k7, meta)
        arrays.update({f"ksp7_{k}": np.asarray(v) for k, v in k7.items() if k != "mapping_error"})
    if res.get("ksp9") is not None:
        from ksp9.eval import trace_summary
        meta["ksp9_summary"] = trace_summary(res["ksp9"])
        arrays.update({f"ksp9_{k}": np.asarray(v) for k, v in res["ksp9"].items()})
        pert = log.get("perturbation") or {}
        if pert.get("triggered") and pert.get("trigger_step") is not None:
            # §16.2.5 recovery curve: the task coordinate at the perturbation step (last policy call at or before it)
            from ksp9.eval import p_at_step
            meta["ksp9_p_at_perturbation"] = p_at_step(res["ksp9"], int(pert["trigger_step"]))
            meta["ksp9_K"] = (res.get("ksp_compiled") or {}).get("K")
    if res.get("ksp10") is not None:
        from ksp10.eval import p_at_step as p_at_step10, trace_summary10
        k10 = res["ksp10"]
        meta["ksp10_K"] = (res.get("ksp_compiled") or {}).get("K")
        meta["ksp10_summary"] = trace_summary10(k10, inserted=meta.get("prompt_inserted_chunks"),
                                                attn_chunks=res.get("attn_chunks"))
        arrays.update({f"ksp10_{k}": np.asarray(v) for k, v in k10.items()})
        pert = log.get("perturbation") or {}
        if pert.get("triggered") and pert.get("trigger_step") is not None and "p_t" in k10:
            meta["ksp10_p_at_perturbation"] = p_at_step10(k10, int(pert["trigger_step"]))
    if res.get("ksp11") is not None:
        from ksp11.eval import trace_summary11
        k11 = res["ksp11"]
        meta["ksp11_summary"] = trace_summary11(k11, inserted=meta.get("prompt_inserted_chunks"))
        arrays.update({f"ksp11_{k}": np.asarray(v) for k, v in k11.items()})
    if log.get("relocation") is not None:
        meta["relocation"] = log["relocation"]
    if res.get("ksp8") is not None:
        arrays.update({f"ksp8_{k}": np.asarray(v) for k, v in res["ksp8"].items()})
    if res.get("key_swap") is not None and meta.get("key_swap") is not None:
        ks = res["key_swap"]
        meta["key_swap"].update(key_swap_record(res, ks))
        arrays["key_swap_first_action"] = np.asarray(ks["first_action"], np.float32)
    arrays["first_action"] = np.asarray(res["first_action"], np.float32)
    np.savez_compressed(task_dir / f"init_{i:03d}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    (task_dir / f"init_{i:03d}.json").write_text(json.dumps(meta, indent=2, default=_json) + "\n")
    return meta


def attention_summary(res, meta):
    from ksp.eval.attention import call_summary
    em = np.asarray(meta["prompt_event_mask"], bool) if meta.get("prompt_event_mask") else None
    src = np.asarray(meta["transform"]["source_chunks"]) if meta.get("transform") else None
    rows = [call_summary(a, sink_mass=float(s), event_mask=em, source_chunks=src)
            for a, s in zip(res["attn_chunks"], res["attn_sink"])]
    return dict(t=res["attn_t"].tolist(), argmax=[r["argmax"] for r in rows],
                argmax_source_chunk=[r.get("argmax_source_chunk") for r in rows],
                sink_mass=[round(r.get("sink_mass", float("nan")), 5) for r in rows],
                event_mass_frac=[round(r["event_mass_frac"], 5) for r in rows] if em is not None else None,
                entropy=[round(r["entropy"], 5) for r in rows])


BELIEF_ARRAY_KEYS = ("t", "b", "q0", "argmax_key", "argmax_chunk", "q0_argmax_key", "q0_argmax_chunk", "entropy",
                    "q0_entropy", "K")


def belief_summary(bel, meta):
    """JSON per-call summary of the key belief (arrays go to the npz as belief_<key>)."""
    src = np.asarray(meta["transform"]["source_chunks"]) if meta.get("transform") else None

    def to_src(c):
        c = np.asarray(c, np.int64)
        if src is None or len(src) == 0:
            return c.tolist()
        return [int(src[x]) if 0 <= x < len(src) else -1 for x in c]
    out = dict(t=np.asarray(bel["t"]).tolist(), K=np.asarray(bel["K"]).tolist(),
               argmax_key=np.asarray(bel["argmax_key"]).tolist(),
               argmax_chunk=np.asarray(bel["argmax_chunk"]).tolist(),
               argmax_source_chunk=to_src(bel["argmax_chunk"]),
               q0_argmax_key=np.asarray(bel["q0_argmax_key"]).tolist(),
               q0_argmax_source_chunk=to_src(bel["q0_argmax_chunk"]),
               entropy=[round(float(x), 5) for x in np.asarray(bel["entropy"])])
    if bel.get("mapping_error"):
        out["mapping_error"] = bel["mapping_error"]
    return out


def ksp7_summary(k7, meta):
    """JSON per-call summary of the KSP7 trace (arrays go to the npz as ksp7_<key>) + per-trial VOC."""
    src = np.asarray(meta["transform"]["source_chunks"]) if meta.get("transform") else None

    def to_src(c):
        c = np.asarray(c, np.int64)
        if src is None or len(src) == 0:
            return c.tolist()
        return [int(src[x]) if 0 <= x < len(src) else -1 for x in c]

    def r4(x):
        return [None if not np.isfinite(v) else round(float(v), 4) for v in np.asarray(x, np.float64)]
    t = np.asarray(k7["t"], np.float64)
    out = dict(t=np.asarray(k7["t"]).tolist(), K=np.asarray(k7["K"]).tolist(),
               belief_argmax_key=np.asarray(k7["belief_argmax_key"]).tolist(),
               belief_argmax_chunk=np.asarray(k7["belief_argmax_chunk"]).tolist(),
               belief_argmax_source_chunk=to_src(k7["belief_argmax_chunk"]),
               prior_argmax_source_chunk=to_src(k7["prior_argmax_chunk"]),
               belief_done=r4(k7["belief_done"]), belief_entropy=r4(k7["belief_entropy"]),
               belief_erank=r4(k7["belief_erank"]), prior_erank=r4(k7["prior_erank"]))
    for d in ("belief", "prior"):
        er = np.asarray(k7[f"{d}_erank"], np.float64)
        ok = np.isfinite(er)
        out[f"voc_{d}"] = st.spearman(er[ok], t[ok]) if ok.sum() >= 3 else float("nan")
    if k7.get("mapping_error"):
        out["mapping_error"] = k7["mapping_error"]
    return out


def key_swap_record(res, ks):
    """Key-swap metrics of one env: first action chunk change (analysis.key_swap_change) + first-call progress
    estimates (expected key rank of belief / prior) under the true and the swapped prompt."""
    from ksp.eval.attention import expected_rank
    out = dict(metrics=an.key_swap_change(np.asarray(res["first_action"]), np.asarray(ks["first_action"])),
               swap_compiled=ks.get("compiled"))
    tr = ks.get("trace") or {}
    k7 = res.get("ksp7") or {}
    first = {}
    for d in ("belief", "prior"):
        if d in tr:
            first[f"swap_{d}_erank"] = expected_rank(tr[d])
            first[f"swap_{d}_K"] = int(len(np.asarray(tr[d]).reshape(-1)) - 1)
        if f"{d}_erank" in k7 and len(k7[f"{d}_erank"]):
            first[f"true_{d}_erank"] = float(k7[f"{d}_erank"][0])
    out["first_call"] = first
    return out


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def summarize(rows, label, n_boot):
    ok = [r for r in rows if r.get("status") == "ok"]
    out = dict(label=label, n_planned=len(rows), n_applicable=len(ok), n_not_applicable=len(rows) - len(ok),
               not_applicable_reasons=dict(Counter(r.get("reason") for r in rows if r.get("status") != "ok")),
               pair_keys=["task_uid", "init_index", "prompt_episode_uid"])
    out["overall"] = st.success_summary([r["success"] for r in ok], strata=[r["task_uid"] for r in ok], n_boot=n_boot)
    # strict: not-applicable trials counted as failures
    out["overall_strict"] = st.success_summary([bool(r.get("success")) for r in rows],
                                               strata=[r["task_uid"] for r in rows], n_boot=n_boot)
    per = {}
    for uid in sorted({r["task_uid"] for r in rows}):
        sub = [r for r in ok if r["task_uid"] == uid]
        per[uid] = st.success_summary([r["success"] for r in sub], n_boot=n_boot) if sub else dict(trials=0)
    out["per_task"] = per
    pert = [r.get("perturbation") or {} for r in ok]
    if any(pert):
        applied = [r for r, p in zip(ok, pert) if p.get("applied")]
        out["perturbation"] = dict(triggered=sum(bool(p.get("triggered")) for p in pert),
                                   applied=len(applied),
                                   RSR=st.success_summary([r["success"] for r in applied],
                                                          strata=[r["task_uid"] for r in applied], n_boot=n_boot)
                                   if applied else None)
    return out


if __name__ == "__main__":
    main()
