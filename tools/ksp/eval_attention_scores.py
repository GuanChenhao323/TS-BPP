#!/usr/bin/env python3
"""Training-free BPP-attention top-K scores (offline, no simulator).

For every prompt episode e of a task: prompt the policy with e (identity chunking), then feed current
observations taken from every OTHER demonstration of the same task (frames at --frame-stride, native
observation horizons, prepared-replay-buffer data with the training image preprocessing) through the
prompt encoder with need_weights=True. Score of chunk c = per-chunk cross-attention mass (last decoder
layer, mean over heads and the 10 query tokens, normalized to the non-sink prompt mass per frame) averaged
over all query frames. Output JSON {"scores": {episode_uid: [n_chunks floats]}, ...} for
tools/ksp/eval_run.py --keep-method bpp_attention --keep-scores.
(Rollout-based scores: tools/ksp/eval_analyze.py attention-scores over clean --log-attention runs.)
"""

from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import json
import os

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "implementation", ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-kind", choices=("bpp", "ksp"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256")
    ap.add_argument("--state-key", default="auto")
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--split", choices=("test", "train"), default="test")
    ap.add_argument("--prompt-roles", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--max-query-demos", type=int, default=10)
    ap.add_argument("--query-batch", type=int, default=64)
    ap.add_argument("--attention-layer", type=int, default=-1)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("--out exists")
    from eval_run import read_records
    records, receipts, dataset_root = read_records(args.manifest, args.split)
    if not args.allow_busy_gpu:
        from tools.checks.check_native_policy import idle_gpu
        idle_gpu(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline")
    for p in (args.bpp_root, args.bpp_root / "deps/LIBERO"):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import tempfile
    import yaml
    tmp = Path(tempfile.mkdtemp(prefix="ksp_attn_libero_cfg_"))
    lib = args.bpp_root / "deps/LIBERO/libero/libero"
    native = args.bpp_root / "behavior_prompting/train_network/env/libero"
    (tmp / "config.yaml").write_text(yaml.safe_dump(dict(benchmark_root=str(lib), assets=str(lib / "assets"),
        bddl_files=str(native / "bddl_files"), init_states=str(native / "init_files"), datasets=str(dataset_root))))
    os.environ["LIBERO_CONFIG_PATH"] = str(tmp)
    import torch
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt
    from tools.evaluation.evaluate_author_bpp import sha256
    from ksp.eval import attention as att
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    if args.checkpoint_sha256 and sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint SHA256 mismatch")
    policy, cfg, info = lr.load_policy(args.policy_kind, args.checkpoint, args.bpp_root, state_key=args.state_key)
    policy.eval().to("cuda:0")
    shape_meta = cfg.shape_meta
    obs_keys = [k for k, v in shape_meta["obs"].items()
                if not v.get("ignore_by_policy", False) and k not in ("task_language", "goal_image")]
    horizons = {k: int(shape_meta["obs"][k]["horizon"]) for k in obs_keys}
    roles = args.prompt_roles or (["test"] if args.split == "test" else ["train"])
    out = dict(schema="ksp-bpp-attention-scores-1", created_utc=datetime.now(timezone.utc).isoformat(),
               command=sys.argv, checkpoint=str(args.checkpoint), load=info, frame_stride=args.frame_stride,
               attention_layer=args.attention_layer, scores={}, n_query_frames={})
    cache = Path(tempfile.mkdtemp(prefix="ksp_attn_forbidden_cache_"))
    for rec in records:
        src = lr.PromptSource(rec, shape_meta, roles=roles, cache_dir=cache / "never")
        prepared = src.sampler.prepared_replay_buffer
        for p in range(src.n_prompts):
            ep = src.episode_uid(p)
            cp = pt.chunk_identity(src.raw_actions(p))
            policy.reset()
            policy.prompt(lr.collate_items([src.build_item(cp, [p])], policy.device))
            rows = []
            others = [q for q in range(src.n_prompts) if q != p][: args.max_query_demos]
            for q in others:
                _, s, e = src._bounds(q)
                frames = np.arange(0, e - s, args.frame_stride)
                for k0 in range(0, len(frames), args.query_batch):
                    fb = frames[k0:k0 + args.query_batch]
                    obs = {}
                    for key in obs_keys:
                        h = horizons[key]
                        idx = s + np.clip(fb[:, None] + np.arange(-h + 1, 1)[None, :], 0, e - s - 1)
                        flat = np.asarray(prepared[key][idx.reshape(-1)])
                        if key in src.rgb_keys:
                            flat = src._rgb_fn(flat)
                        else:
                            flat = flat.astype(np.float32)
                        obs[key] = torch.from_numpy(np.ascontiguousarray(flat.reshape(len(fb), h, *flat.shape[1:]))).to(policy.device)
                    with torch.inference_mode():
                        nobs = normalize_obs_with_optional_prompt(obs, policy.normalizer)
                        _, meta = policy.obs_encoder(nobs, need_weights=True, average_attn_weights=False)
                    w = lr._to_numpy(meta["prompt_with_obs_transfomer_attention_weights"])
                    colmap = lr._to_numpy(meta.get("ksp_memory_chunk_index"))
                    per_col = att.reduce_cross_attention(w, layer=args.attention_layer)
                    rows.append(att.columns_to_chunks(per_col, cp.n_chunks, colmap))
            if rows:
                out["scores"][ep] = att.per_chunk_scores(rows).tolist()
                out["n_query_frames"][ep] = int(sum(len(r) for r in rows))
            print(json.dumps(dict(episode=ep, n_chunks=cp.n_chunks, frames=out["n_query_frames"].get(ep))), flush=True)
        policy.reset()
        src.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
