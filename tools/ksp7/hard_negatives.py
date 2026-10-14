"""v7.3 F2: data-driven same-scene / other-goal hard negatives for the counterfactual key swap.

For every training task of a PREPARED KSP7 run: mean frozen-CLIP CLS of the agentview FIRST frame over up to
`--demos` prompt demos (warp off). Neighbours of a task = the `--k` nearest other tasks by cosine. Tasks that share the
initial layout but differ in the goal have (near-)identical first frames, so the neighbours are exactly the prompts
the current observation cannot tell apart at the start of an episode. No task names or BDDL are used to build the
map; names are only printed for the one-time verification (spec: >= 80 % of pairs share the init layout).

Usage (server; one GPU or CPU):
  python tools/ksp7/hard_negatives.py --run PREPARED_RUN_DIR --out hard_negatives_combination.json [--k 3]
Then pass `--hard-negatives hard_negatives_combination.json` to tools/ksp7/train_ksp7.py when preparing a run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ('implementation', 'tools', 'tools/ksp7/checks'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def neighbours_from_features(names, feats, k):
    """Pure helper (tested): cosine k-NN excluding self -> {name: [k names]}, similarity matrix."""
    f = np.asarray(feats, dtype=np.float64)
    f = f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-12)
    sim = f @ f.T
    np.fill_diagonal(sim, -np.inf)
    out = {}
    for i, n in enumerate(names):
        order = np.argsort(-sim[i])[:k]
        out[n] = [names[j] for j in order]
    return out, sim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--demos', type=int, default=5)
    ap.add_argument('--clip', default='vit_base_patch16_clip_224.openai')
    ap.add_argument('--agent-key', default='agentview_rgb')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    import timm
    import torch
    import torch.nn.functional as F
    from omegaconf import OmegaConf
    from k7_p0_data_checks import build

    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = build(cfg, args.run)
    batched = env['batched']
    saved = batched.warp_config
    batched.warp_config = dict(saved or {}, p_warp=0.0)
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = timm.create_model(args.clip, pretrained=True, num_classes=0).to(dev).eval()
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)
    names, feats = [], []
    for task_name in sorted(batched._plans):
        prompt_indices = batched._plans[task_name][2]
        frames = []
        for idx in list(prompt_indices)[:args.demos]:
            prompt = batched._prompt_item(int(idx))
            img = prompt['obs'][args.agent_key]
            img = torch.as_tensor(np.asarray(img))
            img = img.reshape(-1, *img.shape[-3:])[0]                           # first frame (3, H, W) in [0, 1]
            frames.append(img.float())
        x = torch.stack(frames).to(dev)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        with torch.no_grad():
            f = model((x - mean) / std).float().mean(0)
        names.append(str(task_name))
        feats.append(f.cpu().numpy())
        print(json.dumps(dict(task=str(task_name), demos=len(frames))), flush=True)
    batched.warp_config = saved
    nb, sim = neighbours_from_features(names, np.stack(feats), args.k)
    pairs = [dict(task=n, neighbours=nb[n], cos=[float(sim[names.index(n), names.index(m)]) for m in nb[n]])
             for n in names]
    args.out.write_text(json.dumps(dict(k=args.k, clip=args.clip, demos=args.demos, run=str(args.run),
                                        neighbours=nb, pairs=pairs), indent=1))
    print(json.dumps(dict(out=str(args.out), tasks=len(names)), indent=1))


if __name__ == '__main__':
    main()
