"""T5 (Fable round 4, design/v7_6_decision_fable.md §8.2): prompt self-reconstruction oracle, CPU only.

Does the v7.7 "which" signal prefer the right keys? For every training prompt of a run, fit the v7.7 KeyReconstructor
(23-d gaps of each chunk's first configuration to the next / previous KEPT key -> the chunk's 20 x 10 actions) offline
with FIXED key sets and compare held-out reconstruction MSE:
  all        every chunk kept (the reference, = l_rec_all)
  events     gripper-event chunks + the last chunk
  uniform    ceil(rho n) chunks on a uniform grid (+ last)
  random     ceil(rho n) random chunks (+ last), --random-seeds draws
Expected if the signal is right: events (and uniform) << random at equal count, events close to all.
The same feature code as the encoder (ksp7.encoder.rec_loss) is used: ksp7.modules.first_hit_weights + pose_gap.
usage: rec_oracle.py --run RUN --out OUT.json [--rho 0.4 --steps 3000 --random-seeds 5]"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7_probes as P   # noqa: E402  (also applies K7_IMPL to sys.path)


def prompt_tensors(item, cfg):
    import torch
    from ksp7.geometry import gripper_width, pose_gap, rot6d_to_matrix
    meta = item['metadata']
    n = int(torch.as_tensor(meta['ksp7_n']).reshape(-1)[0])
    post = torch.as_tensor(meta['ksp7_post_index']).reshape(-1).long()
    ev = (torch.as_tensor(meta['ksp7_event_index']).reshape(-1) >= 0)
    obs = item['obs']
    pos, ori, grip = (obs[cfg[k]][0].float() for k in ('pos_key', 'ori_key', 'gripper_key'))
    first = torch.arange(n)
    Rf, tf, wf = rot6d_to_matrix(ori[first]), pos[first], gripper_width(grip[first])
    Rp, tp, wp = rot6d_to_matrix(ori[post]), pos[post], gripper_width(grip[post])
    dt, dR = pose_gap(Rf, tf, Rp, tp, cfg['gap_frame'])
    dt = dt.clamp(-1.0, 1.0)
    i6 = torch.tensor([1., 0, 0, 0, 1, 0])
    r6 = dR[..., :2, :].reshape(n, n, 6) - i6
    dw = (wp.unsqueeze(0) - wf.unsqueeze(1)).unsqueeze(-1)
    f = torch.cat([dt * cfg['pos_scale_chunk'], r6 * cfg['rot_scale'], dw * cfg['grip_scale'],
                   dt.norm(dim=-1, keepdim=True) * cfg['pos_scale_chunk']], dim=-1)
    acts = torch.as_tensor(item['action'])[0].float().reshape(n, -1)
    return dict(n=n, f=f, wf=wf * cfg['grip_scale'], acts=acts, ev=ev)


def features(pt, z):
    import torch
    from ksp7.modules import first_hit_weights
    wn, ln, wpv, _ = first_hit_weights(z)
    f = pt['f']
    x_next = torch.einsum('ji,jif->jf', wn, f) + ln.unsqueeze(-1) * f[:, -1]
    x_prev = torch.einsum('ji,jif->jf', wpv, f)
    return torch.cat([x_next, x_prev, pt['wf'].unsqueeze(-1)], dim=-1)


def key_sets(pt, rho, rng, n_random):
    import torch
    n = pt['n']
    k = max(1, min(n, int(math.ceil(rho * n))))
    sets = {'all': torch.ones(n)}
    e = pt['ev'].float().clone()
    e[-1] = 1.0
    sets['events'] = e
    u = torch.zeros(n)
    u[np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))] = 1.0
    u[-1] = 1.0
    sets['uniform'] = u
    for r in range(n_random):
        z = torch.zeros(n)
        z[rng.choice(n, size=k, replace=False)] = 1.0
        z[-1] = 1.0
        sets[f'random{r}'] = z
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--rho', type=float, default=0.4)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--random-seeds', type=int, default=5)
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-greedy', action='store_true', help='skip the greedy (forward-selection) key set')
    ap.add_argument('--skip-fixed', action='store_true', help='only random + greedy (when all/events/uniform are known)')
    args = ap.parse_args()
    import torch
    from omegaconf import OmegaConf
    from ksp7.encoder import DEFAULT_KSP7
    from ksp7.modules import KeyReconstructor
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    kcfg = dict(DEFAULT_KSP7)
    user = OmegaConf.select(cfg, 'policy.obs_encoder.ksp7', default=None) or OmegaConf.select(cfg, 'model.obs_encoder.ksp7', default=None)
    if user is not None:
        kcfg.update(OmegaConf.to_container(user, resolve=True))
    env = P.build_ksp7(cfg, args.run)
    try:
        bd = env['batched']
        pidx = sorted({int(p) for name in bd._plans for p in bd._plans[name][2]})
        pts = [prompt_tensors(P.prompt_item(env, p), kcfg) for p in pidx]
    finally:
        env['stack'].close()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pts))
    n_test = max(1, int(round(args.test_frac * len(pts))))
    test, train = set(order[:n_test].tolist()), set(order[n_test:].tolist())
    A = torch.cat([p['acts'] for p in pts])
    mu, sd = A.mean(0), A.std(0).clamp_min(1e-6)
    sets_per = [key_sets(p, args.rho, rng, args.random_seeds) for p in pts]
    greedy_sets = {}
    if not args.no_greedy:
        # round 5 (§9.3): a generic reconstructor trained on random key sets of varied size (train prompts), then per
        # prompt forward selection of ceil(rho n) keys (+ last) minimising that prompt's reconstruction error
        torch.manual_seed(args.seed)
        gen = KeyReconstructor()
        gopt = torch.optim.Adam(gen.parameters(), lr=1e-3, weight_decay=1e-4)
        Xg, Yg = [], []
        for i in sorted(train):
            p = pts[i]
            for _ in range(8):
                kk = max(1, int(math.ceil(float(rng.uniform(0.2, 0.8)) * p['n'])))
                z = torch.zeros(p['n'])
                z[rng.choice(p['n'], size=min(kk, p['n']), replace=False)] = 1.0
                z[-1] = 1.0
                Xg.append(features(p, z))
                Yg.append((p['acts'] - mu) / sd)
        Xg, Yg = torch.cat(Xg), torch.cat(Yg)
        for _ in range(args.steps):
            gl = (gen(Xg) - Yg).pow(2).mean()
            gopt.zero_grad()
            gl.backward()
            gopt.step()
        with torch.no_grad():
            for i, p in enumerate(pts):
                n = p['n']
                k = max(1, min(n, int(math.ceil(args.rho * n))))
                chosen = [n - 1]
                cand = list(range(n - 1))
                Y = (p['acts'] - mu) / sd
                while len(chosen) < k and cand:
                    errs = []
                    for c in cand:
                        z = torch.zeros(n)
                        z[chosen + [c]] = 1.0
                        errs.append(float((gen(features(p, z)) - Y).pow(2).mean()))
                    chosen.append(cand.pop(int(np.argmin(errs))))
                z = torch.zeros(n)
                z[chosen] = 1.0
                sets_per[i]['greedy'] = z
                greedy_sets[str(pidx[i])] = sorted(int(c) for c in chosen if c != n - 1)
    if args.skip_fixed:
        for sp in sets_per:
            for k_ in ('all', 'events', 'uniform'):
                sp.pop(k_, None)
    names = list(sets_per[0])
    res = dict(run=str(args.run), prompts=len(pts), rho=args.rho, test_prompts=n_test,
               event_share=float(torch.cat([p['ev'].float() for p in pts]).mean()),
               kept_frac={k: float(np.mean([float(s[k].mean()) for s in sets_per])) for k in names}, mse={})
    for name in names:
        X = {i: features(p, sets_per[i][name]) for i, p in enumerate(pts)}
        Xtr = torch.cat([X[i] for i in sorted(train)])
        Ytr = torch.cat([(pts[i]['acts'] - mu) / sd for i in sorted(train)])
        Xte = torch.cat([X[i] for i in sorted(test)])
        Yte = torch.cat([(pts[i]['acts'] - mu) / sd for i in sorted(test)])
        torch.manual_seed(args.seed)
        net = KeyReconstructor()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(args.steps):
            loss = (net(Xtr) - Ytr).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            res['mse'][name] = dict(train=float(loss), test=float((net(Xte) - Yte).pow(2).mean()))
        print(name, res['mse'][name], flush=True)
    rnd = [res['mse'][k]['test'] for k in names if k.startswith('random')]
    get = lambda k_: res['mse'][k_]['test'] if k_ in res['mse'] else None
    res['summary'] = dict(all=get('all'), events=get('events'), uniform=get('uniform'), greedy=get('greedy'),
                          random_mean=float(np.mean(rnd)), random_min=float(np.min(rnd)),
                          events_vs_random=(get('events') / float(np.mean(rnd))) if get('events') else None,
                          greedy_vs_random=(get('greedy') / float(np.mean(rnd))) if get('greedy') else None)
    if greedy_sets:
        res['greedy_sets'] = greedy_sets                   # prompt index -> kept chunks besides the last (psubset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res['summary'], indent=1))


if __name__ == '__main__':
    main()
