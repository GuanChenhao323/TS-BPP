"""Fable diagnostic (relayed 2026-10-19 18:3x PDT): per model.*.cond_encoder.1 Linear of a ksp11 checkpoint, the Frobenius norm
of the L2 / Z (slow, K_s*D) / R (explicit, 2*explicit_max*D) column blocks and the ratios Z/L2, R/L2 (also per-column RMS
ratios, since the blocks have different widths). Column order (ksp11/policy.py): [dsed ; l2 ; slow ; explicit].
Usage: cond_norms.py RUN_DIR CKPT_NAME...  (reads RUN/resolved_config.yaml for the widths)"""
import sys, re, yaml, torch
run, names = sys.argv[1], sys.argv[2:]
cfg = yaml.safe_load(open(f'{run}/resolved_config.yaml'))
def find(d, key):
    if isinstance(d, dict):
        if key in d: return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None: return r
    return None
k11 = find(cfg, 'ksp11')
for name in names:
    ck = torch.load(f'{run}/checkpoints/{name}', map_location='cpu', weights_only=False)
    sd_all = ck['state_dicts']
    for which in [w for w in ('ema_model', 'model') if w in sd_all]:
        sd = sd_all[which]
        keys = sorted(k for k in sd if re.search(r'cond_encoder\.1\.weight$', k))
        print(f'== {name} [{which}] {len(keys)} cond layers')
        tot = {'L2': 0.0, 'Z': 0.0, 'R': 0.0}; rms = {'L2': [], 'Z': [], 'R': []}
        for k in keys:
            W = sd[k].float()
            cin = W.shape[1]
            # widths: explicit = 2*explicit_max*D, slow = K_s*D, l2 = 22*D, dsed = the rest
            D = int(find(cfg, 'n_emb_ksp9') or 0) or None
            if D is None:
                D = 768
            ex = 2 * int(k11.get('explicit_max', 5)) * D; sl = int(k11.get('perceiver_queries', 4)) * D; l2 = 22 * D
            ds = cin - ex - sl - l2
            blocks = dict(L2=W[:, ds:ds + l2], Z=W[:, ds + l2:ds + l2 + sl], R=W[:, ds + l2 + sl:])
            f = {b: float(v.norm()) for b, v in blocks.items()}
            r = {b: float(v.norm() / max(v.shape[1], 1) ** 0.5) for b, v in blocks.items()}
            for b in f: tot[b] += f[b] ** 2; rms[b].append(r[b])
            print(f'  {k:42s} in={cin} dsed={ds} | |L2|={f["L2"]:.4f} |Z|={f["Z"]:.3e} |R|={f["R"]:.3e} | Z/L2={f["Z"]/f["L2"]:.2e} R/L2={f["R"]/f["L2"]:.2e} | colRMS Z/L2={r["Z"]/r["L2"]:.2e} R/L2={r["R"]/r["L2"]:.2e}')
        T = {b: v ** 0.5 for b, v in tot.items()}
        print(f'  ALL layers: |L2|={T["L2"]:.3f} |Z|={T["Z"]:.3e} |R|={T["R"]:.3e}  Z/L2={T["Z"]/T["L2"]:.2e}  R/L2={T["R"]/T["L2"]:.2e}')
