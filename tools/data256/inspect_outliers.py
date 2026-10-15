"""data256: locate low-PSNR frames (where in the demo) and empty-mask frames; save a few PNGs."""
import json, glob, sys, collections
import numpy as np, h5py, cv2
O = '/data/guanchenhao/ts_bpp/data/canonical_256'; V = sys.argv[1]
rs = [json.load(open(p)) for p in glob.glob(O + '/_results/*.json')]
def psnr(a, b):
    m = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255 ** 2 / np.maximum(m, 1e-12))
def down(x): return np.stack([cv2.resize(i, (128, 128), interpolation=cv2.INTER_AREA) for i in x])
low = [(r['out'], dk) for r in rs for dk, d in r['demos'].items() if 'T' in d and d['eye_in_hand']['psnr_lt30'] > 0]
rng = np.random.default_rng(0); pick = [low[i] for i in rng.choice(len(low), 40, replace=False)]
pos = collections.Counter(); rel = []; cams = collections.Counter()
for f, dk in pick:
    with h5py.File(f) as h:
        g = h[f'data/{dk}/obs']; T = g['agentview_rgb'].shape[0]
        for cam in ('agentview', 'eye_in_hand'):
            p = psnr(down(g[f'{cam}_rgb_256'][()]), g[f'{cam}_rgb'][()])
            for t in np.flatnonzero(p < 30):
                cams[cam] += 1; rel.append(t / (T - 1)); pos['last' if t == T - 1 else ('first' if t == 0 else 'middle')] += 1
print('sampled demos', len(pick), 'low frames by position', dict(pos), 'by cam', dict(cams))
print('relative position quantiles', np.quantile(rel, [0, .25, .5, .75, 1]).round(3) if rel else None)
# agentview low frames: last frame?
lowa = [(r['out'], dk) for r in rs for dk, d in r['demos'].items() if 'T' in d and d['agentview']['psnr_lt30'] > 0][:20]
pa = collections.Counter()
for f, dk in lowa:
    with h5py.File(f) as h:
        g = h[f'data/{dk}/obs']; T = g['agentview_rgb'].shape[0]
        p = psnr(down(g['agentview_rgb_256'][()]), g['agentview_rgb'][()])
        for t in np.flatnonzero(p < 30): pa['last' if t == T - 1 else f'{t}/{T}'] += 1
print('agentview low frames (20 demos):', dict(pa))
# empty eye_in_hand masks
z = [(r['out'], dk, d['eye_in_hand']['mask_zero_frames']) for r in rs for dk, d in r['demos'].items() if 'T' in d and d['eye_in_hand']['mask_zero_frames'] > 0]
print('demos with empty eye_in_hand masks', len(z), [(f.split('/')[-1][:50], dk, n) for f, dk, n in z])
for f, dk, n in z[:2]:
    with h5py.File(f) as h:
        g = h[f'data/{dk}/obs']; m = g['eye_in_hand_robot_mask'][()]; idx = np.flatnonzero(m.reshape(len(m), -1).sum(1) == 0)
        print(dk, 'T', len(m), 'empty frames', idx[:20].tolist(), '...')
        t = int(idx[len(idx) // 2]); im = np.concatenate([g['eye_in_hand_rgb_256'][t], cv2.resize(g['eye_in_hand_rgb'][t], (256, 256), interpolation=cv2.INTER_NEAREST), g['agentview_rgb_256'][t]], 1)[::-1]
        cv2.imwrite(f'{V}/empty_mask_{dk}_t{t}.png', np.ascontiguousarray(im)[..., ::-1])
