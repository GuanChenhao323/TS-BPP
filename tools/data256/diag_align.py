"""pilot diagnostics: time alignment (state offset) of stored frames, last-frame options, extra rs_instance geoms."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, h5py
import render_core as rc
from pilot import psnr
bpp, f5 = Path(sys.argv[1]), Path(sys.argv[2])
rc.libero_config(bpp, f5.parent.parent)
r = rc.DemoRenderer(bpp, rc.bddl_for(bpp, f5), 128, ["/chiliocosm/assets/"])
with h5py.File(f5) as f:
    g = f["data/demo_0"]; S = np.asarray(g["states"]); A = np.asarray(g["actions"]); O = np.asarray(g["obs/agentview_rgb"]); E = np.asarray(g["obs/eye_in_hand_rgb"])
    r.load(g.attrs["model_file"], int(g.attrs["seed"]))
T = len(A)
for t in (10, 60, T - 2):
    row = {}
    for off in (-1, 0, 1, 2):
        s = t + off
        if 0 <= s < len(S):
            obs = r.env.regenerate_obs_from_state(S[s]); row[off] = round(psnr(obs["agentview_image"], O[t]), 2)
    print("frame", t, "agentview psnr by state offset", row)
obs = r.env.regenerate_obs_from_state(S[T - 1]); print("last frame from states[T-1]:", psnr(obs["agentview_image"], O[-1]), psnr(obs["robot0_eye_in_hand_image"], E[-1]))
r.env.regenerate_obs_from_state(S[T - 1]); obs, *_ = r.env.env.step(A[T - 1]); print("last frame from one step:", psnr(obs["agentview_image"], O[-1]), psnr(obs["robot0_eye_in_hand_image"], E[-1]))
# render twice same state -> determinism
o1 = r.env.regenerate_obs_from_state(S[50])["agentview_image"].copy(); o2 = r.env.regenerate_obs_from_state(S[50])["agentview_image"]
print("same state twice identical:", np.array_equal(o1, o2))
d = np.abs(o1.astype(int) - O[49].astype(int)).sum(-1); print("diff frame49: frac px >10:", float((d > 10).mean()), "frac px >0:", float((d > 0).mean()), "max", int(d.max()))
m = r.masker
extra = sorted(set(m.inst_ids.tolist()) - set(m.geom_ids.tolist()))
sim = r.env.sim
print("rs_instance-only geoms:", [(int(gg), sim.model.body_id2name(int(sim.model.geom_bodyid[gg]))) for gg in extra][:20])
r.close()
