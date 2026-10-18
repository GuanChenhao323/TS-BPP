#!/usr/bin/env python3
"""data256 pilot (run BEFORE the full render): 1 task file, 2 demos.

* fidelity: render at 128 from the stored states and compare with the stored 128 rgb (should be ~exact), and render
  at 256, INTER_AREA-downsample to 128 and compare (PSNR per frame / camera; < 30 dB = replay not faithful -> stop);
  both orientations are tried once to confirm the flip convention;
* masks: both methods (robot_mask.py), coverage per frame (mean / max share of pixels), IoU between methods, finger
  geoms visible or not;
* 10 visualisation frames (orig 128 | 256 | 256 + mask overlay, both cameras) as PNG;
* storage: gzip-chunked uint8 vs JPEG byte arrays (size, read time, JPEG PSNR);
* timing per frame.
usage: pilot.py --bpp-root BPP --hdf5 FILE --demos demo_0 demo_1 --out DIR [--asset-marker M]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def per_frame_psnr(x, y):
    return np.array([psnr(a, b) for a, b in zip(x, y)])


def stats(v):
    v = np.asarray(v, np.float64)
    fin = v[np.isfinite(v)]
    return dict(n=int(len(v)), n_inf=int(np.sum(~np.isfinite(v))),
                min=float(fin.min()) if len(fin) else None, p5=float(np.percentile(fin, 5)) if len(fin) else None,
                median=float(np.median(fin)) if len(fin) else None, mean=float(fin.mean()) if len(fin) else None)


def down(imgs, size=128):
    import cv2
    return np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in imgs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--demos", nargs="+", default=["demo_0", "demo_1"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asset-marker", action="append", default=[])
    args = ap.parse_args()
    import h5py
    import cv2
    import render_core as rc
    args.out.mkdir(parents=True, exist_ok=True)
    rc.libero_config(args.bpp_root, args.hdf5.parent.parent)
    bddl = rc.bddl_for(args.bpp_root, args.hdf5)
    t0 = time.time()
    r256 = rc.DemoRenderer(args.bpp_root, bddl, 256, args.asset_marker)
    r128 = rc.DemoRenderer(args.bpp_root, bddl, 128, args.asset_marker)
    t_env = time.time() - t0
    rep = dict(hdf5=str(args.hdf5), demos={}, env_build_s=round(t_env, 2))
    with h5py.File(args.hdf5, "r") as f:
        conv = f["data"].attrs.get("macros_image_convention")
        rep["stored_image_convention"] = conv.decode() if isinstance(conv, bytes) else conv
        for dk in args.demos:
            g = f[f"data/{dk}"]
            states, actions = np.asarray(g["states"]), np.asarray(g["actions"])
            joints = np.asarray(g["obs/joint_states"])
            seed = int(g.attrs["seed"]) if "seed" in g.attrs else 0
            orig = {s: np.asarray(g[f"obs/{s}_rgb"]) for _, s in rc.CAMS}
            xml = g.attrs["model_file"]
            d = dict(T=int(len(actions)))
            t1 = time.time(); r128.load(xml, seed); a128, info = r128.render_demo(states, actions, joints); t128 = time.time() - t1
            t1 = time.time(); r256.load(xml, seed); a256, _ = r256.render_demo(states, actions, joints, all_masks=True)
            t256 = time.time() - t1
            d.update(info, sec_128=round(t128, 1), sec_256_with_masks=round(t256, 1),
                     ms_per_frame_256=round(1000 * t256 / len(actions), 1))
            for _, s in rc.CAMS:
                o = orig[s]
                n128 = per_frame_psnr(a128[f"{s}_rgb"], o)
                n128_flip = per_frame_psnr(a128[f"{s}_rgb"][:, ::-1], o)
                d256 = per_frame_psnr(down(a256[f"{s}_rgb"]), o)
                d[s] = dict(native128_vs_stored=stats(n128), native128_flipped_vs_stored=stats(n128_flip),
                            down256_vs_stored=stats(d256), down256_vs_native128=stats(per_frame_psnr(down(a256[f"{s}_rgb"]), a128[f"{s}_rgb"])),
                            native128_last_frame=psnr(a128[f"{s}_rgb"][-1], o[-1]),
                            native128_first_frame=psnr(a128[f"{s}_rgb"][0], o[0]),
                            exact_frames_native128=int(np.sum([np.array_equal(a, b) for a, b in zip(a128[f'{s}_rgb'], o)])),
                            mean_abs_diff_down256=float(np.mean(np.abs(down(a256[f"{s}_rgb"]).astype(int) - o.astype(int)))))
                mg, mi = a256[f"{s}_mask_geom_body"], a256.get(f"{s}_mask_rs_instance")
                cov = mg.reshape(len(mg), -1).mean(1)
                d[s]["mask_geom_body_coverage"] = dict(mean=float(cov.mean()), max=float(cov.max()), min=float(cov.min()),
                                                       zero_frames=int(np.sum(cov == 0)))
                if mi is not None:
                    covi = mi.reshape(len(mi), -1).mean(1)
                    inter = np.logical_and(mg, mi).sum(); uni = np.logical_or(mg, mi).sum()
                    d[s]["mask_rs_instance_coverage"] = dict(mean=float(covi.mean()), max=float(covi.max()),
                                                             zero_frames=int(np.sum(covi == 0)))
                    d[s]["iou_geom_body_vs_rs_instance"] = float(inter / max(1, uni))
                    d[s]["pixels_only_geom_body"] = int(np.logical_and(mg, ~mi.astype(bool)).sum())
                    d[s]["pixels_only_rs_instance"] = int(np.logical_and(mi, ~mg.astype(bool)).sum())
            # finger / link visibility: which robot bodies appear at all in the agentview segmentation (frame sample)
            sim = r256.env.sim
            bodies = set()
            for t in np.linspace(0, len(actions) - 1, 8).astype(int):
                s_idx = min(t + 1, len(states) - 1)
                r256.env.regenerate_obs_from_state(states[s_idx])
                seg = r256.masker.segment("agentview", 256)
                import mujoco
                gid = np.unique(seg[..., 1][seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)])
                for gg in gid:
                    b = sim.model.body_id2name(int(sim.model.geom_bodyid[gg])) or ""
                    if b.startswith(("robot0_", "gripper0_", "mount0_")):
                        bodies.add(b)
            d["robot_bodies_seen_agentview"] = sorted(bodies)
            d["robot_geom_ids_geom_body"] = int(len(r256.masker.geom_ids))
            d["robot_geom_ids_rs_instance"] = None if r256.masker.inst_ids is None else int(len(r256.masker.inst_ids))
            rep["demos"][dk] = d
            if dk == args.demos[0]:
                # visualisation: 10 frames
                idx = np.linspace(0, len(actions) - 1, 10).astype(int)
                rows = []
                for t in idx:
                    tiles = []
                    for _, s in rc.CAMS:
                        o = cv2.resize(orig[s][t], (256, 256), interpolation=cv2.INTER_NEAREST)
                        im = a256[f"{s}_rgb"][t]
                        ov = im.copy()
                        m = a256[f"{s}_mask_geom_body"][t].astype(bool)
                        ov[m] = (0.45 * ov[m] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
                        tiles += [o, im, ov]
                    row = np.concatenate(tiles, axis=1)
                    row = np.ascontiguousarray(row[::-1] if rep["stored_image_convention"] == "opengl" else row)  # upright
                    cv2.putText(row, f"t={t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    rows.append(row)
                for i in range(0, 10, 5):
                    cv2.imwrite(str(args.out / f"vis_{dk}_{i // 5}.png"), np.concatenate(rows[i:i + 5], axis=0)[..., ::-1])
                # storage test on this demo (agentview 256)
                rep["storage"] = storage_test(a256["agentview_rgb"], a256["agentview_robot_mask"], args.out)
    r128.close(); r256.close()
    (args.out / "pilot_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def storage_test(imgs, mask, out: Path):
    import h5py
    import cv2
    res = {}
    for name, kind in (("gzip4", "gzip"), ("jpeg95", "jpeg"), ("jpeg90", "jpeg")):
        p = out / f"store_{name}.h5"
        t0 = time.time()
        with h5py.File(p, "w") as f:
            if kind == "gzip":
                f.create_dataset("x", data=imgs, chunks=(1,) + imgs.shape[1:], compression="gzip", compression_opts=4)
            else:
                q = int(name[-2:])
                enc = [np.frombuffer(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], np.uint8)
                       for im in imgs]
                dt = h5py.vlen_dtype(np.uint8)
                ds = f.create_dataset("x", (len(enc),), dtype=dt)
                for i, e in enumerate(enc):
                    ds[i] = e
            f.create_dataset("m", data=mask, chunks=(1,) + mask.shape[1:], compression="gzip", compression_opts=4)
        tw = time.time() - t0
        t0 = time.time()
        with h5py.File(p, "r") as f:
            if kind == "gzip":
                back = f["x"][()]
            else:
                back = np.stack([cv2.imdecode(b, cv2.IMREAD_COLOR)[..., ::-1] for b in f["x"][()]])
            m = f["m"][()]
        tr = time.time() - t0
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(imgs), 32)
        t0 = time.time()
        with h5py.File(p, "r") as f:
            for i in idx:
                x = f["x"][int(i)]
                if kind != "gzip":
                    x = cv2.imdecode(x, cv2.IMREAD_COLOR)
        trr = time.time() - t0
        res[name] = dict(bytes_total=p.stat().st_size, bytes_per_frame_rgb_plus_mask=p.stat().st_size / len(imgs),
                         write_s=round(tw, 3), full_read_s=round(tr, 3), random32_read_s=round(trr, 3),
                         psnr_vs_raw=psnr(back, imgs), mask_exact=bool(np.array_equal(m, mask)))
        p.unlink()
    res["raw_bytes_per_frame_rgb"] = int(imgs[0].nbytes)
    return res


if __name__ == "__main__":
    main()
