# data256: LIBERO-Gen re-rendered at 256×256 + robot masks (stage 1)

SSH executor, 2026-10-15 (UTC). Scripts `tools/data256/` (this commit). Output `/data/guanchenhao/ts_bpp/data/canonical_256/`
(NAS; same relative paths as `canonical/`, which is untouched). Machine: 0414 (`di-20260414171222-n5wzl`), 8 GPUs, EGL.

## 1. Result

| | value |
|---|---|
| task files | **495** (Chain 10 test + 311 train, Combination 10 test + 164 train) |
| demos | **12 875** (all 50 of each held-out file = 1000; R1 train + val 20 + 5 per training task = 11 875) |
| frames | **2 814 489** (= planned; every demo's T equals its manifest length) |
| failures | **0** demos, **0** job errors |
| disk | **548.0 GB** (511 GiB) incl. the copied original keys; ≈ 195 KB / frame |
| wall time | 08:47 → 11:36 UTC (2 h 49 min, incl. one restart, §5) |
| worker time | 99.3 worker-hours (48 workers = 6 per GPU) |

| group | files | demos | frames | bytes |
|---|---|---|---|---|
| Chain test | 10 | 500 | 159 125 | 30.6 GB |
| Combination test | 10 | 500 | 98 715 | 20.1 GB |
| Chain train (R1) | 311 | 7 775 | 1 812 066 | 346.9 GB |
| Combination train (R1) | 164 | 4 100 | 744 583 | 150.4 GB |

Stage 2 (all 50 demos of every training task, appended to the same files): see §8 (Combination done, Chain in progress).

### Per-demo file content
Every rendered demo keeps **all original keys and attributes** (`actions, abs_actions, states, robot_states, rewards, dones,
obs/{agentview_rgb, eye_in_hand_rgb, ee_pos, ee_ori, ee_states, gripper_states, joint_states}`, attrs `model_file,
init_state, num_samples, seed`), plus

| key | dtype / shape | storage |
|---|---|---|
| `obs/agentview_rgb_256`, `obs/eye_in_hand_rgb_256` | uint8 (T, 256, 256, 3) | chunk (1, 256, 256, 3), gzip 4 |
| `obs/agentview_robot_mask`, `obs/eye_in_hand_robot_mask` | uint8 0/1 (T, 256, 256) | chunk (1, 256, 256), gzip 4 |
| attrs (demo and `data`) | `render_resolution=256`, `mask_source='geom_body'`; demo `render_state_mapping` | |

`data` group attributes are copied too; `num_demos` / `total` count the demos present (stage 1: 25 per training file).
Images keep the stored flip convention (robosuite `IMAGE_CONVENTION='opengl'`, as `macros_image_convention`).

## 2. Method

* **No action replay.** Each frame is `set_state(stored state)` + `forward` + offscreen render (EGL, robosuite 1.4.0,
  MuJoCo 3.3.0) through BPP's `ControlEnvForRunner`, the demo's model XML (assets relocated as in the k8 sidecar).
* **Time mapping** (verified): BPP's `create_dataset.py` stores `states[t]` = state *before* action t and
  `obs[t]` = observation *after* it, so frame t ← `states[t+1]` (offset scan on the pilot: offset +1 best, e.g.
  frame 60 agentview 34.97 dB vs 30.96 / 30.44 dB at offsets 0 / +2). All 12 875 demos were detected as post-action.
  The last frame's post-action state is not stored: it is rendered from `states[T-1]` (pilot: 35.4 / 32.9 dB
  agentview / eye-in-hand, vs 32.3 / 20.4 dB for one extra `env.step(actions[T-1])`).
* **Mask = `geom_body`**: MuJoCo segmentation render `(objtype, objid)`; robot iff objtype is geom and the geom's body
  is in the `robot0_*` / `gripper0_*` trees of the live sim → links 0–7, hand, both fingers (65 geoms); the mount /
  pedestal is excluded. No dilation.
  * Also tried robosuite's instance grouping (`rs_instance`): same 65 geoms, but robosuite reads objid without checking
    objtype, so it adds ≈ 6 % stray pixels (64 500 on the pilot demo, IoU 0.94–0.96) — rejected.
* **Storage**: pilot comparison on one demo (135 frames, agentview + mask): gzip-4 80 KB/frame, full read 0.20 s,
  32 random frames 0.10 s, lossless; JPEG q95 19.5 KB/frame, 0.25 s / 0.10 s, 43.3 dB. **gzip chosen (PI)**: no
  train/eval mismatch (the online env returns raw pixels), disk is not a constraint (NAS 9.5 PB free).

## 3. Fidelity: 256 → INTER_AREA 128 vs the stored 128 rgb (PSNR, dB)

Per-demo median PSNR (distribution over demos):

| camera | p1 | p5 | p25 | p50 | p75 | p95 |
|---|---|---|---|---|---|---|
| agentview | 32.9 | 33.2 | 33.7 | 34.2 | 34.5 | 34.9 |
| eye_in_hand | 31.9 | 32.3 | 33.0 | 33.9 | 36.4 | 38.8 |

Per-demo minimum PSNR: agentview p5 32.4 / p50 33.3; eye_in_hand p5 26.7 / p50 31.0.
Frames below 30 dB: **agentview 256 (0.009 %)**, one per demo, and every inspected one is the last frame (the
`states[T-1]` approximation); **eye_in_hand 6 517 (0.23 %) in 3 557 demos**, almost all mid-trajectory (sample of 40
demos: 86 eye-in-hand vs 3 agentview frames, 80 middle / 9 last).

* Rendering the stored states at 128 directly gives ≈ 35 dB, not bit-exact (pilot: 0 identical frames; 83 % of
  pixels differ, only 6 % by more than 10 levels, spread over the whole image; the same state rendered twice IS
  identical) → a renderer / GPU / driver difference from the authors' machine, not a replay error (a flipped image
  scores 9–12 dB, a one-step time offset 27–31 dB).
* Likely cause of the eye-in-hand dips (not proven): the stored images were taken right after `mj_step`, whose body
  poses lag the stored qpos by one physics sub-step (see §6); the wrist camera moves with the hand, so fast hand
  motion shows up there. Our frames are rendered at exactly the stored states.
* Worst demos (eye-in-hand min, agentview min): `put_the_bowl_on_the_plate_5` demo_18 15.9 / 33.8;
  `put_the_bowl_in_front_of_the_stove_and_then_put_the_wine_bottle_on_the_cream_cheese` demo_39 16.6 / 32.9;
  `open_the_middle_drawer_of_the_cabinet` demo_31 17.2 / 25.3; `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` demo_14 18.5 / 31.5.

## 4. Mask coverage (share of pixels per frame)

| camera | per-demo mean: p5 / p50 / p95 | per-demo max: p50 / max | per-demo min: p1 / p50 | empty frames |
|---|---|---|---|---|
| agentview | 8.9 % / 11.2 % / 13.4 % | 14.5 % / 20.7 % | 4.9 % / 6.0 % | **0** |
| eye_in_hand | 18.3 % / 18.5 % / 18.7 % | 19.1 % / 23.7 % | 17.4 % / 18.0 % | **114** |

* The 114 empty eye-in-hand masks are all in ONE demo (`put_the_bowl_on_the_stove_10` demo_8, frames 23–136 of 281):
  the wrist camera is inside the cabinet geometry, the stored 128 image is also uniformly dark — correct.
* Pilot check of which robot bodies appear in agentview: `robot0_link0…link7`, `gripper0_right_gripper`,
  `gripper0_leftfinger`, `gripper0_rightfinger` (fingers and all links covered); `mount0_*` correctly excluded.
* Visual check: 10 frames (orig 128 | 256 | 256 + mask) in `results/data256/vis_demo_0_*.png`.

## 5. Run notes / deviations

1. **Scripts in `tools/data256/`** of TS-BPP (not in the BPP upstream tree), per the PI's correction.
2. **R1 demo lists**: `audit/bpp_r1_*_seed0_20261001/preparation.json` and the chain311 `prepared_run/preparation.json`
   only carry counts (train_demos / val_demos); the uid lists come from the same runs' `selection.json`
   (`runs/bpp_r1_{chain311_7epochs,combination164_13epochs}_seed0_20261001/selection.json`, train + validation uids,
   counts match: 7 775 / 4 100).
3. **env_wrapper switch** (§6): implemented as an opt-in wrapper `tools/data256/robot_mask_env.py` around BPP's
   `ControlEnvForRunner`, NOT as an edit of `$BPP_ROOT/.../env_wrapper.py` (upstream tree, imported by running jobs).
4. **Restart at 10:16 UTC**: with direct chunked HDF5 writes to the NAS, 40 of 48 workers sat in uninterruptible IO
   wait (one file took 83 min; CPU 92 % idle). Fix: each file is built on `/dev/shm` and copied to the NAS in one
   sequential write (2–4 s per file), then renamed atomically. The 48 interrupted jobs (claims + 47 partial NAS
   temp files) were removed and re-run from scratch; the 233 finished files were kept. No output was produced by
   the interrupted jobs.
5. Machines: only 0414 GPUs were used (1012's GPUs were all taken by another user's job; 1010 had partly busy GPUs and
   lacks the `/data/guanchenhao` / `/home/guanchenhao` links). CPU-only (OSMesa) rendering was not used: a different
   renderer would not match the EGL frames.

## 6. Online masks (`robot_mask_env.py`) — offline/online equivalence

`RobotMaskEnv(ControlEnvForRunner(...), robot_masks=True)` adds `agentview_robot_mask` / `eye_in_hand_robot_mask`
(uint8 0/1, oriented like the wrapper's returned images, i.e. `offline_mask == online_mask[::-1]`) to every
`reset()` / `step()` observation. Verified on the pilot demo (`pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box`
demo_0, 135 steps, `tools/data256/verify_online_mask.py`):

| check | agentview | eye_in_hand |
|---|---|---|
| online (`forward_before_mask=True`) vs offline path at the SAME sim state | **135 / 135 identical** | **135 / 135 identical** |
| online default (no forward) vs offline at the same state | 7 / 135 identical (others: a few to tens of edge px) | 12 / 135 identical (same) |
| online after action replay vs stored offline masks | 0 / 135 (mean 382 px) | 0 / 135 (mean 105 px) |

* After `mj_step`, MuJoCo's body poses are those of the last sub-step's start (one 2 ms sub-step behind qpos);
  `mj_forward` makes them consistent — that is what the offline path (`set_state` + `forward`) does. Default
  `forward_before_mask=False` keeps the masks pixel-aligned with the images the env returns; `True` gives masks
  identical to the offline data path.
* Action replay does not reproduce the stored states (max |Δstate| 3.55 over the demo, 0.099 at the first step), which
  is why the offline data is rendered from the stored states.

## 7. Files

* `tools/data256/`: `render_core.py` (state → frames + masks), `robot_mask.py` (both mask methods), `render256.py`
  (plan / worker / status; claim files make it multi-host and restartable), `launch_workers.sh`, `pilot.py`,
  `diag_align.py`, `summarize.py`, `inspect_outliers.py`, `robot_mask_env.py`, `verify_online_mask.py`.
* `docs/collaboration/results/data256/`: `summary_r1.json` (all distributions), `pilot_report.json`,
  `verify_online_mask_demo0.json`, `vis_demo_0_{0,1}.png`, `empty_mask_demo_8_t80.png`.
* On the NAS: per-job results `canonical_256/_results/*.json` (per-demo PSNR / coverage / timing), job list
  `canonical_256/_jobs/jobs_r1.json`, worker logs `k7/data256/logs/`.

## 8. Stage 2: all 50 demos of every training task (appended to the stage-1 files)

* Sources: `canonical/` keeps only the 25 R1 demos of a training task. Combination: the full 50-demo files are in
  `data/canonical_fulldata50/` (164 files). Chain: the original 50-demo files were no longer on the NAS or the A100;
  they are re-fetched from the Hub (`austinpatel/libero_gen_goal_chain_hdf5`, through `hf-mirror.com`, since
  huggingface.co is unreachable from the volc machines) at the revision recorded in each canonical manifest and
  verified against the manifest's `source_sha256` (`tools/data256/fetch_full_sources.py`, 311 files ≈ 340 GB,
  into `data/source_fulldata50/libero_gen_goal_chain_hdf5/`).
* `render256.py plan --stage full_combination|full_chain` reads the full source, checks its demo keys equal the
  manifest's `source_demo_names`, and appends to the canonical_256 file of the same canonical path; the 25 stage-1
  demos are kept (skipped), the other 25 are rendered. Check on one file: the 25 canonical demos are identical
  (states, actions, 128 rgb) to the same-named demos of the full source; after the append the file holds 50 demos and
  the stage-1 256 data is byte-identical (sha1 of `demo_0/obs/agentview_rgb_256` unchanged).

### Combination (done, 2026-10-15 11:58 → 12:57 UTC)

| | value |
|---|---|
| files | 164 (each now 50 demos) |
| demos rendered / kept from stage 1 | 4 100 / 4 100 |
| new frames | 745 100 |
| failures | 0 |
| Combination training files on disk | 300.9 GB (was 150.4 GB) |
| PSNR per-demo median, p50 (p5) | agentview 33.6 (33.0); eye_in_hand 33.1 (32.0) dB |
| frames < 30 dB | agentview 123 (one per demo, last frames); eye_in_hand 2 858 in 1 559 demos |
| mask coverage per-demo mean, p50 | agentview 11.6 %; eye_in_hand 18.5 %; empty frames 0 |

### Chain (in progress)

Download running (3 of the first 110 files failed after 8 attempts on mirror connection drops; the server-side waiter
`k7/data256/wait_chain_stage2.sh` re-fetches failed files for up to 5 more rounds, then plans `full_chain` and starts
the render workers once every file is verified). Results will be added here.
