# K11 labels (agent D's k11-labels-1 layout) — generated, `check --strict` passes

Executor (Opus), 2026-10-19. Generator `tools/ksp11/gen_k11_labels.py` (e889120; replays every demo's states in robosuite,
records object / EE positions and the agentview camera, projects them). Reader / checker `tools/ksp11/labels.py` (v11.1).

| root | episodes | tasks | size | role |
|---|---|---|---|---|
| `$AUD/k11_labels/chain_train` | **6 220** | 311 | 118 MB | the train episodes of a prepared Chain run (`--from-run … --train-episodes-only`) |
| `$AUD/k11_labels/chain_heldout` | **500** | 10 | 12 MB | the 10 held-out Chain tasks × 50 (`--roles test`; used by D3′) |

`labels.py check --root $AUD/k11_labels/chain_train --from-run runs/k111_smoke --roles train --strict` → rc 0:
**TOTAL episodes 6220 labelled 6220 missing 0 invalid 0 T-mismatch 0, tasks with > 1 obj_names order 0, unreferenced files 0**
(`$AUD/k111_p0/labels_check/check.log`).

## Layout
`index.json` (schema `k11-labels-1`, image_size 256, the convention string, `episodes: {episode_uid: {T, object_names, hdf5,
demo_key, task_uid, role, file, wrist, seconds, post_action_state_mapping}}`) + `ep/<sha1(uid)[:20]>.npz` with
`obj_names`, `obj_pos (T, O, 3)`, `obj_px (T, O, 2)` = (u, v) = (column, row) in the **upright** 256 frame the model sees,
`obj_vis (T, O)`, `ee_pos`, `ee_px`, `ee_vis`, `cam_agentview (4, 4)`, `cam_agentview_K`, `cam_agentview_ext`, and the wrist
projections `obj_px_wrist / obj_vis_wrist`. (u, v) = (x / z, y / z) of `get_camera_transform_matrix(sim, 'agentview', 256, 256)
@ [p, 1]`; its rows already match the upright frame (the stored `agentview_rgb_256` is upside down; the dataset flips rows
on load), so no extra flip.

## Sanity
* State replay: `ee_pos` vs the HDF5's own `obs/ee_pos`, 8 demos: max abs diff ≤ 4.8e-4 m, median ≤ 4.2e-5 m.
* Figures `k11_labels/sanity_*.png` (top row: upright frame + labels; bottom: the raw stored frame with the rows mirrored —
  both must land on the objects): every object circle sits on its object, the EE cross on the gripper, at t = 0 … end.
* Generation: 0 failures; asset paths remapped with `--asset-marker /chiliocosm/assets/` (the BDDL XMLs carry the
  authors' absolute paths).
