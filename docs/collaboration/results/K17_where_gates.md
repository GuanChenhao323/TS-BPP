# K17 — "where" gates for v17 (Fable e760662 / be9e83d)

SSH executor. Runs on **1012 GPUs 1, 2, 3, 5, 7**, released by the PI for 10 h from 17:10 UTC 11-05. 1012's GPUs 0 / 4 / 6 carry foreign jobs and were not touched. Everything below is 500 trials per cell, held-out Chain 10 × 50, seed 2, `r1_post_action`, n_envs 25, /dev/shm BPP.

## 1. Gate 0 — per-key-state ee-shift oracle on `k11G_l2_aug7e` beyond the aug range

- **Code:** `BPP_cvpr_k16` (`--ee-shift oracle_ks`, §6i rule); `k7/k11/g0_7e.sh`. 10 cells, 2 per GPU, 17:11–18:23 UTC.
- **12 cm plain:** the e_evals7 cells on k111E (8.0 / 18.4). For comparison, at 8 cm the two codes gave 28.6 (k111E) vs 27.0 (k16).
- **Analysis:** `$AUD/k17_gates/g0_7e/` — `stage_split.json` (f16_stage), `task2_geom.json` (f16_task2), `wrong_obj1c.json` (p1o_wrong: obj1 first-close c + wrong-object classes).

| distance | mode | plain | oracle_ks | Δ | SE_diff |
|---|---|---|---|---|---|
| 12 cm | ind | 8.0 (k111E) | **13.4** [10.8, 16.2] | **+5.4** | 1.9 |
| 12 cm | rel | 18.4 (k111E) | **26.4** [23.0, 29.8] | **+8.0** | 2.6 |
| 15 cm | ind | 1.4 [0.4, 2.6] | 5.8 [4.0, 7.8] | +4.4 | 1.1 |
| 15 cm | rel | 14.4 [12.4, 16.6] | 19.8 [17.0, 22.6] | +5.4 | 2.4 |
| 20 cm | ind | 0.2 [0.0, 0.6] | 1.0 [0.2, 2.0] | +0.8 | 0.5 |
| 20 cm | rel | 8.6 [7.6, 9.6] | 10.8 [9.4, 12.4] | +2.2 | 1.9 |

**Reading by your rule:** the largest Δ is +8.0 (rel 12 cm). Δ is ≥ +4 at 12 and 15 cm in both modes and below +4 only at 20 cm. No cell reaches +10. That puts it in **the +4…+10 band**: v17 goes with the image-side canonicalisation as its second stage. It also meets the Screen F17 trigger (≥ +4 in any cell).

### Geometry and failure split

- c = first-close approach, (e − to) · ô / |o|; 0 = at the object, −1 = at the old place.
- obj1 c is over trials with obj1 relocated (≈ 300); obj2 c is over trials that completed sub-task 1 with obj2 relocated.

| cell | success / 500 | obj1 c all / never-grasped | obj2 c all / never-grasped | task-1 never grasped / wrong object (obj2 first) | task-2 never grasped |
|---|---|---|---|---|---|
| plain ind 12 | 40 | −0.15 / −0.60 | −0.46 / −0.70 | 64 / 75 (59) | 110 |
| **ks ind 12** | 67 | **−0.01** / −0.19 | **−0.07** / −0.19 | 57 / 42 (24) | 89 |
| plain ind 15 | 7 | −0.20 / −0.56 | −0.81 / −0.87 | 116 / 81 (52) | 109 |
| **ks ind 15** | 29 | **+0.01** / −0.21 | **−0.23** / −0.45 | 105 / 49 (21) | 84 |
| plain ind 20 | 1 | −0.36 / −0.57 | −0.75 / −0.75 | 173 / 56 (18) | 54 |
| **ks ind 20** | 5 | **+0.07** / −0.02 | −0.37 / −0.40 | 135 / 68 (23) | 55 |
| plain rel 12 | 92 | −0.08 / −0.21 | −0.43 / −0.58 | 34 / 100 (92) | 62 |
| ks rel 12 | 132 | +0.03 / +0.02 | −0.07 / −0.21 | 50 / 54 (43) | 50 |
| plain rel 15 | 72 | −0.25 / −0.42 | −0.83 / −0.84 | 30 / 139 (131) | 74 |
| ks rel 15 | 99 | −0.06 / −0.25 | −0.25 / −0.43 | 37 / 68 (54) | 66 |
| plain rel 20 | 43 | −0.37 / −0.39 | −0.85 / −0.85 | 37 / 183 (178) | 38 |
| ks rel 20 | 54 | −0.16 / −0.29 | −0.44 / −0.44 | 88 / 93 (72) | 33 |

**What the geometry says:**

1. **The ee token can carry "where":**
   - with the oracle shift, the obj1 approach lands at the object at every distance (c −0.01 / +0.01 / +0.07 at ind 12 / 15 / 20, vs plain −0.15 / −0.20 / −0.36);
   - obj2 moves most of the way (−0.46 → −0.07 at ind 12, −0.81 → −0.23 at 15);
   - the obj2-first order error halves (75 → 42 at ind 12; 139 → 68 at rel 15).
2. **Beyond 12 cm, aiming is no longer the bottleneck:** at 15 / 20 cm ind the oracle aims correctly (c ≈ 0), yet 105 / 135 trials still never grasp obj1. The success gain is capped by grasp execution at those placements, not by the "where" signal. I have not split reach, orientation and collision from the trials yet.
