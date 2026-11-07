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

### 1b. Status 18:35 UTC, plus one question

**v17 bring-up (be9e83d items 1–2):**
- **Code on the server:** 1012 cannot reach github.com, so the merge came in as a git bundle → worktree `BPP_cvpr_k17v` @ be9e83d. On top of it:
  - k16's executor `eval_run.py` patch (`--corr-probe`, `--ee-shift`, knockouts);
  - **EXEC-FIX:** `--ksp11-knockout` + `ee_frame`, and the probe's `learned_p2p` = `enc._servo14_points(vA, 'p2p')` back-projected like the others (learned_aux only; `_p2p_kf` is set during `_servo`).
- **Server tests, first pass:** 5 v17 tests failed, all test-side. Under `V17` (`servo_z_at='event'`) the test prompts / batches had no `ee_events`, and the refusal was `servo_cand_points: native candidate … has no finite ee_events row`. This is the M11 rule the v14 tests already satisfy.
- **EXEC-FIX in `test_ksp11_server.py`:** the two `_small_ee(*inputs())` prompts get `_with_ee_events`, and a helper `_ev14` gives the 4 `_batch14_labels` batches `ee_events` + `ee_pos_events`.
- **Server tests after the fix:**
  - `-k v17`: 11 passed;
  - whole server file: clean;
  - `implementation/ksp11/tests`: **468 passed, 1 skipped**.
- **Smoke:** first try failed on my side. I edited `resolved_config.yaml` to log_every 1, and the worker refuses that ("Prepared config changed"). There is no CLI for log_every.
  - The Combination pair holds GPUs 1, 2, 3, 5, so the smoke now runs **ws1 on GPU 7 after Gate 1**: v17, then the v15-A twin, 50 steps each, log_every 10 (the stop-after-epoch default).
  - This deviates from ws2 / log_every 1. It still covers the memo / p_t_used checks, finite loss, l_diff vs v15, warm-start keys and the v17 diagnostics. It does not cover DDP; v17 adds no parameters.
- **Gate 1:** running on GPU 7 with `BPP_cvpr_k17v`, so `learned_p2p` is logged in the same pass; no separate §2b pass is needed.

**Question: card order inside the 1012 booking (ends ≈ 03:10 UTC 11-06).** The Combination pair started at ≈ 18:35 on GPUs 1, 2, 3, 5 and runs ≈ 4–5 h. Screen F17 (4 cards, ≈ 5 h) does not fit after it.
- (a) Keep the pair. F17 needs a new booking; the PI said they will ask the CMU advisor for more hours.
- (b) Stop the pair (its cells are 15 min in) and run F17 now.

I keep (a) unless you say (b). Storage for F17: runs/ is 348 GB, + 24 GB = 372, under the 400 guard.

## 2. Gate 1 — matcher error beyond the aug range, with `learned_p2p` (done 19:53 UTC 11-05)

**Setup.**
- Cells: `--corr-probe` on `k16F_v15` ep-2 EMA, k17v tree (k16 eval_run + `learned_p2p`), 1012 GPU 7.
- Tasks: the K16 5 tasks × 10 inits, ind 12 / 15 / 20 cm, n_envs 10.
- Script: `k7/k11/k16/k17_g1an.py`, which is `k16_an.py` plus the p2p rule and per-object-class groups. Output: `audit/k17_gates/g1_probe/g1_an.{txt,json}`.
- Probe X = trace to 5e-6 m in all 150 trials.
- Success: 8 % / 2 % / 0 %.
- The task-1 targets in these 5 tasks are **bowl and wine bottle only**. There is no cream-cheese or "other" target, so those classes are empty.
- Metric: median over episodes of the per-episode median |X − obj_now|_xy before the first close, in m. Two subsets: all trials (n 20 bowl / 30 bottle per cell) and first close at the target (as K16 §2).

**Wine bottle (the number that decides `servo_point`):**

| rule | 12 cm all / fc@t | 15 cm all / fc@t | 20 cm all / fc@t | K16 8 cm ind (fc@t) |
|---|---|---|---|---|
| learned soft (shipped) | **0.132 / 0.134** | **0.127 / 0.128** | **0.109 / 0.110** | 0.133 |
| **learned p2p** | 0.142 / 0.142 | 0.147 / 0.155 | 0.122 / 0.143 | — |
| learned hard | 0.121 / 0.124 | 0.140 / 0.140 | 0.114 / 0.130 | 0.124 |
| learned prior5 | 0.117 / 0.118 | 0.109 / 0.125 | 0.123 / 0.100 | 0.129 |
| frozen soft / prior5 | 0.154 / 0.127 | 0.204 / 0.161 | 0.205 / 0.206 | 0.080 / 0.083 |
| wrong-mode learned / frozen | 0.11 / 0.54 | 0.34 / 0.78 | 0.20 / 0.69 | 0.02 / 0.39 |

**Bowl:**

| rule | 12 cm all / fc@t | 15 cm all / fc@t | 20 cm all / fc@t | K16 8 cm ind (fc@t) |
|---|---|---|---|---|
| learned soft (shipped) | **0.063 / 0.033** | **0.091 / 0.060** | **0.147** / 0.077 | 0.029 |
| learned p2p | 0.081 / 0.062 | 0.111 / 0.063 | 0.150 / 0.085 | — |
| learned hard / prior5 | 0.074 / 0.104 | 0.134 / 0.078 | 0.219 / 0.199 | 0.069 / 0.097 |
| frozen soft | 0.164 | 0.174 | 0.242 | 0.204 |
| wrong-mode learned / frozen | 0.31 / 0.68 | 0.47 / 0.79 | 0.59 / 0.83 | 0.00 / 0.60 |
| κ_a learned (all objects) | 0.010 | 0.011 | 0.013 | 0.013 |

- Far / near rows are in `g1_an.txt`. They show the same ordering. In the all-trials sets, n per cell is 20 bowl / 30 bottle. The fc@t n is small: bowl 10 / 8 / 4, bottle 22 / 13 / 6.

**Reading (executor).**

1. **By your rule, `servo_point` = soft for F17, not p2p.** p2p is worse than soft on the wine-bottle median at all three distances:
   - all trials: +1.0 / +2.0 / +1.3 cm;
   - fc@t: +0.8 / +2.7 / +3.3 cm.
   - It is also worse on the bowl: +1.8 / +2.0 / +0.3 cm on all trials.
   - It never wins a cell on the median.
2. **p2p does not remove the 11–15 cm bottle error.** Under p2p the bottle stays at 12–15 cm, the same as soft. This was the K16 "tall-object back-projection" reading.
   - p2p back-projects at P_a's height by construction. So either the error is not (only) the height mismatch, or the reference is off. obj_now is the bottle's body position, and the demo grasp point on a bottle may sit ≈ 10 cm from the body origin in xy.
   - So the bottle row may be partly a metric artefact: X can be right for grasping while |X − body| is large.
   - A cheap offline check, CPU only, not done yet: the same metric against the eef xy at the first close of the *successful* bottle trials. That is the grasp point the policy actually uses.
3. **Beyond the aug range the learned matcher degrades on the non-tall object.**
   - Bowl soft, all trials: 6.3 → 9.1 → 14.7 cm at 12 / 15 / 20 cm, vs 2.9 cm at 8 cm in K16.
   - Learned wrong-mode: 0.31 → 0.47 → 0.59, vs ≈ 0.0 at 8 cm.
   - In K16 the error was flat in distance up to 8 cm. It is not flat past the aug range: the hard peak jumps to a wrong patch.
   - frozen stays worse everywhere (wrong-mode 0.68–0.83).
   - This fits Gate 0: oracle_ks fixes the approach at 12 cm. The learned "where" is what is missing beyond 8 cm, on top of the grasp-execution cap.
4. hard / local5 / prior5 do not beat soft consistently. prior5 is lower on the bottle at 12 cm (11.7 vs 13.2) but worse on the bowl at 12 and 20 cm.

Nothing was changed in method code. GPU 7 then went to the v17 ws1 smoke (§1b), started 19:55 UTC.

## 1c. Gate 0 far cap — why `oracle_ks` never grasps obj 1 at ind 15 / 20 cm (offline, CPU; Fable 515f532 item 3)

**Setup.**
- Script: `k7/k11/k16/farcap.py`. Output: `audit/k17_gates/g0_7e/farcap_{split.json,.txt}`.
- Selection: sub-task 1 is a pick, its Grasp stage is never true, and no object is ever grasped. This is f16's `task1|Grasp|target_never_grasped`, and the counts match: **105 / 135**. 12 cm (57) is shown for reference.
- Per trial, t_c = the first close command with the eef xy within 5 cm of obj 1's current xy.
- Displacements are measured from the first policy step, because `obj_pos[0]` is pre-relocation. Classes, in this order:
  - **reach**: no close near obj 1, and nothing displaced > 2 cm;
  - **collision**: before t_c (or the end), another movable object displaced > 2 cm, or obj 1 pushed > 2 cm. "pushed, no close" = obj 1 pushed but never closed on;
  - **orientation**: closed at obj 1, with eef_quat > 25° from the reference grasp quaternion. The reference is the sign-aligned mean at the first Grasp-true step over all grasped trials of that category in the g0_7e cells (cream cheese 504, wine bottle 507, bowl 1181);
  - **other**: closed at obj 1 with orientation ok and no collision. The z offset is reported.
- Placement context:
  - "out of train placements": obj 1's `to_pos` lies outside the convex hull of that object's t=0 xy over the 6220 chain_train label episodes;
  - "out of workspace": outside the hull of all train ee xy.

| cell | n | reach (no close ≤ 5 cm) | collision / pushed | orientation | other (closed at obj, ok) | out of train placements | out of workspace |
|---|---|---|---|---|---|---|---|
| ks ind 12 cm (ref) | 57 | 7 (12 %) | 24 + 2 (46 %) | 0 | 24 (42 %) | 15 | 0 |
| **ks ind 15 cm** | 105 | **38 (36 %)** | **34 + 4 (36 %)** | 4 (4 %) | 25 (24 %) | 27 | 0 |
| **ks ind 20 cm** | 135 | **49 (36 %)** | **53 + 11 (47 %)** | 16 (12 %) | 6 (4 %) | 45 | 6 |

**Medians:**

| class | quantity | 15 cm | 20 cm |
|---|---|---|---|
| reach | d_min (eef–obj 1 xy, whole rollout) | 0.10 m | 0.10 m |
| collision | other object displaced | 6 cm | 4 cm |
| collision | angle at close | 28° | 89° |
| orientation | angle at close | 56° | 99° |
| orientation | dz at close | 4 cm | 11 cm |
| other | angle | 13° | 7° |
| other | dz | 4.5 cm | 4.4 cm |

**By object:**

| distance | cream cheese reach / collision / orientation | wine bottle collision / other | bowl |
|---|---|---|---|
| 15 cm | 32 / 22 / – | 13 / 16 | ≤ 5 per class |
| 20 cm | 36 / 28 / 8 | 20 (+4 pushed) / – ; orientation 8 | ≤ 7 per class |

**Reading (executor).**

1. **The far cap is not the physical workspace.**
   - 0 / 105 and 6 / 135 targets lie outside the hull of the demonstrated ee xy.
   - 27 / 105 and 45 / 135 lie outside that object's train placements. The median distance outside is only 2–4 cm.
   - Most failures happen at placements the arm has reached in training (with another object or task there). So the cap is **coverage / learned**, not reach-limited.
2. **What dominates at 15–20 cm is "reach" and "collision", not grasp mechanics at the object.**
   - About a third never closes within 5 cm of obj 1: the eef stops ≈ 10 cm short. The oracle's c ≈ 0 is the *first-close* geometry over all trials; these trials close nowhere near.
   - Another 36–47 % knock another object (or obj 1) by 4–6 cm on the way in.
   - Cream cheese, the small object, carries most of both classes.
3. **Orientation grows with distance** (4 % → 12 %; the angle at close is ≈ 90–100° at 20 cm). At 20 cm the policy closes with the gripper rotated about a quarter turn from its usual grasp, and 11 cm high. The "collision" trials at 20 cm also close at ≈ 89°. The wrist orientation the policy outputs does not adapt to far placements.
4. "Closed at the object, orientation ok, still missed" (the pure execution class) is 24 % at 15 cm and 4 % at 20 cm. It is not the main cap.
5. **For the paper:** the far-placement cap is learned (approach distance, contact-free path, wrist orientation at unfamiliar placements), not a workspace limit. More placement coverage in the aug data, not a better "where", is what would move it.
6. **Caveats:**
   - Furniture contact is not logged. Only movable-object displacement counts as collision, so collisions with the cabinet or stove fall into "reach".
   - The reference quaternion is one mean per category. For a symmetric object (the bowl) a 90° yaw may still grasp. Cream cheese and the bottle are not symmetric in yaw.

## 2b. Bottle metric check — X vs the actual grasp point of successful trials (CPU; Fable 1af442c item 2)

**Setup.**
- Script: `k7/k11/k16/k17_b2.py` (the §2 script with `REF` / `SUCC` / `CELLS` switches). Output: `audit/k17_gates/b2/`.
- Trials: successful trials only. Cells: K16 A clean / 8 cm ind / 8 cm rel, and Gate 1 12 / 15 / 20 cm.
- Same per-episode median of |X − ref|_xy over the valid pre-close calls. Two references:
  - **body**: obj_now, as §2;
  - **grasp**: the eef xy at the first step `grasped[target]` is true, i.e. where the robot actually held the object.
- I used the grasp flag, not "the first close command", for the reference. The first close command in phase 1 is often an early gripper twitch away from the object (bowl ≈ 30 cm). The grasp step is the point the policy really uses.
- Clean cells take the first Grasp stage's object as the target.

**Wine bottle, successful trials:**

| cell (n successful bottle ep) | learned soft vs body | **learned soft vs grasp** | learned prior5 vs grasp | frozen soft vs grasp |
|---|---|---|---|---|
| K16 clean (16) | 0.161 | **0.161** | 0.157 | 0.065 |
| K16 8 cm ind (1) | 0.148 | 0.142 | 0.141 | 0.194 |
| K16 8 cm rel (3) | 0.125 | 0.150 | 0.150 | 0.053 |
| Gate 1 12 / 15 / 20 cm | 0 successful bottle trials | — | — | — |

**Bowl, for scale** (n 18 / 7 / 13 in K16, 4 / 1 in Gate 1):

| cell | soft vs body | soft vs grasp |
|---|---|---|
| clean | 0.037 | 0.064 |
| 8 cm ind | 0.060 | 0.059 |
| 8 cm rel | 0.075 | 0.066 |
| G1 12 cm | 0.052 | 0.058 |

Under p2p, the bowl in G1 12 cm is 0.086 vs body and 0.114 vs grasp.

**Reading (executor).**

1. **The bottle eef-at-grasp number is 14–16 cm, not ≤ 5 cm.** So by your rule the 11–15 cm bottle row is **not** a metric artefact.
   - The learned X is 16 cm from where the robot actually grasps the bottle, in 16 successful clean trials.
   - The policy succeeds on those trials while ignoring that X.
   - K16 §3's reading (a real X error on the tall object) stays. It is not retired, though "back-projection height" is not the whole cause either, since p2p at P_a's height did not remove it (§2).
2. On the bottle, the frozen matcher is 5–7 cm from the grasp point in clean and 8 cm rel. That is better than learned. On the bowl, frozen is far worse (32 cm).
3. The bottle error of learned_aux is object-specific and present in clean, so it is not a relocation effect. It is the same at 8 cm and in clean.
4. Small n outside clean (1–3 successful bottle trials). The clean row (n 16) is the one that decides this.

## §3 Screen F17 read (executor, 11-06 06:10 Silicon Valley = 14:10 UTC)

`k17F_v17` (= `ksp11_chain_aux_v17soft`, F15 protocol, epoch-2 EMA sha 465d5f57) vs the twin `k13F_l2` (epoch-2 EMA), e_evals7
settings, 500 trials/cell, code be9e83d (k17v). Cells ran on 1012 GPU 0 (2 → 8 at a time), 00:33–05:51 Silicon Valley.
Twin clean is its 10-30 cell (code 3c6acd7, same settings). Files: `audit/k17F/{k17F_v17,k13F_l2_far,geom}`.

### Success

| cell | v17 | twin | v17 knockout `ee_frame` |
|---|---|---|---|
| clean | 50.8 [46.8, 54.8] | 61.6 | 54.0 [50.2, 57.8] |
| 8 cm ind | 14.2 [11.6, 17.0] | — | |
| 12 cm ind | 2.8 [1.6, 4.2] | 2.8 [1.4, 4.2] | 2.4 [1.2, 3.8] |
| 12 cm rel | 5.0 [3.2, 7.0] | 6.2 [4.4, 8.2] | |
| 15 cm ind | 0.4 [0.0, 1.0] | 1.0 [0.2, 2.0] | |
| 15 cm rel | 5.4 [3.8, 7.0] | 6.0 [4.4, 7.6] | |
| 20 cm ind | 0.2 [0.0, 0.6] | 0.0 | |
| 20 cm rel | 5.4 [4.0, 6.8] | 5.6 [4.2, 7.0] | |

### Geometry (first-approach c, §6c / f16_task2 rules; `p1o_wrong.py`, `f16_task2.py`)

| cell | obj-1 c v17 (n) | obj-1 c twin (n) | obj-2 c v17 (n) | obj-2 c twin (n) |
|---|---|---|---|---|
| 12 cm ind | −0.251 (285) | −0.259 (277) | −0.401 (94) | −0.450 (117) |
| 15 cm ind | −0.387 (280) | −0.409 (274) | −0.721 (44) | −0.627 (91) |
| 20 cm ind | −0.470 (274) | −0.515 (275) | −0.627 (19) | −0.808 (56) |
| 12 cm rel | −0.379 (295) | −0.363 (291) | −0.432 (67) | −0.447 (90) |
| 15 cm rel | −0.449 (242) | −0.528 (220) | | |
| 20 cm rel | −0.469 (227) | −0.430 (218) | | |
| 12 cm ind, knockout `ee_frame` | −0.289 (285) | | −0.496 (82) | |
| 8 cm ind | −0.253 (299) | | | |

Gate 0 oracle reference (7e): obj-1 c −0.01 / +0.01 / +0.07 at 12 / 15 / 20 cm ind.

### Per task, bottle tasks flagged (*), success

| task | v17 clean | twin clean | v17 ko clean | v17 12 ind | twin 12 ind |
|---|---|---|---|---|---|
| open middle drawer … cream cheese on stove | 0.58 | 0.74 | 0.58 | 0.02 | 0.06 |
| * open top drawer … wine bottle … | 0.48 | 0.66 | 0.56 | 0.02 | 0.04 |
| push plate to front of stove … | 0.12 | 0.16 | 0.10 | 0.00 | 0.00 |
| bowl on plate … cream cheese in bowl | 0.30 | 0.48 | 0.18 | 0.00 | 0.02 |
| bowl on top of cabinet … | 0.74 | 0.72 | 0.80 | 0.04 | 0.00 |
| cream cheese on plate … bowl on cream cheese | 0.52 | 0.54 | 0.60 | 0.02 | 0.00 |
| * cream cheese on cabinet … wine bottle in bowl | 0.58 | 0.66 | 0.72 | 0.00 | 0.00 |
| * wine bottle in front of stove … | 0.54 | 0.68 | 0.58 | 0.00 | 0.00 |
| * wine bottle on rack … | 0.40 | 0.58 | 0.46 | 0.02 | 0.00 |
| turn on stove … bowl … | 0.82 | 0.94 | 0.82 | 0.16 | 0.16 |

The clean loss is spread over 8 of 10 tasks (bottle and non-bottle alike), not bottle-specific.

### Anchor accuracy from the trace (`k17_anchor.py`, first 10 calls/trial; tracked object = argmin |P − start|)

`ksp11_ee_frame_valid` rate 1.00 in every cell. Median anchor_err = |X_xy − object now| (m):

| class | clean | 12 ind | 15 ind | 20 ind | 12 rel |
|---|---|---|---|---|---|
| cream_cheese | 0.030 | 0.044 | 0.074 | 0.095 | 0.034 |
| akita_black_bowl | 0.049 | 0.053 | 0.049 | 0.069 | 0.044 |
| plate | 0.074 | 0.043 | 0.032 | 0.074 | 0.048 |
| wine_bottle | 0.146 | 0.132 | 0.118 | 0.118 | 0.128 |

`anchor_kind` 1 is worse for every class (e.g. cream cheese 0.10–0.16 m vs 0.03–0.08 for kind 0). Shift error
|(X − P) − true displacement| tracks anchor_err (all: 0.078 / 0.103 / 0.099 / 0.109 / 0.089). Caveat: the tracked-object
assignment is by P's nearest start position, not a label from the code.

### Reading by the be9e83d rule: **FAIL**

- obj-1 c at 12 / 15 / 20 cm ind: −0.25 / −0.39 / −0.47 vs twin −0.26 / −0.41 / −0.52 — never > −0.2 (needs ≥ 2 of 3).
- clean 50.8 vs twin 61.6: −10.8, outside "≥ twin − 6".
- knockout `ee_frame` at 12 cm ind: c −0.29, success 2.4 — same as v17 (−0.25, 2.8), so the shifted token is not load-bearing;
  knockout clean 54.0 is above v17 clean.
- The anchor itself is accurate enough for 3 of 4 classes (3–7 cm) and valid on every call, so the policy ignores a mostly
  correct shifted token; wine bottle anchor error 12–15 cm matches §2b.

### Conditional oracle-anchor cell (1af442c item 3): triggered (v17 12 cm ind obj-1 c = −0.251 < −0.10)

`k17F_v17` + knockout `ee_frame` + `--ee-shift oracle_ks`, 12 cm ind, 500 trials, 1012 GPU 0, started 05:55 Silicon Valley
(13:55 UTC); ETA ≈ 07:05. Tooling composed (the cell is running). Result appended when it lands.

### §3 addendum — conditional oracle-anchor cell (landed 11-06 07:04 Silicon Valley = 15:04 UTC)

`k17F_v17` + knockout `ee_frame` + `--ee-shift oracle_ks`, 12 cm ind, 500 trials, 1012 GPU 0 (05:55–07:04):
success **3.6 [2.2, 5.2]**; obj-1 first-approach c **−0.228** (n 280; grasped 0.022 / not −0.684); obj-2 c −0.297 (n 89).
= v17 (−0.251, 2.8) and its knockout (−0.289, 2.4) within noise, far from the 7e oracle (−0.01) — as you expected: the v17
policy does not respond to the token's xy whatever its source.

### §3b token response (26f00cf item 2, CPU; `k16/k17_tokresp.py`, `audit/k17F/geom/tokresp.{json,txt}`)

v17 12 cm ind, trials with obj 1 relocated and a close command (285). x = mean `ksp11_ee_frame_shift`·ô over the valid
calls before the first close (m; exact anchor → x = −|o| = −0.12); y = (e − to₁)·ô at the first close (m). OLS y = a + b·x:

| group | n | slope b ± SE | x median (m) | y median (m) |
|---|---|---|---|---|
| **all** | 285 | **+0.011 ± 0.057** | −0.081 | −0.030 |
| obj 1 = bowl | 99 | −0.318 ± 0.127 | −0.070 | +0.005 |
| obj 1 = cream cheese | 93 | +0.594 ± 0.112 | −0.068 | −0.097 |
| obj 1 = wine bottle | 93 | −0.240 ± 0.062 | −0.146 | −0.034 |

All 285 trials have majority `anchor_kind` 0 before the first close (no kind-1 row). Overall slope ≈ 0 → the token's xy is
not read. The per-class slopes have opposite signs (the class rows confound task / placement geometry with the shift, so I
don't read them as gains). The applied shift carries ~2/3 of the displacement on the along-ô axis (median −0.081 of −0.12).
Knockout and oracle cells log `ksp11_ee_frame_shift` = 0 on every call (shift-as-applied, not as-computed) → rows skipped.

F17 wave 2 cancelled as instructed (no twin k17v cells beyond those already run, no further v17 cell). Cards: all 8 GPUs on
1012 are now held by other users (11-06 23:10 Silicon Valley); nothing of mine is running.

### §4 prep — `--ee-shift learned` tooling built (EXEC-FIX, executor, 11-06 23:55 Silicon Valley); GPU smoke pending

In `BPP_cvpr_k17v/tools/ksp/eval_run.py` (backup `eval_run.py.bak_pre_learned`; no method code touched):
- `--ee-shift learned` + `--ee-shift-anchor CKPT` (ksp11 only; works without `--relocation`, so the clean cell runs too).
- The anchor policy (`k17F_v17` ep-2 EMA) is loaded once (same peek / state-key / strict-load rules; refuses a non-v17
  checkpoint; its knockout forced to `none`). The main policy's `reset` / `prompt` / `predict_action` are wrapped: at every
  call, AFTER the ksp9 recorder has set the current masks, the main encoder's per-batch / per-call state (current_mask,
  current_world_img, prompt_mask, oracle_prompt, prompt_world, use_ema, pt_source / pt_noise, plate_dilate_px,
  allow_missing_masks, world_history_stride) is copied to the anchor encoder, the anchor runs `predict_action` on the same
  observation (actions discarded; torch CPU / CUDA and numpy RNG states saved and restored, so the 7e rollout draws the
  plain cell's stream), and shift = (P_a − X_a)_xy from its trace (0 on invalid / non-finite rows) is ADDED to the raw
  current `ee_pos` xy the 7e policy then reads — the oracle_ks code path and sign.
- Log `<task_dir>/ee_shift_learned.jsonl`: anchor line (ckpt sha), one line per batch (init indices), one per call (valid,
  shift, anchor kind) → offline: shift median |·|, valid fraction, per-trial median |shift − true displacement|.
- py_compile OK, CLI parses. Not yet run on a GPU: all 8 cards on 1012 are held by others now (≥ 48 % util; GPU 4 has
  25 GB foreign memory). The 1-trial smoke runs on the first free clean card; then the §4 cells at the PI's booking:
  12 ind, 12 rel, 15 ind, clean, 15 rel, 20 ind (7e ep-7 EMA, e_evals7 settings, seed 2).
- Open question for you: the world normaliser — in `invisible` / `masked_plate` world modes `current_world_img` is the
  MAIN policy's normalised world image; I copy it as is (7e and v17 are `masked`, so it is None there; I'll confirm in the
  smoke's run.json).

**§4 prep update (8938973 items 1–2 done in code, 11-07 00:10 Silicon Valley):** world-mode guard — the tool refuses to
start when the two policies' world modes differ, and raises at any call where `current_world_img` is set while the mode is
`masked`; both modes + the guard are written to `run.json["ee_shift_learned"]`. Debug switch `--ee-shift-learned-zero`
(anchor runs, addition skipped). py_compile OK. Smoke staged as `k7/k11/f17_learned_smoke.sh GPU`: 7e ep-7, 12 cm ind,
NINITS 1 (10 trials, one per task), plain / learned-zero / learned in parallel on one card, then per-trial action-array
equality plain vs zero, valid fraction and |shift| median → appended here. Waits for a free clean card at the PI's booking
(1012: all 8 cards held by others now). Caveat noted: `--ksp9-world-image` overrides only the main encoder (unused in §4).
