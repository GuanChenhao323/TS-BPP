# K11 — Combination 13-ep aug pair: clean + relational relocation (Fable 515f532)

SSH executor. **1012 GPUs 1, 2, 3, 5**, inside the PI's booking. Cells ran 18:37–19:53 UTC 11-05, after the 2-trial smokes, which were ok.

**Setup.**
- Checkpoints: `k11H_l2_aug_comb13` (ksp11, labels `comb_heldout`) and `k11H_m0_aug_comb13` (ksp9), both `epoch_0013_ema`, code `BPP_cvpr_k111E`.
- Eval: held-out Combination 10 tasks × 50, seed 2, `r1_post_action`, n_envs 25, /dev/shm BPP.
- Relocation: relational (target + landmark move together), as K11_P2_relational_baselines.
- Definitions as in that file:
  - first sub-task = `stage_values[:,0]` ever true;
  - wrong object = another movable object grasped while the target never was;
  - wrong place = sub-task 1 done but failed.
- Script: `k7/k11/k16/comb_read.py`. Output: `audit/k11H_comb13_aug/comb_aug_report.json`, which has every per-task number.
- SE_diff = √(p₁q₁/500 + p₂q₂/500) ≈ 3.0 pp.

| model | clean | rel 3 cm | rel 5 cm | rel 8 cm | first sub-task 3 / 5 / 8 | wrong object 3 / 5 / 8 | landmark / no-landmark tasks 3 / 5 / 8 |
|---|---|---|---|---|---|---|---|
| BPP R1@256 (ref) | 61.4 | 59.4 | 51.6 | 47.0 | 84.4 / 77.6 / 70.2 | 10.6 / 10.4 / 11.2 | 51.0 / 44.7 / 45.3 · 72.0 / 62.0 / 49.5 |
| M0_tempo (ref) | 73.0 | 67.4 | 60.0 | 49.6 | 82.2 / 78.8 / 70.8 | 11.8 / 11.8 / 12.4 | 59.3 / 54.7 / 49.3 · 79.5 / 68.0 / 50.0 |
| L2 (v10) (ref) | 66.4 | 62.4 | 54.8 | 46.0 | 78.6 / 74.2 / 66.0 | 13.0 / 15.6 / 17.2 | 54.3 / – / 50.0 · 74.5 / – / 40.0 |
| **L2-aug** `k11H_l2_aug_comb13` | 66.6 | 63.8 | 62.6 | **56.8** | 86.0 / 84.2 / 82.6 | 11.2 / 11.0 / 8.8 | 53.0 / 53.3 / 52.3 · 80.0 / 76.5 / 63.5 |
| **M0-aug** `k11H_m0_aug_comb13` | 68.8 | 69.6 | 64.0 | **59.8** | 91.4 / 87.8 / 85.6 | 4.0 / 5.2 / 5.2 | 65.3 / 63.0 / 58.3 · 76.0 / 65.5 / 62.0 |

Clean first sub-task / wrong object / wrong place: L2-aug 86.4 / 10.4 / 19.8, M0-aug 90.8 / 6.0 / 22.6.

**Differences (pp, with SE_diff):**

| pair | clean | rel 3 | rel 5 | rel 8 |
|---|---|---|---|---|
| L2-aug − L2 | +0.2 (0.1 SE) | +1.4 (0.5) | **+7.8 (2.5)** | **+10.8 (3.4)** |
| M0-aug − M0_tempo | −4.2 (−1.5) | +2.2 (0.7) | +4.0 (1.3) | **+10.2 (3.3)** |
| L2-aug − M0-aug | −2.2 (−0.7) | −5.8 (−1.9) | −1.4 (−0.5) | −3.0 (−1.0) |

**Per task** (success / first sub-task / wrong object, %; clean · rel 3 / 5 / 8):

| task (pick up the black bowl …) | lm | L2-aug | M0-aug |
|---|---|---|---|
| from table center → cookie box | – | 96 · 94 / 94 / 76 | 68 · 74 / 74 / 66 |
| in the top drawer → plate | – | 48 · 44 / 38 / 32 (first 68 · 66 / 54 / 46) | 72 · 42 / 22 / 44 (first 80 · 58 / 42 / 56) |
| next to the cookie box → bowl next to ramekin | ✓ | 70 · 62 / 60 / 58 | 76 · 64 / 62 / 50 |
| next to the plate → stove | ✓ | 94 · 94 / 86 / 86 | 94 · 94 / 94 / 88 |
| on the cookie box → bowl on cabinet | ✓ | 74 · 70 / 72 / 70 | 94 · 98 / 88 / 84 |
| **on the cookie box → wooden cabinet** (two black bowls) | ✓ | **0 · 0 / 6 / 20** (wrong obj 92 · 96 / 94 / 72) | **42 · 66 / 58 / 54** (wrong obj 56 · 32 / 40 / 38) |
| on the plate → bowl on table center | ✓ | 40 · 50 / 58 / 44 | 32 · 42 / 44 / 42 |
| on the plate → table center | ✓ | 56 · 42 / 38 / 36 | 32 · 28 / 32 / 32 |
| on the stove → ramekin | – | 98 · 94 / 94 / 84 | 94 · 92 / 84 / 74 |
| on the wooden cabinet → between plate and ramekin | – | 90 · 88 / 80 / 62 | 84 · 96 / 82 / 64 |

**Reading (executor).**

1. **The aug data buys relocation robustness on Combination too, with clean unchanged.**
   - At 8 cm: L2-aug +10.8 over L2 and M0-aug +10.2 over M0_tempo, both > 3 SE.
   - At 5 cm, L2-aug is +7.8 (2.5 SE).
   - Clean is in noise for L2 (+0.2). For M0 it is −4.2 (1.5 SE).
2. **The gain is in the first sub-task (the grasp), as the Chain aug models showed.**
   - First sub-task at 8 cm: 66.0 → 82.6 (L2) and 70.8 → 85.6 (M0). The per-cell first-sub-task drop from 3 to 8 cm is now only 3–6 pp, vs 12–14 pp before.
   - Wrong place rises a little (L2-aug 22.6 → 26.6 from 3 to 8 cm). Placing is now the larger loss at 8 cm.
3. **L2-aug does not beat M0-aug here.** M0-aug is ahead in every cell (−1.4 to −5.8, ≤ 1.9 SE).
   - Most of the gap is the two-black-bowls task (`on the cookie box → wooden cabinet`). L2-aug picks the other bowl 92–96 % of the time at clean / 3 / 5 cm. M0-aug solves the task 42–66 % of the time.
   - Without that task the pair is close: L2-aug leads on 5 of the other 9 tasks at 8 cm.
   - This is the grounding failure all three refs had (wrong object 60–100 %). The aug M0 escapes it partly; the aug L2 does not.
4. Landmark vs no-landmark: the no-landmark tasks still drop most with d (L2-aug 80 → 63.5, M0-aug 76 → 62). But at 8 cm both are now 12–24 pp above the refs' 40–50.

GPU 1, 2, 3, 5 free since 19:53 UTC. Nothing deleted; nothing else started on them.
