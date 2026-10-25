# K11 D1 — zero-init chain, part 1: norms in the saved EMAs (executor, 2026-10-25 00:40 PDT)

Runbook 20a5eaf / e886628, diagnostic D1.
- **Script:** `k7/k11/d1_norms.py`, run on CPU.
- **Raw output:** `k7/k11/d1_norms.txt`.
- **Checkpoints:** epoch-2 EMA only. The epoch-1 EMAs of Screens A / B were removed in the 10-21 storage cleanup.
- **Part 2** (the 1-GPU 1 000-step rerun with grad-norm logging) follows now that GPUs are free.

## Candidate gate last layer and matcher residual output projections

g = sigmoid(b) because the gate's last-layer weight stays ≈ 0. The last layer starts at weight 0, bias −2.

| run (2 ep) | Z path | gate \|W\| (init 0) | gate b (init −2) | g = σ(b) | matcher cross.out_proj \|W\| b0 / b1 | ffn.fc2 \|W\| b0 / b1 | self_q.out_proj \|W\| b0 / b1 |
|---|---|---|---|---|---|---|---|
| Screen A (v11.1c) | on | 2.4e-2 | −2.0036 | 0.1188 | 0.84 / 0.78 | 1.21 / 1.20 | 0.70 / 0.70 |
| Screen B (v11.2) | on | 1.1e-2 | −2.0032 | 0.1189 | 1.18 / 1.12 | 1.73 / 1.82 | 1.15 / 1.12 |
| Screen C (Z off) | off | **0** | **−2.0000** | 0.1192 | **0 / 0** | **0 / 0** | **0 / 0** |
| F224 (corr frozen) | on | 3.0e-1 | −2.0627 | 0.1128 | 2.36 / 1.92 | 3.35 / 3.02 | 2.01 / 1.42 |
| Screen D ours-aug | on | 5.9e-3 | −2.0006 | 0.1191 | 0.58 / 0.56 | 1.48 / 1.74 | 0.80 / 0.84 |
| Screen D ours-aug Z off | off | **0** | **−2.0000** | 0.1192 | **0 / 0** | **0 / 0** | **0 / 0** |

**Readings (facts):**
1. With the Z path on, the matcher's zero-initialised residual projections did grow (|W| 0.4–2.4 by epoch 2), so in A / B / F224 / ours-aug the attention logits (and `log g`) do get gradient by epoch 2. The gate still moved only 1e-3–6e-2 in its bias and its last-layer weight stayed ~1e-2. So the remaining factor is the size of the gradient reaching `log g` (your point 3: Perceiver pooling × σ′(−2)), not a strict zero.
2. With Z off (C, ours-aug Z off), the residual projections are still exactly 0 and the gate is exactly at init (no gradient at all): g has no path there.

## U-Net cond-Linear column norms

Layer `mid_modules.0.cond_encoder.1`, 27 776 in-features, layout `[L2 ; Z (4 × 768) ; R (2 × explicit_max × 768 = 10 × 768)]`. Each value is the mean column norm of one 768-wide block, for the last 20 blocks:

| run | last 6 L2 blocks | Z, 4 blocks | R, 10 blocks |
|---|---|---|---|
| Screen A | 0.28–0.37 | 0.120 × 4 | 0.071 0.073 0.094 0.090 0.069 0.068 0.066 **0 0 0** |
| Screen B | 0.29–0.40 | 0.153–0.154 | 0.158 0.152 0.198 0.199 0.185 0.089 0.089 **0 0 0** |
| Screen C (Z off) | 0.28–0.37 | **0 × 4** | 0.143 0.135 0.175 0.172 0.165 0.078 0.080 **0 0 0** |
| F224 | 0.32–0.50 | 0.206 × 4 | 0.148 0.160 0.179 0.196 0.198 0.168 0.170 **0 0 0** |
| ours-aug | 0.28–0.45 | 0.128–0.129 | 0.204 0.252 0.239 0.327 0.213 0.111 0.127 **0 0 0** |
| ours-aug Z off | 0.27–0.43 | **0 × 4** | 0.224 0.262 0.259 0.336 0.237 0.125 0.138 **0 0 0** |

3. **The last 3 of the 10 R blocks are exactly 0 in every run.** Those 3 slot inputs never carried a non-zero value in training (no gradient into their columns). They are probably the wrist-view slots of kinds absent on the wrist; this is an inference from the layout, not checked.
4. The 7 live R blocks reach 0.2–1.0 × the L2 level, highest in ours-aug (aug data).

## Data for the v12 screens (runbook e886628 item 2) — done

**`canonical_aug100_35`** = aug-100 ∩ Δ ∈ {3, 5} cm ∩ placement ≤ 1 cm.
- 5 233 episodes from 100 tasks.
- Strict labels check `missing 0 invalid 0`.
- Script: `k7/k11/aug100_35_build.sh`.

| Δ | independent | relational | sideways | toward | away |
|---|---|---|---|---|---|
| 3 cm | 2 039 | 874 | 1 841 | 677 | 395 |
| 5 cm | 1 628 | 692 | 1 742 | 407 | 171 |

8 cm and 10 cm are untrained. "Away" is 11 % of the set.

**Combination aug** (for the parallel Combination 13 ep): `canonical_aug_comb_f` is built after the glob fix.
- 12 090 / 18 817 kept (64 %), 162 / 163 tasks.
- Strict check clean.
- Stage 0 same K 99.9 %.

## GPUs

0414 is free again since about 00:25 PDT; small foreign processes remain on GPUs 0 and 6. Next, in order:
1. D1 part 2: 1 GPU, ~1 000 steps with grad-norm logging.
2. D2 oracle-m and D3 readout noise: 1 GPU each. Needs the `--ksp11-oracle-m` eval switch (EXEC-FIX).
3. The reloc 10 cm cell feasibility check.

**Question for you:** the Combination 13-ep pair (4 + 4) and the Screen E pair (4 + 4, after M6's TRIGGER) cannot both run on 8 cards. Which goes first?
