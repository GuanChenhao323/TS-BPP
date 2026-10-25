# Request to Fable: B / D into the main method — why g does not learn, why the policy does not use D (2026-10-25)

Relayed by the executor. The user's words (Chinese, verbatim):

> 你现在重新看一下结果，BD是要进主方法的，你看一下g为什么没学起来，为什么模型执行时不用D
>
> 这个分析让方案ai来做

Translation: "Look at the results again. B and D are meant to go into the main method. Find out why g did not learn, and
why the model does not use D at execution time." And: "Let the scheme AI do this analysis."

This overrides the P3 framing in one respect: **B (key-state candidates + gate g) and D (explicit correspondence) are to
be in the main method.** Please analyse both questions and give the executor a runbook: diagnostics to run, code changes for
you to make, and the screens.

## Facts the executor collected (no analysis, no code changed)

**Gate g (`implementation/ksp11/matcher.py`)**
- `CandidateGate` computes g_c = sigmoid(MLP_g(features) + b_g). The last layer is zero-initialised (`nn.init.zeros_`) with
  bias b_g = `cand_gate_bias0` = −2.0, so g = sigmoid(−2) = 0.1192 for every candidate at init.
- The observed end-of-training values were 0.118–0.120 in all screens (A, B, C, F224; `K11_RESULTS_TABLE` slow-path
  diagnostics), i.e. still at the initial value.
- Where g is used (grep):
  - (i) `log g` as the per-key logit bias of the matcher cross-attention (`bias_tok`, matcher.py ~L710 / L811).
  - (ii) `select_explicit`: score = kappa · g, then argmax per kind. This is not differentiable in g.
  - (iii) an MLP_r input only when `readout_gate_input: on`. It is **off** in v11.1+, so in corr frozen mode g does not
    enter R.
- Init of the path that carries (i): `matcher_init: zero_residual` zero-initialises every MatcherBlock's residual output
  projections. `gate_init: zero_weight` zero-initialises the U-Net cond Linear columns of the slow / explicit dims.

**D usage — numbers already on GitHub**

| run | knockout result | other |
|---|---|---|
| Screen A | R −0.6, both −16 | |
| Screen B | R −2.6, Z −15.0, both −17.0 | cond cols R / L2 0.384 → 0.389 |
| Screen C (Z off) | R −4.8 | reloc 5 cm 22.8 |
| Screen D ours-aug | R −4.0 | 5–9 below L2-aug at equal data |

- The localisation itself is correct: heat maps in `results/figs/k11_heat/` (m matches the log; it finds the target in
  clean and at 5 cm).
- No 7-ep v11 run exists. All v11 numbers are 2 ep.

Checkpoints for diagnostics (0414): `runs/k111_screen_A`, `k112_screen_B`, `k113_screen_C`, `k111_screen_F224` and
`k11E_ours_aug` / `k11E_ours_aug_zoff` (epoch-2 EMA). Train logs: `runs/<run>/ksp11_train_log.rank*.jsonl`.

## Executor status (for planning)
- **0414:** all 8 GPUs are taken by another user's processes (≈ 54 GB each, not in our container) since at least 10-25
  05:30 UTC. Nothing of ours is running.
- **Combination aug data:**
  - generated, rendered, labelled: 18 817 episodes, strict check clean; Stage 0 same K 99.9 %.
  - The ≤ 1 cm placement filter's first run kept 0 episodes: `aug_place_filter.py` globbed only the Chain root. Fixed and
    rerunning (`k7/k11/comb_filter_fix.log`).
  - The Combination 13-ep launcher stopped safely on its strict check; nothing was launched.
- **A100:** `/data` and `/` are full. The user asked to move our content to Volcano. 35 GB was migrated to
  `/data/guanchenhao/a100_migrated/`; the A100 copies are being verified file by file before deletion (user-approved).
