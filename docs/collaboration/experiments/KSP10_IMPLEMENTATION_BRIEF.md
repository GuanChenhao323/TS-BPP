# KSP10 implementation brief (for Opus 5.5, engineering lead) — 2026-10-17

Method spec (authoritative for A / B / training / eval): `docs/collaboration/design/v10_spec.md`. Stage 0, the world
branch and the localiser stay exactly as in `docs/collaboration/design/v9_spec.md` §15.6–§15.13 and as implemented in
`implementation/ksp9/`. Roles: `docs/collaboration/ROLES.md`.
Branch: `cvpr27-v10` (branched from `cvpr27-dev`). Commits prefixed `ksp10:`. Do NOT modify `implementation/ksp9/`
(frozen: it is the v9.6 ablation and the Stage 0 provider), `implementation/ksp7/`, or `implementation/bpp_controls/`
beyond what the eval runner needs. Do not run training locally; the SSH executor runs everything from the runbook.
Upstream BPP code (server: `$BPP_ROOT`; public: https://github.com/real-stanford/behavior_prompting) — read
`behavior_prompting/train_network/model/prompt/prompt_obs_encoder.py` (PairPromptTransformerTokenizer,
PairPromptObsEncoder), `model/common/transformer_decoder_with_attention.py`, `policy/diffusion_unet_policy.py`,
`config/model/obs_encoder/pair_prompt_encoder.yaml`, `config/task/libero_defaults.yaml` before writing anything.
Facts you must respect: LIBERO shape_meta = 2 cameras (CLIP ViT-B/16 CLS each, `share_rgb_model: False`) + 3 low-dim
keys (ee_pos 3, ee_ori rot6d 6, gripper_states 2), obs horizon 2 → 10 current-obs tokens; prompt chunk = 1 obs step +
20 delta actions (10-d), `merge_prompt_tokens: obs_and_action` (one AttentionPoolLatent token per chunk),
`prompt_encoder_enabled: False`, decoder 6 layers / 768 / 8 heads / FFN 3072 / norm_first / dropout 0.1, 4 attention
sinks, learned absolute `prompt_pos_emb` (50 slots) and `prompt_current_obs_pos_emb` (10), `flatten_output: True`
→ U-Net global cond = (10 receding + 10 encoded) × 768.

## 1. Deliverables
1. New package `implementation/ksp10/`. Import — never copy — the unchanged v9 parts from `ksp9`: `world.py`,
   `plateau.py`, `locate.py`, `match.py`, `augment.py`, `data.py`, `world_cache.py`, `plate.py`, `imagesrc.py`, and the
   Stage 0 path of `ksp9.policy` (world ViT frozen copy, fixed projection, HSMM events, geometric localiser with the
   online phase). The cleanest route: `KSP10ObsEncoder(ksp9.policy.KSP9ObsEncoder)` overriding `compile_prompt`
   (memory construction) and `read` (decoder), with the v9 bias path kept behind `bias: on` for the ablation.
   Modules:
   - `memory.py` (spec §4): `StateMotionTokenizer` — state token via a NEW `AttentionPoolLatent` over the 5 modality
     tokens (no action), motion token via `Mlp(211 → 768 → 768)` on [20×10 normalised actions ; Δq = q_{i+1} − q_i
     (11-d normalised proprio, zeros for the last chunk)], event tokens via `Mlp(3×768 → 768 → 768)` on
     [w̄_pre ; w̄_post ; w̄_post − w̄_pre] (plateau means of the frozen pooled world features, each L2-normalised; one
     token per plateau boundary at p_e = k − 0.5), type embeddings (3 × 768), segment-local ordinal u_i and the
     Fourier PE `pe_u = Linear(16 → 768)` (8 frequencies geometric in [0.5, 8]), duplicate counts n_dup(i) (robot-static
     runs inside a plateau: max |Δpos| over the chunk's 20 steps < `dup_pos_tol_m` AND |Δgripper| < 0.005, computed
     from the prompt's own un-normalised actions / proprio), and the entry builder returning
     `keys (B, M, D)`, `values (B, M, D)`, `p_keys (B, M)`, `logit_bias (B, M)`, `entry_type (B, M)`, `key_padding (B, M)`
     with M = 4 sinks + n chunks + (K − 1) events. Padding for variable n / K inside a batch.
   - `attention.py` (spec §5): `TaskCoordRoPE` (partial rotary: first `d_rope = 32` dims of each 96-d head, 16
     frequency pairs with periods geometric in [0.5, 16]; `rotate(x, angles)`), `PairedCrossAttention` (q from the
     decoder stream, K = W_k·keys, V = W_v·values, RoPE on q (angle p_t) and K (angle p_keys; sinks use p_t), additive
     `logit_bias`, boolean key padding, returns per-head weights when asked), `KSP10DecoderLayer` (self-attn over the
     query tokens → PairedCrossAttention → FFN; norm_first; same widths as BPP), `KSP10Decoder` (6 layers; returns
     stacked attention weights like `TransformerDecoderWithAttn`), optional `PromptSelfEncoder` (2 ×
     `TransformerEncoderLayer`-equivalent with RoPE(p) self-attention over {S_i} ∪ {M_i} ∪ {e_k}; re-pair afterwards).
     Implement attention with `torch.nn.functional.scaled_dot_product_attention` where possible (attn_mask = bias +
     padding, float), with a `need_weights` path that computes softmax explicitly.
   - `policy.py`: `KSP10ObsEncoder` and `KSP10Policy(DiffusionUnetPolicy)` (reuse `KSP9Policy`'s training loop
     pieces: diffusion loss, logging, profiler — import or subclass; `compute_loss` = L_diff only; no event losses in
     Stage 1; HSMM frozen). Query side: 10 BPP tokens + `world_mlp(w_t)` + `coord_mlp([Fourier_p(p_t) (16, periods
     geometric in [0.5, 16]); static_t; ρ_t])` + learned `query_pos_emb (12 × 768)`. Output 12 encoded + 10 receding
     tokens → flatten → U-Net global cond (16896). Memory (keys / values / events / p_keys / bias) is compiled ONCE per
     rollout in `prompt()` and cached; per step only the current side runs.
   - `config.py`: `DEFAULT_KSP10` with the switches (spec §13): `mem_split: paired|pooled`, `events: on|off`,
     `u_pe: on|off`, `dup_norm: on|off`, `rope: task|off`, `prompt_pe: absolute|none` (used only when `rope: off`;
     `absolute` = BPP's 50 learned slots added to keys and values), `query_world_token: on|off`,
     `query_coord_token: on|off`, `prompt_self_layers: 0|2`, `bias: off|on` (v9 −β|Δp| path), `pt_jitter: 0.0`,
     `dup_pos_tol_m: 0.001`, `d_rope: 32`, `rope_period_min: 0.5`, `rope_period_max: 16.0`, plus everything v9 needs for
     Stage 0 / world / localiser (inherit `DEFAULT_KSP9`, with `prompt_proprio: absolute`, `hsmm_trainable_stage1: off`,
     `stage1_event_losses: off`, `world_vit: frozen_copy`, `world_proj: fixed`, `patch_space: full`,
     `localizer_proj_dim: 16`, `localizer: geometric`, `localizer_phase: static_only`, `localizer_metric: task_weighted`,
     `world_augment: off`, `world_image: invisible`).
   - `configs/` (Chain unless stated; all `init: stage0` from the v92c Chain Stage 0 checkpoint; `aug: {p_aug: 0.5}`;
     `partner: false`, `partner_diag_prob: 0.05`; canonical_256 image root map as the v9.6 smoke):
     `ksp10_bpp_regression.yaml` (all switches off, `rope: off`, `prompt_pe: absolute`, `mem_split: pooled`,
     `query_world_token: off`, `query_coord_token: off`, `events: off`, `u_pe: off`, `dup_norm: off` → must equal the
     BPP R1 code path numerically), `ksp10_L1_A_abspe.yaml` (A on: paired + events + u_pe + dup_norm; B off: rope off,
     prompt_pe absolute, no query tokens), `ksp10_L2_B_pooled.yaml` (B on: rope task + dup_norm + both query tokens;
     A off: pooled, no events, no u_pe), `ksp10_L3_full.yaml` (A + B, `prompt_self_layers: 0`),
     `ksp10_L4_full_selfenc.yaml` (L3 + `prompt_self_layers: 2`), `ksp10_chain.yaml` / `ksp10_combination.yaml` (main
     runs; the executor copies the winning ladder switches into them), plus `ksp10_chain_plate.yaml`
     (`world_image: masked_plate`) and `ksp10_chain_noaug.yaml` (`p_aug: 0.0`) for later.
   - `eval.py`: extend the ksp9 eval entry so every ksp10 trial logs `ksp10_p_t`, `ksp10_static`, `ksp10_K`, attention
     mass per entry type (chunk / event / sink) and on inserted chunks (pause transforms), and keeps the existing
     switches (`--perturbation P1..P4`, `--ksp9-pt-source oracle`, `--ksp9-pt-noise`, `--ksp9-plate-dilate-px`,
     prompt transforms). Keep the BPP protocol (10 held-out tasks × 50 inits, `--seed 2 --n-inits 50`).
2. Tests `implementation/ksp10/tests/` (CPU, tiny dims; mirror `ksp9/tests` style; the server test file may import
   torch): RoPE relative property (logits depend only on p_k − p_q, exactly, in fp32); sinks get Δ = 0; paired
   attention with keys ≠ values reproduces standard MHA when keys == values; dup-norm makes N identical chunks carry
   the mass of one (softmax check); u_i: pauses collapse (inserted zero-action chunks share the ordinal of the run's
   first chunk), transit u = ρ, plateau u monotone in time and in [0, 1]; event tokens: count = K − 1, p_e = k − 0.5,
   inputs L2-normalised; memory entry layout and padding for a batch with different n and K; the regression config
   produces the SAME global cond as the BPP path (`bpp_r1_regression`) on a fixed batch (bf16 tolerance) — reuse
   `tools/ksp9/checks/k9_regression.py`; prompt() caching: per-step forward does not recompute memory; output shape
   22 × 768; `need_weights` path equals the SDPA path.
3. Tools: `tools/ksp10/train_ksp10.py` (clone of `train_ksp9.py` with the new package), `tools/ksp10/k10_gate_b.py`
   (clean / pause_long / speed_0.5 success, attention mass by entry type, inference step time ratio on an idle GPU,
   first-sub-task rate, per-task table; thresholds from the runbook), `tools/ksp10/k10_attention_fig.py` (attention vs
   time for one episode: chunk index on y, control step on x, with p_t overlaid; for BPP and ksp10), reuse
   `tools/ksp9/k9_recovery_curve.py` (make it accept `ksp10_*` keys).
4. Runbook `docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md` is written by Fable; you add a "Commands" appendix
   with the exact train / eval / gate commands and checkpoint paths once the code exists (same format as the KSP9
   runbook, same env variables `$CODE $BPP_ROOT $RUNS $DATA256 $AUD`).
5. Worklog `docs/collaboration/worklog/2026-10-17_opus_ksp10.md`: every `# FABLE-REVIEW` decision listed.

## 2. Non-negotiables
- No simulator object state, time index, proprioception of the CURRENT observation, or execution history enters the
  coordinate p_t, static_t, or the localiser (unchanged from v9). The prompt's OWN actions / proprio may be used for
  u_i and n_dup (they are the demonstration, not the live state).
- All prompt chunks are kept; dup-norm is a logit bias, never a deletion.
- Stage 1 loss = L_diff only; HSMM and the world ViT copy frozen; world branch never augmented.
- `ksp10_bpp_regression` must be numerically equivalent to BPP R1 (same global cond on a fixed batch within bf16
  tolerance; same loss).
- Inference step time target ≤ 1.25 × BPP on an idle GPU; log it. Memory compiled once per rollout.
- If a spec detail is ambiguous or infeasible, implement the simplest faithful version, mark it `# FABLE-REVIEW` in
  code and list it in the worklog — never silently change the method. Do not add losses, schedulers or heuristics
  that are not in the spec.
- Keep every switch independently testable; the ladder configs must differ ONLY in the listed switches.

## 3. Reuse map
`ksp9.policy.KSP9ObsEncoder` (world branch, `events()`, `plateau_localize`, `current_world`, `online_static`,
`compile_prompt` structure, `read` structure incl. the bias path), `ksp9.policy.KSP9Policy` (loss / logging /
profiler), `ksp9.pe` (Fourier features), `ksp9.data` (dataset, pairing, augmentation hooks), `ksp9.workspace`
(training loop), `ksp9.eval` (runner switches), `ksp9.baselines` (static dedup for the control), upstream
`AttentionPoolLatent`, `TransformerObsEncoder.key_model_map / key_projection_map` (modality tokens),
`DiffusionUnetPolicy` (U-Net, loss, sampling).
