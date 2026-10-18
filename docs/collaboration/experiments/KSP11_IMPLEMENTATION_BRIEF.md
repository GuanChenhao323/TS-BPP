# KSP11 implementation brief — key-state dual-anchor behavior prompting (Fable 5.1, 2026-10-18 05:40 PDT)

Spec: `docs/collaboration/design/v11_spec.md` (§0–§6; the authority on the method). This brief maps it to files, classes
and functions. Implementer: **Opus 5.5** on branch **`cvpr27-v11`** (branched from `cvpr27-v10` head, pushed to GitHub).
Fable reviews the diff and merges into `cvpr27-v10`. Runs happen on the servers (torch, LIBERO, EGL); this container has
no torch, so CPU tests must be pure-python / numpy and torch tests are `pytest.importorskip('torch')`-guarded and run by
the executor.

## 0. Non-negotiables
- **Do not edit** `behavior_prompting/` (upstream), `implementation/ksp9/`, `implementation/ksp10/`, `tools/ksp9/`,
  `tools/ksp10/`. New code lives in `implementation/ksp11/` and `tools/ksp11/`; the only edits outside are the
  registration of `--policy-kind ksp11` in `tools/ksp/eval_run.py` (mirror the ksp10 lines) and nothing else there.
- **P7 — step 0 equals L2.** With `slow: on` and fresh initialisation the policy's global cond must be
  `[L2 cond ; zeros]` and the loss must equal `ksp10_L2_B_pooled` on the same batch (regression §3.5). Every new term
  enters through `tanh(a)` with `a = 0` at init, or through a candidate gate `sigmoid(. + b_g)`, `b_g = -2`.
- **No new losses, no regularisers, no schedules, no data-protocol changes.** Only L_diff. No augmentation range changes.
- **No new pip packages.** `timm` is already there; load DINO through timm with local weights
  (`pretrained_cfg_overlay=dict(file=<path>)`), fall back to `transformers` only if timm lacks the architecture — say so.
- Every parameter you had to choose: `# FABLE-REVIEW` on the line + an entry in the worklog
  `docs/collaboration/worklog/2026-10-18_opus_ksp11.md` (create it; same format as `2026-10-17_opus_ksp10.md`).
- Every spec ambiguity you resolve: a worklog entry under "Spec questions", with what you chose. Do not block on them.
- Commit in logical units (config → keyframes → spatial → matcher → policy → data → eval → tools/configs → tests →
  docs); push `cvpr27-v11` after each unit; commit messages end with the attribution lines (Co-Authored-By Opus;
  Claude-Session). Do NOT push to `cvpr27-v10`.
- Borrow freely from public reference implementations **as reading material** (LoFTR's `LoFTREncoderLayer` /
  dual-softmax, Flamingo / open-flamingo `PerceiverResampler`, BLIP-2 Q-Former, DINOv2/DINOv3 timm model names), but
  write the code in-repo (small, dependency-free, consistent with ksp10's style). Cite the source file in a comment.
- Determinism: random control candidates use `np.random.default_rng(int.from_bytes(hashlib.sha256(prompt_uid.encode()).digest()[:8], 'little'))`
  at eval; at training, the dataset rng (as ksp9 augmentation does).

## 1. `implementation/ksp11/config.py` (pure python)
- `L2_SWITCHES = dict(mem_split='pooled', events='off', u_pe='off', dup_norm='on', rope='task', prompt_pe='none',
  query_world_token='on', query_coord_token='on', prompt_self_layers=0, bias='off', coord_scheme='world')` — exactly
  `ksp10_L2_B_pooled.yaml`'s block (read it; assert equality in a test).
- `V11_SWITCHES = dict(slow='on', kf_candidates='events', kf_random=2, kf_wrist='grasp_release',
  spatial_backbone='dinov3_b16', spatial_weights='', spatial_input=224, patch_budget=2048, patch_pool_grid=7,
  matcher_layers=2, matcher_dim=384, matcher_heads=8, matcher_rope='on', matcher_d_rope=32, footprint_prior='on',
  footprint_alpha0=2.0, footprint_beta0=0.0, explicit_readout='on', explicit_max=5, perceiver_queries=4,
  perceiver_layers=2, gate_init='zero', cand_gate='on', cand_gate_bias0=-2.0, dual_softmax_tau=0.1,
  kf_grip_delta=0.01, kf_cross_view='off')`.
- `DEFAULT_KSP11 = DEFAULT_KSP10 ∪ L2_SWITCHES ∪ V11_SWITCHES`; `resolve()` validates (values, `spatial_backbone ∈
  {dinov3_b16, dinov2_b14}`, `spatial_input` = 224 for dinov3_b16 and 196 for dinov2_b14 — both give a 14×14 grid; error
  otherwise), and **refuses** any change to the L2 block unless `allow_l2_override: True` is set (ablations only).
- `ksp10_view(cfg)` = the ksp10 config (L2 block + inherited keys) that `KSP10ObsEncoder.__init__` receives.
- `switches(cfg)` for logging; `slow_enabled(cfg)`.
- `DEFAULT_TRAIN11 = DEFAULT_TRAIN10` unchanged.

## 2. `implementation/ksp11/keyframes.py` (pure numpy; CPU tests)
- `gripper_event_steps(width: (T,), delta) -> List[(step, kind)]` → thin wrapper over
  `ksp.eval.oracle_events.gripper_events_from_width` (import it; do not re-implement); `kind ∈ {grasp, release}`
  mapped from `close` / `open`.
- `candidates(n_chunks, chunk_n, phase, kk, rho, grip_events_src_steps, src_chunk_map, rng, kf_random) -> List[Cand]`
  where `Cand = dict(kind, step(native, in the *prompt's* timeline or None), chunk(int, in the prompt), p(float),
  transit(int or None), is_native(bool))`:
  - `grasp` / `release`: for each source event step s: source chunk `c_src = s // chunk_n`; prompt chunk = first index i
    with `src_chunk_map[i] == c_src` (skip if absent after augmentation); `p = p_i`; `step = s` (native frame to read
    from the SOURCE demo); `is_native=True`.
  - `transit_start` / `transit_end`: from `phase` (0 static / 1 transit) and `kk`: for each maximal transit run
    (s..e): start = chunk s, end = chunk e+1 if it exists else e; `p` = `kk[s] + rho[s]` for start, `kk[e]+1` (next
    plateau integer) for end; `transit` = run index; `is_native=False` (take the prompt's 1 Hz frame of that chunk).
  - `first` = chunk 0, `last` = chunk n−1, `is_native=False`.
  - `random`: `kf_random` chunks drawn uniformly from chunks not already used, `is_native=False`.
  - **Dedup**: same (native step or chunk) kept once with priority grasp/release > transit > first/last > random.
    Priority is by *frame identity*: a native event frame and the 1 Hz frame of the same chunk are different frames —
    keep both (the event frame is the precise one).
- `footprints(Wp_change: (n-1, 196) or None, cands, phase) -> (C, 196)`: for transit candidates, F = normalised sum of
  `|Ep_{i+1} − Ep_i|` patch norms over the run (use `ksp9.locate.patch_change_weights` conventions: floor 0.1 of max,
  then normalise to sum 1); for all other candidates uniform 1/196. Returns float32.
- `budget(n_tokens_per_frame_list, patch_budget, grid_full=14, grid_pool=7) -> pool: bool` — pool all frames to 7×7 when
  Σ exceeds the budget (all-or-nothing per prompt, so shapes are uniform within a prompt).
- `type_index(kind) -> int` over `KINDS = ('grasp','release','transit_start','transit_end','first','last','random','query')`.
- Tests: synthetic phase/kk/rho; augmentation map with duplicated chunks; dedup; budget; footprint normalisation; the
  Chain example (two transits + 4 gripper events → 10 candidates + 2 random).

## 3. `implementation/ksp11/spatial.py` (torch)
- `class FrozenSpatialBackbone(nn.Module)`: `__init__(name, weights_path, input_size)`; `name='dinov3_b16'` → timm
  `vit_base_patch16_dinov3.lvd1689m` (if the installed timm lacks it, raise with a clear message and the timm version
  needed); `name='dinov2_b14'` → timm `vit_base_patch14_dinov2.lvd142m` with `dynamic_img_size=True`, `img_size=196`.
  `requires_grad_(False)`, `eval()` always (override `train()` to keep eval mode), bf16 autocast inside.
  `forward(img: (B,3,H,W) in [0,1] after BPP crop) -> (B, 196, 768)`: resize to `input_size` (bilinear, antialias),
  ImageNet normalise, `forward_features`, drop CLS + register tokens (`num_prefix_tokens`), assert 196 tokens.
- `prepare(img, key, encoder, training)`: apply BPP's `key_train_transform_map[key]` / `key_eval_transform_map[key]`
  of the content tokenizer (same objects `KSP10ObsEncoder` uses for the content ViT) BEFORE the backbone — one code
  path for prompt key frames and current frames.
- `grid_pool(tokens (B,196,768), grid=7) -> (B,49,768)` (2×2 average pool on the 14×14 grid); `patch_centres(grid) ->
  (grid², 2)` in [0,1]²; `sinusoidal_2d(grid, dim) -> (grid², dim)`.
- Server test: load with a given weights path, 196 tokens, no grad, deterministic in eval.

## 4. `implementation/ksp11/matcher.py` (torch)
- `class KeyFrameTokenizer(nn.Module)`: `W_in: Linear(768→D_m)`, `E_type: Embedding(8, D_m)`, `E_view: Embedding(2,
  D_m)`, `MLP_fp: Linear(1→D_m)` (footprint scalar → D_m; zero-init weight so uniform footprints add a constant),
  `forward(X (C,N_p,768), kinds (C,), view (0/1), F (C,N_p) or None, grid) -> K (C·N_p, D_m)`; adds `sinusoidal_2d`.
- `class CandidateGate(nn.Module)`: `MLP_g: [one-hot(kind)(8); grip_state(1); dEp_norm(1); mean_feat(768→64 proj);
  frac(p)(1)] → 64 → 1`, bias init `cand_gate_bias0`; `forward(...) -> g (C,) in (0,1)`; returns also `log g` expanded
  per token for the attention bias.
- `class MatcherBlock(nn.Module)`: `self_q` (MHA over current tokens of one view), `self_k` (MHA over key-frame tokens,
  block-diagonal by candidate: attention mask so tokens attend within their own frame only), `cross` (current→key, with
  task-coordinate RoPE on q by `p_t` and on k by `p_c`; reuse `ksp10.attention.TaskCoordRoPE` with head dim D_m/H_m and
  `d_rope=matcher_d_rope` — if its interface assumes 96-d heads, wrap/parametrise, do not copy-paste it), `ffn`
  (D_m→4D_m→D_m), norm_first, dropout 0.1. Cross-attention logit bias = per-token `log g_c` (from CandidateGate) +
  `key_padding_mask` for the unused budget slots. Per view (agentview / wrist) the block is applied separately with
  shared weights but `kf_cross_view='off'` ⇒ queries of view v see only keys of view v.
- `class Matcher(nn.Module)`: `matcher_layers` blocks; returns `Q' (B, N_q, D_m)` and `K' (C·N_p, D_m)` after the last
  block, plus the last cross-attention weights per candidate (for `a_{c,v}` in §2.4 and for the trace).
- `class DualSoftmaxReadout(nn.Module)`: `S = Q'ₙ K'ₙᵀ / τ` (L2-normalised features, `log_tau` learnable, init
  log 0.1); `P = softmax_rows(S) * softmax_cols(S)` per candidate; `omega_c = softmax_v(alpha·F_c + beta·a_c)` with
  `alpha`, `beta` scalars (init `footprint_alpha0`, `footprint_beta0`; `footprint_prior='off'` freezes alpha=0);
  `m_c = Σ_u Σ_v P[u,v] ω_v x_u / Σ P ω`, `κ_c = Σ_u Σ_v P[u,v] ω_v` clipped to [0,1]; `r_c = MLP_r([Fourier_8(m_c)(32);
  κ_c; one-hot(kind)(8); g_c]) → D (768)`; selection: per kind in (grasp, release, transit_start, transit_end) keep the
  candidate with max κ·g (zeros + valid=0 flag if the kind is absent), plus one `random` summary (κ-weighted mean of the
  random candidates' r) → fixed `explicit_max=5` slots (B, 5, 768). wrist view: same, its own 5 slots.
- `class PerceiverReadout(nn.Module)`: `K_s=perceiver_queries` learned queries (D), `perceiver_layers` × [cross-attn
  over the concatenated current tokens of both views (projected D_m→D), FFN]; returns `Z (B, K_s, D)`.
- `class SlowPathway(nn.Module)`: owns tokenizer, gate, matcher, readouts and the two gates `a_1`, `a_2`
  (`nn.Parameter(torch.zeros(()))` each; `gate_init='one'` ⇒ constants 1 and the candidate gate fixed at 1); `forward
  (kf: dict, cur: dict, p_t) -> dict(Z_gated (B,K_s,D), R_gated (B, 2·explicit_max, D), diag)`.

## 5. `implementation/ksp11/policy.py`
- `class KSP11ObsEncoder(KSP10ObsEncoder)`: `__init__(shape_meta, obs_encoder, ksp11=None, **kw)`: resolves the ksp11
  config, passes `ksp10_view` to the parent, builds `FrozenSpatialBackbone` + `SlowPathway` when `slow_enabled`.
  - `compile_prompt(prompt, *, stochastic, content=True)`: call the parent; then build candidates (needs `comp['ev']`
    phase/k/rho/K, `prompt['metadata']['ksp9_src_chunk']`, `prompt['metadata']['ksp11_kf']` (native gripper frames and
    steps supplied by the dataset / eval accessor), prompt 1 Hz frames `obs[agentview]`, `obs[wrist]`), run the frozen
    backbone on the candidate frames (agentview all; wrist for grasp/release only), compute footprints from the world
    branch's patch tokens (`comp['Wp']` or the equivalent per-chunk patch map the world branch already holds — find it;
    if only pooled vectors are cached, recompute from the world ViT copy once per prompt), apply the budget rule,
    tokenise, compute candidate gates; store under `comp['kf']` (tokens per view, p_c per token, kinds, g, F, valid
    masks, budget flag). Cached per rollout exactly as `comp['mem']`.
  - `read(receding, comp, ...)`: call the parent to get `(out_L2, meta, loc)` — **do not change the parent's path** —
    then if slow: current frames = last history frame of `agentview` and `wrist` from `receding` (the same tensors the
    content ViT sees, through `prepare`), backbone → tokens → `SlowPathway(kf, cur, p_t from loc['p_t_used'])` →
    `out = cat([out_L2 (B, 22·D) ; Z_gated.flatten ; R_gated.flatten])`. If `slow='off'` return the parent's output
    untouched (so `ksp11` with `slow: off` IS L2, same cond dim as L2).
  - `meta` additions (need_weights or always, cheap): `ksp11_gates = (tanh a_1, tanh a_2)`, per-candidate `g`, `kind`,
    `kappa`, `m` (B, C, 2), budget flag; `_trace` extends the parent's trace with these (ksp11_* keys).
  - `output_shape()` / the native dummy pass: extend the parent's `_shape_pass` so the U-Net cond dim includes the
    slow slots (`22·D + (K_s + 2·explicit_max)·D` when slow on).
  - `get_optim_groups`: parent's + slow-pathway params (weight decay as decoder; **no decay** on a_1, a_2, b_g,
    log_tau, alpha, beta, E_type, E_view, perceiver queries).
- `class KSP11Policy(KSP10Policy)`: passes `ksp11_kf` metadata from the batch / eval prompt dict into the prompt (as
  `KSP10Policy` does for `ksp10_raw_action`); logs the §3.4 diagnostics; `warm_start` must report the new keys and the
  re-initialised U-Net cond tensors exactly as ksp10 does.

## 6. `implementation/ksp11/data.py`
- `class KSP11Dataset(KSP9CrossEpisodeBatchedByTaskDataset)` (or the ksp10 subclass if one exists — check
  `ksp10/workspace.py`): override `_prompt` to call the parent and then add `meta['ksp11_kf']`: detect gripper events on
  the SOURCE demo's full-rate gripper width (`obs/gripper_states` or the `gripper_qpos` key the replay buffer has —
  look at `oracle_events.gripper_width`), read the native frames of `agentview_rgb` and `eye_in_hand_rgb` at those
  steps through the same reader / image-root mapping the 1 Hz prompt frames use (canonical_256 → the 224 pipeline: same
  decode + channel order + dtype as `augmented_prompt` / the prompt dataset `__getitem__`; apply NO image transform here
  — `prepare()` applies BPP's transform inside the encoder), store `steps`, `src_chunk`, `kind`, `agentview (E,3,H,W)`,
  `wrist (E,3,H,W)`; E ≤ 8 (pad + valid mask to a fixed 8 for collation). Document the exact keys in the worklog.
- Eval side (`tools/ksp/eval_run.py` / `ksp.eval.libero_rollout` prompt accessor): the prompt dict given to
  `KSP11Policy.prompt()` must carry the same `ksp11_kf` block — add a small helper in `ksp11/eval.py`
  (`attach_keyframes(prompt, accessor, chunk_n, delta)`) and call it from the ksp11 branch of `eval_run.py` (the only
  edit there besides registration). For transformed prompts (pause_long etc.) the source steps are in the source demo's
  timeline and `ksp9_src_chunk` maps them — reuse `prompt_transforms`' `chunk_source_chunks`.

## 7. `implementation/ksp11/eval.py`
- `summarize_trace11(trace_rows)`: gates, per-kind mean g and κ, m statistics, budget frequency, cross-attention mass per
  kind (incl. `random`), inserted-chunk mass if `prompt_inserted_chunks` is available (chunk-level: a candidate is
  "inserted" if its chunk is inserted) → written into each trial json under `ksp11_summary`; npz keys `ksp11_g`,
  `ksp11_kappa`, `ksp11_m`, `ksp11_kind`, `ksp11_gates`.
- `attach_keyframes(...)` (see §6).

## 8. `tools/ksp11/`
- `train_ksp11.py`: copy of `train_ksp10.py` with the ksp11 policy / dataset / config and `--config` from
  `implementation/ksp11/configs/`; `--smoke-steps`, `--stop-after-epoch`, `--init-checkpoint` (Stage 0) identical.
- `checks/k11_regression.py`: (a) `ksp11_l2_regression`: build `ksp11_chain` (slow on, fresh init, seed 0) and
  `ksp10_L2_B_pooled` from the same Stage 0 init on fixed batches (`k9_regression.build_data` style): compare the first
  `22·D` dims of the global cond (max abs rel diff), assert the remaining dims are exactly 0, compare the loss; (b)
  `ksp11_bpp_regression` = ksp10's (switches all off) through the ksp11 class. JSON output `passed`, numbers.
- `k11_gate_b.py`: ksp10's `k10_gate_b.py` row + the slow-pathway statistics (gates, g by kind, κ by kind) from
  `ksp11_summary`.

## 9. `implementation/ksp11/configs/`
- `ksp11_chain.yaml` = L2 block + V11 defaults (main); `ksp11_combination.yaml` (13 ep); `ksp11_L2_regression.yaml`
  (`slow: off` → must equal `ksp10_L2_B_pooled`); ablations as copies with one switch: `ksp11_gate_one.yaml`
  (`gate_init: one`, `cand_gate: off`), `ksp11_no_explicit.yaml` (`explicit_readout: off`), `ksp11_no_footprint.yaml`,
  `ksp11_no_rope_m.yaml` (`matcher_rope: off`), `ksp11_no_wrist.yaml` (`kf_wrist: none`), `ksp11_synthicl.yaml`
  (`explicit_readout: off, footprint_prior: off, cand_gate: off, matcher_rope: off`), `ksp11_m3.yaml`
  (`matcher_layers: 3`), `ksp11_dinov2.yaml` (`spatial_backbone: dinov2_b14, spatial_input: 196`),
  `ksp11_chain_plate.yaml` (`world_image: masked_plate` — the non-privileged main protocol; mirror `ksp10_chain_plate`).
  A test asserts each ablation differs from `ksp11_chain` in exactly the stated keys.

## 10. Tests (`implementation/ksp11/tests/`)
- CPU (no torch): `test_config.py` (L2 block equality with the yaml; resolve errors; ablation diffs), `test_keyframes.py`
  (§2 cases), `test_budget.py`.
- Server (`test_ksp11_server.py`, importorskip torch + a local weights path env `KSP11_SPATIAL_WEIGHTS`): backbone 196
  tokens; `SlowPathway` forward shapes with C=10 candidates, budget pooling branch; gates zero ⇒ outputs zero; cond dim;
  one `forward_train` step on a synthetic batch with the slow path on/off; `summarize_trace11` on a fake trace.
- Run the CPU tests here: `PYTHONPATH=/usr/local/lib/python3.13/dist-packages:/usr/lib/python3/dist-packages
  /root/.local/bin/pytest implementation/ksp11/tests implementation/ksp10/tests -q -p no:cacheprovider` (ksp10's must
  still pass: you did not touch it).

## 11. Worklog + runbook stub
- `docs/collaboration/worklog/2026-10-18_opus_ksp11.md`: files, FABLE-REVIEW list, spec questions, how to run; and
  append to `docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md` a **command appendix section "ksp11"** only (no phase
  text — Fable writes the phase): train / regression / eval commands with the real flags you implemented, weights path
  variable `KSP11_SPATIAL_WEIGHTS`, and the `--policy-kind ksp11` eval line.

## 12. Order of work and definition of done
config → keyframes (+tests) → spatial → matcher → policy → data → eval + eval_run registration → tools + configs →
server test file → worklog + runbook appendix. Done = CPU tests green here, every file documented, pushed to
`cvpr27-v11`, worklog lists every FABLE-REVIEW line and every spec question. Then stop and report (do not merge).
