# KSP v10.1 implementation brief — `coord_scheme: ego_world` (wrist-view within-plateau coordinate)

Fable, 2026-10-17. Authoritative design: `docs/collaboration/design/v10_spec.md` §15 (read it first; §14 explains why).
Branch `cvpr27-v10`. Implementer: Opus 5.5. Executor runs on the server; CPU tests must pass here.

## 0. What changes, in one paragraph

v10 (L3) gives every prompt chunk a world coordinate p_i = k + ρ_i (plateau index + transit arc length): chunks inside a
plateau all share p = k, so the query cannot address "approach → align → grasp" inside a plateau, and the policy lost the
within-plateau order / per-chunk identity that BPP's absolute slots carried (§14: −8 … −16 points on clean LIBERO-Gen).
v10.1 adds an **ego layer**: inside each plateau, the pause-collapsed arc length η of the FROZEN wrist-camera features
(CLIP ViT copy, deterministic transform) along the prompt's own wrist trajectory. New coordinate (`coord_scheme:
ego_world`): plateau chunk p = 2k + η_i, transit chunk p = 2k + 1 + ρ_i, event token of boundary k−1→k at 2k − 0.5,
p ∈ [0, 2K − 1]. The live query gets η_t by projecting its current wrist feature onto plateau k*'s wrist polyline
(k*, static_t from the unchanged world layer). Nothing learned is added; no clock, no proprioception, no history.
`coord_scheme: world` (default) must reproduce v10 bit-for-bit.

## 1. Non-negotiables

- Do NOT edit anything under `implementation/ksp9/` (import and call it). Do NOT change BPP code.
- `coord_scheme: world` is the default; every existing config resolves to the same values as before plus the new keys
  at their defaults; `ksp10_bpp_regression` stays BPP-equivalent (`is_bpp_equivalent` unchanged in meaning).
- The wrist stream is a frozen measurement: `ksp9_world_vit` (eval, no grad), the wrist key's EVAL transform
  (`self._transform(key, [img], augment=False)`), CLIP normalisation as in `_world_vit_forward`. Never the trainable
  content ViT, never the train augmentation, never a cache (`CachedWorld` is agentview-only; the wrist stream is
  always computed online from the images in the batch).
- No new learnable parameters. ψ_t's input stays `2·coord_freqs + 2` (frac_t replaces rho_t in the last slot).
- No time index, no step counter, no proprioception, no execution history enters η or p (brief §2 of v10 still holds).
- Every value you had to choose: mark `# FABLE-REVIEW` and list it in the worklog.
- Commits: `ksp10.1 <scope>: <what>`; end with the attribution lines of the session. Push to `cvpr27-v10`.

## 2. Files and exact changes

### 2.1 `implementation/ksp10/layout.py` (numpy only) — add

```python
def arc_fraction(X) -> np.ndarray:
    """(m, d) vertices in time order -> (m,) cumulative arc length / total; total 0 -> zeros (m = 1 -> [0.]).
    Zero-length steps (pauses) add nothing; resampling along the same path keeps the fraction (same convention as
    ksp9.plateau.transit_rho and the default pv of ksp9.locate._nearest_on_polyline)."""

def plateau_chunk_sets(phase, k, K) -> List[np.ndarray]:
    """Index arrays (time order) of the PLATEAU chunks (phase == 0) of plateau j, j = 0..K-1."""

def ego_world_coords(phase, k, rho, eta) -> np.ndarray:
    """p_i = 2 k + eta_i on plateau chunks, 2 k + 1 + rho_i on transit chunks (k = the transit's start plateau)."""

def ego_world_event_p(K) -> np.ndarray:
    """(max(K-1, 0),): event of boundary k-1 -> k at 2 k - 0.5, k = 1..K-1 (event_layout order)."""

def coord_max(K, scheme) -> float:
    """Largest coordinate: K - 1 ('world'), 2 K - 1 ('ego_world')."""
```
Update the module docstring's conventions paragraph (p = k + ρ for `world`, the ego_world formula for `ego_world`).

### 2.2 `implementation/ksp10/config.py`

- `V10_SWITCHES` += `coord_scheme='world'` (`'world' | 'ego_world'`), `ego_metric='task_weighted'`
  (`'task_weighted' | 'pooled'`), `ego_key='eye_in_hand_rgb'` (the wrist camera key of the task's shape_meta).
- `SWITCH_VALUES10` += the two enumerations. `BPP_SWITCHES10` += `coord_scheme='world'`.
- `resolve`: `coord_scheme == 'ego_world'` requires `world_branch_needed(cfg)` (else ValueError) and
  `ego_key != world_key`. `switches()` lists the new keys (they are in `V10_SWITCHES`, so automatic).
- `query_localisation_needed` / `world_branch_needed`: unchanged (ego only changes p where p is already used).

### 2.3 `implementation/ksp10/policy.py` — `KSP10ObsEncoder`

`__init__`
- `self.ego = cfg['coord_scheme'] == 'ego_world'`; `self.ego_key = cfg['ego_key']`.
- If `self.ego`: require `self.world_branch`, `self.ego_key in self.rgb_keys`, `self.ego_key != self.world_key`,
  `self.world_vit_frozen_copy` (the copy exists), `self.phase_aware` (localizer_phase != off) — ValueError otherwise.

New helper
```python
def _ego_tokens(self, img: torch.Tensor):
    """Wrist frames (N, 3, H, W) policy-normalised -> (pooled (N, C) f32, patches (N, P, C) f32), both LayerNormed,
    from the FROZEN ViT copy through the wrist key's deterministic eval transform (spec §15.1). No grad."""
    x = self._transform(self.ego_key, [img], augment=False)[0]
    with torch.no_grad():
        out = self._world_vit_forward(x)              # CLIP normalisation + frozen copy, eval, no grad
    pooled = F.layer_norm(out[:, 0].float(), (out.shape[-1],))
    patches = F.layer_norm(out[:, self.world_prefix:].float(), (out.shape[-1],))
    return pooled, patches
```
(`_world_vit_forward` is ksp9's; it already applies `model_normalization_transform` and runs `ksp9_world_vit` under
no_grad. Do not call `_world_images` / masks for the wrist stream: the wrist image is used as is, fingers visible.)

New helper
```python
def _ego_embed(self, patches, pooled, R, weights) -> np.ndarray:
    """Rows in the ego metric (float64 numpy): task_weighted -> concat_p(w_p R^T x_p) (N, P r), computed ON THE
    DEVICE exactly like the torch branch of KSP9ObsEncoder.loc_embed (einsum 'npc,cr->npr' with R and the weights
    as float32 tensors, then .reshape(N, -1).cpu().double().numpy()); pooled -> pooled.cpu().double().numpy() (N, C)."""
```
Do not use the numpy `ksp9.locate.task_weighted_embed` for the query rows (B = 100 rows × 196 × 768 × 16 in float64 on
the host every step is too slow); the prompt side may use either (same values). Use `self._loc_R(C)` for R (the same
fixed seeded projection as the world localiser; `localizer_proj_dim` 16) and
`L.patch_change_weights(patches_k, float(cfg['localizer_weight_floor']))` for the per-plateau weights (accepts torch or
numpy; pass the detached float32 patches of that plateau). Index tensors with torch index tensors
(`torch.as_tensor(idx, device=...)`), not numpy arrays, when selecting rows of CUDA tensors.

`compile_prompt` — after the world branch (`comp['ev']` exists) and after `p_i = kk + rho`, `u/n_dup`, `layout`:
```python
if self.ego:
    pooled_w, patches_w = self._ego_tokens(obs[self.ego_key][0])          # (n, C), (n, P, C)
    R = self._loc_R(int(patches_w.shape[-1]))
    eta = np.zeros(n); lines, eta_lines, weights = {}, {}, {}
    for j, idx in enumerate(LY.plateau_chunk_sets(phase, kk, K)):
        if len(idx) == 0: continue                                          # cannot happen (Viterbi: >= 1 chunk)
        w_j = (L.patch_change_weights(patches_w[idx], floor) if cfg['ego_metric'] == 'task_weighted' else None)
        E_j = self._ego_embed(patches_w[idx], pooled_w[idx], R, w_j)        # (n_j, d_e) float64
        eta[idx] = LY.arc_fraction(E_j)
        lines[j], eta_lines[j], weights[j] = E_j, eta[idx].copy(), w_j
    p_i = LY.ego_world_coords(phase, kk, rho, eta)
    if u is not None:                 # §15.1: u = eta on plateau chunks, rho on transit chunks; n_dup unchanged
        u = np.where(phase == 0, eta, np.clip(rho, 0.0, 1.0))
    if layout is not None:
        for e, pe in zip(layout, LY.ego_world_event_p(K)): e['p'] = float(pe)
        p_e = np.asarray([e['p'] for e in layout], np.float64)
    comp['ego'] = dict(R=R, lines=lines, eta_lines=eta_lines, weights=weights, eta=eta)
    info.update(p=p_i, eta=eta, u=u, p_e=p_e, coord_scheme='ego_world')
```
Keep the existing order: `ue = tk.u_embed(u)` must see the ego `u` (compute `ue` after this block). `info['p']` must be
the ego coordinate (the `prompt()` summary and the trace read it).

`_localize` — after `loc = self.plateau_localize(...)` and `loc['static'] = static`:
```python
if self.ego:
    if getattr(self, 'pt_override', None) is not None or float(getattr(self, 'pt_noise_sigma', 0.0) or 0.0) > 0:
        raise ValueError('pt_override / pt_noise_sigma are world-coordinate eval controls (ksp9 §16.2.3); '
                         'not supported with coord_scheme ego_world')
    if static is None: raise RuntimeError('ego_world needs the phase-aware localiser (static_t)')
    ego = comp['ego']
    k_star = np.asarray(loc['k_star'], np.int64); rho_t = np.asarray(torch.as_tensor(loc['rho_t']).float().cpu(), np.float64)
    eta_t = np.zeros(B); d_ego = np.full(B, np.nan)
    rows = np.flatnonzero(static)
    if len(rows):
        pooled_q, patches_q = self._ego_tokens(receding[self.ego_key][:, -1][rows])   # last current wrist frame
        for j in np.unique(k_star[rows]):
            sel = rows[k_star[rows] == j]; loc_sel = np.flatnonzero(k_star[rows] == j)
            q = self._ego_embed(patches_q[loc_sel], pooled_q[loc_sel], ego['R'], ego['weights'][int(j)])
            d, v = L._nearest_on_polyline(q, ego['lines'][int(j)], ego['eta_lines'][int(j)])
            eta_t[sel], d_ego[sel] = v, d
    p_new = np.where(static, 2.0 * k_star + eta_t, 2.0 * k_star + 1.0 + rho_t)
    loc.update(p_t=p_new, eta_t=eta_t, d_ego=d_ego, frac_t=np.where(static, eta_t, rho_t))
```
Notes: `_nearest_on_polyline` returns scalars for a single row (`np.ndim(p) == 1`) — always pass a 2-D `q`.
`loc['k_star']`, `loc['rho_t']` stay the world-layer values (trace / diagnostics). A changing row on the last plateau
(k* = K−1, ρ_t = 0) gets p = 2K − 1 (= the last plateau's end). K = 1 → p = η_t.

`read`
- `pt_jitter` clip upper bound: `LY.coord_max(K, cfg['coord_scheme'])` instead of `max(K - 1, 0)`.
- coord token: last slot = `loc.get('frac_t', loc['rho_t'])` (same shape handling as today).
- Nothing else: RoPE / bias / entries consume `mem['p_keys']` and `p_t` as before.

`_trace`: add `ksp10_eta_t` and `ksp10_d_ego` when present. `prompt()`: info += `eta` (rounded list) and
`coord_scheme`. `forward_train` diag: add `eta_t_mean` when present.

### 2.4 Configs (`implementation/ksp10/configs/`)
- `ksp10_E_full.yaml` = `ksp10_L3_full.yaml` + `coord_scheme: ego_world`, `ego_metric: task_weighted`,
  `rope_period_max: 32.0`, `coord_period_max: 32.0` (p now spans [0, 2K − 1]; the relative geometry is kept by
  doubling the longest period; `rope_period_min` / `coord_period_min` stay 0.5). Header comment: spec §15.5.
- `ksp10_E_pooled.yaml` = E_full + `ego_metric: pooled` (ablation / fallback of G-a(η)).
- `test_configs.py`: the "ladder differs only in switches" test must accept E_* (the period keys are in
  `V10_SWITCHES`, so they count as switches; add E_full / E_pooled to the list it checks).

### 2.5 `tools/ksp10/k10_eta_check.py` — G-a(η) (spec §15.4; runs on the server, 1 GPU, ~20 min)
Build on `tools/ksp9/k9_gate_a.py` (demo loading, pause / speed augmentation of a prompt, partner demos D' of the same
task). Load the Stage 0 checkpoint with `ksp10_E_full` (Stage 1 code path, no training needed: η has no parameters).
For each demo of the R1 low-data Chain split (training tasks; `--demos-per-task 5`), `compile_prompt` and report:
- (a) `spearman_eta_time`: per plateau with ≥ 4 plateau chunks, Spearman(η_i, chunk index); report median over
  plateaus and `frac_spearman_ge_0.9`.
- (b) `pause_eta_shift`: insert pauses (the gate-A pause augmentation, training range), recompile, map original chunks
  back, `max |Δη|` per demo → median and `frac_le_0.05`.
- (c) `speed_eta_shift`: speed_0.5 (eval transform) and speed_2 resampling, η at corresponding frames → median |Δη|
  and `frac_le_0.1`.
- (d) `cross_demo`: prompt = demo A, rows = the plateau chunks of partner demo B of the same task (only pairs with
  K_A == K_B; report the pair count and the skipped count); for each B chunk in plateau j: project its wrist embedding
  (with A's weights of plateau j) onto A's polyline j → η̂; compare with η_B of that chunk (B's own arc fraction) →
  `frac(|η̂ − η_B| ≤ 0.25)` (pass ≥ 0.8), median |Δ|, and the same with `ego_metric: pooled` as a second column.
Write `OUT/eta_check.json` + `OUT/eta_check.md` with a PASS / FAIL line per criterion (thresholds of §15.4).

### 2.6 Tests
- CPU (`implementation/ksp10/tests/test_ego_layout.py`, new): `arc_fraction` (linear path → linspace; duplicated
  vertices → unchanged values for the originals; 2× resampled straight path → equal η at shared frames; m = 1 → [0];
  all-equal vertices → zeros); `ego_world_coords` (plateau 2k+η, transit 2k+1+ρ, continuity: η = 1 end ↔ 2k+1,
  ρ = 1 end ↔ 2k+2); `ego_world_event_p` (2k − 0.5, length K − 1, K = 1 → empty); `coord_max`; config: ego_world
  resolves, requires the world branch, default `world` leaves every existing config's resolved dict unchanged apart
  from the three new keys; `k10_eta_check` metric helpers (pure numpy parts) on synthetic data.
- Server (`test_ksp10_server.py`): `ksp10_E_full` builds from the Stage 0 checkpoint; `forward_train` runs (B = 2);
  `output_shape` 22 × D; `mem['p_keys']` of chunk entries within [0, 2K − 1] and events at 2k − 0.5; `loc['p_t']`
  within the same range; `eta_t` ∈ [0, 1]; `coord_scheme: world` config produces the SAME `p_keys` / loss as before
  this change (regression: compare with a fixed seed against the pre-change values recorded in the test).
- Run `pytest implementation/ksp10/tests -q` (CPU subset here; the executor runs the server tests).

### 2.7 Docs
- `docs/collaboration/worklog/2026-10-17_opus_ksp10.md`: append a v10.1 section (what, FABLE-REVIEW list, test counts).
- `docs/collaboration/experiments/SSH_RUNBOOK_KSP10.md`: no edits (Fable updates Phase 1b).

## 3. Acceptance
1. CPU tests pass; the regression config and every `coord_scheme: world` config are unchanged in behaviour.
2. `python tools/ksp10/train_ksp10.py --config ksp10_E_full --stop-after-epoch 0 --smoke` (or the existing smoke
   entry point) runs on the server; the executor then runs G-a(η) and the 2-epoch E_full smoke per the runbook.
3. Diff reviewed by Fable before the executor trains.
