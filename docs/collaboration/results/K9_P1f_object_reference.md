# K9 P1f: object-state reference p_obj for the continuous localiser (spec §15.10, validation only)

SSH executor, 2026-10-16 12:24 → 14:26 UTC (05:24 → 07:26 PDT). Code `cvpr27-dev` 7ebee1b. **No retraining**: the
v92c Stage 0 checkpoints (`K9_P1d` addendum, `K9_P1e`). `k9_gate_a.py --dp-ref object` and `k9_loc_errors.py`
(`--world-sidecar`), one suite per GPU (g6 Chain, g7 Combination). Object-state sidecar
`/data/guanchenhao/ts_bpp/data/k8_world/{chain,combination}` (simulator only, never a model input). Outputs
`audit/k9_ga_v92c_obj_{chain,comb}/`, `audit/k9_loc_v92c_obj/`; copies in `results/K9_P1f/`.

## Headline

**The physical reference sides with the original target, not with the localiser.** On Chain, p_self (the P1e
target k̂ + ρ′) agrees with p_obj in **99.0 %** of the rows (|p_self − p_obj| ≤ 0.25, median 0.000), while the
geometric localiser p* agrees with p_obj in **80.3 %** (train) / **78.2 %** (held-out), the same as against p_self
(0.807 / 0.789). By the §15.10.1 decision rule (p* ≥ 0.85 against p_obj AND p_self no closer to p_obj than p*)
**the localiser does not pass against the physical reference; the localiser needs work** — Fable + Opus decide.
Combination: p* 0.899 / 0.930 against p_obj (p_self 0.999 / 0.998).

The weakness is not only mid-transit: against p_obj, Chain p* is 0.72 in mid transit, 0.80 in the edge band and 0.86
inside plateaus (train), where p_self is 0.94 / 1.00 / 1.00. Phase 2 (Stage 1 Chain smoke) runs as released; the
localiser has no parameters, so the smoke checkpoint can be re-scored with any later localiser.

## p* and p_self against p_obj (frac within 0.25, medians, sign of p* − p_obj)

| | Chain train | Chain held-out | Comb. train | Comb. held-out |
|---|---|---|---|---|
| rows with p_obj (undefined) | 18 077 (220) | 788 (10) | 7 746 (0) | 512 (0) |
| **frac(\|p* − p_obj\| ≤ 0.25)** | **0.803** | **0.782** | 0.899 | 0.930 |
| frac(\|p_self − p_obj\| ≤ 0.25) | 0.990 | 0.990 | 0.999 | 0.998 |
| median \|p* − p_obj\| | 0.093 | 0.110 | 0.066 | 0.057 |
| median \|p_self − p_obj\| | 0.000 | 0.000 | 0.000 | 0.000 |
| p* over / under (> 0.25 / < −0.25) | 0.096 / 0.101 | 0.090 / 0.128 | 0.062 / 0.039 | 0.045 / 0.025 |
| signed median p* − p_obj | +0.013 | +0.001 | +0.034 | +0.038 |
| for comparison, P1e p* vs p_self (all rows) | 0.807 | 0.789 | 0.907 | 0.928 |

Decision rule (§15.10.1), Chain: p* vs p_obj 0.803 < 0.85 → **no**; p_self no closer than p* → **no** (p_self is
much closer). Not passing; no tuning.

## By class (distance of the partner row to the nearest partner plateau edge: edge ≤ 1 chunk, else mid transit / plateau)

| class | Chain train p* / p_self (n) | Chain held-out p* / p_self (n) | Comb. train p* / p_self (n) | Comb. held-out p* / p_self (n) |
|---|---|---|---|---|
| edge band | 0.800 / 0.998 (10 723) | 0.815 / 0.998 (481) | 0.883 / 0.999 (3 924) | 0.903 / 0.996 (247) |
| mid transit | **0.725** / 0.943 (2 810) | **0.662** / 0.949 (136) | 0.852 / 0.999 (1 064) | 0.902 / 1.000 (82) |
| plateau interior | 0.859 / 1.000 (4 544) | 0.784 / 1.000 (171) | 0.938 / 1.000 (2 758) | 0.978 / 1.000 (183) |
| mid: median \|p* − p_obj\| / \|p_self − p_obj\| | 0.125 / 0.074 | 0.158 / 0.092 | 0.093 / 0.050 | 0.073 / 0.034 |
| mid: p* over / under | 0.137 / 0.138 | 0.235 / 0.103 | 0.070 / 0.077 | 0.061 / 0.037 |
| plateau: p* over / under | 0.106 / 0.035 | 0.099 / 0.117 | 0.061 / 0.000 | 0.022 / 0.000 |

Values are frac(|· − p_obj| ≤ 0.25). Undefined p_obj rows (no moving object / joint in the sidecar for that transit)
are excluded: 220 / 10 Chain rows, all in edge / mid.

Observations (for the method owners, no action taken):
* p_self and p_obj are both measured along the partner's OWN transit (feature arc length vs object path length), so
  their agreement shows that ρ′ is a faithful progress measure on the partner itself; it does not by itself show that
  "the same progress" is what the nearest point on the prompt's path should return. The rule as written still reads
  "localiser needs work".
* Inside plateaus Chain p* misses p_obj in 14 % (train) / 22 % (held-out) of rows, mostly overshoot on the training
  split (0.106 vs 0.035): on a plateau p_obj = k̂ exactly, so these are rows whose world vector is nearest to a point
  inside a prompt transit or on another plateau.
* Held-out Chain mid-transit rows lean to overshoot (0.235 vs 0.103).

## Other
* Phase 2: the Stage 1 Chain smoke needed two engineering fixes before it trained (599cb4b: warm start loads no
  normalizer — BPP's optimizer check; a004433: warm start keeps BPP's `_dummy_variable` frozen — DDP unused-parameter
  error at step 2). A 2-GPU 30-step DDP check passed; the Stage 1 normalizer equals the Stage 0 one (72 tensors, max
  |diff| 0.0). The 6-GPU smoke has been training since 13:54 UTC (ETA ≈ 16:00 UTC). Details in `K9_P2_smoke.md`.
* g6 / g7 now run the BPP 2-epoch reference (world size 2, see K9_P2).
* The Combination baselines wait on 1010 (symlinks created with the user's approval; watcher starts them when 6 GPUs
  are free there).
