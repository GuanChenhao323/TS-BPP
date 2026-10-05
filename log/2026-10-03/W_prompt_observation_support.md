# W prompt observation source support

One bounded CPU-only measurement completed on the already selected stove TRAIN
episodes demo_33, demo_14 and demo_35. This work is independent of full P-I
training and introduces no training launch condition, label or configuration
change. The actual native dataset, reviewed clock provider and canonical prompt
builder were used. Original demonstration actions were copied only by the
canonical builder; no action-derived semantic evidence was produced.

The measured object is the genuine PRE-GATE trial lattice in the frozen prompt
structure implementation: the observed start, every interior actual action
timestamp and the real terminal observation. Only timestamp/modality/source/
terminal metadata entered the existing window helper. Camera metadata has one
CLS and sixteen configured region tokens per frame; each proprio key has one
token. No feature tensor, gate or predicted boundary was fabricated. Learned
gate support and final predicted-boundary admission remain UNKNOWN.

## Results

The frozen configuration uses nearest_observed windows with a 1.0-second radius
and a real observation per 20-action chunk plus an independent terminal frame.
Both cameras retain the same raw observation indices and source clock times.

| TRAIN demo | Retained raw observation indices | Trial lattice points | Terminal reuse per camera | Retained reviewed-on agentview frames |
| --- | --- | ---: | ---: | ---: |
| demo_33 | 0,20,40,60,78 | 80 | 18 | 1 |
| demo_14 | 0,20,40,60,80,88 | 90 | 8 | 2 |
| demo_35 | 0,20,40,60,80,85 | 87 | 5 | 2 |

Trial lattice points are candidate timestamps, not predicted stages. Counts use
the native exact interior comparisons, including its floating-point source
clock arithmetic. Terminal reuse counts distinct candidate windows selecting
the actual terminal frame; no endpoint label is transferred to earlier frames.

Appearance brackets are evaluation anchors only. They were inspected after all
window selections and were never supplied as boundary inputs. At their two
endpoint timestamps the nearest retained source frames are:

| Demo / prior appearance bracket | Selected pre raw obs | Pre distances (s) | Selected post raw obs | Post distances (s) |
| --- | ---: | --- | ---: | --- |
| demo_33 / 67 to 68 | 60 | 0.350, 0.400 | 78 | 0.550, 0.500 |
| demo_14 / 77 to 78 | 60 | 0.850, 0.900 | 80 | 0.150, 0.100 |
| demo_35 / 74 to 75 | 60 | 0.700, 0.750 | 80 | 0.300, 0.250 |

All six evaluated anchors have physical pre/post frames available inside the
radius. Agentview post frames overlap the prior reviewed visible-on intervals.
No retained agentview frame overlaps the prior reviewed visible-off intervals
63..67, 73..77 and 70..74. Therefore this EXISTING reference alone validates no
retained off/on pair: earlier frames, including raw obs60, remain unknown under
that reference. This does not prove that raw obs60 is visually ambiguous or that
W is impossible. It identifies the limit of the previously reviewed evidence.
All wrist appearance states remain unknown because that camera has no qualified
appearance reference. Proprio sources carry observed metadata but no appearance
condition judgment. Temporal availability is not semantic condition support.

Six contact sheets show the actual canonical-builder frames before policy image
augmentation. They were visually inspected for correct indices, clock titles,
terminal inclusion, native orientation and rendered readability. The inspection
did not promote new frames or wrist views to training labels. These demos were
previously studied; the appearance reference is a model visual review, not a
held-out human reference or physical simulator task-success predicate.

## Evidence and provenance

- Report and six sheets: local log/2026-10-03/W_prompt_observation_support_v1;
  remote /home/guanchenhao/TS_BPP/log/2026-10-03/W_prompt_observation_support_v1.
- Source tool: tools/measure_weak_prompt_observation_support.py.
- Executed tool SHA: ec03f17bbafa2229e6094e81614f421e788efb1ca64c63d1006a1ea5f3a9aa5f.
- Final source SHA after reviewed bool-index correction:
  0fe2eb9e817cab5558f7238afc0883d9bdce15bfb70559c50c1ce8afb9c184ad.
- Frozen configuration:
  /data/guanchenhao/ts_bpp/runs/ts_bpp_P_I_chain311_7epochs_seed0_20261003_v2/resolved_config.yaml;
  SHA dec37b427e84733553a0f97f7a75527b9706003a806482b5644b7b511136cc3f.
- Prior appearance reference: log/2026-10-02/1438_stove_visual_eval_reference.json;
  SHA de00ad32b0eccfb63ae1b7ffd49ed37103c8647d55f292ee1217a51019b3e46e.
- Fixed three-demo selection SHA:
  d48e70e61c50ce5393a0346298b194fb34999f146be659c6d62609dbd1f234c3.
- Published stove source manifest SHA:
  11b900202997ce3967473c009f9c83b1179fda6a349ff41cecd91e3e25fa8ff7.
- Old review time bundle SHA:
  c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd.
- Current Chain time bundle SHA:
  a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef.
- Exact saved-control-clock registry SHA:
  cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337.

The report retains each episode's source index SHA, exact saved control-clock
SHA and provider receipt, streamed observation-array SHA checks, every trial
selection and PNG SHA. Existing review sheets and review-report hashes were
verified before measurement. Source stats and role/length identities were
checked before and after reads. Only states[:,0] was read by the clock provider;
no simulator predicates, other state columns or P labels were used. The source
clock remains the existing reviewed R1/saved-20Hz convention, not new sensor
timestamp verification.

Live canonical builder, clock provider, prompt tokenizer, prompt structure and
window-helper source hashes were compared against the v2 frozen package and
matched exactly. No network/checkpoint was loaded, no CUDA context initialized,
no eligibility mask changed, no new trajectories executed and no dataset or
checkpoint downloaded. Only this 641244-byte reporting JSON and six small
generated sheets were synchronized locally (1813421 bytes total).

## Review and execution

The mandatory reviewer caught the native dataset requirement that shape_meta
be an OmegaConf DictConfig before execution. The direct API use was corrected
and the reviewer cleared clock, source order, token multiplicities and lattice
semantics. The one bounded run returned status complete, three episodes and
exit0. Its native import warned about a configured legacy dataset directory;
the actual sources came from the verified canonical replay, with no path change.

A Torch warning appeared only in report frame-reuse counting because mixing a
NumPy bool mask with a Torch bool mask produced deprecated uint8 indexing. The
final source converts that real raw-index bool mask with torch.from_numpy. The
reviewer confirmed identical selected memberships, no statistical or clock
change, and no rerun required. The report deliberately preserves its executed
SHA rather than claiming the final source was the executed version.

This measurement establishes available observation sources, not a learned W
supervision pipeline, calibrated condition estimator, recovery ability or task
success. Further method changes or expansion of visual truth are outside this
bounded measurement.
