# Existing BPP Chain sources: native requirement qualification and training readiness

## Scope and current state

This is a bounded read-only source audit, not a new P training or sidecar registration. The prior P-I job is terminal: completed_P_I_diagnostic,20 optimizer updates and validation. Its PID2606927 is absent. Full Chain/Combination TS-BPP benchmark training remains unstarted.

The user asked whether formal TS-BPP training can begin. The current answer is not yet for the complete method: single-drawer P-I establishes working effect gradients, while qualified multi-requirement supervision, full-process prompt equivalence and recovery/normal deployment evidence remain incomplete. Native BPP comparison settings remain unchanged. There is no need to ask again about routine BPP epochs or checkpoint ranking.

The pending expansion question concerns new multi-requirement diagnostic supervision, not permission for this read-only qualification. No model, training labels, W, controller or immutable source has been changed here.

## Actual selected source inventory

Selection: /data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/selection.json.
Metadata inventory: P_I_existing_source_goal_inventory.json, SHA256 fb118abe61cd3ee8754885fecca15d31d50618d9a2dcf91384e4684de53a3bee.

Every selected source manifest digest was checked against its original receipt. Actual native BDDL files were parsed with the official parser and hashed. Inventory totals:

| TRAIN source stratum | Tasks |
|---|---:|
| libero_goal_chain_firststep_view | 21 |
| libero_goal_chain_secondstep_view | 146 |
| libero_goal_chain_selected_inverse_view | 144 |
| Total | 311 |

Actual native final-goal expressions have171one-atom and140two-atom tasks. Four complete inverse-view chains have only one final native goal atom: task167,168,175,176. Their multi-step titles do not supply a second native goal label.

All311files share the same object/fixture naming signature. This does not certify equal target-region geometry, initial states, visibility, prescribed process or cross-task prompt equivalence. It is only a candidate prerequisite for cross-requirement diagnostics.

## Official BPP code contract

Independent read-only explorer review verified official BPP HEAD ec29e62dde999ac3423df7d99a773c1dd28b480e and origin real-stanford/behavior_prompting.

Official paths below are relative to /home/guanchenhao/BPP/behavior_prompting/train_network (local mirror D:/000/college/robot/idea/behavior_prompting/behavior_prompting/train_network).

- config/task/liberogen_goal_chain.yaml:4-11 includes firststep,secondstep and selected_inverse in TRAIN; selected_view is unseen evaluation.
- scripts/libero/gen_extra_libero_envs_configs/tasks_spec.yaml:251-267 separates firststep/secondstep sources and explicitly requires full chained tasks in inverse.
- scripts/libero/gen_extra_libero_envs.py:3132-3159 establishes is_chained and filters before registering tasks;3369-3373 takes inverse only from that filtered set.
- generate_chained_execution_steps:4161-4185 and generate_demonstrations.py:2258-2304 execute chain steps within one actual environment trajectory;2440-2450 stores one HDF5 demo. Views link already-generated files; they do not splice independent trajectories.
- dataset/libero_replay_image_dataset.py:407-493 preserves complete source episode/task boundaries.
- common/sampler.py:502-545,859-899 reads a complete same-task prompt demonstration. Training does not concatenate firststep and secondstep HDF5 files.
- workspace/train_policy_workspace.py:104-115,134-153 plus dataset/batched_dataset.py:67-84 implement default shared whole-prompt task batching over query windows.
- utils/prompt_util.py:63-110 retains native20-action chunks and one observation per chunk.
- policy/diffusion_unet_policy.py:172-230 has original action diffusion supervision, without explicit native effects or stage losses.

Thus real complete TRAIN chains are already present. They need not be newly collected or assembled. However, original BPP having learned actions from them does not prove that TS-BPP's additional effect/locator/invariance supervision has been constructed.

TS canonical sampling also applies a distinct-episode prompt rule; it cannot be described as identical to every native BPP shared-task-batch detail. This remains an explicitly controlled R1 sampling difference.

## Real native physical qualification

Tool: tools/qualify_existing_native_sources.py.
Report: P_I_existing_source_qualification_v1.json.
Six fixed episodes were selected by source order, not by predicate outcomes: first selected TRAIN and first selected VAL in tasks167,200,310. Each source HDF5, canonical manifest and BDDL digest was checked before and after restoration. Saved XML/state widths and all successor-state joints were checked. Native atoms jointly matched the actual native success function. No actions were executed, RGB read, test sources read or training sidecars produced. All final missing successor states remain unknown.

Restorer seed7 initializes only reconstruction; saved XML and states define physical facts. It is not the original demonstrator seed.

| Task / episode | Actual native effects | Unchanged P-I compiler |
|---|---|---|
|167 TRAIN demo12 | In cream-cheese cabinet:16.85-16.90s | supported,1event |
|167 VAL demo49 | In cream-cheese cabinet:17.65-17.70s | supported,1event |
|200 TRAIN demo47 | bowl-on-cheese7.50-7.55s; wine-on-region13.10-13.15s; wine condition LOST13.45-13.50s; regained13.50-13.55s | unsupported_nonmonotone_P |
|200 VAL demo11 | bowl-on-cheese5.75-5.80s; wine-on-region14.55-14.60s | supported,2events |
|310 TRAIN demo42 | stove-on4.30-4.35s; wine-on-cabinet15.60-15.65s | supported,2events |
|310 VAL demo10 | stove-on4.15-4.20s; wine-on-cabinet14.90-14.95s | supported,2events |

Task310's first effect occurs12.40s before TRAIN physical support ends and11.95s before VAL support ends. It supplies a genuine intermediate effect rather than another endpoint-only completion.

Task200TRAIN demonstrates a real recurrence. The first valid effect is discarded along with the whole episode by the current monotone-only diagnostic compiler. The failing source is preserved; no atom was smoothed, persisted, carried forward or silently reclassified to make it pass. Six fixed examples do not estimate whole-dataset recurrence frequency.

Task167 opens a drawer then inserts an object, but its native final goal contains only In. The current goal-only source extractor cannot certify the earlier opening as a separately labelled requirement. A second manual stage must not be inferred from its title.

These facts establish candidate data support, not predicted-g admission, visual identifiability, path equivalence, recovery success or readiness for all TS losses. Intermediate events help diversify supervision; they do not by themselves eliminate time-position shortcuts. The two sampled task310 first-event fractions are themselves similar.

## Implementation review and version boundary

Read-only code reviewer found and fixed explicit task joins before execution: inventory UID and source-receipt UID must match the selected task; BDDL must equal official hdf5_to_bddl(selected canonical source).

The executed v1 report records its exact producer digest. After the completed6episode run, the tool's official utility import was moved after the existing dependency loader to make the repository/configuration guard unconditional, and seed provenance was added to future reports. The physical facts are not reinterpreted. The v1 run used the explicitly configured LIBERO_CONFIG_PATH and pinned BPP environment. A real CLI invocation with missing LIBERO_CONFIG_PATH now fails at the guard before upstream import and creates no output. The latest source digest therefore differs from v1's producer digest; it is not a new physical run.

## What cannot be silently changed

1. Monotone-only P-I excludes a complete episode when a native atom returns true-to-false. Supporting recurring condition patterns would change target admission/event identity and requires an explicit method decision. No such change has been made.
2. Final native goals are not a complete declaration of every required intermediate operation. Adding source-metadata-derived requirements or additional native predicates must remain separately reviewed; no approach/grasp/pull labels may be invented.
3. Current P-I effect realization matches the full before/after condition patterns, not just each changed atom. For a two-effect chain, a single reference may not satisfy both transitions' before-patterns. A same-evidence wrong-g comparison must distinguish an actually negative target from an unknown/unapplicable one. Cross-task identity alone cannot supply a negative.
4. Multi-requirement P-I diagnostics cannot replace W, certify invariance pairs or be called the complete method by relabelling a successful BC run.

The next possible scoped action, once the pending data/supervision expansion is aligned, is to process actual existing full TRAIN/VAL chain sources under unchanged accepted rules and measure their real per-task admission. Unsupported cases must remain visible and counts reported; no difficult tasks are removed from the benchmark BC split. If recurrence or missing intermediate requirements prevents the planned losses, present the complete evidence and alternatives before changing semantics.

## Evidence delivery

Metadata, small physical reports and P_I_existing_source_events.png are synchronized under the named local TS_BPP/log/2026-10-03 folder and remote TS_BPP/log/2026-10-03. The event figure was inspected and distinguishes actual native facts from predicted stages. No dataset or checkpoint was downloaded.
