# K10 Phase 0 — issue 2: `ksp10_L3_full` 5-step smoke fails in the Stage 0 warm start (for Opus; executor did not patch)

SSH executor, 2026-10-17 ≈ 15:30 UTC (08:30 PDT), 0414 g4. Code `cvpr27-v10` 455a53f (+ the executor's test-tool fix to
`tools/ksp10/checks/k10_regression.py`, committed with this file).

## Phase 0 status so far
| step | result |
|---|---|
| `pytest ksp10/tests` (server, after 455a53f) | **52 passed** |
| `pytest ksp9/tests` + shared eval tests | **153 passed** (first run: 2 failures `OSError: [Errno 39] Directory not empty` in pytest's tmp_path cleanup on the NAS; rerun with `--basetemp=/tmp/...` on local disk: all pass — environment, not code) |
| `k10_regression.py` vs BPP R1 (3 batches, fp32 + bf16) | **passed: true** — max cond_rel_maxabs 0.0, max loss_rel_diff 1.15e-7, strict load missing 0 / unexpected 0 |
| L3 5-step smoke | **FAIL** (below) — eval smoke and the config checklist not reached |

Executor fix (test tool, not method code): `k10_regression.py` normalised the batch with the CPU `normalizer` from
`dataset.get_normalizer()`; BPP's `_normalize` moves its input to the scale's device (`normalizer.py:269`), so the prompt
images reached the CUDA ViT as CPU tensors (`Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)`).
Now uses `native.normalizer` (the on-device copy, the one `compute_loss` uses).

## Symptom
```
ksp10/workspace.py:90  KSP10TrainPolicyWorkspace.__init__ -> warm_start_ksp10(self.model, init)
ksp10/workspace.py:61  warm_start_ksp10 -> split_warm_start_keys(state, model_state)
ksp10/workspace.py:32  if k in model_state and tuple(v.shape) != tuple(model_state[k].shape))
AttributeError: 'dict' object has no attribute 'shape'
```
Init: `$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt` (v92c Chain Stage 0, the runbook's `S0_CHAIN`).

## Root cause
`payload['state_dicts']['model']` of the Stage 0 checkpoint has 986 entries; exactly one is not a tensor:
`_extra_training_split_info` (a `dict` of demo keys — BPP's training split, stored in the policy state dict). It survives
`W9.stage1_init_state` (914 entries left, the same one non-tensor) and it is in `policy.state_dict()` too, so
`split_warm_start_keys` calls `.shape` on it. (ksp9's `warm_start_stage1` has no shape comparison, so v9 never hit it.)

## Suggested fix (for reference only — not applied)
In `split_warm_start_keys`, compare shapes only for tensors:
`if k in model_state and torch.is_tensor(v) and torch.is_tensor(model_state[k]) and tuple(v.shape) != tuple(model_state[k].shape)`
(non-tensor entries load as before through `load_state_dict`), plus a unit test with a non-tensor entry in both dicts.
