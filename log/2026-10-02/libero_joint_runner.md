# Callable LIBERO joint-policy runner: integration and evidence

Verification timestamp: 2026-10-02 16:00:42 UTC. This completes the independently owned callable runner integration. It does not enable a formal benchmark, establish recovery success, validate a trained checkpoint, or calibrate an observation checker.

## Delivered scope

New production source: `D:/000/college/robot/idea/TS_BPP/implementation/tsbpp/libero_joint_runner.py` (remote mirror `/home/guanchenhao/TS_BPP/implementation/tsbpp/libero_joint_runner.py`). New tests: `D:/000/college/robot/idea/TS_BPP/implementation/tests/test_libero_joint_runner.py`. Existing training, structured policy, belief/runtime, inference, supervision, controller, and original BPP sources were not edited by this workstream. No training, evaluation benchmark, simulator launch, EGL context, downloads of weights/data, recovery perturbation, or GPU use occurred in this integration workstream.

The complete callable route is supplied `JointStructuredDiffusionPolicy.eval()` -> supplied reviewed full `StructureEncoding` -> actual observed RGB/proprioception and completed-action history -> `policy.encode_history` -> `structured_inference.online_step` -> existing runtime decision -> existing stage-aware lookup/native diffusion sampler -> native 10D-to-7D action conversion -> actual control execution -> recorded T+1 observations. The checker is an explicit caller-supplied observation-only function; there is no generated quality score, oracle stage input, default calibration, invented hold command, or recovery controller.

## Exact implementation contracts

| Responsibility | Source evidence | Verified behavior |
|---|---|---|
| Explicit observation checks | `libero_joint_runner.py:37`, `ObservationChecks`; constructor at line 255 | Quality in [0,1] and three bool decisions are required. Missing checker/provenance refuses before native initialization. The callback receives detached copies of only the five current native policy modalities and actual causal-history tensors. It receives no trial/task ID, simulator object, reward, predicate, stage label, or planned future action. Callback correctness/calibration remains caller-owned. |
| Prompt/source/version boundary | `libero_joint_runner.py:51`, `encoding_sha256`; `ReviewedPrompt` at line 77 | Caller must supply the reviewed FULL encoding, TRAIN role, source/time SHA256, full-source counts and review receipt, plus prompt/model/normalizer/token-budget identifiers. All structure tensors/diagnostics are fingerprinted; mutation during a trial refuses. The runner neither truncates nor re-encodes the prompt and never guesses checkpoint shapes. The source-to-encoding review is a declared caller contract, not falsely represented as a reopened demonstration audit. |
| Trial identity and source role | `LiberoTrial`, line 110; `run`, line 337; `_run_trial`, line 369 | Safe unique trial UIDs, explicit task/family/role and initial-state index/array are required. The initial-state bytes are hashed in the plan. Engineering and TEST denominators cannot be mixed. Formal TEST trials require an actual native `ControlEnvForRunner`; a fixture is refused before issuing any controls. Native initialization preserves clear-init -> seed 7 -> reset -> register supplied init -> reset. |
| Native renderer boundary | `create_native_environment`, line 131 | Native camera height/width and rendering GPU ID are mandatory caller arguments. Policy image size is independent: dataset/native raster 128 can be resized to policy 224 without silently replacing native rendering with 224. Optional `render_size` retains the native wrapper convention. This helper imports the existing native wrapper and uses unchanged OSC_POSE delta/absolute semantics. |
| RGB/proprioception preprocessing | `prepare_observations`, line 309 | Native wrapper RGB is already vertically flipped/upright: no second flip. uint8 HWC -> CHW/255 -> bilinear resize with `align_corners=False`; XYZW quaternion -> WXYZ -> native 6D rotation. Only `agentview_rgb`, `eye_in_hand_rgb`, `ee_pos`, `ee_ori`, `gripper_states` enter the policy. Native numeric normalization occurs once in existing `encode_history` and once for current observations inside `online_step`. |
| Actual causal history | `_ObservedHistory`, lines 180-250 | Dense live T+1 source: obs[k] -> action[k] -> obs[k+1]. Every returned interior control observation is retained. Eight real recent anchors over at most 2 s use the existing real-clock grid selection; first unavailable pair has explicit false validity. Each anchor receives only a completed past action at/before its actual clock, with a separate completion-time offset. Current branch uses the latest two native frames. Offline `build_causal_unroll` is not misused by fabricating a future action for the latest live query. |
| Independent runtime state | `_run_trial`, lines 369-442 | A fresh `StructuredRuntime` and policy reset per trial, including repeated UIDs across separate run calls. Existing `online_step` owns score -> belief/attempt -> lookup order; no second fusion, GT allow mask, or state-label overwrite. Existing runtime retains attempt-reference features; runner history additionally includes actual macro interiors. |
| Native controls and budgets | conversion at lines 297/303; `settling_action`, line 327; execution at lines 446-507 | Native axis-angle/6D rotation conversion preserves position/gripper. No clipping, gain, retiming or pose guard is added. Settling opens gripper with original native delta command or original absolute current pose with -90 degrees Z orientation adjustment. Settling is outside policy generation, recorded as actual executed controls, and included in observed history. Default prefix 12, base budget 550, settling `ceil(10/12)*12=12`, total 562. Sampling keeps the native full horizon and executes only the configured prefix. Raw done/remaining budget truncate execution without padding. Native reward success stops after the macro prefix, not halfway through a reward-positive macro. |
| Blocked/completed/error separation | `_run_trial`, lines 432-444 and 500-534 | Missing returned action row ends that trial as blocked or model-completed. No synthetic pause/hold, automatic restart or recovery intervention is supplied. Model completion is not native task success. Native maximum observed reward/success is stored separately from execution status, including a subsequent persistence/close error. |
| Execution receipts | `_Trace`, line 144; dispatch/acknowledgement at lines 450-495 | Streamed HDF5 stores all raw allowed observations, native 7D and actually executed policy 10D controls, actual control-completion clocks, wall issue/completion/availability times, settling mask, evaluator reward/raw done. JSONL retains decisions, belief/actor weights, query/history source indices/validity, every issued/acknowledged control and macro boundaries. Evaluator arrays are never passed to policy/checker. Returned native steps are acknowledged before persistence; a failed step remains explicitly unacknowledged. A failed pre-issue log never claims an unissued control. |
| Denominators | `run`, lines 337-367 | Every planned trial has a result when trial failure can be written; native success numerator uses the complete planned denominator. Initialization failure can leave native success unknown (`null`), not fabricated false evidence. Blocked, model-completed, raw-done, budget and error counts are separate. Persistent storage failure fails closed and cannot guarantee a writable final summary; there is no silent logging fallback. |

## Native source comparison

All paths in this table are in `D:/000/college/robot/idea/behavior_prompting/behavior_prompting/train_network/`, mirrored at `/home/guanchenhao/BPP/behavior_prompting/train_network/`.

- `env_runner/libero_image_runner.py:create_env:50-64` and `env/libero/env_wrapper.py:ControlEnvForRunner:16-143` define camera/native OSC_POSE configuration. Native raster comes from environment metadata, independently of actor resize.
- `env/libero/env_wrapper.py:prepare_observation:143-164` performs the native RGB vertical flip; its `step` returns the allowed wrapper observation and native reward/done/info. Wrapper reset/register-init and regenerate-from-state supply the native initialization route; simulator/task truths stay in the evaluator/environment.
- `env_runner/libero_image_runner.py:115-116` rounds settling to execution-horizon multiples. Its initialization at `329-334`, preprocessing at `571-626`, and settling at `632-661` are the preserved reference route.
- `env_runner/libero_image_runner.py:703-710` samples the native full action horizon and converts before executing the prefix. `transform_action_for_policy:936-956` concatenates position, converted orientation and gripper; `model/common/rotation_transformer.py` supplies the same conversion implementation.
- `gym_util/multistep_wrapper.py:MultiStepWrapper.step` retains interior observations, aggregates maximum reward and stops on raw done/total budget. The outer native runner performs success detection at macro boundaries and reports maximum reward (`libero_image_runner.py:879`). The new runner steps explicitly so every interior observation/control can be written; it does not add a new control law.
- Existing TS contracts used without edits: `implementation/tsbpp/structured_training.py:JointStructuredDiffusionPolicy.encode_history:124-140`; `history_features.py:NativeHistoryFeatures.forward`; `structured_inference.py:online_step`; `structured_runtime.py:StructuredRuntime`; `causal_history.py:build_causal_unroll` (reference for anchor/mask semantics, not called on an invented future live target).

## CPU verification and retained attempts

Environment: existing `/data/guanchenhao/envs/bpp-cu128/bin/python`; `CUDA_VISIBLE_DEVICES` empty, `PYTHONDONTWRITEBYTECODE=1`, bounded CPU threads, existing native BPP/TS paths and LIBERO configuration. No install or fallback import was used.

Final execution: **14 tests passed in 5.477 s**. Exact log: `/data/guanchenhao/ts_bpp/audit/libero_joint_runner_cpu_20261002_v1/tests_reviewed.log`, local copy `D:/000/college/robot/idea/TS_BPP/log/2026-10-02/libero_joint_runner_tests.log`.

The tests use the actual small random-weight `JointStructuredDiffusionPolicy`, real native BPP vision/UNet/DDPM sampler and existing fixture normalizer; the environment is an explicitly named synthetic acknowledged-control fixture. This checks engineering behavior, not a learned robotics skill. The cases cover real sampling/full encoding, native rotation/absolute settling, RGB orientation, causal current/history masks, no future/predicted controls, native budget and macro interiors, blocked/no sampler/no hold, raw done prefix truncation, missing checker/metadata rejection, repeated UID fresh state, step/close errors with retained denominators, confirmed execution despite post-step write failure, pre-issue write failure without invented commands, TEST fixture refusal, and actual locator/runtime model-completed output without native success.

Retained failed attempts:

1. `tests.log`: initial 10-case execution, 6 errors from receipt hashing of existing integer-key diagnostics. Hash traversal now handles the existing nested diagnostic contract. No simulator execution occurred.
2. `tests_after_hash_fix.log`: 10 cases, 5 failures/1 error caused by simultaneously supplying explicit encoding and a cache key, correctly rejected by existing `StructuredObsEncoder`. Runner now supplies only the full explicit encoding; the complete key remains recorded for caller version provenance. A bounded failed fixture trace is retained under `debug_v1/`.
3. `tests_after_context_fix.log`: 10 tests passed in 3.326 s before independent review.
4. `tests_reviewed.log`: final 14-test pass after review fixes and additional failure/role/completion counterexamples.

Independent reviewer `/root/pilot_code_review` found two trace-accounting edge cases and a native raster-default concern. All were fixed and explicitly tested. Final disposition: no remaining HIGH/CRITICAL or actionable MEDIUM findings in the callable engineering interface. Local reviewer ASCII/LF/no-BOM and AST checks passed; final runtime evidence is the remote 14-case suite. There are no changes to existing production modules.

Native import check also passed: actual `behavior_prompting.train_network.env.libero.env_wrapper.ControlEnvForRunner` and new `tsbpp.libero_joint_runner.LiberoJointRunner` imported successfully. Log `/data/guanchenhao/ts_bpp/audit/libero_joint_runner_cpu_20261002_v1/native_import_final.log`; no environment was instantiated and no simulator/EGL context/GPU was used. Existing robosuite private-macro and deprecation warnings remain warnings; no patch was applied.

## Persistent visual debug evidence

Latest frozen evidence: `/data/guanchenhao/ts_bpp/audit/libero_joint_runner_cpu_20261002_v1/evidence_v2/`. Previous `evidence_v1/` and failed logs remain audit history; the final receipt binds the latest source files and actual traces.

- Active engineering fixture: actual sampler invoked once; 10 native settling controls + 2 policy controls acknowledged; 13 T+1 observations; fixture reward first becomes 1 at action 11, but the native two-action macro finishes action 12. This fixture reward is not LIBERO task success.
- Blocked engineering fixture: 10 settling controls acknowledged, zero policy actions; status `blocked`, reason `initial_state_unknown`. The explicit checker rejected history; no sampler/hold/recovery command was generated.
- GPU availability to evidence process: false.
- Debug PNG: `D:/000/college/robot/idea/TS_BPP/log/2026-10-02/libero_joint_runner_trace.png`,101365 bytes. All axes show the full actual fixture clock extent; the dotted line marks the real policy query. The title explicitly marks synthetic controls/random weights and absence of a simulator task result. The rendered image was visually inspected locally.
- Compact receipt: `D:/000/college/robot/idea/TS_BPP/log/2026-10-02/libero_joint_runner_cpu_receipt.json`. Only this small receipt, test/import logs and approved PNG were copied locally; remote trace datasets and weights were not downloaded.

![CPU engineering trace](D:/000/college/robot/idea/TS_BPP/log/2026-10-02/libero_joint_runner_trace.png)

## Final source and artifact SHA256

| Item | Bytes | SHA256 |
|---|---:|---|
| Runner source |32544|`8960a0ddd477063a95d6e2931aeee32ee9832703bbebf30fdf195b9ad05fd68a`|
| Test/evidence source |22995|`b19638eb535f41f62039de9689fea54f0683921db7f35dced7dab48e9fb53b61`|
| PNG |101365|`a0c66fa674f85e24998fbbf2b1dff8b58ef1b27b188cd3678f3bcdbbb8bd91fe`|
| Compact evidence receipt |4212|`54ab4ebc2d28301c6443a15de01dd46c23d54ff1e8cdea66c1cec1cdb1292972`|
| Final tests log |3058|`52ecce999f37bf62df75c88ed950679bd324747da16930ce33899cf0045668ef`|
| Native import log |612|`74ed7b3cddd6481bfc71a8dafe652ab293e4794f64ed00872e2d65281d30076d`|

Local source hashes match the remote hashes recorded by executed `evidence_v2/receipt.json`. That receipt additionally binds the plan, active/blocked summaries, HDF5 traces and decision events. Source/report files are ASCII, LF and have no UTF-8 BOM.

## Remaining gates and scientific limits

1. Supply a frozen trained joint policy/checkpoint with proven model/normalizer/token-budget versions and independently reviewed complete prompt/source/time bindings. This runner deliberately does not load/guess checkpoints or certify arbitrary caller metadata.
2. Supply the actual observation-only checker with independently established history sufficiency/current-condition/recoverability definitions and TRAIN-only calibration receipt. An injected function and its string identifier are not proof of calibration or visual identifiability. The CPU checker is explicitly uncalibrated.
3. Bind the real LIBERO task/family/init-state and TRAIN-prompt plan from the formal native source protocol: correct 50 initial states per task, prompt assignment/pairing, seeds, camera metadata, checkpoints and test families. The callable runner does not invent this 500-episode schedule or merge engineering/test roles.
4. Verify an actual native camera/control-clock rollout with the real trained policy and approved checker before formal evaluation. Import success and fixture timing do not prove MuJoCo rendering or task completion. No native rollout was launched in this workstream.
5. Treat blocked/model-completed trials as explicit terminal outcomes for this hook. Approved recovery interventions/observation controls require a separate controller decision; this hook supplies none. It proves neither successful recovery nor the proposed scientific insight.
6. Validate real end-to-end throughput/storage cost for dense two-camera 20 Hz traces. Persistent filesystem failure refuses and cannot promise an intact writable final summary. No compression/performance/quality fallback was introduced.

The delivered result is a reviewed, callable real-policy-to-native-control integration with audit evidence. The full TS-BPP method, benchmark accuracy, learned necessary-condition/path separation, and effect-driven recovery remain unverified by these engineering tests.
