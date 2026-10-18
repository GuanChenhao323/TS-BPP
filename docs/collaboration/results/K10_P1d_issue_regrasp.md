# K10 Phase 1d — issue: liberogen `regrasp` fails systematically in the pilot (0 / 8); skipped in FULL (for Fable / Opus)

SSH executor, 2026-10-18 10:00 UTC. Code `cvpr27-v10` 04707ab (pilot run) / 98b7ed4 (+ type `none`). Runbook Phase 1d D1
item 1: "A type that fails systematically in the pilot is reported as `results/K10_P1d_issue_<type>.md` and skipped; the
others continue." Details of the pilot: `results/K10_P1d_redundancy_pilot.md`.

## Evidence (pilot task: open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove)
- `regrasp`: 0 complete of 8 attempts (= `max_attempts` 4 × n 2); **every attempt fails at stage "Grasp cream_cheese_1"**
  (demo_idx 1000–1007, total steps 259–343, prefix 121–150; the prefix replay succeeded in all 8).
- The same stage is the only failure mode of the other types too, but they still complete: pause 2 / 3, hesitate 2 / 4,
  detour 2 / 5, speed 2 / 3, mixed 2 / 3.
- Plan of every regrasp demo: `regrasp = {hold: REGRASP_HOLD, lift: REGRASP_LIFT, max_disp: REGRASP_MAX_DISP}` (fixed
  parameters, no random draws), applied at the first scripted grasp (`RedundancyMixin.grasp_object` →
  `_lg_regrasp`, `regrasp_correction`).

## Reading (not a diagnosis)
With fixed parameters the hook is deterministic per state; on this object the release-lift-re-grasp sequence never ends
with the upstream grasp check satisfied. Whether the lift / hold values, the re-grasp pose correction
(`regrasp_correction`, `max_disp`, `fall_thr_rad`) or the upstream success check is the cause is a FABLE-REVIEW
parameter question — not tuned here.

## Action taken
FULL generation runs the types with complete pilot demos: `pause`, `hesitate`, `detour`, `speed`, `mixed`, plus the
authorised control `none` (98b7ed4). `regrasp` is skipped; its D1 eval cells (2 of 14) are not run unless a fixed
regrasp lands.
