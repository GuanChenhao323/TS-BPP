"""KSP v11 configuration (brief §1): DEFAULT_KSP11 = DEFAULT_KSP10 (Stage 0 / world branch / localiser as v9.6, every
v10 key) + the L2 block (`ksp10_L2_B_pooled`, FIXED) + the v11 slow-path switches (spec §5), the ksp10 view of a v11
config (what KSP10ObsEncoder.__init__ receives) and the validation rules.

Pure python (no torch). Every value Opus had to choose is marked `# FABLE-REVIEW` and listed in the worklog
(docs/collaboration/worklog/2026-10-18_opus_ksp11.md); the v11 switch defaults themselves are the brief's (§1).

The L2 block is the fast path of v11 (spec §1.1, P7): a v11 config may not change it unless `allow_l2_override: True`
(ablations only, e.g. ksp11_bpp_regression = every v10 switch off through the ksp11 class).

v11.1 (spec §2.9): corr frozen (default) | learned_aux | learned, corr_input, corr_key_view, corr_tau, corr_alpha,
corr_omega (+ corr_hard_thr), matcher_init, readout_gate_input; train key corr_weight (learned_aux). corr: learned is
v11.0 exactly: LEARNED_FORCED overrides corr_input / corr_key_view / matcher_init / readout_gate_input with the v11.0
values (corr_tau / corr_alpha / corr_omega are unused there: the learnable dual_softmax_tau / footprint_alpha0 / beta0
of the v11.0 readout apply).

v11.1b (Fable 2026-10-19 after D3', brief M2 + amendment; V11B_KEYS): kf_event_rule v11_1 (default) | v11_0 with
kf_grip_open_frac / kf_grip_min_dwell (keyframes.gripper_events_v111: a release needs a re-open by open_frac of the
grasp's opening, re-grip / bounce pairs closer than min_dwell native steps are dropped; v11_0 = the zig-zag hysteresis
of v11.0 / v11.1); footprint_rule v11_1c (default) | v11_1b | v11_1 | v11_0 with footprint_tau_hold (grasp / release footprints
from their own gripper hold instead of the nearest transit run); corr_dst_frame run_start (default) | event (the
correspondence key frame of release / transit_end: the prompt frame from before the object arrives); corr_dst_target
next_rest (default) | current with corr_rest_window / corr_rest_eps (their auxiliary target: the object's next-rest
pixel, training only). The v11.1 behaviour = kf_event_rule v11_0, footprint_rule v11_1, corr_dst_frame event,
corr_dst_target current. corr: learned forces footprint_rule v11_0, corr_dst_frame event, corr_dst_target current
(LEARNED_FORCED); kf_event_rule is not forced (a v11.0-exact reproduction also pins kf_event_rule: v11_0).

v11.2 (spec §2.10, Fable 2026-10-19 13:00 PDT; brief M3; V112_KEYS + the train key obs_dropout). Both OFF by default =
v11.1b exactly: readout_offset off | on (the explicit readout input of every candidate gains the end-effector-relative
offset m - e: Fourier_8 of m_soft - e and of m_hard - e, the raw m_soft - e and a flag e_valid; e = the end-effector pixel
in the corr coordinates - training: the label rows ksp11_ee_px, else / evaluation: the proprioceptive ee_pos projected
with the CONSTANT agentview camera corr_camera) with corr_camera None | <.npz with cam_agentview (4, 4) [+ image_size]>
(required by readout_offset on; the file is opened at encoder construction); train obs_dropout 0.0 in [0, 1) (training
only: the agentview feature tokens of BPP's current-observation encoder are zeroed for each current row with this
probability; ksp11.policy.KSP11ObsEncoder.set_obs_dropout). corr: learned forces readout_offset off (LEARNED_FORCED).

v11.3 (brief M4, after Screens A / B: zeroing R costs nothing, zeroing Z costs 15-16, because Z = PerceiverReadout over
the CURRENT frame's matcher outputs Qp is itself a learned current-frame correspondence; V113_KEYS): z_source current
(default = v11.2 exactly) | prompt (Z = the Perceiver over the PROMPT side only: the matcher's key-frame tokens of both
views, one Z per prompt broadcast to the batch; blind to the current frame) | off (Z = 0; the cond layout, the Perceiver
module and n_slow_tokens unchanged, so checkpoints keep their shapes). corr: learned (v11.0: R itself reads Qp) forces
z_source current (LEARNED_FORCED_V113).

v12 (Fable 2026-10-25 docs/collaboration/design/v12_BD_analysis.md §3, brief M6; V12_KEYS + the train key gate_weight).
Both OFF by default = v11.3 exactly: gate_mode v11 | v12 (Part B: the explicit slots by a soft selection softmax(kappa g /
gate_tau_sel) per kind, slot = sum_c w_c g_c r_c, so g is on R's graph; an auxiliary BCE target for g from the world
layer's progress p_t, weight train gate_weight; the last gate layer small-normal instead of zero) with gate_tau_sel > 0;
servo_residual off | on (Part D: a zero-initialised linear servo term W phi added to the diffusion head's action block,
phi from the explicit slots' image-plane offsets to the end effector; needs readout_offset on). gate_mode v12 needs the
v11.1 explicit path and a learnable candidate gate. corr: learned forces both off (LEARNED_FORCED_V12).

v13 (Fable 2026-10-30 docs/collaboration/design/v13_servo_design.md §3, brief M7; V13_KEYS + the train key servo_weight).
Every key at its default = v12 exactly: kf_select argmax | next (Part B: per explicit kind the candidate NEXT along the
world layer's progress - the smallest p_c with p_c >= p_t - keyframes.NEXT_TOL, ties by the largest kappa, none ahead ->
the last of its kind, no p_t -> the largest kappa; deterministic, g leaves the selection and stays a logged diagnostic;
needs the v11.1 explicit path, gate_mode v11 and a localising fast path); servo_version v12 | v13 (Part D, servo_residual
on only: v13 = the phase-gated servo head - gripper open (RAW width >= servo_grip_thr) -> the next grasp (else the next
transit_start), closed -> the next release (else the next transit_end); phi (6) = [unit offset to the end effector, its
length, kappa, valid, grip_closed]; an MLP 6 -> 32 -> action_dim with a zero last layer; its own regression loss L_servo =
mean_b |s_b - mean_t nactions_bt|^2, weight train servo_weight) with servo_grip_thr (m); matcher on | off (Part C: off =
the matcher blocks never run; needs z_source off). servo_residual on under v13 needs corr_camera (the end effector e) but
NOT readout_offset (e is computed whenever readout_offset or the servo needs it: ee_needed), and it builds the v11.1
explicit path even with explicit_readout off (the servo-alone ablation: R stays exactly 0); z_source off with
explicit_readout off is then allowed (the servo is the slow pathway's output). corr: learned forces kf_select argmax and
matcher on (LEARNED_FORCED_V13). servo_apply output | input (Fable 2026-10-30, after M7's risk 1; servo_residual on, either
servo_version): output = the M6 hook on the U-Net's epsilon output (the implied x0 moves by s); input = residual diffusion
- a forward PRE-hook feeds the U-Net x_t - sqrt(abar_t) s (the noisy residual a - s of the same noise) and leaves its
output untouched, so every scheduler step stays on the residual chain (epsilon prediction only; KSP11Policy checks it).

v14 (Fable 2026-10-30 after Screen F13, brief M10; V14_KEYS; every key at its default = v13 exactly): servo_version v14 =
the metric servo - the v13 phase rule picks the active key state, its matched pixel is back-projected with corr_camera onto
the horizontal plane at the prompt demo's own end-effector height of that candidate's chunk (geometry, no learning), the
direction u to that point from the proprioceptive ee_pos enters the action through ONE learned gain g (and one learned
rotation theta of the xy plane) on the servo dims only; L_servo on those dims over the rows with a valid target.
servo_dims xy (default: action dims 0-1) | xyz (+ a learned z shift on dim 2); servo_rot learned (default: theta, zero-init)
| off (theta a zero buffer). Both keys are ignored unless servo_version v14. v14 shares v13's requirements (servo_residual
on, slow on, corr_camera; readout_offset may stay off; the explicit path is built with explicit_readout off) - the
helpers servo_gated_enabled (v13 | v14) / servo14_enabled.
servo_z_at chunk (default = M10's v14 bit for bit) | event (Fable 2026-10-30 after the executor's K14_servo_geom.md, brief
M11: the far-row cosine of u vs the xy chunk mean 0.578 at the chunk height -> 0.667 at the event height): the target
plane's height z_c (and the 'corr' knockout's point) of a NATIVE key-state candidate = the prompt demo's own full-rate
end effector AT its grasp / release event step (the ksp11_kf block's ee_events: proprioception of the prompt demo, not a
label) instead of at the first step of its chunk; 1 Hz candidates keep the chunk's. Ignored unless servo_version v14.
servo_point soft (default = M11's v14 bit for bit) | hard | local3 | local5 | prior5 (brief M12, after K14_servo_geom.md
sections 8c-8d: the trained v14's far cosine 0.45 vs 0.61 / 0.63 with the oracle point - the soft-argmax m_soft of a
diffuse, multi-modal correspondence (kappa_a ~ 0.056) is pulled between its modes): the point of the active candidate's
correspondence the servo back-projects - m_soft | the argmax patch centre | the p-weighted mean over the 3 x 3 / 5 x 5
window around the argmax | that 5 x 5 rule inside a disc of keyframes.SERVO_PRIOR_R (3 / 14 of the corr crop) around the
prompt's own key-state point projected into the current corr frame (matcher.corr_point). Ignored unless servo_version
v14.

v15 (Fable 2026-10-31 after Screen F14, brief M13; V15_KEYS; every key at its default = M12's v14 bit for bit): the
explicit WHERE as a CONDITIONING signal of the denoiser. where_cond off (default) | on: the metric geometry of the v14
servo's active key state (matcher.where_features_v15: its relocation X - P_a, the remaining vector X - ee, their lengths,
kappa, valid, closed) is projected by ksp11_slow.where (a zero-initialised Linear to the U-Net global cond width) and
ADDED to the cond at the end of read() (needs servo_residual on and servo_version v14). servo_shift on (default: the v14
shift) | off: no gain head is built and the U-Net input is never shifted (the pre-hook gets an all-zero shift; train
servo_lr_scale must then be 1). servo_dir goal (default: u = (X - ee)_xy, v14) | delta (u = (X - P_a)_xy: the relocation
of the active key state from the prompt to the current scene; the gain head's phi gains min(|X - P_a|_xy, 0.6); needs
servo_shift on and train servo_weight 0 - the chunk mean L_servo regresses is not the relocation's target). At their
defaults the three keys are ignored outside v14; any other value outside v14 is an error naming the key. The
encoder x train rules (delta / servo_weight, servo_shift off / servo_lr_scale) are check_encoder_train.

v17 (CORE §7 2026-11-05 "where" rethink, brief M15; V17_KEYS; every key at its default = M13 bit for bit): the WHERE as a
change of the COORDINATE FRAME of the one input the policy is known to read (oracle (b'): the current raw ee_pos), not a
new channel. ee_frame absolute (default) | anchor: the current end effector token is formed from ee' = ee - X_a + P_a (X_a =
the v14 geometry's point of the active key state, P_a = the prompt's own end effector there); rows without a valid anchor
keep the raw ee. Needs servo_residual on, servo_version v14, servo_shift off, where_cond off, readout_offset off and
pt_jitter 0; check_encoder_train adds train servo_weight 0 / servo_lr_scale 1. ee_frame_grad off (default: X_a detached) |
on. servo_point gains 'p2p' (the point-to-point matcher rule: ONE prompt patch, the one under the projection of the
candidate's own point, matched against the current frame; window mass < p2p_min_mass in [0, 1] -> invalid). At their
defaults the three keys are ignored outside v14; any other value outside v14 is an error naming the key.
"""

from __future__ import annotations

import math
import numbers
from typing import Dict, List, Optional

from ksp10 import config as C10

# --------------------------------------------------------------------------------------------- the L2 block
# = the v10 switch block of implementation/ksp10/configs/ksp10_L2_B_pooled.yaml (+ its implicit coord_scheme world);
# implementation/ksp11/tests/test_config.py asserts the equality with the yaml
L2_SWITCHES: Dict = dict(mem_split='pooled', events='off', u_pe='off', dup_norm='on', rope='task', prompt_pe='none',
                         query_world_token='on', query_coord_token='on', prompt_self_layers=0, bias='off',
                         coord_scheme='world')

# --------------------------------------------------------------------------------------------- v11 switches
V11_SWITCHES: Dict = dict(
    slow='on',                     # §2 slow pathway on | 'off' = exactly L2 (same cond dim as L2)
    kf_candidates='events',        # §2.1 physical event candidates | 'strided' = second batch (§4.4), not built
    kf_random=2,                   # §2.1 R random control candidates (training: dataset rng; eval: sha256(prompt uid))
    kf_wrist='grasp_release',      # §2.2 wrist frames for grasp / release only | 'none' (no wrist view) | 'all'
    spatial_backbone='dinov3_b16',  # §1.2 frozen Phi: DINOv3 ViT-B/16 (timm) | 'dinov2_b14' (fallback, 196 px)
    spatial_weights='',            # local weights file (timm format); '' = env KSP11_SPATIAL_WEIGHTS (launcher fills it)
    spatial_input=224,             # Phi input side: 224 (dinov3_b16) / 196 (dinov2_b14) -> both a 14 x 14 grid
    patch_budget=2048,             # §2.6 N_tok = sum_c N_p(c) <= 2048 (agentview + wrist), else every frame -> 7 x 7
    patch_pool_grid=7,             # §2.6 pooled grid (2 x 2 average pooling of the 14 x 14 grid)
    matcher_layers=2,              # §2.3 matcher blocks (ablation m3: 3)
    matcher_dim=384,               # §1.3 D_m
    matcher_heads=8,               # §1.3 H_m (head dim 48)
    matcher_rope='on',             # §2.3 world-coordinate RoPE in the current -> key-frame cross-attention | 'off'
    matcher_d_rope=16,             # spec §2.3: the first 1/3 of the 48-d matcher head (8 frequency pairs, periods as L2);
                                   # Fable review 2026-10-18 of the brief's 32 (2/3 rotated left too little pure content)
    footprint_prior='on',          # §2.4 world-change footprint prior (alpha) + footprint token term | 'off'
    footprint_alpha0=2.0, footprint_beta0=0.0,          # §2.4 alpha, beta initial values (learnable)
    explicit_readout='on',         # §2.4 dual-softmax explicit correspondence slots | 'off' (a_2 frozen 0)
    explicit_max=5,                # §2.4 grasp / release / transit_start / transit_end + one random summary
    perceiver_queries=4,           # §2.5 K_s
    perceiver_layers=2,            # §2.5
    gate_init='zero_weight',       # §2.5 (Fable 2026-10-19, K11_P1_screen): gates fixed at 1 and the new U-Net cond
                                   # columns (slow Z / explicit R) zero-initialised = ControlNet zero WEIGHTS: step 0 = L2
                                   # and the slow pathway gets a gradient from step 1 | 'zero' = tanh gates a_1 = a_2 = 0
                                   # (deadlocks: W_new and the slow pathway get no gradient) | 'one' = constants 1 +
                                   # candidate gate fixed 1 (no zero-init of W_new)
    cand_gate='on',                # §2.2 candidate gate g_c = sigmoid(MLP_g(.) + b_g) | 'off' (g = 1)
    cand_gate_bias0=-2.0,          # §2.2 b_g initial value (KEMO negative bias)
    dual_softmax_tau=0.1,          # §2.4 tau initial value (log tau learnable)
    kf_grip_delta=0.01,            # §1.2 gripper-width hysteresis (oracle_events.gripper_events_from_width)
    kf_cross_view='off',           # §2.3 view pairing: current view v -> key frames of view v only ('on' = second batch)
    # ---- v11.1 explicit correspondence (spec §2.9, Fable 2026-10-19 10:00 PDT)
    corr='frozen',                 # 'frozen' = the explicit slots from a FIXED dual softmax on frozen Phi tokens (no grad) |
                                   # 'learned_aux' = + a residual adapter A on those tokens (identity at init) trained by the
                                   # auxiliary correspondence loss (train.corr_weight) | 'learned' = v11.0 exactly (the
                                   # learnable dual softmax on the matcher outputs; forces LEARNED_FORCED below)
    corr_input=224,                # Phi input side of the explicit path: 224 -> 14 x 14 (D3' 2026-10-19: 448 is worse, p_hit 0.31 vs 0.44, and 2.4x step time) | 448 -> 28 x 28 |
                                   # 224 -> 14 x 14 (DINOv2: 392 / 196 px, the same grids)
    corr_key_view='world',         # agentview key frames: the robot-free world view (ksp11_kf agentview_world for native
                                   # events, the prompt's ksp9_world for 1 Hz candidates; raw when absent) | 'raw'
    corr_tau=0.05,                 # fixed dual-softmax temperature (D3' decides; spec preset 0.05)
    corr_alpha=8.0,                # omega = softmax(alpha F^) (D3' decides between 4, 8 and the hard mask)
    corr_omega='soft',             # 'soft' = softmax(alpha F^) | 'hard' = uniform over the patches with F^ >= corr_hard_thr
    corr_hard_thr=0.25,            # the hard mask's threshold on F^ (spec §2.9 "F^ >= 0.25")
    matcher_init='zero_residual',  # §2.9: the output projections of self_q / self_k / cross / ffn of every MatcherBlock
                                   # start at 0 (the Perceiver path's matcher = identity at init) | 'default' (v11.0)
    readout_gate_input='off',      # §2.9: g is NOT an input of MLP_r ('on' = v11.0; forced under corr: learned)
    # ---- v11.1b (Fable 2026-10-19 after D3'; module docstring). The v11.1 values: v11_0 / v11_1 / event / current
    kf_event_rule='v11_1',         # gripper events: 'v11_1' = keyframes.gripper_events_v111 (re-open fraction + pair
                                   # filter) | 'v11_0' = the zig-zag hysteresis (oracle_events, kf_grip_delta)
    kf_grip_open_frac=0.5,         # v11_1: a release must re-open by this fraction of (plateau - grasp width), [0, 1]
    kf_grip_min_dwell=10,          # v11_1: drop adjacent opposite events whose onsets are < 10 native steps apart (0 = off)
    footprint_rule='v11_1c',       # v11_1c: the run inside the event's hold (sharp F_early / F_late), else the hold's own
                                   # change rows (v11_1b = always the hold rows; 'v11_1' = the nearest transit
                                   # run, keyframes.footprint_source | 'v11_0' = v11.0, forced under corr: learned)
    footprint_tau_hold=2.0,        # v11_1b: decay (chunks) of the hold weights towards its start (grasp) / end (release)
    corr_dst_frame='run_start',    # release / transit_end key frame = the prompt frame of the hold's grasp chunk / the
                                   # run's start (before the object arrives) | 'event' = their own frame (v11.1)
    corr_dst_target='next_rest',   # release / transit_end aux target = the object's next-rest pixel (training labels)
                                   # | 'current' = its current pixel (v11.1)
    corr_rest_window=20,           # next_rest: native steps without motion that make a rest (>= 1)
    corr_rest_eps=0.002,           # next_rest: m per native step above which the object moves (> 0)
    # ---- v11.2 (spec §2.10, Fable 2026-10-19 13:00 PDT; brief M3 Part A). Off = v11.1b exactly (same MLP_r)
    readout_offset='off',          # 'on' = MLP_r of every explicit candidate also reads [Fourier_8(m_soft - e);
                                   # Fourier_8(m_hard - e); m_soft - e; e_valid] (e = the end-effector pixel in the corr
                                   # coordinates; zeros + e_valid 0 where e is missing / outside the crop and on the wrist
                                   # view) | 'off'
    corr_camera=None,              # None | path of an .npz holding cam_agentview (4, 4) (+ image_size, default 256): the
                                   # CONSTANT agentview calibration that projects the proprioceptive ee_pos (tools/ksp11/
                                   # labels.py camera writes it); required by readout_offset on, opened at construction
    # ---- v11.3 (brief M4; module docstring). current = v11.2 exactly
    z_source='current',            # Perceiver Z from: 'current' = the current frame's matcher outputs Qp (v11.0 - v11.2) |
                                   # 'prompt' = the prompt's key-frame tokens only (blind to the current frame) | 'off' = 0
    # ---- v12 (Fable 2026-10-25 v12_BD_analysis §3, brief M6; module docstring). Both OFF = v11.3 exactly
    gate_mode='v11',               # 'v11' = argmax slot selection by kappa g, slot = r (g off R's graph) | 'v12' = soft
                                   # selection softmax(kappa g / gate_tau_sel) per kind, slot = sum_c w_c g_c r_c, the
                                   # auxiliary gate target (train gate_weight) and a small-normal last gate layer
    gate_tau_sel=0.1,              # v12: temperature of the soft slot selection (kappa g in [0, 1]: 0.1 keeps it peaked)
    servo_residual='off',          # 'on' = a zero-initialised linear servo term W phi on the diffusion head's action block
                                   # (phi = the explicit slots' image-plane offsets to the end effector; needs
                                   # readout_offset on) | 'off'
    # ---- v13 (Fable 2026-10-30 v13_servo_design §3, brief M7; module docstring). Every key at its default = v12 exactly
    kf_select='argmax',            # explicit slot per kind: 'argmax' = the largest kappa g (v11 / v12) | 'next' = the candidate
                                   # next along p_t (p_c >= p_t - 0.25, the smallest p_c; ties: largest kappa; none ahead:
                                   # the last of its kind; no p_t: largest kappa) - deterministic, g not used
    matcher='on',                  # 'off' = the matcher blocks never run (prompt nor current side; needs z_source off)
    servo_version='v12',           # servo_residual on: 'v12' = linear W phi (22; needs readout_offset on) | 'v13' = the
                                   # phase-gated MLP servo head (phi 6) + its regression loss (train servo_weight) |
                                   # 'v14' = the metric servo (v13's phase rule; the back-projected target point, one
                                   # learned gain on the servo dims; brief M10)
    servo_grip_thr=0.06,           # v13: the RAW gripper width (gripper_states q0 - q1, m) below which the gripper is closed
    servo_apply='output',          # servo_residual on: where the shift s enters the diffusion head - 'output' = the M6 hook
                                   # (epsilon: output - sqrt(abar_t / (1 - abar_t)) s, the implied x0 moves by s) | 'input' =
                                   # residual diffusion (a U-Net forward PRE-hook feeds x_t - sqrt(abar_t) s, the output is
                                   # untouched: the U-Net denoises a - s; epsilon prediction only)
    # ---- v14 (Fable 2026-10-30 after Screen F13, brief M10; module docstring). Ignored unless servo_version v14
    servo_dims='xy',               # v14: the action dims the metric servo shifts - 'xy' = 0-1 (g R(theta) u) | 'xyz' = 0-2
                                   # (+ a learned z shift); rot6d 3-8 and the gripper 9 are never shifted
    servo_rot='learned',           # v14: 'learned' = one scalar rotation theta of u in the xy plane (zero-init, undecayed: the
                                   # camera frame -> controller frame calibration) | 'off' = theta a zero buffer (R = I)
    servo_z_at='chunk',            # v14 (brief M11): the target plane height / 'corr' point of a native (grasp / release)
                                   # candidate - 'chunk' = the prompt's ee_pos at the candidate's chunk (M10) | 'event' =
                                   # the prompt demo's own full-rate ee_pos at the event step (ksp11_kf ee_events)
    servo_point='soft',            # v14 (brief M12): the point of the active candidate's correspondence the servo
                                   # back-projects - 'soft' = m_soft (M11) | 'hard' = the argmax patch centre |
                                   # 'local3' / 'local5' = the p-mean over the 3 x 3 / 5 x 5 window around the argmax |
                                   # 'prior5' = local5 inside a disc around the prompt's own key-state point
                                   # (matcher.corr_point)
    # ---- v15 (Fable 2026-10-31 after Screen F14, brief M13; module docstring). Every key at its default = M12's v14
    where_cond='off',              # v15: 'on' = the active key state's metric geometry -> ksp11_slow.where (zero-init Linear)
                                   # ADDED to the U-Net global cond (needs servo_residual on, servo_version v14) | 'off'
    servo_shift='on',              # v15: 'on' = the v14 shift on the U-Net input | 'off' = no gain head, no shift (needs v14)
    servo_dir='goal',              # v15: the shift's direction - 'goal' = (X - ee)_xy (v14) | 'delta' = (X - P_a)_xy, the
                                   # relocation of the active key state prompt -> current (needs servo_shift on, v14 and
                                   # train servo_weight 0)
    # ---- v17 (CORE §7 2026-11-05 "where" rethink, brief M15; module docstring). Every key at its default = M13 exactly
    ee_frame='absolute',           # v17: the CURRENT proprioceptive ee_pos token of BPP's tokenizer - 'absolute' (today) |
                                   # 'anchor' = expressed in the active key state's anchor frame, ee' = ee - X_a + P_a
                                   # (X_a = the v14 geometry's back-projected point, P_a = the prompt's own key-state end
                                   # effector cand_pt[a]); needs servo_residual on, servo_version v14, servo_shift off,
                                   # where_cond off, readout_offset off
    ee_frame_grad='off',           # v17 anchor: 'off' = X_a detached before it touches the token | 'on' = L_diff reaches
                                   # the matcher / adapter through X_a (frozen DINO stays frozen)
    p2p_min_mass=0.0,              # v17 servo_point p2p: a window mass below it -> the row's anchor is invalid (raw ee)
)
V11B_KEYS = ('kf_event_rule', 'kf_grip_open_frac', 'kf_grip_min_dwell', 'footprint_rule', 'footprint_tau_hold',
             'corr_dst_frame', 'corr_dst_target', 'corr_rest_window', 'corr_rest_eps')
V11_1_VALUES = dict(kf_event_rule='v11_0', footprint_rule='v11_1', corr_dst_frame='event', corr_dst_target='current')
V112_KEYS = ('readout_offset', 'corr_camera')               # v11.2 encoder keys (+ the train key obs_dropout)
V113_KEYS = ('z_source',)                                  # v11.3 encoder key
V12_KEYS = ('gate_mode', 'gate_tau_sel', 'servo_residual')  # v12 encoder keys (+ the train key gate_weight)
V13_KEYS = ('kf_select', 'matcher', 'servo_version', 'servo_grip_thr',   # v13 encoder keys (+ the train key servo_weight)
            'servo_apply')
V14_KEYS = ('servo_dims', 'servo_rot', 'servo_z_at',      # v14 encoder keys (servo_version accepts 'v14'; M11:
            'servo_point')                                 # servo_z_at; M12: servo_point)
V15_KEYS = ('where_cond', 'servo_shift', 'servo_dir')      # v15 encoder keys (brief M13; act under servo_version v14 only)
V15_DEFAULTS = dict(where_cond='off', servo_shift='on', servo_dir='goal')   # = M12's v14 (and ignored outside v14)
V17_KEYS = ('ee_frame', 'ee_frame_grad', 'p2p_min_mass')    # v17 encoder keys (brief M15; act under servo_version v14
                                                           # only; servo_point gains 'p2p')
V17_DEFAULTS = dict(ee_frame='absolute', ee_frame_grad='off', p2p_min_mass=0.0)   # = M13 (and ignored outside v14)
SERVO_GATED_VERSIONS = ('v13', 'v14')                      # the phase-gated servo heads (v13's phase rule / next pointer)

SWITCH_VALUES11 = dict(slow=('on', 'off'), kf_candidates=('events',), kf_wrist=('grasp_release', 'none', 'all'),
                       spatial_backbone=('dinov3_b16', 'dinov2_b14'), matcher_rope=('on', 'off'),
                       footprint_prior=('on', 'off'), explicit_readout=('on', 'off'), gate_init=('zero_weight', 'zero', 'one'),
                       cand_gate=('on', 'off'), kf_cross_view=('off',),
                       corr=('frozen', 'learned_aux', 'learned'), corr_input=(224, 448), corr_key_view=('world', 'raw'),
                       corr_omega=('soft', 'hard'), matcher_init=('zero_residual', 'default'),
                       readout_gate_input=('off', 'on'),
                       kf_event_rule=('v11_1', 'v11_0'), footprint_rule=('v11_1c', 'v11_1b', 'v11_1', 'v11_0'),
                       corr_dst_frame=('run_start', 'event'), corr_dst_target=('next_rest', 'current'),
                       readout_offset=('off', 'on'), z_source=('current', 'prompt', 'off'),
                       gate_mode=('v11', 'v12'), servo_residual=('off', 'on'),
                       kf_select=('argmax', 'next'), matcher=('on', 'off'), servo_version=('v12', 'v13', 'v14'),
                       servo_apply=('output', 'input'), servo_dims=('xy', 'xyz'), servo_rot=('learned', 'off'),
                       servo_z_at=('chunk', 'event'),
                       servo_point=('soft', 'hard', 'local3', 'local5', 'prior5', 'p2p'),   # = keyframes.SERVO_POINT_RULES
                       where_cond=('off', 'on'), servo_shift=('on', 'off'), servo_dir=('goal', 'delta'),   # v15
                       ee_frame=('absolute', 'anchor'), ee_frame_grad=('off', 'on'))                       # v17

SPATIAL_INPUT = dict(dinov3_b16=224, dinov2_b14=196)       # §1.2: both give 14 x 14 = 196 patches
SPATIAL_GRID = 14
N_EXPLICIT_KINDS = 4                                       # grasp, release, transit_start, transit_end (+ random)
PATCH_PX = dict(dinov3_b16=16, dinov2_b14=14)              # Phi patch side (px)
CORR_GRID = {224: 14, 448: 28}                             # corr_input -> patch grid side of the explicit path
# corr: learned = v11.0 exactly (spec §2.9 "learned = the v11.0 path"): these keys take the v11.0 values whatever the
# config says (the v11.1 defaults are not errors there; a copy "ksp11_chain with corr: learned" needs one key)  # FABLE-REVIEW
# v11.1b (brief M2 + amendment): + footprint_rule v11_0, corr_dst_frame event, corr_dst_target current. kf_event_rule
# is NOT forced (the brief lists only these three): a v11.0-exact run also pins kf_event_rule: v11_0   # FABLE-REVIEW
# v11.2 (brief M3 Part C): + readout_offset off (the v11.0 DualSoftmaxReadout has no offset input)
LEARNED_FORCED = dict(corr_input=224, corr_key_view='raw', matcher_init='default', readout_gate_input='on',
                      footprint_rule='v11_0', corr_dst_frame='event', corr_dst_target='current', readout_offset='off')
# v11.3 (brief M4): + z_source current (the v11.0 DualSoftmaxReadout reads Qp itself). A dict of its own, applied right
# after LEARNED_FORCED, so LEARNED_FORCED stays the v11.2 constant its test pins                       # FABLE-REVIEW
LEARNED_FORCED_V113 = dict(z_source='current')
# v12 (brief M6): corr: learned (v11.0) has neither the v11.1 explicit path the soft selection / servo read nor the end
# effector: both switches forced off (a dict of its own, as LEARNED_FORCED_V113)
LEARNED_FORCED_V12 = dict(gate_mode='v11', servo_residual='off')
# v13 (brief M7): the v11.0 readout selects by argmax kappa g over the matcher outputs Qp: kf_select argmax, matcher on
# (servo_residual is already forced off by LEARNED_FORCED_V12)                                           # FABLE-REVIEW
LEARNED_FORCED_V13 = dict(kf_select='argmax', matcher='on')

DEFAULT_KSP11: Dict = dict(C10.DEFAULT_KSP10)
DEFAULT_KSP11.update(L2_SWITCHES)
DEFAULT_KSP11.update(V11_SWITCHES)
DEFAULT_KSP11['allow_l2_override'] = False

# brief §1: L_diff only (P10) ... + spec §2.9 lambda_corr of the auxiliary correspondence loss (corr: learned_aux only)
# + v11.2 (spec §2.10 (b), brief M3 Part B) obs_dropout: the per-row probability of zeroing the current agentview feature
# token(s) of BPP's observation encoder while training (0 = no dropout, nothing installed)
DEFAULT_TRAIN11: Dict = dict(C10.DEFAULT_TRAIN10)
DEFAULT_TRAIN11['corr_weight'] = 1.0
DEFAULT_TRAIN11['obs_dropout'] = 0.0
# + v12 (brief M6 Part B) gate_weight: the weight of the auxiliary gate loss L_gate (encoder gate_mode v12 only)
DEFAULT_TRAIN11['gate_weight'] = 0.1
# + v13 (brief M7 Part D) servo_weight: the weight of the servo head's regression loss L_servo (encoder servo_residual on
# with servo_version v13 only; 0 = no L_servo in the loss, still logged)
DEFAULT_TRAIN11['servo_weight'] = 1.0
# + servo_lr_scale (Fable 2026-10-30, after the Phase 1k DDP smoke: the zero-init head moved 0.010 in 250 steps - under Adam
# a parameter moves <= lr per step, so at BPP's 5e-5 the head cannot reach the O(1) chunk-mean target within a 2-ep screen;
# the ksp9 beta_lr_scale precedent): the LR multiplier of the v13 servo head's parameters (ksp11_slow.servo13.*) in BPP's
# optimizer (KSP11Policy.get_optimizer: their own param groups at lr x servo_lr_scale, the decay rule unchanged). 1 = today.
# v14 (brief M10): the same for the v14 head (ksp11_slow.servo14.*, theta included); the v14 screens run 1.0.
DEFAULT_TRAIN11['servo_lr_scale'] = 1.0
TRAIN11_KEYS = ('corr_weight', 'obs_dropout', 'gate_weight', 'servo_weight',   # the v11 train keys (KSP10Policy never
                'servo_lr_scale')                                               # sees them)

SECOND_BATCH = dict(kf_candidates=('strided', 'learned top-k candidates (spec §4.4 "strided", second batch)'),
                    kf_cross_view=('on', 'cross-view correspondence (spec §2.3 "left as an ablation")'))


def ksp10_view(cfg: dict) -> dict:
    """The dict KSP10ObsEncoder.__init__ receives: every ksp10 key of the v11 config (the L2 block + the inherited
    Stage 0 / world branch / localiser keys)."""
    return {k: cfg[k] for k in C10.DEFAULT_KSP10}


def _real(cfg: dict, key: str) -> float:
    """A finite real number (int / float, not bool / str) -> float; ValueError otherwise."""
    v = cfg[key]
    if isinstance(v, (bool, str)) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
        raise ValueError(f'ksp11.{key} must be a finite number, got {v!r}')
    return float(v)


def _integer(cfg: dict, key: str, lo: int) -> int:
    """An integer-valued number >= lo (10 or 10.0, not bool / str / 10.5) -> int; ValueError otherwise."""
    v = cfg[key]
    ok = not isinstance(v, (bool, str)) and isinstance(v, numbers.Real) and math.isfinite(float(v))
    if not ok or int(v) != v or int(v) < int(lo):
        raise ValueError(f'ksp11.{key} must be an integer >= {lo}, got {v!r}')
    return int(v)


def event_config(cfg: dict) -> dict:
    """The gripper-event rule of a resolved encoder config (or of the dataset's 'ksp11' entry, the same key names):
    dict(rule, open_frac, min_dwell) = the `events` argument of ksp11.eval.keyframe_block / attach_keyframes (the
    hysteresis delta is kf_grip_delta, passed separately)."""
    return dict(rule=str(cfg['kf_event_rule']), open_frac=float(cfg['kf_grip_open_frac']),
                min_dwell=int(cfg['kf_grip_min_dwell']))


def missing_v11b(user: Optional[dict]) -> List[str]:
    """The v11.1b keys a user encoder config does not set (a checkpoint trained before v11.1b stores none of them:
    resolve() then applies the v11.1b defaults, NOT the v11.1 behaviour V11_1_VALUES it was trained with)."""
    u = dict(user or {})
    return [k for k in V11B_KEYS if k not in u]


def resolve(user: Optional[dict] = None) -> dict:
    """DEFAULT_KSP11 updated with `user`; unknown keys, invalid values and changes of the L2 block (without
    allow_l2_override) are errors. The ksp10 view must resolve as well (ksp10 / ksp9 validate their own keys)."""
    base = dict(DEFAULT_KSP11)
    user = dict(user or {})
    unknown = set(user) - set(base)
    if unknown:
        raise ValueError(f'unknown ksp11 keys {sorted(unknown)}')
    if not bool(user.get('allow_l2_override', False)):
        changed = sorted(k for k in L2_SWITCHES if k in user and user[k] != L2_SWITCHES[k])
        if changed:
            raise ValueError(f'ksp11: the L2 block (fast path, spec §1.1 / P7) is fixed; {changed} differ from '
                             'ksp10_L2_B_pooled (set allow_l2_override: True for an ablation)')
    base.update(user)
    for key, (value, what) in SECOND_BATCH.items():
        if base[key] == value:
            raise ValueError(f"ksp11.{key}={value!r}: {what} is not built in this implementation batch")
    for key, allowed in SWITCH_VALUES11.items():
        if base[key] not in allowed:
            raise ValueError(f'ksp11.{key} must be one of {allowed}, got {base[key]!r}')
    want = SPATIAL_INPUT[base['spatial_backbone']]
    if int(base['spatial_input']) != want:
        raise ValueError(f"ksp11.spatial_input must be {want} for {base['spatial_backbone']} (a 14 x 14 patch grid), "
                         f"got {base['spatial_input']}")
    for key in ('kf_random', 'patch_budget', 'matcher_layers', 'matcher_dim', 'matcher_heads', 'perceiver_queries',
                'perceiver_layers', 'patch_pool_grid', 'matcher_d_rope'):
        if int(base[key]) != base[key] or int(base[key]) < (0 if key == 'kf_random' else 1):
            raise ValueError(f'ksp11.{key} must be a {"non-negative" if key == "kf_random" else "positive"} '
                             f'integer, got {base[key]!r}')
    g = int(base['patch_pool_grid'])
    if SPATIAL_GRID % g or g >= SPATIAL_GRID:
        raise ValueError(f'ksp11.patch_pool_grid must divide {SPATIAL_GRID} and be smaller (2 x 2 pooling -> 7)')
    if int(base['matcher_dim']) % int(base['matcher_heads']) or int(base['matcher_dim']) % 4:
        raise ValueError('ksp11.matcher_dim must be divisible by matcher_heads and by 4 (2-D sine-cosine PE)')
    head = int(base['matcher_dim']) // int(base['matcher_heads'])
    if int(base['matcher_d_rope']) % 2 or int(base['matcher_d_rope']) > head:
        raise ValueError(f'ksp11.matcher_d_rope must be even and <= the matcher head dim ({head})')
    if int(base['explicit_max']) != N_EXPLICIT_KINDS + 1:
        raise ValueError(f'ksp11.explicit_max is structural (grasp / release / transit_start / transit_end + one '
                         f'random summary = {N_EXPLICIT_KINDS + 1}), got {base["explicit_max"]}')
    if not float(base['dual_softmax_tau']) > 0 or not float(base['kf_grip_delta']) > 0:
        raise ValueError('ksp11.dual_softmax_tau and kf_grip_delta must be > 0')
    # ---- v11.1 (spec §2.9): validated as given, then corr: learned forces the v11.0 values
    try:
        tau, alpha, thr = (float(base[k]) for k in ('corr_tau', 'corr_alpha', 'corr_hard_thr'))
    except (TypeError, ValueError):
        raise ValueError('ksp11.corr_tau / corr_alpha / corr_hard_thr must be numbers') from None
    if not (math.isfinite(tau) and tau > 0):
        raise ValueError(f'ksp11.corr_tau must be a finite number > 0, got {base["corr_tau"]!r}')
    if not (math.isfinite(alpha) and alpha >= 0):            # alpha 0 = uniform omega          # FABLE-REVIEW
        raise ValueError(f'ksp11.corr_alpha must be a finite number >= 0, got {base["corr_alpha"]!r}')
    if not 0.0 < thr <= 1.0:                                 # F^ is max-normalised to [0, 1]   # FABLE-REVIEW
        raise ValueError(f'ksp11.corr_hard_thr must be in (0, 1] (a threshold on the max-normalised footprint), '
                         f'got {base["corr_hard_thr"]!r}')
    # ---- v11.1b: validated as given (numbers: no bool / str), stored as float / int
    frac = _real(base, 'kf_grip_open_frac')
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f'ksp11.kf_grip_open_frac must be in [0, 1], got {base["kf_grip_open_frac"]!r}')
    tau_hold, eps = _real(base, 'footprint_tau_hold'), _real(base, 'corr_rest_eps')
    if not tau_hold > 0:
        raise ValueError(f'ksp11.footprint_tau_hold must be > 0 (chunks), got {base["footprint_tau_hold"]!r}')
    if not eps > 0:
        raise ValueError(f'ksp11.corr_rest_eps must be > 0 (m per native step), got {base["corr_rest_eps"]!r}')
    base.update(kf_grip_open_frac=frac, kf_grip_min_dwell=_integer(base, 'kf_grip_min_dwell', 0),
                footprint_tau_hold=tau_hold, corr_rest_window=_integer(base, 'corr_rest_window', 1), corr_rest_eps=eps)
    base['corr_input'] = int(base['corr_input'])
    # ---- v11.2: corr_camera is None or a path string (its file is opened by the encoder, not here: resolve() stays
    # pure - the launcher / workspace / eval resolve configs on machines that may not hold the file)   # FABLE-REVIEW
    cam = base['corr_camera']
    if cam is not None and not (isinstance(cam, str) and cam.strip()):
        raise ValueError(f'ksp11.corr_camera must be None or the path of an .npz with cam_agentview, got {cam!r}')
    # ---- v12: gate_tau_sel a finite number > 0 (validated even when gate_mode is v11: a typo never waits)
    tau_sel = _real(base, 'gate_tau_sel')
    if not tau_sel > 0:
        raise ValueError(f'ksp11.gate_tau_sel must be > 0, got {base["gate_tau_sel"]!r}')
    base['gate_tau_sel'] = tau_sel
    # ---- v13: servo_grip_thr a finite number > 0 (m; validated whatever servo_version: a typo never waits)
    grip_thr = _real(base, 'servo_grip_thr')
    if not grip_thr > 0:
        raise ValueError(f'ksp11.servo_grip_thr must be > 0 (a gripper width in m), got {base["servo_grip_thr"]!r}')
    base['servo_grip_thr'] = grip_thr
    if base['corr'] == 'learned':
        base.update(LEARNED_FORCED)
        base.update(LEARNED_FORCED_V113)
        base.update(LEARNED_FORCED_V12)
        base.update(LEARNED_FORCED_V13)
    # ---- v11.3: z_source prompt / off only act on the slow pathway; off without the explicit readout would leave the
    # slow pathway with no output at all (= L2 with zero cond columns: use slow off)                   # FABLE-REVIEW
    # v13: ... unless the v13 servo is on (its shift on the action block is the output: the servo-alone ablation)
    if base['z_source'] != 'current':
        if base['slow'] != 'on':
            raise ValueError(f"ksp11.z_source {base['z_source']!r} needs the slow pathway (slow on)")
        if base['z_source'] == 'off' and base['explicit_readout'] != 'on' and not servo_gated_enabled(base):
            raise ValueError('ksp11.z_source off with explicit_readout off leaves the slow pathway without any output '
                             '(Z = 0 and R = 0): use slow off (or servo_residual on with servo_version v13 | v14)')
    # ---- v13 Part C: matcher off skips the matcher blocks, whose outputs only the Perceiver Z reads (z_source current /
    # prompt; corr: learned forces matcher on)                                                          # FABLE-REVIEW
    if base['matcher'] == 'off':
        if base['slow'] != 'on':
            raise ValueError('ksp11.matcher off needs the slow pathway (slow on)')
        if base['z_source'] != 'off':
            raise ValueError(f"ksp11.matcher off needs z_source off (z_source {base['z_source']!r} reads the matcher's "
                             'outputs)')
    if base['readout_offset'] == 'on':                       # after the forcing: corr: learned has no offset input
        if base['corr_camera'] is None:
            raise ValueError('ksp11.readout_offset on needs corr_camera (an .npz holding cam_agentview (4, 4): '
                             'tools/ksp11/labels.py camera --root LABELS --out FILE)')
        if not corr_enabled(base):                           # no explicit readout to extend    # FABLE-REVIEW
            raise ValueError('ksp11.readout_offset on needs the v11.1 explicit path (slow on, explicit_readout on, '
                             'corr frozen | learned_aux)')
    # ---- v12 (after the forcing): the soft selection acts on the v11.1 explicit path and needs a learnable candidate
    # gate (cand_gate on, gate_init zero | zero_weight); the servo reads the end effector of readout_offset  # FABLE-REVIEW
    if base['gate_mode'] == 'v12':
        if not corr_enabled(base):
            raise ValueError('ksp11.gate_mode v12 needs the v11.1 explicit path (slow on, explicit_readout on, corr frozen '
                             '| learned_aux)')
        if not cand_gate_enabled(base):
            raise ValueError('ksp11.gate_mode v12 needs the learnable candidate gate (cand_gate on, gate_init zero_weight '
                             '| zero): with g fixed at 1 there is nothing to learn')
    if base['servo_residual'] == 'on':
        # v13: e decoupled from readout_offset (brief M7 Part D.2); v14 (brief M10) the same requirements - its target
        # point is the back-projection through corr_camera, and e is still computed for the trace  # FABLE-REVIEW
        if base['servo_version'] in SERVO_GATED_VERSIONS:
            v = base['servo_version']
            if base['slow'] != 'on':
                raise ValueError(f'ksp11.servo_residual on (servo_version {v}) needs the slow pathway (slow on)')
            if base['corr_camera'] is None:
                raise ValueError(f'ksp11.servo_residual on (servo_version {v}) needs corr_camera (the end effector e: the '
                                 'label rows while training, the corr_camera projection of ee_pos at evaluation; an .npz '
                                 'holding cam_agentview (4, 4)); readout_offset may stay off')
        elif not offset_enabled(base):
            raise ValueError('ksp11.servo_residual on needs readout_offset on (the end effector e: labels while training, '
                             'the corr_camera projection of ee_pos at evaluation) on the v11.1 explicit path')
    # ---- v15 (brief M13; after the forcing: corr: learned has no servo): the three keys act on the v14 metric servo only.
    # At their defaults they are ignored elsewhere (every chain yaml pins them); any other value outside v14 is an error
    # naming the key (never a silently inactive switch)
    v14 = servo14_enabled(base)
    if not v14:
        for key in V15_KEYS:
            if base[key] != V15_DEFAULTS[key]:
                raise ValueError(f"ksp11.{key} {base[key]!r} needs servo_residual on and servo_version v14 (the v14 metric "
                                 f"servo's geometry of the active key state), got servo_residual "
                                 f"{base['servo_residual']!r} / servo_version {base['servo_version']!r}")
    if base['servo_dir'] == 'delta' and base['servo_shift'] != 'on':
        raise ValueError("ksp11.servo_dir delta is the direction of the v14 shift: it needs servo_shift on (servo_shift off "
                         'builds no gain head and never shifts)')
    if (v14 and base['servo_shift'] == 'off' and base['where_cond'] == 'off' and base['z_source'] == 'off'
            and base['explicit_readout'] != 'on'):
        # the z_source / explicit_readout rule above, with the v14 servo neither shifting nor conditioning   # FABLE-REVIEW
        raise ValueError('ksp11.servo_shift off with where_cond off, z_source off and explicit_readout off leaves the slow '
                         'pathway without any output (no shift, Z = 0, R = 0, no where cond)')
    # ---- v17 (brief M15): p2p_min_mass a number in [0, 1] (validated whatever servo_version: a typo never waits); the
    # three keys act on the v14 geometry only (a non-default value outside v14 is an error naming the key, as v15's);
    # ee_frame anchor is tested ALONE: any other v14 output switch on is an error, never a silent combination
    mm = _real(base, 'p2p_min_mass')
    if not 0.0 <= mm <= 1.0:
        raise ValueError(f"ksp11.p2p_min_mass must be in [0, 1] (a window mass), got {base['p2p_min_mass']!r}")
    base['p2p_min_mass'] = mm
    if not v14:
        for key in V17_KEYS:
            if base[key] != V17_DEFAULTS[key]:
                raise ValueError(f"ksp11.{key} {base[key]!r} needs servo_residual on and servo_version v14 (the v14 "
                                 f"geometry of the active key state), got servo_residual {base['servo_residual']!r} / "
                                 f"servo_version {base['servo_version']!r}")
    if base['ee_frame'] == 'anchor':
        for key, want in (('servo_shift', 'off'), ('where_cond', 'off'), ('readout_offset', 'off')):
            if base[key] != want:
                raise ValueError(f"ksp11.ee_frame anchor is tested alone: it needs {key} {want!r}, got {key} "
                                 f'{base[key]!r} (combining v17 with the v14 shift / the v15 where cond / the offset '
                                 'readout is not supported)')
        if float(base['pt_jitter']) != 0.0:                                                       # FABLE-REVIEW
            raise ValueError(f"ksp11.ee_frame anchor needs pt_jitter 0 (the slow pathway runs BEFORE ksp10's read and "
                             f"cannot see the jitter ksp10 draws there), got pt_jitter {base['pt_jitter']!r}")
    # ---- v13 Part B: the progress-indexed selection replaces the slot rule of the v11.1 explicit path; gate_mode v12 is
    # another slot rule (soft selection + the gate target), so the two cannot be combined              # FABLE-REVIEW
    if base['kf_select'] == 'next':
        if not corr_enabled(base):
            raise ValueError('ksp11.kf_select next needs the v11.1 explicit path (slow on, corr frozen | learned_aux, '
                             'explicit_readout on or the v13 servo)')
        if base['gate_mode'] == 'v12':
            raise ValueError('ksp11.kf_select next replaces the slot selection: it cannot be combined with gate_mode v12 '
                             '(soft selection + gate target); use gate_mode v11 (g stays a logged diagnostic)')
    view = C10.resolve(ksp10_view(base))
    if base['slow'] == 'on':
        if not C10.world_branch_needed(view):
            raise ValueError('ksp11 slow pathway needs the world branch (Stage 0 phases / k / rho for the transit '
                             'candidates and the world-change footprints)')
        if base['matcher_rope'] == 'on' and not C10.query_localisation_needed(view):
            raise ValueError('ksp11 matcher_rope needs p_t of the query rows (a localising fast path)')
        if base['kf_select'] == 'next' and not C10.query_localisation_needed(view):
            raise ValueError('ksp11 kf_select next needs p_t of the query rows (a localising fast path)')
    return base


def resolve_train(user: Optional[dict] = None) -> dict:
    """ksp10's train config (L_diff only, its own validation) + the v11 train keys (TRAIN11_KEYS: corr_weight = the
    auxiliary correspondence loss weight, spec §2.9 lambda_corr, used with corr: learned_aux only; v11.2 obs_dropout =
    the per-row probability of zeroing the current agentview feature tokens while training, a number in [0, 1)).
    KSP11Policy hands KSP10Policy the dict without the v11 keys (split_train)."""
    user = dict(user or {})
    extra = {k: user.pop(k) for k in TRAIN11_KEYS if k in user}
    out = C10.resolve_train(user)
    w = float(extra.get('corr_weight', DEFAULT_TRAIN11['corr_weight']))
    if not (math.isfinite(w) and w >= 0):
        raise ValueError(f'ksp11_train.corr_weight must be a finite number >= 0, got {extra.get("corr_weight")!r}')
    out['corr_weight'] = w
    p = extra.get('obs_dropout', DEFAULT_TRAIN11['obs_dropout'])
    ok = not isinstance(p, (bool, str)) and isinstance(p, numbers.Real) and math.isfinite(float(p))
    if not ok or not 0.0 <= float(p) < 1.0:        # 1 = never an agentview token: not a training setting  # FABLE-REVIEW
        raise ValueError(f'ksp11_train.obs_dropout must be a number in [0, 1), got {p!r}')
    out['obs_dropout'] = float(p)
    gw = extra.get('gate_weight', DEFAULT_TRAIN11['gate_weight'])
    ok = not isinstance(gw, (bool, str)) and isinstance(gw, numbers.Real) and math.isfinite(float(gw))
    if not ok or float(gw) < 0.0:
        raise ValueError(f'ksp11_train.gate_weight must be a finite number >= 0, got {gw!r}')
    out['gate_weight'] = float(gw)
    sw = extra.get('servo_weight', DEFAULT_TRAIN11['servo_weight'])
    ok = not isinstance(sw, (bool, str)) and isinstance(sw, numbers.Real) and math.isfinite(float(sw))
    if not ok or float(sw) < 0.0:
        raise ValueError(f'ksp11_train.servo_weight must be a finite number >= 0, got {sw!r}')
    out['servo_weight'] = float(sw)
    ls = extra.get('servo_lr_scale', DEFAULT_TRAIN11['servo_lr_scale'])
    ok = not isinstance(ls, (bool, str)) and isinstance(ls, numbers.Real) and math.isfinite(float(ls))
    if not ok or float(ls) <= 0.0:
        raise ValueError(f'ksp11_train.servo_lr_scale must be a finite number > 0, got {ls!r}')
    out['servo_lr_scale'] = float(ls)
    return out


def split_train(cfg: dict):
    """A resolved v11 train config -> (the ksp10 train config, {v11 key: value})."""
    return ({k: v for k, v in cfg.items() if k not in TRAIN11_KEYS}, {k: cfg[k] for k in TRAIN11_KEYS if k in cfg})


def slow_enabled(cfg: dict) -> bool:
    return cfg['slow'] == 'on'


def corr_enabled(cfg: dict) -> bool:
    """The v11.1 explicit path (spec §2.9: frozen Phi tokens at corr_input -> fixed dual softmax -> explicit slots) is
    built: slow on, explicit_readout on, corr frozen | learned_aux (corr: learned = the v11.0 DualSoftmaxReadout).
    v13 (brief M7): also with explicit_readout off when the v13 servo reads it (servo13_enabled; R stays 0 there); v14
    (brief M10): the same for the v14 servo (servo_gated_enabled)."""
    return (slow_enabled(cfg) and cfg['corr'] != 'learned'
            and (cfg['explicit_readout'] == 'on' or servo_gated_enabled(cfg)))


def corr_aux(cfg: dict) -> bool:
    """The residual adapter A + the auxiliary correspondence loss (corr: learned_aux)."""
    return corr_enabled(cfg) and cfg['corr'] == 'learned_aux'


def offset_enabled(cfg: dict) -> bool:
    """v11.2 Part A (spec §2.10 (a)): the explicit readout reads the end-effector-relative offset m - e (readout_offset on
    on the v11.1 explicit path; resolve() refuses it elsewhere and corr: learned forces it off)."""
    return corr_enabled(cfg) and cfg['readout_offset'] == 'on'


def z_source(cfg: dict) -> str:
    """v11.3 Perceiver Z source of a resolved config: 'current' (v11.0 - v11.2) | 'prompt' | 'off'; a dict without the
    key (a pre-v11.3 config) -> 'current'."""
    return str(cfg.get('z_source', 'current'))


def gate_mode(cfg: dict) -> str:
    """v12 Part B: 'v11' (argmax selection, the v11.3 behaviour) | 'v12' (soft selection + the gate target); a dict without
    the key (a pre-v12 config) -> 'v11'."""
    return str(cfg.get('gate_mode', 'v11'))


def servo_enabled(cfg: dict) -> bool:
    """v12 Part D: the servo residual on the action block (servo_residual on; resolve() requires readout_offset on and
    corr: learned forces it off); a dict without the key -> off."""
    return slow_enabled(cfg) and str(cfg.get('servo_residual', 'off')) == 'on'


def servo_version(cfg: dict) -> str:
    """v13: 'v12' (the linear W phi of M6) | 'v13' (the phase-gated servo head + L_servo) | 'v14' (brief M10: the metric
    servo); a dict without the key -> v12."""
    return str(cfg.get('servo_version', 'v12'))


def servo13_enabled(cfg: dict) -> bool:
    """v13 Part D: the servo residual on with servo_version v13."""
    return servo_enabled(cfg) and servo_version(cfg) == 'v13'


def servo14_enabled(cfg: dict) -> bool:
    """v14 (brief M10): the servo residual on with servo_version v14 (the metric servo)."""
    return servo_enabled(cfg) and servo_version(cfg) == 'v14'


def servo_gated_enabled(cfg: dict) -> bool:
    """v13 / v14: a phase-gated servo head (servo_residual on, servo_version v13 | v14) - the shared plumbing: the RAW
    gripper phase, the agentview next pointer, the explicit path built with explicit_readout off, the L_servo target."""
    return servo_enabled(cfg) and servo_version(cfg) in SERVO_GATED_VERSIONS


def servo_dims(cfg: dict) -> str:
    """v14: 'xy' (action dims 0-1) | 'xyz' (0-2); a dict without the key -> xy. Ignored unless servo_version v14."""
    return str(cfg.get('servo_dims', 'xy'))


def servo_rot(cfg: dict) -> str:
    """v14: 'learned' (one rotation theta of u in the xy plane) | 'off'; a dict without the key -> learned."""
    return str(cfg.get('servo_rot', 'learned'))


def servo_z_at(cfg: dict) -> str:
    """v14 (brief M11): 'chunk' (the target plane at the prompt's ee_pos of the candidate's chunk, M10) | 'event' (a
    native candidate's plane / 'corr' point at the prompt demo's own ee_pos of its event step); a dict without the key
    -> chunk. Ignored unless servo_version v14."""
    return str(cfg.get('servo_z_at', 'chunk'))


def servo_point(cfg: dict) -> str:
    """v14 (brief M12): 'soft' (m_soft: M11's v14) | 'hard' | 'local3' | 'local5' | 'prior5' - the point of the active
    candidate's correspondence the metric servo back-projects (matcher.corr_point); a dict without the key -> soft.
    Ignored unless servo_version v14."""
    return str(cfg.get('servo_point', 'soft'))


def where_cond(cfg: dict) -> str:
    """v15 (brief M13): 'off' (the v14 cond) | 'on' (the active key state's metric geometry projected by ksp11_slow.where
    and added to the U-Net global cond); a dict without the key -> off. Acts under servo_version v14 only."""
    return str(cfg.get('where_cond', V15_DEFAULTS['where_cond']))


def servo_shift(cfg: dict) -> str:
    """v15 (brief M13): 'on' (the v14 shift on the U-Net input) | 'off' (no gain head, an all-zero shift); a dict without
    the key -> on. Acts under servo_version v14 only."""
    return str(cfg.get('servo_shift', V15_DEFAULTS['servo_shift']))


def servo_dir(cfg: dict) -> str:
    """v15 (brief M13): the v14 shift's direction - 'goal' (u = (X - ee)_xy, v14) | 'delta' (u = (X - P_a)_xy: the
    relocation of the active key state from the prompt to the current scene); a dict without the key -> goal. Acts under
    servo_version v14 only."""
    return str(cfg.get('servo_dir', V15_DEFAULTS['servo_dir']))


def where_enabled(cfg: dict) -> bool:
    """v15: the where conditioning is built and injected (where_cond on under the v14 metric servo)."""
    return servo14_enabled(cfg) and where_cond(cfg) == 'on'


def servo_shift_enabled(cfg: dict) -> bool:
    """v15: the v14 gain head is built and the U-Net input shifted (servo_version v14 with servo_shift on)."""
    return servo14_enabled(cfg) and servo_shift(cfg) == 'on'


def ee_frame(cfg: dict) -> str:
    """v17 (brief M15): 'absolute' (the raw current ee_pos token, M13) | 'anchor' (ee' = ee - X_a + P_a: the current end
    effector in the active key state's anchor frame); a dict without the key -> absolute. Acts under v14 only."""
    return str(cfg.get('ee_frame', V17_DEFAULTS['ee_frame']))


def ee_frame_grad(cfg: dict) -> str:
    """v17 (brief M15): 'off' (X_a detached before the token edit) | 'on' (L_diff reaches the matcher / adapter through
    X_a); a dict without the key -> off."""
    return str(cfg.get('ee_frame_grad', V17_DEFAULTS['ee_frame_grad']))


def p2p_min_mass(cfg: dict) -> float:
    """v17 (brief M15): the servo_point p2p window mass below which a row's anchor is invalid; a dict without the key ->
    0.0."""
    return float(cfg.get('p2p_min_mass', V17_DEFAULTS['p2p_min_mass']))


def ee_frame_enabled(cfg: dict) -> bool:
    """v17: the current ee_pos token is edited into the anchor frame (ee_frame anchor under the v14 metric servo)."""
    return servo14_enabled(cfg) and ee_frame(cfg) == 'anchor'


def check_encoder_train(enc: dict, train: dict) -> None:
    """v15 (brief M13): the rules between a RESOLVED encoder config and a RESOLVED v11 train config (resolve /
    resolve_train; KSP11Policy and the launcher's check_run_config call it): under the v14 servo, servo_dir delta needs
    train servo_weight 0 (L_servo regresses the chunk mean, which is not the relocation's target: its gain is learned by
    L_diff alone - a non-zero weight is an error, never silently ignored), and servo_shift off needs train servo_lr_scale
    1 (there is no gain head whose learning rate it could scale). brief M15: ee_frame anchor needs train servo_weight 0 and
    servo_lr_scale 1.0 (no head exists). A train dict without the key takes DEFAULT_TRAIN11."""
    if not servo14_enabled(enc):
        return
    w = float(train.get('servo_weight', DEFAULT_TRAIN11['servo_weight']))
    if servo_dir(enc) == 'delta' and w != 0.0:
        raise ValueError(f'ksp11 servo_dir delta needs train servo_weight 0 (L_servo regresses the chunk mean, not the '
                         f"relocation's target: the delta shift's gain is learned by L_diff alone), got servo_weight {w:g}")
    ls = float(train.get('servo_lr_scale', DEFAULT_TRAIN11['servo_lr_scale']))
    if ee_frame(enc) == 'anchor' and (w != 0.0 or ls != 1.0):       # brief M15: no gain head exists (servo_shift off)
        raise ValueError(f'ksp11 ee_frame anchor builds no gain head (servo_shift off, no L_servo term): it needs train '
                         f'servo_weight 0 and servo_lr_scale 1.0, got servo_weight {w:g} / servo_lr_scale {ls:g}')
    if servo_shift(enc) == 'off' and ls != 1.0:
        raise ValueError(f'ksp11 servo_shift off builds no gain head: train servo_lr_scale must be 1.0 (nothing to scale), '
                         f'got servo_lr_scale {ls:g}')


def servo_apply(cfg: dict) -> str:
    """v13 (Fable 2026-10-30, after M7's risk 1): where the servo shift enters the diffusion head - 'output' (the M6 U-Net
    forward hook on the epsilon output) | 'input' (residual diffusion: a forward pre-hook moves the U-Net's input by
    -sqrt(abar_t) s); a dict without the key -> output."""
    return str(cfg.get('servo_apply', 'output'))


def ee_needed(cfg: dict) -> bool:
    """v13 (brief M7 Part D.2): the end effector e (labels while training, the corr_camera projection of ee_pos at
    evaluation) is computed whenever the offset readout OR the servo reads it (v12: the servo implies readout_offset)."""
    return offset_enabled(cfg) or servo_enabled(cfg)


def kf_select(cfg: dict) -> str:
    """v13 Part B: 'argmax' (kappa g per kind: v11 / v12) | 'next' (progress-indexed); a dict without the key -> argmax."""
    return str(cfg.get('kf_select', 'argmax'))


def matcher_enabled(cfg: dict) -> bool:
    """v13 Part C: the matcher blocks run (matcher on, the default; a dict without the key -> on)."""
    return str(cfg.get('matcher', 'on')) == 'on'


def corr_grid(corr_input: int) -> int:
    """Patch grid side of the explicit path: 224 -> 14, 448 -> 28."""
    if int(corr_input) not in CORR_GRID:
        raise ValueError(f'corr_input must be one of {sorted(CORR_GRID)}, got {corr_input!r}')
    return CORR_GRID[int(corr_input)]


def corr_pixels(backbone: str, corr_input: int) -> int:
    """Phi input side (px) of the explicit path: grid x patch (dinov3_b16: 224 / 448; dinov2_b14: 196 / 392 - the same
    14 x 14 / 28 x 28 grids).                                                                        # FABLE-REVIEW"""
    return corr_grid(corr_input) * PATCH_PX[backbone]


def n_slow_tokens(cfg: dict) -> int:
    """Extra U-Net cond tokens: K_s Perceiver tokens + 2 views x explicit_max explicit slots (0 with slow off)."""
    return int(cfg['perceiver_queries']) + 2 * int(cfg['explicit_max']) if slow_enabled(cfg) else 0


def wrist_view(cfg: dict) -> bool:
    """kf_wrist 'none' removes the wrist view from the slow pathway (no wrist key frames, no current wrist tokens;
    its explicit slots stay empty).                                                               # FABLE-REVIEW"""
    return cfg['kf_wrist'] != 'none'


def gates_learnable(cfg: dict) -> bool:
    return cfg['gate_init'] == 'zero'


def cand_gate_enabled(cfg: dict) -> bool:
    """gate_init 'one' fixes the candidate gate at 1 as well (brief §4); 'zero' / 'zero_weight' keep it."""
    return cfg['cand_gate'] == 'on' and cfg['gate_init'] in ('zero', 'zero_weight')


def zero_init_new_cond(cfg: dict) -> bool:
    """gate_init 'zero_weight' (Fable 2026-10-19): the U-Net cond Linear columns of the slow / explicit dims start at 0."""
    return slow_enabled(cfg) and cfg['gate_init'] == 'zero_weight'


def switches(cfg: dict) -> dict:
    """Resolved-config checklist (runbook Phase 0): the v11 switches, the L2 block and the fixed v9 keys."""
    keys = list(V11_SWITCHES) + list(L2_SWITCHES) + list(C10.V9_OVERRIDES) + ['allow_l2_override']
    return {k: cfg[k] for k in keys if k in cfg}


__all__ = ['L2_SWITCHES', 'V11_SWITCHES', 'V11B_KEYS', 'V11_1_VALUES', 'V112_KEYS', 'V113_KEYS', 'SWITCH_VALUES11',
           'SPATIAL_INPUT', 'SPATIAL_GRID', 'N_EXPLICIT_KINDS', 'PATCH_PX', 'CORR_GRID', 'LEARNED_FORCED',
           'LEARNED_FORCED_V113', 'LEARNED_FORCED_V12', 'LEARNED_FORCED_V13', 'V12_KEYS', 'V13_KEYS', 'V14_KEYS',
           'V15_KEYS', 'V15_DEFAULTS', 'SERVO_GATED_VERSIONS', 'DEFAULT_KSP11',
           'DEFAULT_TRAIN11', 'TRAIN11_KEYS', 'ksp10_view', 'event_config', 'missing_v11b',
           'resolve', 'resolve_train', 'split_train', 'slow_enabled', 'corr_enabled', 'corr_aux', 'offset_enabled',
           'z_source', 'gate_mode', 'servo_enabled', 'servo_version', 'servo13_enabled', 'servo14_enabled',
           'servo_gated_enabled', 'servo_dims', 'servo_rot', 'servo_z_at', 'servo_point', 'where_cond', 'servo_shift',
           'servo_dir', 'where_enabled', 'servo_shift_enabled', 'V17_KEYS', 'V17_DEFAULTS', 'ee_frame', 'ee_frame_grad',
           'p2p_min_mass', 'ee_frame_enabled', 'check_encoder_train', 'servo_apply', 'ee_needed',
           'kf_select',
           'matcher_enabled', 'corr_grid', 'corr_pixels', 'n_slow_tokens', 'wrist_view', 'gates_learnable',
           'cand_gate_enabled', 'zero_init_new_cond', 'switches']
