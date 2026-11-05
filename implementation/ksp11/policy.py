"""KSP v11 encoder + policy on top of the frozen ksp10 code (server only: torch, timm, behavior_prompting).

KSP11ObsEncoder(ksp10.policy.KSP10ObsEncoder)
    The fast path is L2 UNCHANGED: KSP10ObsEncoder is built from the ksp10 view of the v11 config (the fixed L2 block),
    compile_prompt / read call the parent first and never alter its outputs.
    compile_prompt (prompt side, once per prompt / rollout, cached in comp['kf']): candidates (ksp11.keyframes) from
        the parent's Stage 0 segmentation (comp['ev'] phase / k / rho), the gripper events of the ksp11_kf block
        (prompt metadata, source-demo native frames) and the augmentation map (block 'src_map' = ksp9_src_chunk);
        candidate frames (native event frames or the prompt's 1 Hz frames; wrist frames for grasp / release) -> BPP's
        camera transform (spatial.prepare) -> frozen Phi -> budget pooling -> tokens, footprints (from the world
        branch's patch features comp['Wp']), candidate gates, key-side matcher states.
    read (per call): parent read -> (out_L2 (B, 22 D), meta, loc); slow on: the current agentview / wrist frames (last
        history frame, the content ViT's tensors through spatial.prepare) -> Phi -> SlowPathway(kf, cur, p_t from
        loc['p_t_used']) -> out = [out_L2 ; gamma_1 Z (K_s D) ; gamma_2 R (2 explicit_max D)] (gate_init zero_weight, the default: gamma = 1
        and the matching U-Net cond columns start at 0; zero: gamma = tanh(a), a = 0 at init). slow off: the
        parent's output untouched (ksp11 with slow off IS L2).
    Every random draw of the slow path (training augmentation, dropout) comes from an independent persistent stream
        (the caller's CPU / CUDA RNG states are restored), so the fast path and the diffusion loss consume exactly L2's
        random numbers: at fresh init (a_1 = a_2 = 0) the cond is [L2 cond ; zeros] and the loss equals L2's whenever the
        U-Net's cond columns of L2 are copied (tools/ksp11/checks/k11_regression.py).
    meta / trace (contract keys): ksp11_gates (tanh a_1, tanh a_2), ksp11_g (C,), ksp11_kind (C,), ksp11_chunk (C,),
        ksp11_kappa (B, C), ksp11_m (B, C, 2), ksp11_kappa_w / ksp11_m_w (wrist), ksp11_attn_kind (B, 7),
        ksp11_budget, ksp11_n_transit, ksp11_n_events.
    v11.1 explicit path (spec §2.9; corr frozen | learned_aux, ksp11.config.corr_enabled): the explicit candidates
        (keyframes.CORR_KINDS, in keyframes.corr_order) get a second frozen Phi forward at corr_input (spatial.prepare_corr:
        the deterministic eval transform) on their key image - agentview: the robot-free world view (corr_key_view
        world: the block's agentview_world for native events with has_world, the prompt's ksp9_world / the eval
        prompt_world for 1 Hz candidates; the raw frame otherwise, logged in info['corr_key_view_used']), wrist: raw -
        with the F_early / F_late footprints (keyframes.footprints, 14 x 14 nearest-upsampled to the corr grid; wrist
        uniform) -> comp['kf']['corr']; read: the current frames at corr_input -> Correspondence -> the explicit slots
        (the Perceiver path unchanged: 224 + budget). The trace keeps ksp11_kappa / ksp11_m (= m_soft) aligned with
        ksp11_kind (NaN outside the explicit candidates) and adds ksp11_m_hard, ksp11_H (+ _w). corr: learned = v11.0.
    corr: learned_aux: the auxiliary correspondence loss when the policy hands the batch's label rows over
        (_corr_rows): targets u* = spatial.corr_targets(candidate object, ksp11_corr_px, ksp11_corr_vis) on the
        agentview candidates -> _corr_out (l_corr, valid fraction).
    v11.1b (brief M2 + amendment; ksp11.config V11B_KEYS): the ksp11_kf block's event_rule record must be the encoder's
        kf_event_rule (keyframes.check_event_rule); footprints by footprint_rule (v11_1b: grasp / release from their
        gripper hold); corr_dst_frame run_start: release / transit_end key frames = the prompt frame of
        keyframes.corr_key_chunk (info corr_key_chunk); corr_dst_target next_rest: their aux targets from the batch rows
        ksp11_corr_px_dst / ksp11_corr_vis_dst (spatial.corr_targets_dst; logged corr_n_valid_dst).
    v11.2 (spec §2.10, brief M3; both off by default = v11.1b exactly):
        readout_offset on (Part A): read() computes e (B, 2) = the end effector of every current row in the agentview corr
        coordinates (spatial.ee_coords) + e_valid - training with the batch label rows ksp11_ee_px / ksp11_ee_vis
        (KSP11Policy.compute_loss hands them over: _ee_rows), otherwise the CONSTANT camera corr_camera (spatial.
        load_camera at construction) projecting the RAW proprioceptive ee_pos of the last obs step (spatial.project_ee;
        KSP11Policy.compute_loss / predict_action hand it over: _ee_raw, the encoder only sees the normalised one) -
        and the explicit readout appends matcher.offset_features (agentview view; the wrist view gets zeros). Trace
        ksp11_e / ksp11_e_valid; train diag ksp11_e_valid_frac, ksp11_e_from_labels, ksp11_e_cam_err_px (labels vs camera).
        obs_dropout > 0 (Part B, KSP11Policy calls set_obs_dropout): a forward hook on BPP's tokenizer self.obs_encoder
        (the module ksp10's read calls as self.obs_encoder(receding) -> (prompt_receding_tokens, receding_tokens)) zeroes
        the agentview token of every obs step in BOTH outputs for the rows of a mask that read() draws from the slow
        path's RNG stream (_slow_rng: the base stream is untouched) before calling the parent; training only; the
        world-layer localiser (_localize: the raw / world image through the world ViT), the prompt side and the
        correspondence's current frames (_corr_current: the raw image) never pass through the tokenizer. Train diag
        obs_dropout_frac. No hook is installed with obs_dropout 0.
    Normalises the key-frame images of the ksp11_kf block with the prompt normaliser (as the 1 Hz prompt frames), adds
    the augmentation map (batch metadata ksp9_src_chunk, stripped before the encoder by strip_ksp9) and delegates to
    KSP10Policy (L_diff only); train log ksp11_train_log.rank<r>.jsonl with the slow-path diagnostics (spec §3.4).
    corr: learned_aux + batch rows ksp11_corr_px / ksp11_corr_vis: loss = L_diff + corr_weight L_corr (spec §2.9),
    logged l_corr / corr_valid_frac; without the rows no auxiliary loss (warned once).
    v11.2: train obs_dropout > 0 -> encoder.set_obs_dropout(p) at construction; readout_offset on -> compute_loss /
    predict_action hand the encoder the raw ee_pos of the last obs step (+ the ksp11_ee_* label rows while training);
    every ksp11_ee_* batch key is stripped before BPP's code, as the ksp11_corr_* ones.
    v11.3 (brief M4): encoder z_source current | prompt | off acts inside SlowPathway (matcher.py) only; the compiled
    info carries info['z_source'] (compiled_info['ksp11'] / the eval trace), the train log nothing new.
v12 (brief M6, docs/collaboration/design/v12_BD_analysis.md §3; both off = v11.3 exactly, no new key / module / draw):
    gate_mode v12 (Part B): SlowPathway selects the explicit slots softly (matcher.select_explicit_soft); with
        KSP11Policy.compute_loss's request (_gate_loss_on) read() adds the auxiliary gate target L_gate =
        matcher.gate_loss(g, kinds, p_c, p_t = loc['p_t_used']) -> _gate_out (KSP11Policy adds train gate_weight L_gate,
        logs l_gate / g_active_mean / g_inactive_mean); p_t None -> no L_gate.
    servo_residual on (Part D): read() builds phi (B, 22) = matcher.servo_features of the agentview explicit path (the
        selection weights of the slots, m_soft, kappa) and the end effector e of readout_offset, and the shift s = W phi
        (ksp11_slow.servo; ksp11_knockout 'servo' zeroes it) -> stashed as _servo_phi / _servo_shift for the U-Net
        forward hook that KSP11Policy installs (KSP11Policy._servo_hook: matcher.apply_servo_shift, epsilon -> the
        implied x0 moves by exactly s). The route keeps every existing state-dict key: W lives at
        obs_encoder.ksp11_slow.servo.W.{weight, bias} (+ 2 keys; the Stage 0 warm start allows ksp11_slow.* as missing),
        the U-Net stays self.model (no wrapper, no key remapping); BPP's get_optimizer reaches W through the encoder's
        ksp11_* optimiser groups, the EMA (diffusers EMAModel over policy.parameters()) through the policy's
        parameters, a deep copy carries its own hook (a bound method of the copied policy). Trace ksp11_servo_shift
        (B, action_dim) / ksp11_servo_phi (B, 22); train log servo_W_norm, servo_shift_rms.
v13 (brief M7, docs/collaboration/design/v13_servo_design.md §3; every switch at its default = v12 exactly):
    kf_select next / matcher off act inside SlowPathway (matcher.py). e is computed whenever readout_offset OR the servo
        reads it (need_e = config.ee_needed: the camera / ee_pos check, the ksp11_ee_* label rows and the raw ee_pos
        hand-over follow need_e instead of readout_offset).
    servo_version v13 (servo_residual on): _servo13 - the phase closed = RAW gripper width (gripper_states q0 - q1 of the
        last obs step, handed over by KSP11Policy.compute_loss / predict_action as _ee_raw is: _grip_raw) < servo_grip_thr
        picks the active key state among the agentview's next-selection candidates, phi (B, 6) =
        matcher.servo_features_v13, s = ksp11_slow.servo13(phi) -> the unchanged U-Net hook. KSP11Policy.compute_loss
        hands over the target = mean over the horizon of BPP's nactions (_servo13_target) -> L_servo = mean_b |s_b -
        target_b|^2 (_servo_out), loss += servo_weight L_servo (eval-mode validation losses too); logged l_servo,
        l_servo_zero, servo_gain, servo_weight, and on log steps servo13_W_norm, servo_shift_rms, servo_phi_valid_frac,
        servo_closed_frac, servo_closed_cmd_agree, servo_eps_rms (the hook's output-space correction). Trace
        ksp11_servo_phi (B, 6), ksp11_servo_shift (B, A), ksp11_servo_active (B,) (prompt candidate index, -1 none),
        ksp11_servo_closed (B,). State dict: + obs_encoder.ksp11_slow.servo13.{fc1, fc2}.{weight, bias} (no servo.W.*).
    servo_apply input (Fable 2026-10-30, after M7's risk 1; servo_residual on, epsilon prediction only): residual
        diffusion - instead of the output hook, KSP11Policy installs a U-Net forward PRE-hook (_servo_pre_hook, with
        kwargs) feeding x_t - sqrt(abar_t) s and leaving the output untouched (apply_servo_shift is not used); s = 0 /
        the 'servo' knockout = servo off exactly; the train log carries servo_eps_rms None (an output-space quantity).
        No new state-dict key; a deep copy carries its own pre-hook.
v14 (brief M10, after Screen F13; every default = v13 exactly):
    servo_version v14 (servo_residual on): _servo14 - the v13 phase rule picks the active key state a; its pixel m_soft[b,
        a] -> matcher.corr_to_px (the camera frame) -> matcher.backproject_plane onto Z = z_c, z_c = the PROMPT demo's own
        end-effector height at a's chunk (the RAW prompt obs ee_pos: KSP11Policy._with_keyframes copies it into the
        ksp11_kf block as PROMPT_EE_FIELD before BPP normalises the prompt - the same source at train and eval; training
        with the labels' ee_pos_chunks: they must agree within PROMPT_EE_TOL); d = target - the RAW proprioceptive ee_pos
        (_ee_raw: required, never the label rows); phi (B, 5) = matcher.servo_features_v14; ServoHead14 (ksp11_slow.
        servo14: fc1, fc2, theta) -> g; s = matcher.servo_shift_v14 = g R(theta) u on dims 0-1 (servo_dims xyz: + s_z on
        dim 2) in RAW action units times the action normaliser's linear scale (_act_scale, KSP11Policy measures it per
        call: _servo_action_scale), zero elsewhere and on invalid rows -> the unchanged hooks. L_servo = mean over the
        valid rows of |s - mean_t nactions|^2 on the servo dims (_servo_out). Train log (log steps): l_servo /
        l_servo_zero / l_servo_const (servo dims, valid rows), servo14_W_norm, servo_theta_deg, servo_shift_rms (servo
        dims), servo_valid_frac, servo_closed_frac, servo_closed_cmd_agree, servo_dist_mean, servo_frac_far, servo_cos_far /
        servo_cos_near, servo_ratio_far, servo_g_far / servo_g_near, servo_kappa_mean (no servo_gain, servo_phi_valid_frac,
        servo13_W_norm). Trace: ksp11_servo_target (B, 3), ksp11_servo_u (B, 2), ksp11_servo_dist / _dz (B,),
        ksp11_servo_g (B, n_out), ksp11_servo_shift (B, A), ksp11_servo_active / _closed / _valid (B,) (no
        ksp11_servo_phi). Knockout 'corr' (v14 only): the target := the prompt's own ee_pos at a's chunk (3-D, no
        correspondence); 'servo' zeroes the applied shift as before.
    servo_z_at (brief M11, after the executor's K14_servo_geom.md: far cos 0.578 at the chunk height -> 0.667 at the event
        height; ignored unless v14): _compile_keyframes builds the per-candidate servo point cand_pt (C, 3) float64 =
        keyframes.servo_cand_points - 'chunk' (the default) = the prompt ee_pos of the candidate's chunk for every
        candidate (= M10 bit for bit); 'event' = for a NATIVE (grasp / release) candidate the block's ee_events row of its
        event (the prompt demo's own full-rate proprioceptive ee_pos AT the event step: ksp11.eval.keyframe_block(ee_pos=);
        a NaN row is a ValueError, never a silent chunk height), the chunk's for the 1 Hz candidates. _servo14 takes
        z_c = cand_pt[a][2] and the 'corr' knockout's point = cand_pt[a] (WHERE as the prompt knows it). Training under
        'event' with the labels' ee_pos_events in the block: every packed event where both are finite agrees within
        PROMPT_EE_TOL (ValueError naming the row, step and values; the max difference in the compiled info
        ee_events_label_err). Train log (log steps): servo_zc_event_frac = the valid rows whose active candidate took
        the event height (0 under chunk).
    servo_point (brief M12, after K14_servo_geom.md sections 8c-8d: trained far cos 0.45 vs the oracle point's 0.61 /
        0.63; ignored unless v14): the point of the active candidate's correspondence that _servo14 back-projects =
        matcher.corr_point(q, the agentview corr grid's centres, G, servo_point) - 'soft' (the default) = vA['m'] itself
        (corr_stats' m_soft: M11's v14 bit for bit, gradients included), 'hard' / 'local3' / 'local5' / 'prior5' (the
        prior = the forward projection of each candidate's cand_pt into the corr frame, _servo14_prior). _servo14_dir
        (the back-projection + the 1.5 m rule + u / dist) is shared by _servo14 and the diagnostics. Train log (log steps,
        no_grad): servo_cos_far_<rule> for every rule (the far cosine with the direction from that rule's point; the
        configured rule's = servo_cos_far), servo_pt_mass_mean, servo_prior_frac, and with the training label rows the
        oracle (_servo14_oracle): servo_cos_far_oracle, servo_pt_err_<rule>, servo_wrong_mode_frac, servo_oracle_rows.
        No new trace key.
v15 (brief M13, after Screen F14 - K14_servo_geom.md §10, CORE §7; every default = M12's v14 bit for bit):
    where_cond on: _servo (after _servo14) builds f = matcher.where_features_v15 of the active key state's geometry
        (_servo14 now also returns X float64 with its graph, P_a and ee_raw) and read() ADDS ksp11_slow.where(f) (a
        zero-initialised Linear(10, sum(cond_layout()))) to the U-Net global cond after the Z / R concat and the
        knockouts (_where_inject); the new knockout 'where' skips the addition. Train log (log steps): where_W_norm,
        where_inj_rms, where_cond_rms, where_valid_frac, where_delta_mean, where_delta_big_frac (+ with the label rows
        where_delta_err, where_oracle_rows); trace ksp11_where_delta (B, 2) m (NaN on invalid rows), ksp11_where_valid.
    servo_shift off: _servo14 runs its geometry only (_servo14_geometry), no ServoHead14, the shift an all-zero (B, A)
        tensor (the pre-hook returns x_t bit for bit), no L_servo / l_servo* key, the diag reduced to the head-free keys
        (no ksp11_servo_g in the trace); the 'servo' knockout is a ValueError.
    servo_dir delta: the shift's direction = the relocation (X - P_a)_xy (servo_features_v14(origin=P_a)), phi 6, the
        shift on the rows with a relocation; L_servo logged as goal's (train servo_weight 0: diagnostics only); train
        log + servo_delta_zero_frac. KSP11Policy checks config.check_encoder_train at construction.
v17 (brief M15, CORE §7 2026-11-05 "where" rethink; every default = M13 bit for bit, no new module / parameter / buffer):
    ee_frame anchor (servo_version v14, servo_shift off, where_cond off, readout_offset off): read() runs
        _read_anchor - the localiser once (memoised for ksp10's read: _localize), the slow pathway and the v14 geometry on
        the RAW ee (_slow_pre), then the current ee_pos token of BPP's tokenizer is re-framed on the rows with a valid
        anchor: receding[ee_pos] (normalised) += normalizer scale (KSP11Policy._ee_obs_scale, _ee_scale per call) * (P_a -
        X_a)_xy on every obs step (_ee_frame; ee' = ee - X_a + P_a), and ksp10's read tokenises that copy; X_a detached
        unless ee_frame_grad on. Knockout 'ee_frame' (eval): the raw token. Train log (log steps) ee_frame_valid_frac,
        ee_frame_shift_mean, ee_frame_shift_big_frac (+ with the label rows ee_frame_anchor_err, ee_frame_oracle_rows);
        trace ksp11_ee_frame_valid (B,), ksp11_ee_frame_shift (B, 2) (the applied shift), ksp11_anchor_X / _P (B, 3),
        ksp11_anchor_kind (B,), ksp11_ee_frame_applied.
    servo_point p2p: the active candidate's point = matcher.corr_point(p2p_q(...), 'p2p') - ONE prompt patch (under the
        projection of cand_pt[c] into the prompt key frame, keyframes.p2p_query_idx_np) matched against the current
        frame's patches (the correspondence's unit tokens, softmax at corr_tau, no omega), its local5 window; rows without
        a query patch or with a window mass < p2p_min_mass are invalid (_servo14_p2p). Diagnostics servo_cos_far_p2p /
        servo_pt_err_p2p join the per-rule set.
Spec: docs/collaboration/design/v11_spec.md; brief: docs/collaboration/experiments/KSP11_IMPLEMENTATION_BRIEF.md.
Choices made by Opus are marked FABLE-REVIEW.
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ksp9.policy import CachedWorld, log_due
from ksp10 import config as C10
from ksp10.policy import KSP10ObsEncoder, KSP10Policy

from . import config as C
from . import keyframes as KF
from . import spatial as SP
from .matcher import (Correspondence, SlowPathway, apply_servo_shift, backproject_plane, corr_point, corr_to_px,
                      gate_loss, p2p_q, servo_active, servo_features, servo_features_v13, servo_features_v14,
                      servo_input_shift, servo_shift_v14, where_features_v15)

KSP11_PREFIX = 'ksp11_'
KF_META = 'ksp11_kf'                     # prompt metadata key of the key-frame block (keyframes.pack_events)
SRC_META = 'ksp9_src_chunk'
WORLD_META = 'ksp9_world'                # the prompt's robot-free world frames (1 Hz; ksp9.policy.WORLD_META)
CORR_PX, CORR_VIS = 'ksp11_corr_px', 'ksp11_corr_vis'     # v11.1 label rows (agent D): (B, n_obj, 2) / (B, n_obj)
CORR_PX_DST, CORR_VIS_DST = 'ksp11_corr_px_dst', 'ksp11_corr_vis_dst'    # v11.1b: the objects' next-rest pixels
CORR_ROW_PREFIX = 'ksp11_corr_'          # every batch key with this prefix is consumed here (never reaches BPP code)
EE_PX, EE_VIS = 'ksp11_ee_px', 'ksp11_ee_vis'          # v11.2 label rows (ksp11.data): (B, 2) / (B,)
EE_ROW_PREFIX = 'ksp11_ee_'              # v11.2: consumed here as well (never reaches BPP code)
EE_KEY = 'ee_pos'                        # v11.2: the proprioceptive end-effector position (BPP LIBERO obs key)  # FABLE-REVIEW
GRIP_KEY = 'gripper_states'              # v13: the finger qpos [x, -y] (robot0_gripper_qpos; BPP LIBERO obs key, range-
                                         # normalised by BPP's normaliser: the servo's phase reads the RAW width)
NO_DECAY_NAMES = ('a_1', 'a_2', 'log_tau', 'alpha', 'beta', 'queries')
KIND_NAMES = KF.KINDS[:-1]               # without 'query'
SLOW_SEED_SALT = 0x5EED11                # FABLE-REVIEW: slow-path RNG stream = initial_seed + salt + 7919 rank
# eval-only knockouts (encoder attribute ksp11_knockout; tools/ksp/eval_run.py --ksp11-knockout): v12 'servo' zeroes the
# servo shift (servo_residual on only); v14 'corr' (servo_version v14 only): the servo's target point := the prompt's own
# ee_pos at the active candidate's chunk (no correspondence: WHERE as the prompt knows it); v15 'where' (where_cond on
# only): the where projection is not added to the cond (everything else, the shift included, unchanged); v17 'ee_frame'
# (ee_frame anchor only): the current ee_pos token is NOT re-framed (the raw ee; the geometry and its trace unchanged)
KNOCKOUTS = ('none', 'Z', 'R', 'both', 'servo', 'corr', 'where', 'ee_frame')
PROMPT_EE_FIELD = 'prompt_ee_raw'        # v14: the ksp11_kf block field KSP11Policy._with_keyframes fills with the prompt's
                                         # RAW obs ee_pos (n, 3) before BPP's normaliser sees the prompt  # FABLE-REVIEW
PROMPT_EE_TOL = 1e-3                     # m: training with labels - prompt ee_pos vs the block's ee_pos_chunks (brief M10)


def with_prompt_ee(prompt: dict) -> dict:
    """v14: the prompt dict (RAW: before BPP normalises it) with its ksp11_kf block carrying PROMPT_EE_FIELD = a copy of
    prompt['obs']['ee_pos'] (the prompt demo's proprioceptive end effector per 1 Hz chunk) - what KSP11Policy._with_keyframes
    does at training and evaluation; a direct encoder call (tests) applies it to its prompt itself. Never mutates the
    input; a prompt without the block is returned as is; one without obs ee_pos is a ValueError."""
    meta = dict(prompt.get('metadata') or {})
    blk = meta.get(KF_META)
    if blk is None:
        return prompt
    pe = (prompt.get('obs') or {}).get(EE_KEY)
    if pe is None:
        raise ValueError(f"ksp11 servo_version v14: the prompt has no obs {EE_KEY!r} (the prompt demo's end-effector "
                         'heights: the target plane)')
    blk = dict(blk)
    blk[PROMPT_EE_FIELD] = pe.detach().clone() if torch.is_tensor(pe) else np.array(pe, np.float64)
    meta[KF_META] = blk
    return dict(prompt, metadata=meta)


def _warn_once(owner, tag: str, msg: str) -> None:
    """A loud warning once per owner object and tag."""
    seen = owner.__dict__.setdefault('_ksp11_warned', set())
    if tag in seen:
        return
    seen.add(tag)
    import warnings
    warnings.warn(msg)
    print('!' * 20 + ' ' + msg, flush=True)


def _info_once(owner, tag: str, msg: str) -> None:
    """An informational line once per owner object and tag (stdout, no warning)."""
    seen = owner.__dict__.setdefault('_ksp11_said', set())
    if tag in seen:
        return
    seen.add(tag)
    print(msg, flush=True)


def ee_raw_of(obs) -> Optional[np.ndarray]:
    """v11.2: the RAW proprioceptive end-effector position of the current rows from an un-normalised obs dict (batch
    obs / predict_action's obs_dict: obs[EE_KEY] (B, T, 3) -> the last obs step, or (B, 3)) as float64 numpy; None
    when the dict has no EE_KEY."""
    x = obs.get(EE_KEY) if isinstance(obs, dict) else None
    if x is None:
        return None
    a = x.detach().double().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float64)
    if a.ndim == 3:
        a = a[:, -1]
    if a.ndim != 2 or a.shape[-1] != 3:
        raise ValueError(f'ksp11 readout_offset: {EE_KEY} must be (B, T, 3) or (B, 3), got {tuple(a.shape)}')
    return a


def grip_width_of(obs) -> Optional[np.ndarray]:
    """v13: the RAW gripper opening width (B,) float64 of the current rows from an un-normalised obs dict (batch obs /
    predict_action's obs_dict: obs[GRIP_KEY] (B, T, 2) finger qpos -> q0 - q1 of the last obs step, keyframes.
    grip_width_last_np); None when the dict has no GRIP_KEY."""
    x = obs.get(GRIP_KEY) if isinstance(obs, dict) else None
    if x is None:
        return None
    a = x.detach().double().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float64)
    return KF.grip_width_last_np(a)


def _zero_tokens(tokens: torch.Tensor, drop: torch.Tensor, n_mod: int, idx: Optional[int]) -> torch.Tensor:
    """v11.2 obs_dropout: tokens (B, T n_mod, D) in BPP's tokenizer layout (time-major: token t n_mod + m = modality m of
    obs step t) -> a copy with modality idx zeroed at EVERY obs step of the rows where drop (B,) is True (exact zeros;
    every other token bit-identical; no gradient to the zeroed entries). idx None (the modality is not in this output)
    -> tokens unchanged. Zeros, not a learned "missing" token (BPP's dropped_token_embedding of prompt-token dropout):
    the decoder query of that slot keeps only its position embedding.                               # FABLE-REVIEW"""
    if idx is None:
        return tokens
    B, L = int(tokens.shape[0]), int(tokens.shape[1])
    if L % int(n_mod):
        raise ValueError(f'ksp11 obs_dropout: {L} tokens are not a multiple of the {n_mod} modalities per obs step')
    if int(drop.shape[0]) != B:
        raise ValueError(f'ksp11 obs_dropout: a mask of {int(drop.shape[0])} rows for {B} current rows')
    pos = torch.arange(int(idx), L, int(n_mod), device=tokens.device)
    m = torch.zeros(B, L, dtype=torch.bool, device=tokens.device)
    m[:, pos] = drop.to(device=tokens.device, dtype=torch.bool)[:, None]
    return tokens.masked_fill(m[..., None], 0.0)


def _scatter(x, pos, n: int) -> np.ndarray:
    """(B, C_e[, k]) values of the explicit candidates at positions pos (C_e,) -> (B, n[, k]) float32, NaN elsewhere
    (the trace stays aligned with ksp11_kind / the wrist frames)."""
    a = x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32)
    out = np.full((a.shape[0], int(n)) + a.shape[2:], np.nan, np.float32)
    if len(pos):
        out[:, np.asarray(pos, np.int64)] = a
    return out


def _np(x, nd: int) -> np.ndarray:
    """Tensor / array -> numpy with leading size-1 (collation) dims dropped down to `nd` dims."""
    a = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    while a.ndim > nd and a.shape[0] == 1:
        a = a[0]
    return a


def _img(x, device) -> torch.Tensor:
    """(E, 3, H, W) images (leading size-1 dims dropped; uint8 -> [0, 1]) as float32 on `device`."""
    t = x.to(device) if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), device=device)
    while t.dim() > 4 and t.shape[0] == 1:
        t = t[0]
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    return t.float()


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get('RANK', '0'))


def _outer_load_strict(default=True):
    """The `strict` argument of the outermost torch Module.load_state_dict call on the stack (EXEC-FIX), or default."""
    import sys
    code, f, found = torch.nn.Module.load_state_dict.__code__, sys._getframe(1), None
    while f is not None:
        if f.f_code is code:
            found = f.f_locals.get('strict', found)
        f = f.f_back
    return default if found is None else bool(found)


class KSP11ObsEncoder(KSP10ObsEncoder):
    """Drop-in replacement of BPP's PairPromptObsEncoder (same constructor + a `ksp11` dict)."""

    def __init__(self, shape_meta: dict, obs_encoder, ksp11: Optional[dict] = None, **kwargs):
        cfg = C.resolve(ksp11)
        super().__init__(shape_meta=shape_meta, obs_encoder=obs_encoder, ksp10=C.ksp10_view(cfg), **kwargs)
        self.ksp11_cfg = cfg
        self.slow = C.slow_enabled(cfg)
        self.wrist_key = cfg['ego_key']           # the wrist camera of shape_meta (ksp10's ego_key)  # FABLE-REVIEW
        self.wrist_on = C.wrist_view(cfg)
        self.n_slow = C.n_slow_tokens(cfg)
        D = int(self.n_emb_ksp9)
        tok = self.obs_encoder
        _, n_cur, n_pcur = tok.get_max_token_count()
        self.l2_dim = (int(n_cur) + int(n_pcur) + int(self.n_extra_query)) * D
        self.ksp11_spatial = None
        self.ksp11_slow = None
        self._slow_rng_state = None
        self._t_slow: Dict[str, float] = {}
        self._slow_diag: Dict[str, float] = {}
        self._ksp11_log_step = True
        # v11.1 explicit path (spec §2.9)
        self.corr_mode = cfg['corr']
        self.corr_on = C.corr_enabled(cfg)
        self.corr_aux = C.corr_aux(cfg)
        self.corr_input = int(cfg['corr_input'])
        self.corr_grid = C.corr_grid(self.corr_input)
        self.corr_px = C.corr_pixels(cfg['spatial_backbone'], self.corr_input)
        self.corr_world = cfg['corr_key_view'] == 'world'
        self.corr_model_px = int(shape_meta['obs'][self.world_key]['shape'][-1])     # BPP's image side (224)
        # the CenterCrop side of the world camera's eval transform (BPP: 212): prepare_corr crops exactly so; an eval
        # transform without a CenterCrop crops nothing, so the labels then map onto the full frame
        crop = SP.eval_crop_size(self, self.world_key)
        self.corr_crop = self.corr_model_px if crop is None else int(crop)                 # FABLE-REVIEW
        if crop is None and C.corr_aux(cfg):
            _warn_once(self, 'no_center_crop', f'ksp11 corr labels: no CenterCrop in the eval transform of '
                                               f'{self.world_key}: label pixels map onto the full {self.corr_model_px} '
                                               'px frame')
        self._corr_rows = None                    # set by KSP11Policy.compute_loss: the batch's label rows
        self._corr_out = None                     # the auxiliary loss of the last read (learned_aux with labels)
        # v11.1b (brief M2 + amendment): the event rule the ksp11_kf blocks must carry, the footprint rule, the
        # destination key frame / aux target of release / transit_end
        self.event_rule = C.event_config(cfg)
        self.kf_grip_delta = float(cfg['kf_grip_delta'])
        self.footprint_rule = cfg['footprint_rule']
        self.footprint_tau_hold = float(cfg['footprint_tau_hold'])
        self.corr_dst_frame = cfg['corr_dst_frame']
        self.corr_dst_target = cfg['corr_dst_target']
        missing = C.missing_v11b(ksp11)
        if self.slow and missing:                 # e.g. a checkpoint trained before v11.1b      # FABLE-REVIEW
            applied = {k: cfg[k] for k in missing}
            _warn_once(self, 'v11b_defaults', f'ksp11: the encoder config does not set {missing}: the v11.1b defaults '
                                              f'apply ({applied}). A checkpoint trained before v11.1b used '
                                              f'{C.V11_1_VALUES}: evaluate it from its frozen run sources '
                                              '(run_sources/<run>/tools/ksp/eval_run.py) or pin those values')
        # v11.2 Part A (spec §2.10 (a)): the end-effector-relative offset readout. The constant camera is opened HERE
        # (a missing / malformed corr_camera file is a construction error); no buffer: off = the v11.1b state dict, and
        # an evaluation machine needs the file at the configured path (the checkpoint does not carry it)  # FABLE-REVIEW
        self.readout_offset = C.offset_enabled(cfg)
        # v13 (brief M7 Part D.2): e is computed whenever the offset readout OR the servo reads it (v12: the servo implies
        # readout_offset, so need_e == readout_offset for every pre-v13 config)
        self.need_e = C.ee_needed(cfg)
        self.corr_camera_P, self.corr_camera_size = None, SP.LABEL_FRAME
        self._ee_rows = None                      # set by KSP11Policy.compute_loss: the batch's ksp11_ee_* label rows
        # set by KSP11Policy.compute_loss / predict_action: the RAW ee_pos (B, 3) - the policy holds the normaliser, the
        # encoder only receives the normalised obs (stash per call rather than un-normalising here)   # FABLE-REVIEW
        self._ee_raw = None
        self._ee_diag: Dict[str, float] = {}
        if self.need_e:
            ee = (shape_meta.get('obs') or {}).get(EE_KEY)
            who = 'readout_offset on' if self.readout_offset else 'servo_residual on'
            if ee is None or [int(x) for x in ee.get('shape', [])] != [3]:
                raise ValueError(f'ksp11 {who} needs the proprioceptive {EE_KEY!r} (shape [3]) in shape_meta obs')
            self.corr_camera_P, self.corr_camera_size = SP.load_camera(cfg['corr_camera'])
            _info_once(self, 'camera', f"ksp11 {who}: corr_camera {cfg['corr_camera']} (image_size "
                                       f'{self.corr_camera_size}, P row 0 {np.round(self.corr_camera_P[0], 3).tolist()})')
        # v12 (brief M6): Part B gate target / Part D servo stash (plain attributes: off = the v11.3 state dict)
        self.gate_mode = C.gate_mode(cfg)
        self.servo_on = C.servo_enabled(cfg)
        self._gate_loss_on = False                # set by KSP11Policy.compute_loss (gate_mode v12)
        self._gate_out = None                     # L_gate of the last read (+ its diagnostics)
        self._servo_phi = None                    # (B, 22) of the last read (servo on); cleared by KSP11Policy
        self._servo_shift = None                  # (B, action_dim) W phi (zeros under the 'servo' knockout)
        self._servo_diag: Dict[str, float] = {}
        # v13 (brief M7 Part D): the phase-gated servo head (plain attributes: every default = the v12 encoder)
        self.servo_version = C.servo_version(cfg)
        self.servo13_on = C.servo13_enabled(cfg)
        self.servo_grip_thr = float(cfg.get('servo_grip_thr', KF.SERVO_GRIP_THR))
        self.servo_apply = C.servo_apply(cfg)      # output (the M6 hook) | input (residual diffusion: KSP11Policy's pre-hook)
        self._grip_raw = None                     # set by KSP11Policy.compute_loss / predict_action: the RAW width (B,)
        self._grip_cmd = None                     # set by KSP11Policy.compute_loss: the raw gripper command (B,) (diag)
        self._servo_target = None                 # set by KSP11Policy.compute_loss: the L_servo target (B, A)
        self._servo_out = None                    # L_servo of the last read (+ l_servo_zero, servo_gain)
        self._servo_eps = None                    # the hook's epsilon-space shift rms of the last training call (diag)
        # v14 (brief M10): the metric servo (plain attributes: servo_version v12 / v13 = False / the v13 behaviour)
        self.servo14_on = C.servo14_enabled(cfg)
        self.servo_gated = C.servo_gated_enabled(cfg)          # v13 | v14: the RAW gripper phase, the L_servo target
        self.servo_dims = C.servo_dims(cfg)
        self.servo_rot = C.servo_rot(cfg)
        self.servo_z_at = C.servo_z_at(cfg)       # v14 (brief M11): chunk (M10) | event: a native candidate's plane height
        self.servo_point = C.servo_point(cfg)     # v14 (brief M12): soft (M11: m_soft) | hard | local3 | local5 | prior5
        # v15 (brief M13; plain attributes: every default = the v14 encoder): the where conditioning, the shift switch and
        # its direction source
        self.where_on = C.where_enabled(cfg)
        self.servo_shift_on = not self.servo14_on or C.servo_shift(cfg) == 'on'
        self.servo_dir = C.servo_dir(cfg)
        self._where_diag: Dict[str, Optional[float]] = {}
        self._act_scale = None                    # set by KSP11Policy per call (v14): the action normaliser's scale (A,)
        # v17 (brief M15; plain attributes, no module / parameter / buffer: every default = the v15 encoder): the
        # anchor-frame current ee_pos token and the point-to-point matcher rule
        self.ee_frame_on = C.ee_frame_enabled(cfg)
        self.ee_frame_grad = C.ee_frame_grad(cfg) == 'on'
        self.p2p_min_mass = C.p2p_min_mass(cfg)
        self._ee_scale = None                     # set by KSP11Policy per call (anchor): normalizer[EE_KEY]'s scale (3,)
        self._loc_memo = None                     # _read_anchor: the localiser dict of THIS read (see _localize)
        self._loc_memo_hits = 0
        self._p2p_kf = None                       # the compiled prompt side of the running read (servo_point p2p)
        self._p2p_cache = None
        self._ee_frame_diag: Dict[str, Optional[float]] = {}
        self.corr_crop_box = None                 # v14: (side, offset) of the eval CenterCrop (the inverse of ee_coords)
        if self.servo14_on:
            self.corr_crop_box = SP.center_crop_box(self.corr_model_px, SP.CROP_RATIO, self.corr_crop)
            if self.action_dim < len(KF.SERVO_DIMS[self.servo_dims]):
                raise ValueError(f'ksp11 servo_dims {self.servo_dims!r} needs an action of >= '
                                 f'{len(KF.SERVO_DIMS[self.servo_dims])} dims, got {self.action_dim}')
        if self.servo_gated:
            gs = (shape_meta.get('obs') or {}).get(GRIP_KEY)
            if gs is None or [int(x) for x in gs.get('shape', [])] != [2]:
                raise ValueError(f'ksp11 servo_version {self.servo_version} needs the proprioceptive {GRIP_KEY!r} (shape '
                                 '[2]: the finger qpos) in shape_meta obs (the gripper phase)')
        # v11.2 Part B (spec §2.10 (b)): agentview-feature dropout; KSP11Policy calls set_obs_dropout(train obs_dropout)
        self._obs_dropout_p = 0.0
        self._obs_drop_layout = None
        self._obs_drop_mask = None                # the rows of the current read() (set / cleared around the parent's read)
        self._obs_drop_hits = 0
        self._obs_drop_diag: Dict[str, float] = {}
        if self.slow:
            if not self.world_branch:
                raise ValueError('ksp11 slow pathway needs the world branch (Stage 0 segmentation, footprints)')
            for key in (self.world_key, self.wrist_key):
                if key not in self.rgb_keys:
                    raise ValueError(f'ksp11: camera {key!r} is not a prompt camera {self.rgb_keys}')
            if self.wrist_key == self.world_key:
                raise ValueError('ksp11: the wrist camera (ego_key) must differ from the world camera')
            self.ksp11_spatial = SP.FrozenSpatialBackbone(cfg['spatial_backbone'], cfg['spatial_weights'],
                                                          int(cfg['spatial_input']))
            H = int(self.prompt_with_obs_decoder.layers[0].self_attn.num_heads)
            # v15 where_cond on: the where projection's width = the total U-Net global cond read() returns, i.e. the sum
            # of cond_layout() = l2 (22 D) + Perceiver Z (K_s D) + explicit R (2 explicit_max D) = 36 D at the defaults
            self.ksp11_slow = SlowPathway(cfg, self.ksp11_spatial.dim, D, perceiver_heads=H, dropout=self.p_drop,
                                          action_dim=int(self.action_dim),           # v12 servo head (on only)
                                          cond_width=int(sum(self.cond_layout().values())))
            if self.corr_on and self.corr_px != self.ksp11_spatial.input_size and not self.ksp11_spatial.dynamic:
                raise ValueError(f'ksp11 corr_input {self.corr_input}: the frozen backbone cannot run at '
                                 f'{self.corr_px} px (no timm dynamic_img_size)')
            self._register_load_state_dict_pre_hook(self._corr_checkpoint_hint)

    def _corr_checkpoint_hint(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        """A strict load of a v11.0 checkpoint (explicit readout ksp11_slow.readout.*) into a v11.1 encoder (the default
        corr: frozen builds ksp11_slow.corr.*), or the reverse, fails anyway; this adds the remedy to the error."""
        slow = self.ksp11_slow
        # EXEC-FIX: torch's load_state_dict always passes strict=True to the pre-hooks (the strict check comes after,
        # and any error_msgs entry raises even on strict=False); read the caller's strict from the outermost
        # Module.load_state_dict frame instead (unknown -> strict, the previous behaviour).
        strict = _outer_load_strict(default=strict)
        if not strict or slow is None:                   # a hint on strict loads only            # FABLE-REVIEW
            return
        has_v110 = any(k.startswith(prefix + 'ksp11_slow.readout.') for k in state_dict)
        has_v111 = any(k.startswith(prefix + 'ksp11_slow.corr.') for k in state_dict)
        if has_v110 and slow.corr is not None:
            error_msgs.append('ksp11: the checkpoint holds the v11.0 explicit readout (ksp11_slow.readout.*); load it '
                              'with encoder ksp11.corr: learned (the v11.1 default corr: frozen builds ksp11_slow.corr.*)')
        if has_v111 and slow.readout is not None:
            error_msgs.append('ksp11: the checkpoint holds the v11.1 correspondence (ksp11_slow.corr.*); load it with '
                              'the corr mode it was trained with (frozen / learned_aux), not corr: learned')

    # ------------------------------------------------------------------------------------------- helpers
    def ksp11_parameter_names(self):
        return sorted(n for n, _ in self.named_parameters() if n.startswith(KSP11_PREFIX))

    def cond_layout(self) -> dict:
        """Widths of the U-Net global cond: [L2 (22 D) ; Perceiver Z (K_s D) ; explicit R (2 explicit_max D)]."""
        D = int(self.n_emb_ksp9)
        if not self.slow:
            return dict(l2=self.l2_dim, slow=0, explicit=0)
        return dict(l2=self.l2_dim, slow=int(self.ksp11_cfg['perceiver_queries']) * D,
                    explicit=2 * int(self.ksp11_cfg['explicit_max']) * D)

    def set_stage(self, stage: int) -> None:
        super().set_stage(stage)
        sp = getattr(self, 'ksp11_spatial', None)
        if sp is not None:                        # Phi is frozen everywhere (spec §2.7), also after a warm start
            for p in sp.parameters():
                p.requires_grad_(False)
            sp.eval()

    @contextlib.contextmanager
    def _slow_rng(self, device):
        """Training: an independent persistent random stream for the slow path (augmentation of the key / current
        frames, dropout); the caller's CPU / CUDA RNG states are restored, so the fast path and the diffusion loss draw
        exactly L2's random numbers. Evaluation: nothing in the slow path is random (eval transform, no dropout) -> no
        fork (no per-call RNG state traffic)."""
        if not self.training:
            yield
            return
        device = torch.device(device)
        cuda = device.type == 'cuda'
        with torch.random.fork_rng(devices=[device] if cuda else []):
            st = self._slow_rng_state
            if st is None or (cuda and st[1] is None):
                seed = (int(torch.initial_seed()) + SLOW_SEED_SALT + 7919 * _rank()) % (2 ** 63)
                torch.default_generator.manual_seed(seed)             # this device only (not torch.manual_seed)
                if cuda:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            else:
                torch.set_rng_state(st[0])
                if cuda:
                    torch.cuda.set_rng_state(st[1], device)
            try:
                yield
            finally:
                self._slow_rng_state = (torch.get_rng_state(),
                                        torch.cuda.get_rng_state(device) if cuda else None)

    @contextlib.contextmanager
    def _timed(self, name: str):
        """Wall time of a slow-path section on profiled steps (CUDA-synchronised), summed into _t_slow[name]."""
        if not getattr(self, '_prof_on', False):
            yield
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._t_slow[name] = self._t_slow.get(name, 0.0) + time.perf_counter() - t

    def _phi(self, img: torch.Tensor, key: str, is_prompt: bool = True) -> torch.Tensor:
        """Policy-normalised frames (N, 3, H, W) of camera `key` -> BPP transform (train / eval) -> frozen Phi tokens.
        The slow path's augmentation draw is its own (independent stream), not the content ViT's.    # FABLE-REVIEW"""
        with self._timed('phi'):
            x = SP.prepare(img, key, self, training=self.training, is_prompt=is_prompt)
            return self.ksp11_spatial(x)

    def _phi_corr(self, img: torch.Tensor, key: str) -> torch.Tensor:
        """v11.1 explicit path: policy-normalised frames (N, 3, H, W) -> the deterministic eval transform + resize to
        corr_input (spatial.prepare_corr, also while training: no augmentation draw) -> frozen Phi at corr_input
        ((N, corr_grid^2, d)). Key frames and current frames take this one path."""
        with self._timed('phi_corr'):
            x = SP.prepare_corr(img, key, self, self.corr_px)
            return self.ksp11_spatial(x, size=self.corr_px)

    def _world_frames(self, prompt: dict, n: int, hw, device) -> Optional[torch.Tensor]:
        """The prompt's robot-free world frames (n, 3, H, W) at the raw frames' size (bilinear, as the world branch
        resizes them): metadata ksp9_world (training: normalised by KSP10Policy.compute_loss) or the encoder's
        prompt_world (evaluation: tools/ksp/eval_run.py); None when there are none or only cached world features."""
        meta = prompt.get('metadata', {}) or {}
        pw = meta.get(WORLD_META) if isinstance(meta, dict) else None
        if pw is None:
            pw = getattr(self, 'prompt_world', None)
        if pw is None or isinstance(pw, CachedWorld):
            return None
        w = torch.as_tensor(pw, device=device)
        if w.dtype == torch.uint8:
            w = w.float() / 255.0
        w = w.float().reshape(-1, *w.shape[-3:])
        if w.shape[0] != int(n) or w.shape[1] != 3:
            _warn_once(self, 'world_frames', f'ksp11 corr_key_view world: {tuple(w.shape)} world frames for {n} prompt '
                                             'chunks; the 1 Hz key frames use the raw view')
            return None
        if tuple(w.shape[-2:]) != tuple(hw):             # the world branch's / BPP decode's resize op   # FABLE-REVIEW
            w = F.interpolate(w, size=tuple(hw), mode='bilinear', align_corners=False)
        return w

    def _kf_block(self, prompt: dict, device) -> dict:
        meta = prompt.get('metadata', {}) or {}
        blk = meta.get(KF_META) if isinstance(meta, dict) else None
        if blk is None:
            raise ValueError(f'ksp11 slow pathway needs prompt metadata {KF_META!r} (ksp11.data.KSP11Dataset at '
                             'training, ksp11.eval.attach_keyframes at evaluation)')
        if blk.get('event_rule') is not None:            # v11.1b: one event rule for training and evaluation;
            ev = self.event_rule                         # blocks without the record (older callers) pass  # FABLE-REVIEW
            KF.check_event_rule(_np(blk['event_rule'], 1), ev['rule'], self.kf_grip_delta, ev['open_frac'],
                                ev['min_dwell'])
        out = dict(steps=_np(blk['steps'], 1).astype(np.int64), kind=_np(blk['kind'], 1).astype(np.int64),
                   valid=_np(blk['valid'], 1).astype(bool), agentview=_img(blk['agentview'], device),
                   wrist=_img(blk['wrist'], device))
        out['seed'] = None if blk.get('seed') is None else _np(blk['seed'], 1).astype(np.uint8)
        out['n_events'] = int(_np(blk['n_events'], 1).reshape(-1)[0]) if blk.get('n_events') is not None else \
            int(out['valid'].sum())
        src = blk.get('src_map')
        if src is None:
            src = meta.get(SRC_META)
        out['src_map'] = None if src is None else _np(src, 1).astype(np.int64)
        # v11.1 (agent D's optional fields): native world frames, object indices / positions for the aux-loss labels
        out['agentview_world'] = None if blk.get('agentview_world') is None else _img(blk['agentview_world'], device)
        hw_ = blk.get('has_world')                       # world frames without flags: every row      # FABLE-REVIEW
        out['has_world'] = (None if out['agentview_world'] is None else
                            np.ones(len(out['valid']), bool) if hw_ is None else _np(hw_, 1).astype(bool))
        out['obj_idx'] = None if blk.get('obj_idx') is None else _np(blk['obj_idx'], 1).astype(np.int64)
        out['obj_pos_chunks'] = (None if blk.get('obj_pos_chunks') is None else
                                 _np(blk['obj_pos_chunks'], 3).astype(np.float64))
        out['ee_pos_chunks'] = (None if blk.get('ee_pos_chunks') is None else
                                _np(blk['ee_pos_chunks'], 2).astype(np.float64))
        out['n_obj'] = None if blk.get('n_obj') is None else int(_np(blk['n_obj'], 1).reshape(-1)[0])
        # v14 (brief M10): the prompt's RAW obs ee_pos per chunk (KSP11Policy._with_keyframes / with_prompt_ee)
        out['prompt_ee'] = (None if blk.get(PROMPT_EE_FIELD) is None else
                            _np(blk[PROMPT_EE_FIELD], 2).astype(np.float64))
        # v14 servo_z_at event (brief M11): the prompt demo's own full-rate ee_pos at the packed native event steps
        # (keyframes.pack_events ee_events; NaN = padding / a block built without ee_pos) and the labels' copy there
        # (ee_pos_events, training only: the 1e-3 check)
        out['ee_events'] = None if blk.get('ee_events') is None else _np(blk['ee_events'], 2).astype(np.float64)
        out['ee_pos_events'] = (None if blk.get('ee_pos_events') is None else
                                _np(blk['ee_pos_events'], 2).astype(np.float64))
        return out

    # ------------------------------------------------------------------------------------------- prompt side
    def compile_prompt(self, prompt: dict, *, stochastic: bool, content: bool = True) -> dict:
        comp = super().compile_prompt(prompt, stochastic=stochastic, content=content)
        if self.slow and content:
            dev = prompt['obs'][self.world_key].device
            with self._slow_rng(dev):
                comp['kf'] = self._compile_keyframes(prompt, comp)
        return comp

    def _compile_keyframes(self, prompt: dict, comp: dict) -> dict:
        """The prompt side of the slow pathway (spec §2.1, §2.2, §2.6, §3.2) -> comp['kf']."""
        cfg = self.ksp11_cfg
        obs = prompt['obs']
        n = int(comp['n'])
        dev = obs[self.world_key].device
        blk = self._kf_block(prompt, dev)
        ev = comp['ev']
        phase = np.asarray(ev['phase'], np.int64)
        kk = np.asarray(ev['k'], np.int64)
        rho = np.asarray(torch.as_tensor(ev['rho']).detach().float().cpu().numpy(), np.float64)
        events = KF.unpack_events(blk)
        src_map = blk['src_map']
        if src_map is not None and len(src_map) != n:
            raise ValueError(f'ksp11_kf src_map has {len(src_map)} entries for {n} prompt chunks')
        rng = None
        if int(cfg['kf_random']) > 0:
            if blk['seed'] is None:
                raise ValueError('ksp11_kf has no seed for the random control candidates (training: dataset rng; '
                                 'evaluation: sha256(prompt uid))')
            rng = KF.rng_from_seed(blk['seed'])
        cands = KF.candidates(n, self.chunk_n, phase, kk, rho, events, src_map, rng, int(cfg['kf_random']))
        Cn = len(cands)
        kinds = torch.as_tensor(KF.kinds_array(cands), device=dev)
        chunks = np.asarray([c['chunk'] for c in cands], np.int64)
        p_c = np.asarray([c['p'] for c in cands], np.float64)
        # ---- frames: native event frames (source demo) or the prompt's 1 Hz frame of the candidate's chunk
        hw = tuple(obs[self.world_key].shape[-2:])

        rows = np.flatnonzero(blk['valid'])                               # block row of the e-th valid event

        def frames(key: str, sel: List[int]) -> torch.Tensor:
            src = blk['agentview'] if key == self.world_key else blk['wrist']
            out = []
            for j in sel:
                c = cands[j]
                if c['is_native']:
                    x = src[int(rows[int(c['event'])])]
                    if tuple(x.shape[-2:]) != hw:
                        x = F.interpolate(x[None], size=hw, mode='bilinear', align_corners=False)[0]
                    out.append(x)
                else:
                    out.append(obs[key][0, int(c['chunk'])].float())
            return torch.stack(out, 0) if out else obs[key].new_zeros((0, 3) + hw).float()
        if self.wrist_on:
            wsel = [j for j, c in enumerate(cands)
                    if cfg['kf_wrist'] == 'all' or c['kind'] in KF.NATIVE_KINDS]
        else:
            wsel = []
        pool = KF.budget(Cn + len(wsel), int(cfg['patch_budget']))
        grid = int(cfg['patch_pool_grid']) if pool else KF.GRID_FULL
        XA_full = self._phi(frames(self.world_key, list(range(Cn))), self.world_key)        # (C, 196, d)
        XW_full = self._phi(frames(self.wrist_key, wsel), self.wrist_key) if wsel else None
        XA = SP.grid_pool(XA_full, grid) if pool else XA_full
        XW = (SP.grid_pool(XW_full, grid) if pool else XW_full) if XW_full is not None else None
        # ---- footprints from the world branch's patch features (no new ViT pass)
        Wp = comp.get('Wp')
        D_ch = KF.patch_change_norms(Wp.detach().float().cpu().numpy()) if Wp is not None else None
        if D_ch is not None and D_ch.shape[1] != KF.GRID_FULL ** 2:
            raise ValueError(f'world patch grid has {D_ch.shape[1]} patches, the footprint needs 196 (14 x 14)')
        # footprint_rule (v11.1b): v11_1b = hold-based grasp / release footprints (the default), v11_1 = the nearest
        # run's F_early / F_late (v11.1), v11_0 = the v11.0 rule (forced under corr: learned = v11.0)
        Fp_full = KF.footprints(D_ch, cands, phase, n_patches=KF.GRID_FULL ** 2, mode=self.footprint_rule,
                                tau_hold=self.footprint_tau_hold)
        Fp = KF.pool_footprints(Fp_full, KF.GRID_FULL, grid) if pool else Fp_full
        F_t = torch.as_tensor(Fp, device=dev)
        F_hat = F_t / F_t.amax(-1, keepdim=True).clamp_min(1e-12)         # max-normalised (uniform -> 1)
        # ---- candidate gate inputs
        raw = self._raw_actions(prompt, n)
        grip = np.zeros(Cn)
        if raw is not None:
            for j, c in enumerate(cands):
                off = int(c['step']) % self.chunk_n if c['is_native'] else 0
                grip[j] = float(raw[int(c['chunk']), off, self.action_dim - 1])   # prompt's gripper command  # FABLE-REVIEW
        if D_ch is not None and len(D_ch):
            mag = D_ch.mean(1)
            mag = mag / max(float(mag.max()), 1e-12)
            dEp = mag[np.clip(chunks, 0, len(mag) - 1)]                   # forward change of the chunk  # FABLE-REVIEW
        else:
            dEp = np.zeros(Cn)
        slow = self.ksp11_slow
        g, log_g = slow.candidate_gates(kinds, torch.as_tensor(grip, device=dev, dtype=torch.float32),
                                        torch.as_tensor(dEp, device=dev, dtype=torch.float32),
                                        XA_full.mean(1), torch.as_tensor(KF.frac(p_c), device=dev,
                                                                        dtype=torch.float32))
        with self._timed('matcher'):
            vA = slow.prompt_view(XA, kinds, 0, F_hat if slow.footprint else None, grid, p_c, log_g)
            if XW is not None:
                widx = torch.as_tensor(wsel, device=dev, dtype=torch.long)
                vW = slow.prompt_view(XW, kinds[widx], 1, None, grid, p_c[np.asarray(wsel, np.int64)], log_g[widx])
            else:
                widx = torch.zeros(0, device=dev, dtype=torch.long)
                vW = slow.prompt_view(XA.new_zeros((0,) + tuple(XA.shape[1:])), kinds[:0], 1, None, grid,
                                      p_c[:0], log_g[:0])
        n_transit = len(KF.transit_runs(phase))
        info = dict(C=Cn, C_wrist=len(wsel), budget=bool(pool), grid=grid, n_transit=n_transit,
                    n_events=int(blk['n_events']), n_events_used=int(sum(1 for c in cands if c['is_native'])),
                    tokens=int((Cn + len(wsel)) * grid * grid), kinds=[c['kind'] for c in cands],
                    chunks=chunks.tolist(), p=[round(float(x), 4) for x in p_c],
                    native_steps=[None if c['step'] is None else int(c['step']) for c in cands],
                    z_source=slow.z_source)                   # v11.3 (brief M4): compiled info only, not the train log
        corr = None
        if self.corr_on:                                  # v11.1 explicit path (spec §2.9)
            corr = self._compile_corr(prompt, blk, cands, kinds, Fp_full, wsel, phase, rows, frames, hw, n, dev)
            info.update(corr['info'])
        out = dict(views=[vA, vW], g=g, log_g=log_g, wrist_idx=widx, kinds=kinds, chunks=chunks, p=p_c, F=F_t,
                   cands=cands, info=info, corr=corr)
        if self.servo14_on:                               # v14: the target plane heights / the 'corr' knockout's points
            out['prompt_ee'] = self._prompt_ee(blk, n, info)
            out['cand_pt'], out['cand_zev'] = self._cand_points(blk, cands, rows, out['prompt_ee'], info)
        return out

    def _cand_points(self, blk: dict, cands, rows, pe: np.ndarray, info: dict):
        """v14 (brief M11): (cand_pt (C, 3) float64, cand_zev (C,) bool) = keyframes.servo_cand_points(cands, the RAW
        prompt ee_pos per chunk, the block's ee_events, rows = the block row of each valid event, servo_z_at): 'chunk' =
        pe[chunk] for every candidate (M10's rule, ee_events never read); 'event' = a native candidate's ee_events row
        (the prompt demo's own proprioception at its event step; NaN / absent -> ValueError naming it). Training under
        'event' with the labels' ee_pos_events: keyframes.ee_events_label_err within PROMPT_EE_TOL (ValueError otherwise:
        the replay's ee_pos and the label file disagree at the event steps), the max difference -> info
        ['ee_events_label_err']; eval mode never compares (no labels), 'chunk' never reads either field.  # FABLE-REVIEW"""
        ev = blk.get('ee_events')
        if self.servo_z_at == 'event' and self.training and blk.get('ee_pos_events') is not None and ev is not None:
            err = KF.ee_events_label_err(ev, blk['ee_pos_events'], blk['steps'], tol=PROMPT_EE_TOL)
            if err is not None:
                info['ee_events_label_err'] = float(err)
        return KF.servo_cand_points(cands, pe, ev if self.servo_z_at == 'event' else None, rows, self.servo_z_at)

    def _prompt_ee(self, blk: dict, n: int, info: dict) -> np.ndarray:
        """v14 (brief M10): the prompt demo's RAW proprioceptive end effector per prompt chunk (n, 3) float64 - the block's
        PROMPT_EE_FIELD (KSP11Policy._with_keyframes copies prompt['obs']['ee_pos'] there before BPP normalises the
        prompt: the same source at training and evaluation). Missing -> ValueError (never the normalised tensor, never
        the labels). Training with the label-side copy (the block's ee_pos_chunks): every chunk where both are finite must
        agree within PROMPT_EE_TOL (ValueError otherwise: the prompt's frames and the label frames disagree); the largest
        difference goes to info['prompt_ee_label_err'].                                                # FABLE-REVIEW"""
        pe = blk.get('prompt_ee')
        if pe is None:
            raise ValueError(f"ksp11 servo_version v14 needs the prompt's RAW obs {EE_KEY!r} in the ksp11_kf block "
                             f'({PROMPT_EE_FIELD!r}: KSP11Policy._with_keyframes adds it; a direct encoder call: '
                             'ksp11.policy.with_prompt_ee(prompt) on the raw prompt)')
        pe = np.asarray(pe, np.float64)
        if pe.ndim == 3 and pe.shape[0] == int(n):        # (n, T, 3): the last obs step of each 1 Hz frame
            pe = pe[:, -1]
        if pe.shape != (int(n), 3):
            raise ValueError(f'ksp11 servo_version v14: the prompt ee_pos is {pe.shape} for {n} prompt chunks')
        lab = blk.get('ee_pos_chunks')
        if self.training and lab is not None:
            lab = np.asarray(lab, np.float64)
            if lab.shape == pe.shape:
                both = np.isfinite(lab).all(-1) & np.isfinite(pe).all(-1)
                if both.any():
                    err = np.abs(lab[both] - pe[both]).max(-1)
                    info['prompt_ee_label_err'] = float(err.max())
                    if float(err.max()) > PROMPT_EE_TOL:
                        c = int(np.flatnonzero(both)[int(np.argmax(err))])
                        raise ValueError(f'ksp11 servo_version v14: the prompt ee_pos and the labels\' ee_pos_chunks '
                                         f'differ by {float(err.max()):.4g} m (> {PROMPT_EE_TOL}) at prompt chunk {c} '
                                         f'(prompt {pe[c].round(4).tolist()}, labels {lab[c].round(4).tolist()}): the '
                                         'prompt frames and the label frames are not the same steps')
            else:
                _warn_once(self, 'prompt_ee_lab', f'ksp11 servo v14: ee_pos_chunks {lab.shape} vs the prompt ee_pos '
                                                  f'{pe.shape}: not compared')
        return pe

    def _compile_corr(self, prompt: dict, blk: dict, cands, kinds: torch.Tensor, Fp_full: np.ndarray, wsel, phase,
                      rows, frames, hw, n: int, dev) -> dict:
        """The v11.1 explicit path's prompt side (spec §2.9) -> comp['kf']['corr'] = dict(views [agentview, wrist] of
        SlowPathway.corr_view dicts, order (C_e,) = keyframes.corr_order (the deterministic candidate order of every
        (B, C_e) tensor), obj (C_e,) the agentview candidates' object index (-1 = none) for the aux-loss labels, info).
        Agentview key images: the world view (corr_key_view world) - the block's agentview_world (native events with
        has_world) / the prompt's world frames (1 Hz candidates) - else the raw frame; resized like the world branch's
        images; footprints = the v11.1 rule, 14 x 14 nearest-upsampled to the corr grid, F^ max-normalised (None with
        footprint_prior off: uniform omega). Wrist key images: the raw frames of the explicit candidates among the
        wrist frames, uniform omega (spec §2.9 "腕部关键帧：ω 均匀").
        v11.1b corr_dst_frame run_start: a destination candidate (keyframes.DST_KINDS: release / transit_end) takes the
        PROMPT 1 Hz frame of keyframes.corr_key_chunk instead (release: its hold's grasp chunk; transit_end: its run's
        start - the destination before the object arrives): the world frame of that chunk (corr_key_view world, when
        the prompt has world frames) else the raw one; info['corr_key_chunk'] (-1 = own frame). Footprints, the wrist /
        Perceiver key frames and the block are unchanged. corr['kinds'] / corr['dst'] = the kinds / the DST_KINDS mask
        of the explicit candidates (the aux targets, _corr_aux)."""
        slow = self.ksp11_slow
        obs = prompt['obs']
        sel = KF.corr_order(cands)
        key_ch = KF.corr_key_chunks(cands, sel, phase, self.corr_dst_frame,
                                    footprint_rule=self.footprint_rule)             # (C_e,) -1 = own frame
        world = self._world_frames(prompt, n, hw, dev) if self.corr_world else None
        nat_world = blk['agentview_world'] if self.corr_world else None
        imgs, used = [], []
        for j, ch in zip(sel, key_ch):
            c = cands[int(j)]
            if ch >= 0:                                   # v11.1b destination key frame (a prompt chunk's frame)
                if world is not None:
                    x, view = world[int(ch)], 'world'
                else:
                    x, view = obs[self.world_key][0, int(ch)], 'raw'
            elif c['is_native']:
                r = int(rows[int(c['event'])])
                if nat_world is not None and bool(blk['has_world'][r]):
                    x, view = nat_world[r], 'world'
                else:
                    x, view = blk['agentview'][r], 'raw'
                if tuple(x.shape[-2:]) != hw:
                    x = F.interpolate(x[None].float(), size=hw, mode='bilinear', align_corners=False)[0]
            elif world is not None:
                x, view = world[int(c['chunk'])], 'world'
            else:
                x, view = obs[self.world_key][0, int(c['chunk'])], 'raw'
            imgs.append(x.float())
            used.append(view)
        d_feat = int(self.ksp11_spatial.dim)
        empty = obs[self.world_key].new_zeros((0, self.corr_grid ** 2, d_feat)).float()
        XA = self._phi_corr(torch.stack(imgs, 0), self.world_key) if imgs else empty
        F_hat = None
        if slow.footprint and len(sel):
            Fs = Fp_full[sel]
            if self.corr_grid != KF.GRID_FULL:
                Fs = KF.upsample_footprint(Fs, KF.GRID_FULL, self.corr_grid)
            F_hat = torch.as_tensor(KF.footprint_hat(Fs), device=dev)
        vA = slow.corr_view(XA, F_hat, kinds[torch.as_tensor(sel, device=dev, dtype=torch.long)], sel, sel)
        wpos = [i for i, j in enumerate(wsel) if cands[j]['kind'] in KF.CORR_KINDS]
        wc = [int(wsel[i]) for i in wpos]
        XW = self._phi_corr(frames(self.wrist_key, wc), self.wrist_key) if wc else empty
        vW = slow.corr_view(XW, None, kinds[torch.as_tensor(wc, device=dev, dtype=torch.long)], wc, wpos)
        obj = self._corr_objects(blk, cands, sel, phase, rows, n)
        info = dict(corr_C=int(len(sel)), corr_C_wrist=len(wc), corr_grid=self.corr_grid,
                    corr_cands=[int(j) for j in sel], corr_key_view_used=used, corr_obj=[int(o) for o in obj],
                    corr_key_chunk=[int(x) for x in key_ch])
        kinds_e = [cands[int(j)]['kind'] for j in sel]
        return dict(views=[vA, vW], order=sel, obj=obj, info=info, kinds=kinds_e,
                    dst=np.asarray([k in KF.DST_KINDS for k in kinds_e], bool))

    def _corr_objects(self, blk: dict, cands, sel, phase, rows, n: int) -> np.ndarray:
        """(C_e,) object index of the agentview explicit candidates (keyframes.candidate_objects): native events from
        the block's obj_idx (per row; -1 unknown), transit candidates from obj_pos_chunks (n, n_obj, 3) per PROMPT chunk
        (+ ee_pos_chunks (n, 3) for the nearest-object fallback); all -1 without these optional fields (agent D)."""
        ev_obj = None
        oi = blk.get('obj_idx')
        if oi is not None and (not len(rows) or len(oi) > int(rows.max())):
            ev_obj = oi[rows]
        pos, ee = blk.get('obj_pos_chunks'), blk.get('ee_pos_chunks')
        if pos is not None and (pos.ndim != 3 or pos.shape[0] != int(n) or pos.shape[-1] != 3):     # FABLE-REVIEW
            _warn_once(self, 'obj_pos_chunks', f'ksp11 corr labels: obj_pos_chunks {pos.shape} for {n} prompt chunks '
                                               '(expected (n, n_obj, 3) per prompt chunk): no transit labels')
            pos = None
        if ee is not None and (ee.ndim != 2 or ee.shape[0] != int(n) or ee.shape[-1] != 3):
            ee = None
        return KF.candidate_objects(cands, sel, phase, event_obj=ev_obj, obj_pos=pos, ee_pos=ee, n_obj=blk.get('n_obj'))

    # ------------------------------------------------------------------------------------------- v11.2 Part B
    def set_obs_dropout(self, p: float) -> None:
        """Agentview-feature dropout (spec §2.10 (b)): p > 0 installs a forward hook on BPP's tokenizer (self.obs_encoder)
        that, while training, zeroes the agentview token of every obs step of the rows drawn by read() (probability p
        per current row; the slow path's RNG stream); p = 0 removes it (nothing installed: bit-identical to v11.1b).
        A hook rather than a wrapper module: a wrapper would rename every state-dict key under obs_encoder.obs_encoder.*
        (Stage 0 warm start, the world-ViT fill hook, v11.1b checkpoints) and need attribute delegation for the many
        ksp9 / ksp10 accesses to self.obs_encoder.<x>.                                               # FABLE-REVIEW
        It does not need the slow pathway: with slow off it drops the agentview tokens of L2 alike (an ablation; the
        mask then comes from the otherwise unused slow stream).                                       # FABLE-REVIEW"""
        p = float(p)
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f'ksp11 obs_dropout must be in [0, 1], got {p!r}')
        self._remove_obs_dropout_hook()
        self._obs_dropout_p = p
        self._obs_drop_layout = None
        if p > 0.0:
            self._obs_drop_layout = self._obs_dropout_layout()
            self.obs_encoder.register_forward_hook(self._obs_dropout_hook)

    @property
    def obs_dropout_installed(self) -> bool:
        return any(getattr(h, '__func__', None) is KSP11ObsEncoder._obs_dropout_hook
                   for h in self.obs_encoder._forward_hooks.values())

    def _remove_obs_dropout_hook(self) -> int:
        """Remove this encoder's dropout hook(s) from the tokenizer (found by the bound function, so a deep copy - the
        EMA model - finds its own: no RemovableHandle is kept). -> the number removed."""
        hooks = self.obs_encoder._forward_hooks
        mine = [k for k, h in hooks.items() if getattr(h, '__func__', None) is KSP11ObsEncoder._obs_dropout_hook]
        for k in mine:
            del hooks[k]
        return len(mine)

    def _obs_dropout_layout(self) -> dict:
        """(n modalities per obs step, index of the agentview camera) of both tokenizer outputs, from BPP's own token
        order (TransformerObsEncoder.get_obs_names: sorted rgb keys then sorted low-dim keys, per obs step; the
        tokenizer flattens (B, T, n_mod, D) time-major): receding_tokens (the U-Net cond's current tokens) over the
        current-obs keys, prompt_receding_tokens (the prompt decoder's query) over the prompt-current-obs keys (None
        when the agentview camera is not one of them)."""
        tok = self.obs_encoder
        names_r = list(tok.receding_obs_encoder.get_obs_names(rgb_keys=tok.current_obs_rgb_keys,
                                                              low_dim_keys=tok.current_obs_low_dim_keys))
        names_p = list(tok.prompt_obs_encoder.get_obs_names(rgb_keys=tok.prompt_current_obs_rgb_keys,
                                                            low_dim_keys=tok.prompt_current_obs_low_dim_keys))
        key = self.world_key
        if key not in names_r:
            raise ValueError(f'ksp11 obs_dropout: the agentview camera {key!r} is not a current-obs token {names_r}')
        return dict(receding=(len(names_r), names_r.index(key)),
                    prompt=(len(names_p), names_p.index(key) if key in names_p else None),
                    names=dict(receding=names_r, prompt=names_p))

    def _obs_dropout_hook(self, module, args, output):
        """Forward hook of the tokenizer: only a receding-only call (ksp10 read: self.obs_encoder(receding) ->
        (prompt_receding_tokens, receding_tokens)) while training with a drawn mask is rewritten; every other call
        (prompt-only, the output_shape dummy pass, evaluation) passes untouched."""
        drop = self._obs_drop_mask
        if drop is None or not self.training:
            return None
        obs = args[0] if args else None
        if not isinstance(output, tuple) or len(output) != 2 or not isinstance(obs, dict) or 'prompt' in obs:
            return None
        lay = self._obs_drop_layout
        prc, rc = output
        self._obs_drop_hits += 1
        return _zero_tokens(prc, drop, *lay['prompt']), _zero_tokens(rc, drop, *lay['receding'])

    def _draw_obs_dropout(self, receding: dict) -> Optional[torch.Tensor]:
        """The rows (B,) bool whose agentview tokens are dropped in this read: training with obs_dropout > 0 only; one
        uniform per row from the slow path's own CPU stream (_slow_rng), so the base CPU / CUDA streams - BPP's
        augmentation, dropout, the diffusion noise - are untouched. None otherwise (no draw)."""
        p = float(self._obs_dropout_p)
        if p <= 0.0 or not self.training:
            return None
        img = receding[self.world_key]
        with self._slow_rng(img.device):        # CPU draw: the same mask on any device for one seed   # FABLE-REVIEW
            u = torch.rand(int(img.shape[0]))                      # the default CPU generator = the slow stream here
        return (u < p).to(img.device)

    # ------------------------------------------------------------------------------------------- v11.2 Part A
    def set_ee_pos(self, ee_pos) -> None:
        """The RAW (un-normalised) proprioceptive end-effector position of the current rows ((B, 3), or (B, T, 3): the last
        obs step) for the following read() calls - what KSP11Policy.compute_loss / predict_action hand over (and clear)
        around every call; a direct encoder call under readout_offset on needs it. None clears it."""
        self._ee_raw = None if ee_pos is None else ee_raw_of({EE_KEY: ee_pos})

    def set_gripper_states(self, gripper_states) -> None:
        """v13: the RAW (un-normalised) gripper_states of the current rows ((B, T, 2) or (B, 2): the finger qpos; the last
        obs step's width q0 - q1 is kept) for the following read() calls - what KSP11Policy.compute_loss / predict_action
        hand over (and clear) around every call; a direct encoder call under servo_version v13 needs it. None clears it."""
        self._grip_raw = None if gripper_states is None else grip_width_of({GRIP_KEY: gripper_states})

    def _grip_closed(self, B: int, device) -> torch.Tensor:
        """v13 phase (B,) bool: the RAW gripper width of the last obs step < servo_grip_thr (BPP range-normalises
        gripper_states, so the normalised one the encoder receives would not compare with a width in m). A non-finite
        width counts as open. No width for this call is a ValueError (never a silent 'open').            # FABLE-REVIEW"""
        w = self._grip_raw
        if w is None:
            raise ValueError(f'ksp11 servo_version {self.servo_version}: no gripper width for this call (KSP11Policy.compute_loss / '
                             f'predict_action hand the raw {GRIP_KEY} over; a direct encoder call needs '
                             'encoder.set_gripper_states(raw gripper_states))')
        w = np.asarray(w, np.float64).reshape(-1)
        if w.shape[0] != B:
            raise ValueError(f'ksp11 servo_version {self.servo_version}: {w.shape[0]} gripper widths for {B} current rows')
        closed = np.isfinite(w) & (w < float(self.servo_grip_thr))
        return torch.as_tensor(closed, dtype=torch.bool, device=device)

    def _ee_point(self, B: int, device):
        """e (B, 2) float32 = the end effector of each current row in the agentview corr coordinates (spatial.ee_coords:
        the frame of the readout's m) and e_valid (B,) bool (False -> the offset features are zeros + flag 0). Source:
        training with the batch label rows (ksp11_ee_px / _vis, upright 256 frame) -> those; else the camera projection
        of the raw ee_pos (spatial.project_ee with corr_camera; the evaluation source), logged once. With both
        (training with labels) the mean pixel distance of the two is logged (ksp11_e_cam_err_px: the check that the
        evaluation source reproduces the training one). The label rows count only in training mode (a validation
        compute_loss in eval mode takes the camera, as evaluation does); no source at all is a ValueError, never a silent
        zero offset; label rows that are all invalid while the camera sees the end effector warn once.  # FABLE-REVIEW"""
        rows, raw = self._ee_rows, self._ee_raw
        cam = None
        if raw is not None:
            raw = np.asarray(raw, np.float64).reshape(-1, 3)
            if raw.shape[0] != B:
                raise ValueError(f'ksp11 readout_offset: {raw.shape[0]} end-effector positions for {B} current rows')
            cam = SP.project_ee(raw, self.corr_camera_P)                # (B, 2) pixels of the camera's frame
        kw = dict(crop_size=self.corr_crop, model=self.corr_model_px)
        diag: Dict[str, float] = {}
        if rows is not None and self.training:
            px = np.asarray(rows['px'], np.float64).reshape(-1, 2)
            vis = np.asarray(rows['vis'], bool).reshape(-1)
            if px.shape[0] != B or vis.shape[0] != B:
                raise ValueError(f'ksp11 readout_offset: {EE_PX} has {px.shape[0]} / {EE_VIS} {vis.shape[0]} rows for '
                                 f'{B} current rows')
            xn, inside = SP.ee_coords(px, self.corr_input, src=SP.LABEL_FRAME, **kw)
            valid = vis & inside
            src = 'labels'
            if cam is not None:                                         # training check of the evaluation source
                cam_l = cam * (float(SP.LABEL_FRAME) / float(self.corr_camera_size))
                both = np.isfinite(px).all(-1) & np.isfinite(cam_l).all(-1)
                if both.any():
                    diag['ksp11_e_cam_err_px'] = float(np.linalg.norm(px[both] - cam_l[both], axis=-1).mean())
                if not valid.any() and SP.ee_coords(cam, self.corr_input, src=self.corr_camera_size, **kw)[1].any():
                    _warn_once(self, 'ee_labels_empty', f'ksp11 readout_offset: no valid {EE_PX} row in a batch whose '
                                                        'camera projection is inside the crop (label files without '
                                                        'ee_px?): the offset features are zero on such batches')
        elif cam is not None:
            xn, inside = SP.ee_coords(cam, self.corr_input, src=self.corr_camera_size, **kw)
            valid = inside
            src = 'camera'
        else:
            raise ValueError(f'ksp11 readout_offset / servo_residual on: no end-effector position for this call '
                             f'(KSP11Policy.compute_loss / predict_action hand the raw {EE_KEY} over; a direct encoder '
                             'call needs encoder.set_ee_pos(raw ee_pos))')
        what = (f'the batch label rows {EE_PX}' if src == 'labels' else
                f'the corr_camera projection of the proprioceptive {EE_KEY}')
        _info_once(self, f'ee_src_{src}', f'ksp11 readout_offset: e from {what} '
                                          f'({"training" if self.training else "evaluation"})')
        diag.update(ksp11_e_valid_frac=float(valid.mean()) if B else 0.0, ksp11_e_from_labels=float(src == 'labels'))
        self._ee_diag = diag
        e = torch.as_tensor(np.where(valid[:, None], xn, 0.0), dtype=torch.float32, device=device)
        return e, torch.as_tensor(valid, dtype=torch.bool, device=device)

    # ------------------------------------------------------------------------------------------- read
    def read(self, receding: dict, comp: dict, *, mask: Optional[torch.Tensor] = None, need_weights: bool = False,
             average_attn_weights: bool = False, use_ema: bool = False, world=None, world_prev=None, has_prev=None):
        """ksp10's read (the fast path, L2) -> the slow pathway (_slow_pre: the current frames, SlowPathway, the aux /
        gate / servo parts) -> the cond concat, the knockouts, the where injection and the trace (_slow_post); the same
        ops in the same order as before the brief-M15 split (ee_frame absolute: bit for bit). v17 ee_frame anchor:
        _read_anchor (the slow pathway BEFORE ksp10's read, whose tokenizer then sees the re-framed current ee_pos)."""
        kw = dict(mask=mask, need_weights=need_weights, average_attn_weights=average_attn_weights, use_ema=use_ema,
                  world=world, world_prev=world_prev, has_prev=has_prev)
        # v11.2 Part B: the rows whose agentview tokens the tokenizer hook zeroes inside the parent's read (None: no
        # dropout this call; nothing drawn)
        drop = self._draw_obs_dropout(receding)
        if self.slow and self.ee_frame_on:
            return self._read_anchor(receding, comp, drop, kw)
        out, meta, loc = self._parent_read(receding, comp, drop, kw)
        if not self.slow:
            return out, meta, loc
        st = self._slow_pre(receding, comp, loc, int(out.shape[0]), out.device, need_weights)
        return self._slow_post(out, meta, loc, st)

    def _parent_read(self, receding: dict, comp: dict, drop, kw: dict):
        """ksp10's read with the obs_dropout mask of this call installed for the tokenizer hook (v11.2 Part B)."""
        self._obs_drop_mask, self._obs_drop_hits = drop, 0
        try:
            out, meta, loc = super().read(receding, comp, **kw)
        finally:
            self._obs_drop_mask = None
        if drop is not None:                      # the hook must have rewritten exactly the one tokenizer call: a
            if self._obs_drop_hits != 1:          # dropout that silently did not happen is an error   # FABLE-REVIEW
                raise RuntimeError(f'ksp11 obs_dropout: the tokenizer output was rewritten {self._obs_drop_hits} times '
                                   'in this read (expected 1: is the forward hook installed?)')
            self._obs_drop_diag = dict(obs_dropout_frac=float(drop.float().mean()) if drop.numel() else 0.0)
        return out, meta, loc

    def _localize(self, receding: dict, comp: dict, mask, world, world_prev, has_prev, use_ema: bool) -> dict:
        """brief M15: ksp10's localiser, or - inside _read_anchor's call of ksp10's read - the dict _read_anchor already
        computed for THIS read (the memo; counted in _loc_memo_hits). The memo is exact: ksp10's read calls _localize
        once with the same receding (the anchor edit changes ee_pos only, which the localiser never reads), mask, world
        and use_ema; evaluating it twice would also advance the stateful parts (the eval phase history of _eval_static,
        the comparator EMA under use_ema, pt_noise_sigma's generator)."""
        memo = self._loc_memo
        if memo is not None:
            self._loc_memo_hits += 1
            return memo
        return super()._localize(receding, comp, mask, world, world_prev, has_prev, use_ema)

    def _read_anchor(self, receding: dict, comp: dict, drop, kw: dict):
        """v17 ee_frame anchor (brief M15): (i) the localiser ONCE (ksp10's own want_loc rule: query localisation or
        evaluation with the world branch) -> p_t_used = ksp10's (pt_jitter 0: config.resolve requires it); (ii) the slow
        pathway and the v14 geometry on the RAW ee (_slow_pre: X_a, P_a, valid); (iii) - (iv) the re-framed copy of
        receding (_ee_frame: ee_pos = N(ee) + scale (P_a - X_a)_xy on the valid rows, every obs step); (v) ksp10's read
        on that copy with the localiser memoised (_localize returns (i)'s dict; it must be hit exactly once, and the
        p_t_used ksp10 derives from it must equal (i)'s); (vi) _slow_post as in read(). The 'ee_frame' knockout passes
        receding unedited (everything else identical). Random streams: the obs_dropout draw and the slow pathway use the
        slow stream in the same order as read(); the localiser draws nothing from the global stream unless world_augment
        is on (then its draws come before the tokenizer's here, after them in read())."""
        cfg10 = self.ksp10_cfg
        if self.training and float(cfg10['pt_jitter']) > 0:
            raise ValueError('ksp11 ee_frame anchor: pt_jitter > 0 is not supported (the slow pathway runs before '
                             "ksp10's read draws the jitter)")
        img = receding[self.world_key]
        B, dev = int(img.shape[0]), img.device
        want_loc = C10.query_localisation_needed(cfg10) or (self.world_branch and not self.training)
        loc0 = pre = None
        if want_loc:
            loc0 = super()._localize(receding, comp, kw['mask'], kw['world'], kw['world_prev'], kw['has_prev'],
                                     kw['use_ema'])
            pre = dict(p_t_used=np.asarray(loc0['p_t'], np.float64).copy())          # = ksp10's (no jitter)
        st = self._slow_pre(receding, comp, pre, B, dev, kw['need_weights'])
        ef = self._ee_frame(st, receding)
        rec = receding if st['ko'] == 'ee_frame' else ef['receding']
        self._loc_memo, self._loc_memo_hits = loc0, 0
        try:
            out, meta, loc = self._parent_read(rec, comp, drop, kw)
        finally:
            self._loc_memo = None
        if self._loc_memo_hits != int(want_loc) or (want_loc and loc is not loc0):
            raise RuntimeError(f'ksp11 ee_frame anchor: the memoised localiser was used {self._loc_memo_hits} times in '
                               f"ksp10's read (expected {int(want_loc)}: did ksp10's want_loc rule change?)")
        if want_loc and not np.array_equal(np.asarray(loc['p_t_used'], np.float64), pre['p_t_used']):
            raise RuntimeError("ksp11 ee_frame anchor: ksp10's p_t_used differs from the slow pathway's")
        st['res']['ee_frame'] = dict(ef['trace'], applied=st['ko'] != 'ee_frame')
        return self._slow_post(out, meta, loc, st)

    def _slow_pre(self, receding: dict, comp: dict, loc: Optional[dict], B: int, dev, need_weights: bool) -> dict:
        """The slow pathway of one read up to (and including) the servo (read()'s former lines, unchanged): p_t from
        loc['p_t_used'], the end effector e, the current frames -> SlowPathway, the aux correspondence loss, the
        knockout checks, the gate target, _servo. -> dict(kf, res, ko, log_now)."""
        kf = comp['kf']
        p_t = None
        if loc is not None and loc.get('p_t_used') is not None:
            p_t = torch.as_tensor(np.asarray(loc['p_t_used'], np.float64), device=dev, dtype=torch.float32)
        log_now = (not self.training) or bool(getattr(self, '_ksp11_log_step', True))
        want = bool(need_weights or log_now)
        # v11.2 Part A: the end effector of every current row (deterministic: labels / camera, no random number); v13:
        # whenever the offset readout or the servo reads it
        ee = self._ee_point(B, dev) if self.need_e else None
        with self._slow_rng(dev):
            cur = dict(A=self._phi(receding[self.world_key][:, -1], self.world_key, is_prompt=False),
                       W=(self._phi(receding[self.wrist_key][:, -1], self.wrist_key, is_prompt=False)
                          if self.wrist_on else None))
            cur_corr = self._corr_current(receding, kf) if self.corr_on else None
            res = self.ksp11_slow(kf, cur, p_t, want_weights=want, timer=self._timed, cur_corr=cur_corr, ee=ee)
        res['ee'] = ee
        if self.corr_aux and self._corr_rows is not None:
            self._corr_aux(kf, res)
        ko = getattr(self, 'ksp11_knockout', 'none')    # EXEC-FIX (Fable 90a2a23 item 4b): eval-only slot knockout
        if ko not in KNOCKOUTS:                          # v12: an unknown value is an error (was ignored)  # FABLE-REVIEW
            raise ValueError(f'ksp11_knockout must be one of {KNOCKOUTS}, got {ko!r}')
        if ko == 'ee_frame' and not self.ee_frame_on:     # v17: the anchor-frame edit of the current ee token
            raise ValueError("ksp11_knockout 'ee_frame': an ee_frame absolute checkpoint - nothing to knock out (the "
                             'current ee_pos token is never re-framed)')
        if ko == 'servo' and not self.servo_on:
            raise ValueError("ksp11_knockout 'servo' needs a servo_residual on checkpoint")
        if ko == 'corr' and not self.servo14_on:          # v14: the target point without the correspondence
            raise ValueError("ksp11_knockout 'corr' needs a servo_version v14 checkpoint (the metric servo's target point)")
        if ko == 'servo' and not self.servo_shift_on:     # v15: no gain head, the shift is 0 already
            raise ValueError("ksp11_knockout 'servo': servo_shift off: nothing to knock out (no gain head, the U-Net input "
                             'is never shifted)')
        if ko == 'where' and not self.where_on:           # v15: the where projection on the U-Net cond
            raise ValueError("ksp11_knockout 'where' needs a where_cond on checkpoint (the where projection of the U-Net "
                             'global cond)')
        if self.gate_mode == 'v12' and self._gate_loss_on:          # v12 Part B: the auxiliary gate target
            self._gate_target(kf, p_t, log_now)
        if self.servo_on:                                           # v12 Part D: phi and the shift W phi
            self._p2p_kf, self._p2p_cache = kf, None               # brief M15 servo_point p2p: this read's prompt side
            try:
                res['servo'] = self._servo(res, p_t, zero=ko == 'servo', log_now=log_now, kf=kf, corr_ko=ko == 'corr')
            finally:
                self._p2p_kf = self._p2p_cache = None
        return dict(kf=kf, res=res, ko=ko, log_now=log_now)

    def _slow_post(self, out: torch.Tensor, meta: dict, loc, st: dict):
        """read()'s former tail (unchanged): the Z / R knockouts, the cond concat, the v15 where injection, the trace /
        train diagnostics -> (out, meta, loc)."""
        kf, res, ko, log_now = st['kf'], st['res'], st['ko'], st['log_now']
        Z, R = res['Z'], res['R']
        if ko in ('Z', 'both'):
            Z = torch.zeros_like(Z)
        if ko in ('R', 'both'):
            R = torch.zeros_like(R)
        out = torch.cat([out, Z.reshape(Z.shape[0], -1).to(out.dtype), R.reshape(R.shape[0], -1).to(out.dtype)], 1)
        if self.where_on:                             # v15: the where conditioning, after the concat and the knockouts
            out = self._where_inject(out, res['servo'], kf, knocked=ko == 'where', log_now=log_now)
        if log_now:                                   # flat ksp11_* keys in meta (and in the eval trace)
            tr = self._slow_trace(kf, res)
            meta.update(tr)
            if self.training:
                self._slow_diag = self._slow_diag_from(kf, tr)
        return out, meta, loc

    # ------------------------------------------------------------------------------------------- v12 (brief M6)
    def _gate_target(self, kf: dict, p_t, log_now: bool) -> None:
        """Part B: L_gate = mean over the explicit candidates x the current rows of BCE(g_c, y_bc), y_bc = |p_c - p_t(b)|
        <= GATE_TARGET_RADIUS (0.5) in the world coordinates (p_c = the candidates' k + rho, the key side's RoPE coordinate; p_t = loc['p_t_used'],
        the same coordinates - the brief's "chunk units" read as these, see the worklog) -> _gate_out (l_gate; on log steps
        g_active_mean / g_inactive_mean). No p_t (no world layer) -> no L_gate (_gate_out stays None).  # FABLE-REVIEW"""
        if p_t is None:
            _warn_once(self, 'gate_no_pt', 'ksp11 gate_mode v12: no p_t (no world-layer localisation): no gate loss')
            return
        gl = gate_loss(kf['g'], kf['kinds'], kf['p'], p_t)
        out = dict(l_gate=gl['l_gate'])
        if log_now:
            y, g = gl['y'].detach(), gl['g_ex'].detach()[None].expand_as(gl['y'])
            act, ina = y > 0, y <= 0
            out.update(g_active_mean=float(g[act].mean()) if bool(act.any()) else None,
                       g_inactive_mean=float(g[ina].mean()) if bool(ina.any()) else None,
                       gate_active_frac=float(y.mean()) if y.numel() else None)
        self._gate_out = out

    def _servo(self, res: dict, p_t, *, zero: bool, log_now: bool, kf: Optional[dict] = None,
               corr_ko: bool = False) -> dict:
        """Part D: phi (B, 22) from the agentview explicit path (the slots' selection weights - soft under gate_mode v12,
        one-hot argmax under v11 -, m_soft, kappa) and the end effector e (readout_offset; an invalid e / an absent kind ->
        zeros), s = W phi (ksp11_slow.servo; the 'servo' knockout -> zeros) -> stashed for KSP11Policy's U-Net hook. The
        agentview view only (e exists there only); the wrist slots never enter phi.                    # FABLE-REVIEW
        v13 (servo_version v13): _servo13. v14 (servo_version v14): _servo14 (kf: the compiled prompt side; corr_ko: the
        'corr' knockout)."""
        if self.servo13_on:
            return self._servo13(res, zero=zero, log_now=log_now)
        if self.servo14_on:
            sv = self._servo14(res, kf, zero=zero, corr_ko=corr_ko, log_now=log_now)
            if self.where_on:                     # v15: the where features from _servo14's geometry
                sv['where'] = self._where_features(sv)
            return sv
        vA = res['views'][0]
        B = int(res['Z'].shape[0])
        dev = res['Z'].device
        e, e_valid = res['ee'] if res.get('ee') is not None else (None, None)
        if vA is not None and vA.get('sel_w') is not None:
            sel_w, kappa, m = vA['sel_w'], vA['kappa'], vA['m']
        else:                                     # no agentview explicit candidate: every kind invalid
            sel_w = torch.zeros(B, 4, 0, device=dev)
            kappa, m = torch.zeros(B, 0, device=dev), torch.zeros(B, 0, 2, device=dev)
        phi = servo_features(sel_w, kappa, m, e, e_valid, p_t)
        s = self.ksp11_slow.servo(phi)
        if zero:
            s = torch.zeros_like(s)
        self._servo_phi, self._servo_shift = phi, s
        if log_now and self.training:
            with torch.no_grad():
                W = self.ksp11_slow.servo.W
                self._servo_diag = dict(servo_W_norm=float(torch.sqrt(W.weight.float().pow(2).sum()
                                                                      + W.bias.float().pow(2).sum())),
                                        servo_shift_rms=float(s.detach().float().pow(2).mean().sqrt()),
                                        servo_phi_valid_frac=float(phi[:, 4:4 * 5:5].detach().mean()))
        return dict(phi=phi, shift=s)

    def _servo13(self, res: dict, *, zero: bool, log_now: bool) -> dict:
        """v13 Part D (brief M7): the phase (closed = RAW gripper width < servo_grip_thr, _grip_closed) picks the active key
        state among the agentview's next-selection candidates (SlowPathway: chosen_next; matcher.servo_active: open ->
        the next grasp else transit_start, closed -> the next release else transit_end), phi (B, 6) =
        matcher.servo_features_v13(active, kappa, m_soft, e, closed), s = ServoHead13(phi) (ksp11_slow.servo13; the
        'servo' knockout zeroes the applied shift) -> stashed for KSP11Policy's U-Net hook (unchanged). With the
        target handed over by KSP11Policy.compute_loss: L_servo = mean_b |s_b - target_b|^2 (every action dim, the
        UN-knocked-out head output) -> _servo_out (+ l_servo_zero = mean_b |target_b|^2, servo_gain = mean over the rows
        with valid phi of |s_b| / |target_b|). Train diagnostics on log steps: servo13_W_norm (|[fc2.W, fc2.b]|_F, zero
        at init), servo_shift_rms, servo_phi_valid_frac, servo_closed_frac, servo_closed_cmd_agree (closed vs the raw
        gripper command of the action block's first step > 0: LIBERO +1 = close; a check of servo_grip_thr). -> dict(phi,
        shift, active (B,) index into the agentview explicit candidates (-1 none), closed (B,), cand (C_e,) their prompt
        candidate indices).                                                                            # FABLE-REVIEW"""
        vA = res['views'][0]
        B = int(res['Z'].shape[0])
        dev = res['Z'].device
        e, e_valid = res['ee'] if res.get('ee') is not None else (None, None)
        closed = self._grip_closed(B, dev)
        if vA is not None and vA.get('chosen_next') is not None:
            chosen, kappa, m = vA['chosen_next'], vA['kappa'], vA['m']
            cand = np.asarray(vA['cand'], np.int64).reshape(-1)
        else:                                     # no agentview explicit candidate: every row invalid
            chosen = torch.full((B, len(KF.EXPLICIT_KINDS)), -1, dtype=torch.long, device=dev)
            kappa, m = torch.zeros(B, 0, device=dev), torch.zeros(B, 0, 2, device=dev)
            cand = np.zeros(0, np.int64)
        active = servo_active(chosen, closed)
        phi = servo_features_v13(active, kappa, m, e, e_valid, closed)
        s_head = self.ksp11_slow.servo13(phi)
        s = torch.zeros_like(s_head) if zero else s_head
        self._servo_phi, self._servo_shift = phi, s
        tgt = self._servo_target
        if tgt is not None:                       # KSP11Policy.compute_loss (training and eval-mode validation losses)
            t = torch.as_tensor(tgt, device=dev).float()
            if tuple(t.shape) != tuple(s_head.shape):
                raise ValueError(f'ksp11 servo v13: target {tuple(t.shape)} for a shift of {tuple(s_head.shape)}')
            with torch.autocast(device_type=dev.type, enabled=False):
                l_servo = (s_head.float() - t).pow(2).sum(-1).mean()
            with torch.no_grad():
                tn = t.norm(dim=-1)
                ok = (phi[:, 4] > 0) & (tn > 0)
                gain = float((s_head.detach().float().norm(dim=-1)[ok] / tn[ok]).mean()) if bool(ok.any()) else None
                # the best constant prediction (= what fc2.bias alone reaches): only l_servo below it says phi is used
                l_const = float((t - t.mean(0, keepdim=True)).pow(2).sum(-1).mean())               # FABLE-REVIEW
                self._servo_out = dict(l_servo=l_servo, l_servo_zero=float(t.pow(2).sum(-1).mean()),
                                       l_servo_const=l_const, servo_gain=gain)
        if log_now and self.training:
            with torch.no_grad():
                fc2 = self.ksp11_slow.servo13.fc2
                d = dict(servo13_W_norm=float(torch.sqrt(fc2.weight.float().pow(2).sum() + fc2.bias.float().pow(2).sum())),
                         servo_shift_rms=float(s.detach().float().pow(2).mean().sqrt()),
                         servo_phi_valid_frac=float(phi[:, 4].mean()),
                         servo_closed_frac=float(closed.float().mean()) if B else 0.0)
                cmd = self._grip_cmd
                if cmd is not None and len(np.asarray(cmd).reshape(-1)) == B and B:
                    c = np.asarray(cmd, np.float64).reshape(-1) > 0
                    d['servo_closed_cmd_agree'] = float(np.mean(c == closed.cpu().numpy()))
                self._servo_diag = d
        return dict(phi=phi, shift=s, active=active, closed=closed, cand=cand)

    def _servo14(self, res: dict, kf: dict, *, zero: bool, corr_ko: bool, log_now: bool) -> dict:
        """v14 (brief M10, the metric servo). The active key state a = v13's (the RAW gripper phase over the agentview's
        next-selection candidates: matcher.servo_active). Its target point: m_soft[b, a] -> matcher.corr_to_px (the exact
        inverse of spatial.ee_coords: corr_camera's frame) -> matcher.backproject_plane onto Z = z_c, z_c = the prompt
        demo's own end-effector height at a's prompt chunk (kf['prompt_ee'], the RAW prompt obs ee_pos); the 'corr'
        knockout takes kf['prompt_ee'] at that chunk (3-D) instead. brief M11: both read the per-candidate point
        kf['cand_pt'][a] (servo_z_at chunk: exactly that chunk's prompt ee_pos; event: a native candidate's own event-step
        end effector, _cand_points). d = target - the RAW proprioceptive ee_pos of the row
        (_ee_raw, the same source as _ee_point's camera branch; required - never the label rows); valid = an active
        candidate, a valid back-projection (finite, non-singular, in front of the camera) and |target - ee| <= 1.5 m.
        phi = matcher.servo_features_v14, the head's outputs g = ksp11_slow.servo14(phi), u_rot = R(theta) u, s =
        matcher.servo_shift_v14(g, u_rot, _act_scale, valid) (the servo dims only; the 'servo' knockout zeroes the applied
        shift). The graph runs m_soft -> target -> u / dist -> s (not detached, as v13); ee_pos and z_c are data. With the
        target handed over (KSP11Policy.compute_loss): L_servo = the mean over the valid rows of |s - target|^2 on the
        servo dims (the un-knocked-out head; 0 in the graph without a valid row) -> _servo_out (+ l_servo_zero /
        l_servo_const on the same rows and dims, None without one). Train diagnostics on log steps (_servo14_diag).
        brief M12 servo_point: the back-projected point is the configured rule's (_servo14_points: soft = m_soft[b, a]
        itself, the other rules matcher.corr_point of vA['q']); the back-projection, the 1.5 m rule and the validity are
        _servo14_dir (shared with the diagnostics), bit for bit the M11 ops.
        -> dict(phi, shift, active, closed, cand, target (B, 3), u (B, 2) after R(theta), dist, dz, g (B, n_out), valid,
        kappa, z_event (B,) the active candidate's point is the event-step one, pt_mass (B,) the configured rule's window
        mass of the active candidate (soft: 1)).                                                         # FABLE-REVIEW
        brief M13 (v15): the geometry (the active key state, P_a, X, valid, kappa, closed, ee) is _servo14_geometry, the
        head part runs only under servo_shift on. servo_shift off: no head (g None), s = an all-zero (B, A) float32
        tensor every call (the pre-hook then returns x_t bit for bit), no L_servo (_servo_out stays None), the train diag
        reduced to the head-free keys (_servo14_diag with head None). servo_dir delta: servo_features_v14(origin=P_a) -
        u = the relocation (X - P_a)_xy's unit, phi (6) + min(|X - P_a|_xy, 0.6), the shift on valid_shift (the rows
        with a relocation >= SERVO15_DELTA_EPS); L_servo and its keys as goal's (diagnostics only: train servo_weight 0).
        The dict also carries X (B, 3) float64 (the target with its graph), P_a (B, 3) float64 (NaN without an active
        key state) and ee_raw (B, 3) float64 (the RAW proprioceptive ee the servo used) for the where features.
        brief M15: the same X / P_a / valid are the v17 anchor (_ee_frame); servo_point p2p's invalid rows (no query
        patch, window mass < p2p_min_mass) come out invalid through a NaN point (_servo14_p2p)."""
        geo = self._servo14_geometry(res, kf, corr_ko=corr_ko)
        B, dev = geo['B'], geo['dev']
        X, ee, P_a, valid, closed, kap_a = geo['X'], geo['ee'], geo['P_a'], geo['valid'], geo['closed'], geo['kap_a']
        A = int(self.action_dim)
        head = self.ksp11_slow.servo14 if self.servo_shift_on else None
        # brief M13 servo_dir delta: the direction source is the key state's relocation (X - P_a); goal = v14's call
        feat = servo_features_v14(X, ee, kap_a, valid, closed,
                                  origin=P_a if (head is not None and self.servo_dir == 'delta') else None)
        if head is not None:
            g = head(feat['phi'])
            u_rot = head.rotate(feat['u'])
            s_head = servo_shift_v14(g, u_rot, self._act_scale, feat.get('valid_shift', feat['valid']), self.servo_dims,
                                     A)
            s = torch.zeros_like(s_head) if zero else s_head
        else:                                     # brief M13 servo_shift off: no head, never a shift
            g = s_head = None
            u_rot = feat['u']
            s = torch.zeros(B, A, dtype=torch.float32, device=dev)
        self._servo_phi, self._servo_shift = feat['phi'], s
        dims = list(KF.SERVO_DIMS[self.servo_dims])
        vm = feat['valid']
        t = None
        tgt = self._servo_target
        if tgt is not None:                       # KSP11Policy.compute_loss (training and eval-mode validation losses)
            t = torch.as_tensor(tgt, device=dev).float()
            if tuple(t.shape) != tuple(s.shape):
                raise ValueError(f'ksp11 servo v14: target {tuple(t.shape)} for a shift of {tuple(s.shape)}')
            if head is not None:                  # servo_shift off: nothing to regress (the target feeds the diag only)
                with torch.autocast(device_type=dev.type, enabled=False):
                    w = vm.float()
                    err = (s_head[:, dims].float() - t[:, dims]).pow(2).sum(-1)
                    l_servo = (err * w).sum() / w.sum().clamp_min(1.0)   # the valid rows' mean; 0 (in the graph) without
                with torch.no_grad():
                    td = t[:, dims][vm]
                    n_v = int(td.shape[0])
                    l0 = float(td.pow(2).sum(-1).mean()) if n_v else None
                    lc = float((td - td.mean(0, keepdim=True)).pow(2).sum(-1).mean()) if n_v else None
                self._servo_out = dict(l_servo=l_servo, l_servo_zero=l0, l_servo_const=lc)
        if log_now and self.training:
            pt = geo['pt']
            if pt is not None:
                pt.update(P_a=P_a, ee=ee)
            self._servo_diag = self._servo14_diag(head, s, s_head, t, g, feat, kap_a, closed, dims, geo['zev_a'], pt=pt)
        return dict(phi=feat['phi'], shift=s, active=geo['active'], closed=closed, cand=geo['cand'], target=X.float(),
                    u=u_rot, dist=feat['dist'], dz=feat['dz'], g=g, valid=vm, kappa=kap_a, z_event=geo['zev_a'],
                    pt_mass=geo['pt_mass'], X=X, P_a=P_a, ee_raw=ee)

    def _servo14_geometry(self, res: dict, kf: dict, *, corr_ko: bool) -> dict:
        """brief M13: the head-free part of _servo14 (M12's lines, unchanged): the RAW gripper phase, the active key state a
        among the agentview's next-selection candidates (matcher.servo_active), the RAW ee, P_a = cand_pt[a] (NaN without
        an active candidate), the configured point rule's point back-projected (_servo14_dir; the 'corr' knockout: X :=
        P_a), valid = an active candidate with a valid target, kappa_a, the event-height flag, the window mass and the
        point-rule diagnostics' inputs (pt; None without an agentview explicit candidate). -> dict(B, dev, active,
        closed, cand, ee, P_a, X, valid, kap_a, zev_a, pt_mass, pt)."""
        vA = res['views'][0]
        B = int(res['Z'].shape[0])
        dev = res['Z'].device
        closed = self._grip_closed(B, dev)
        if vA is not None and vA.get('chosen_next') is not None:
            chosen, kappa, m = vA['chosen_next'], vA['kappa'], vA['m']
            cand = np.asarray(vA['cand'], np.int64).reshape(-1)
        else:                                     # no agentview explicit candidate: every row invalid
            chosen = torch.full((B, len(KF.EXPLICIT_KINDS)), -1, dtype=torch.long, device=dev)
            kappa, m = torch.zeros(B, 0, device=dev), torch.zeros(B, 0, 2, device=dev)
            cand = np.zeros(0, np.int64)
        active = servo_active(chosen, closed)
        raw = self._ee_raw
        if raw is None:
            raise ValueError(f'ksp11 servo_version v14: no RAW end-effector position for this call (KSP11Policy.'
                             f'compute_loss / predict_action hand the raw {EE_KEY} over; a direct encoder call needs '
                             'encoder.set_ee_pos(raw ee_pos)) - the label rows are never used for the servo')
        raw = np.asarray(raw, np.float64).reshape(-1, 3)
        if raw.shape[0] != B:
            raise ValueError(f'ksp11 servo_version v14: {raw.shape[0]} end-effector positions for {B} current rows')
        ee = torch.as_tensor(raw, dtype=torch.float64, device=dev)
        cpt = None if kf is None else kf.get('cand_pt')
        if cpt is None or kf.get('prompt_ee') is None:
            raise ValueError('ksp11 servo_version v14: the compiled prompt side has no prompt_ee / cand_pt (the prompt '
                             'ee_pos and the per-candidate servo points)')
        nan = float('nan')
        rows = torch.arange(B, device=dev)
        a0 = active.clamp_min(0)
        pt = None                                 # brief M12: the point rule's inputs for the diagnostics
        if len(cand):
            # (C_e, 3): servo_z_at chunk = the prompt ee_pos of each candidate's chunk (M10's pe[chunk] bit for bit);
            # event = a native candidate's own event-step end effector (brief M11, _cand_points)
            cpt_e = np.asarray(cpt, np.float64)[cand]
            pts = torch.as_tensor(cpt_e, device=dev)
            zev = torch.as_tensor(np.asarray(kf['cand_zev'], bool).reshape(-1)[cand], device=dev)
            # brief M12: the configured rule's point of every candidate (soft: vA['m'] itself, M11 bit for bit)
            prior = self._servo14_prior(cpt_e, dev) if self.servo_point == 'prior5' else None
            cp = self._servo14_points(vA, self.servo_point, prior)
            P_a, m_a, kap_a = pts[a0], cp['point'][rows, a0], kappa[rows, a0]
            pt_mass = cp['mass'][rows, a0]
            zev_a = zev[a0] & (active >= 0)
            pt = dict(vA=vA, kf=kf, cpt=cpt_e, prior=prior, rows=rows, a0=a0, active=active, mass=pt_mass)
        else:
            P_a = torch.full((B, 3), nan, dtype=torch.float64, device=dev)
            m_a, kap_a = m.new_zeros(B, 2), kappa.new_zeros(B)
            pt_mass = kappa.new_zeros(B)
            zev_a = torch.zeros(B, dtype=torch.bool, device=dev)
        P_a = torch.where((active >= 0)[:, None], P_a, torch.full_like(P_a, nan))
        if corr_ko:                               # the 'corr' knockout: WHERE as the prompt knows it (3-D)
            ok = torch.isfinite(P_a).all(-1)
            X = torch.where(ok[:, None], P_a, torch.zeros_like(P_a))
            ok = ok & self._servo14_near(X, ee)
        else:
            geo = self._servo14_dir(m_a, P_a, ee)  # the back-projection + the 1.5 m rule (shared with the diag)
            X, ok = geo['X'], geo['ok']
        valid = (active >= 0) & ok
        return dict(B=B, dev=dev, active=active, closed=closed, cand=cand, ee=ee, P_a=P_a, X=X, valid=valid, kap_a=kap_a,
                    zev_a=zev_a, pt_mass=pt_mass, pt=pt)

    # ------------------------------------------------------------------------------------------- v14 servo_point (M12)
    @staticmethod
    def _servo14_near(X: torch.Tensor, ee: torch.Tensor) -> torch.Tensor:
        """v14 (no gradient): the end effector is finite and the target X within SERVO14_MAX_DIST (3-D) of it."""
        with torch.no_grad():
            e_ok = torch.isfinite(ee).all(-1)
            near = (X - torch.where(e_ok[:, None], ee, torch.zeros_like(ee))).norm(dim=-1) <= KF.SERVO14_MAX_DIST
        return e_ok & near

    def _servo14_dir(self, points: torch.Tensor, P_a: torch.Tensor, ee: torch.Tensor) -> Dict[str, torch.Tensor]:
        """brief M12: a point (B, 2) in the agentview corr coordinates -> its servo direction exactly as _servo14 builds
        it: matcher.corr_to_px (the corr_camera frame) -> matcher.backproject_plane onto Z = P_a[:, 2] (the active
        candidate's plane height; NaN = no active candidate -> invalid) with the 1.5 m rule (ref = ee and _servo14_near)
        -> u / dist of matcher.servo_features_v14 (u BEFORE R(theta)) -> dict(u (B, 2), dist (B,), ok (B,) bool, X (B, 3)
        float64; invalid rows u = 0, X = 0). The graph to `points` is kept (_servo14 under learned_aux)."""
        side, off = self.corr_crop_box
        px = corr_to_px(points, side=side, off=off, src=self.corr_camera_size, model=self.corr_model_px)
        X, ok = backproject_plane(px, P_a[:, 2], self.corr_camera_P, ref=ee)
        ok = ok & self._servo14_near(X, ee)
        f = servo_features_v14(X, ee, X.new_zeros(int(X.shape[0])), ok)
        return dict(u=f['u'], dist=f['dist'], ok=f['valid'], X=X)

    def _servo14_prior(self, pts: np.ndarray, device) -> torch.Tensor:
        """brief M12 prior5: the FORWARD projection of each candidate's servo point (cand_pt rows (C_e, 3): the prompt's
        own key-state point; P_a = the active row) into the current agentview corr frame - spatial.project_ee with
        corr_camera, then spatial.ee_coords with the crop box / model px that corr_to_px inverts (the frame of m) ->
        (C_e, 2) float64; NaN (no prior -> local5 for that row) for a non-finite point or one behind the camera."""
        cam = SP.project_ee(np.asarray(pts, np.float64).reshape(-1, 3), self.corr_camera_P)
        xn, _ = SP.ee_coords(cam, self.corr_input, src=self.corr_camera_size, crop_size=self.corr_crop,
                             model=self.corr_model_px)
        return torch.as_tensor(np.asarray(xn, np.float64), dtype=torch.float64, device=device)

    def _servo14_points(self, vA: dict, rule: str, prior=None, *, exact_soft: bool = True) -> Dict[str, torch.Tensor]:
        """brief M12: the point rule `rule` on the agentview correspondence vA['q'] (B, C_e, N) -> matcher.corr_point dict
        (point (B, C_e, 2), mass (B, C_e), ...) on the corr grid's own centres buffer (the one corr_stats used). soft
        with exact_soft (the training path) = vA['m'] itself (corr_stats' m_soft, the identical tensor: the servo's
        gradient reaches the correspondence exactly as in M11) and mass 1; exact_soft False recomputes it
        (corr_point soft: the same ops, the same values - the diagnostics).                            # FABLE-REVIEW"""
        if rule == 'soft' and exact_soft:
            return dict(point=vA['m'], mass=torch.ones_like(vA['kappa']))
        q = vA['q']
        G = int(round(math.sqrt(int(q.shape[-1]))))
        if rule == 'p2p':                         # brief M15: ONE prompt patch per candidate (_servo14_p2p)
            return self._servo14_p2p(vA, G)
        return corr_point(q, self.ksp11_slow.corr.centres(G), G, rule, prior=prior, prior_r=KF.SERVO_PRIOR_R)

    def _p2p_inputs(self, vA: dict) -> dict:
        """brief M15 servo_point p2p: the query patch of every agentview explicit candidate of the running read =
        keyframes.p2p_query_idx_np(cand_pt[c], corr_camera, the eval crop box, corr_camera's image size, BPP's image side,
        G) - the patch of the PROMPT key frame (the robot-free world view under corr_key_view world: the same constant
        camera) under the projection of the candidate's own point (servo_z_at event: a native candidate's event-step end
        effector, i.e. the grasp / place point) - and that view's key unit tokens Kn (the correspondence's keys). Cached
        per read (the configured rule and the diagnostics share it). -> dict(idx (C_e,) long, ok (C_e,) bool, Kn)."""
        kf = self._p2p_kf
        if kf is None:
            raise RuntimeError('ksp11 servo_point p2p: no compiled prompt side for this read (read() sets it around _servo)')
        c = self._p2p_cache
        if c is not None and c['vA'] is vA:
            return c['out']
        cv = ((kf.get('corr') or {}).get('views') or [None, None])[0]
        if cv is None or cv.get('keys') is None:
            raise RuntimeError('ksp11 servo_point p2p: the prompt side has no agentview explicit key frames')
        cand = np.asarray(vA['cand'], np.int64).reshape(-1)
        if not np.array_equal(cand, np.asarray(cv['cand'], np.int64).reshape(-1)):
            raise RuntimeError('ksp11 servo_point p2p: the current view and the key view list different candidates')
        G = int(cv['keys']['grid'])
        side, off = self.corr_crop_box
        idx = KF.p2p_query_idx_np(np.asarray(kf['cand_pt'], np.float64)[cand], self.corr_camera_P, side, off,
                                  self.corr_camera_size, self.corr_model_px, G)
        dev = vA['q'].device
        out = dict(idx=torch.as_tensor(idx, dtype=torch.long, device=dev),
                   ok=torch.as_tensor(idx >= 0, dtype=torch.bool, device=dev), Kn=cv['keys']['Kn'])
        self._p2p_cache = dict(vA=vA, out=out)
        return out

    def _servo14_p2p(self, vA: dict, G: int) -> Dict[str, torch.Tensor]:
        """brief M15 servo_point p2p: q' = matcher.p2p_q(the current unit tokens vA['Qn'], the key unit tokens, the query
        patches, the matcher's corr_tau) - the softmax over the current patches of ONE prompt patch's similarity (the same
        features the dual softmax reads: the learned_aux adapter's or the frozen ones; no footprint omega; one-sided) ->
        matcher.corr_point(q', ..., 'p2p') (= local5: the 5 x 5 window around its argmax, mass = the window mass) ->
        dict(point, mass, idx, prior_ok, valid (B, C_e) = a query patch inside the grid and mass >= p2p_min_mass); the
        point is NaN on the invalid rows, so _servo14_dir's back-projection marks them invalid (X = 0, ok False) wherever
        the point is used - the geometry, the per-rule diagnostics and the oracle errors alike - with a zero gradient."""
        inp = self._p2p_inputs(vA)
        if vA.get('Qn') is None:
            raise RuntimeError('ksp11 servo_point p2p: the correspondence did not return the current unit tokens (Qn)')
        qp = p2p_q(vA['Qn'], inp['Kn'], inp['idx'], float(self.ksp11_slow.corr.tau))
        out = corr_point(qp, self.ksp11_slow.corr.centres(G), G, 'p2p')
        valid = inp['ok'][None, :] & (out['mass'] >= float(self.p2p_min_mass))
        out['point'] = torch.where(valid[..., None], out['point'], torch.full_like(out['point'], float('nan')))
        out.update(valid=valid, q=qp)
        return out

    def _servo14_diag(self, head, s, s_head, t, g, feat, kap_a, closed, dims, zev_a=None,
                      pt: Optional[dict] = None) -> Dict[str, Optional[float]]:
        """v14 train-log diagnostics (log steps, no gradient; None where a statistic has no row): servo14_W_norm
        (|[fc2.W, fc2.b]|_F, 0 at init), servo_theta_deg, servo_shift_rms (the applied shift on the servo dims),
        servo_valid_frac, servo_closed_frac, servo_closed_cmd_agree (as v13), servo_dist_mean (valid rows), servo_frac_far
        (the valid rows with dist > SERVO14_FAR = 0.10 m), servo_kappa_mean (the active candidate's kappa on the valid
        rows: the correspondence-miss risk), and with the target: servo_cos_far / servo_cos_near = the mean cosine between
        the head's s_xy and the target's xy (normalised units) on the far / near (dist < 0.05 m) valid rows (0 where
        either is the zero vector: NaN-safe), servo_ratio_far = the mean |s_xy| / |t_xy| on the far rows (|t_xy| > 1e-6);
        servo_g_far / servo_g_near = the mean gain g on those rows; brief M11 servo_zc_event_frac = the valid rows whose
        active candidate's plane height is the event-step one (0 under servo_z_at chunk; under event = the valid rows
        with a native active candidate); brief M12 the point-rule keys (_servo14_point_diag; pt = _servo14's inputs, None
        without an agentview explicit candidate). Every key above keeps its M11 definition and value.     # FABLE-REVIEW
        brief M13: head None (servo_shift off) -> only the head-free keys: servo_shift_rms (of the all-zero shift: 0),
        servo_valid_frac, servo_closed_frac, servo_closed_cmd_agree, servo_dist_mean, servo_frac_far, servo_kappa_mean,
        servo_zc_event_frac and the M12 point-rule / oracle keys (their cosines with g := 1 and R = I: the unit
        directions times the normaliser's scale - the sign / direction only); servo14_W_norm, servo_theta_deg,
        servo_cos_far / _near, servo_ratio_far, servo_g_far / _near absent (trace.V14_HEAD_LOG_KEYS). servo_dir delta:
        + servo_delta_zero_frac = the valid rows whose relocation |X - P_a|_xy < SERVO15_DELTA_EPS (no shift there);
        servo_cos_far is then the cosine of the relocation-aimed s with the chunk mean (and every rule's cosine uses its
        point's relocation, so the configured one still equals servo_cos_far).                         # FABLE-REVIEW"""
        with torch.no_grad():
            B = int(s.shape[0])
            vm = feat['valid']
            dist = feat['dist'].float()
            far, near = vm & (dist > KF.SERVO14_FAR), vm & (dist < KF.SERVO14_NEAR)

            def mean(x, mask):
                return float(x[mask].float().mean()) if bool(mask.any()) else None
            d: Dict[str, Optional[float]] = {}
            if head is not None:
                fc2 = head.fc2
                d.update(servo14_W_norm=float(torch.sqrt(fc2.weight.float().pow(2).sum() + fc2.bias.float().pow(2).sum())),
                         servo_theta_deg=float(torch.rad2deg(head.theta.detach().float())))
            d.update(servo_shift_rms=float(s.detach()[:, dims].float().pow(2).mean().sqrt()) if B else 0.0,
                     servo_valid_frac=float(vm.float().mean()) if B else 0.0,
                     servo_closed_frac=float(closed.float().mean()) if B else 0.0)
            cmd = self._grip_cmd
            if cmd is not None and len(np.asarray(cmd).reshape(-1)) == B and B:
                c = np.asarray(cmd, np.float64).reshape(-1) > 0
                d['servo_closed_cmd_agree'] = float(np.mean(c == closed.cpu().numpy()))
            n_v = int(vm.sum())
            d.update(servo_dist_mean=mean(dist, vm), servo_frac_far=float(far.sum()) / n_v if n_v else None,
                     servo_kappa_mean=mean(kap_a.detach(), vm))
            zv = torch.zeros_like(vm) if zev_a is None else zev_a.to(vm.device)
            d['servo_zc_event_frac'] = mean(zv.float(), vm)                # brief M11
            cosine = None
            if t is not None:
                txy = t[:, :2].float()

                def cosine(s_):                    # per row: cos(s_xy, t_xy), 0 where either is the zero vector
                    sxy_ = s_.detach()[:, :2].float()
                    nn_ = sxy_.norm(dim=-1) * txy.norm(dim=-1)
                    return torch.where(nn_ > 1e-12, (sxy_ * txy).sum(-1) / nn_.clamp_min(1e-12), torch.zeros_like(nn_))
                if s_head is not None:
                    sxy = s_head.detach()[:, :2].float()
                    cos = cosine(s_head)
                    tn = txy.norm(dim=-1)
                    rf = far & (tn > 1e-6)
                    d.update(servo_cos_far=mean(cos, far), servo_cos_near=mean(cos, near),
                             servo_ratio_far=mean(sxy.norm(dim=-1) / tn.clamp_min(1e-6), rf))
            if g is not None:
                g0 = g.detach()[:, 0].float()
                d.update(servo_g_far=mean(g0, far), servo_g_near=mean(g0, near))
            if feat.get('valid_shift') is not None:   # brief M13 servo_dir delta: the rows without a relocation
                d['servo_delta_zero_frac'] = mean((~feat['valid_shift']).float(), vm)
            d.update(self._servo14_point_diag(head, g, far, vm, cosine, pt, mean))
        return d

    def _servo14_point_diag(self, head, g, far, vm, cosine, pt: Optional[dict], mean) -> Dict[str, Optional[float]]:
        """brief M12 train-log diagnostics of the point rule (inside _servo14_diag's no_grad; log steps only - the cost is
        one matcher.corr_point per rule on the (B, C_e, N) correspondence plus the back-projections, i.e. a few argmaxes
        and masked sums: negligible next to the step). For EVERY rule r in keyframes.SERVO_POINT_RULES the active
        candidate's point (corr_point of vA['q']; soft recomputed: = vA['m']) is turned into a direction exactly as
        _servo14 does (_servo14_dir) and into the shift the head would apply with it, s_r = servo_shift_v14(g, R(theta)
        u_r, _act_scale, valid_r) (the head's own g and the normaliser's scale: the same cosine definition as
        servo_cos_far, so the configured rule's value IS servo_cos_far):
          servo_cos_far_<r>   (with the target) the mean over the FAR valid rows (servo_cos_far's mask: the configured
                              rule's valid rows with dist > 0.10 m) of cos(s_r,xy, t_xy); a row where rule r's point does
                              not back-project validly counts 0 (as a zero vector);
          servo_pt_mass_mean  the configured rule's window p-mass of the active candidate, mean over the valid rows (soft 1);
          servo_prior_frac    the valid rows whose prior5 disc (cand_pt[a] projected, radius SERVO_PRIOR_R) is non-empty;
        + _servo14_oracle with the training label rows. None where a statistic has no row; without an agentview
        explicit candidate (pt None) the same keys, all None.                                          # FABLE-REVIEW
        brief M13: without a head (servo_shift off) g := 1 and R = I (_servo14_gain_rot: the cosines then compare the unit
        directions times the normaliser's scale with t); under servo_dir delta every rule's direction is its point's
        relocation from P_a (_servo14_shift_dir), as the configured shift's."""
        rules = KF.SERVO_POINT_RULES
        d: Dict[str, Optional[float]] = {}
        if pt is None:
            if cosine is not None:
                d.update({f'servo_cos_far_{r}': None for r in rules})
            d.update(servo_pt_mass_mean=None, servo_prior_frac=None)
            if self.training and self._corr_rows is not None:
                d.update(servo_cos_far_oracle=None, servo_wrong_mode_frac=None, servo_oracle_rows=0,
                         **{f'servo_pt_err_{r}': None for r in rules})
            return d
        vA, rows, a0, P_a, ee = pt['vA'], pt['rows'], pt['a0'], pt['P_a'], pt['ee']
        dev = P_a.device
        prior = pt['prior'] if pt.get('prior') is not None else self._servo14_prior(pt['cpt'], dev)
        A = int(self.action_dim)
        g_, rot = self._servo14_gain_rot(head, g, int(P_a.shape[0]), dev)
        geo = {}
        for r in rules:
            cp = self._servo14_points(vA, r, prior, exact_soft=False)
            gr = self._servo14_dir(cp['point'].detach()[rows, a0], P_a, ee)
            gr['prior_ok'] = cp['prior_ok'][rows, a0]
            geo[r] = gr
            if cosine is not None:
                u_r, ok_r = self._servo14_shift_dir(gr, P_a, ee)
                s_r = servo_shift_v14(g_, rot(u_r), self._act_scale, ok_r, self.servo_dims, A)
                d[f'servo_cos_far_{r}'] = mean(cosine(s_r), far)
        d['servo_pt_mass_mean'] = mean(pt['mass'].detach(), vm)
        d['servo_prior_frac'] = mean(geo['prior5']['prior_ok'].float(), vm)
        if self.training and self._corr_rows is not None:
            d.update(self._servo14_oracle(pt, geo, head, g, far, cosine, mean))
        return d

    def _servo14_gain_rot(self, head, g, B: int, dev):
        """The gain and the rotation the point-rule / oracle diagnostics apply to a direction: the head's own (g detached,
        R(theta)) - brief M12 - or, brief M13 servo_shift off (no head), g := 1 ((B, n_out) ones) and R = I."""
        if head is not None:
            return g.detach(), head.rotate
        return (torch.ones(B, KF.SERVO14_N_OUT[self.servo_dims], device=dev), lambda u: u.float())

    def _servo14_shift_dir(self, gr: dict, P_a: torch.Tensor, ee: torch.Tensor):
        """The direction a diagnostic shift is aimed along and its rows, from a _servo14_dir dict gr (a rule's or the
        oracle's point): servo_dir goal = (gr['u'], gr['ok']) (brief M12); brief M13 delta = the relocation of that point
        from P_a (servo_features_v14(origin=P_a): its u and valid_shift), as _servo14 aims the configured shift."""
        if self.servo_dir != 'delta':
            return gr['u'], gr['ok']
        f = servo_features_v14(gr['X'], ee, gr['X'].new_zeros(int(gr['X'].shape[0])), gr['ok'], origin=P_a)
        return f['u'], f['valid_shift']

    def _oracle_point(self, kf: dict, active: torch.Tensor, B: int, dev):
        """brief M12's oracle point (the lines of _servo14_oracle, factored out for the v15 where diagnostics - brief M13;
        the same values): the active candidate a -> its object corr['obj'][a] -> that object's label pixel in the row's
        current agentview frame (rows['px'] / rows['vis'], or rows['px_dst'] / ['vis_dst'] for a destination candidate
        under corr_dst_target next_rest) -> the corr coordinates (spatial.ee_coords, src = LABEL_FRAME). -> (xo (B, 2)
        float64 tensor, 0 on the rows without a label; lab (B,) bool tensor: a known (0 <= obj < n_obj), visible and
        finite label)."""
        lab_rows = self._corr_rows
        px = np.asarray(lab_rows['px'], np.float64)
        vis = np.asarray(lab_rows['vis'], bool)
        if px.ndim != 3 or px.shape[0] != B or vis.shape != px.shape[:2]:
            raise ValueError(f"ksp11 servo v14 oracle: label rows {px.shape} / {vis.shape} for {B} current rows")
        corr = kf.get('corr') or {}
        obj = np.asarray(corr.get('obj', ()), np.int64).reshape(-1)
        act = active.detach().cpu().numpy().astype(np.int64)
        a0n = np.maximum(act, 0)
        n_obj = int(px.shape[1])
        o = np.full(B, -1, np.int64)
        if len(obj):
            o = np.where(act >= 0, obj[np.minimum(a0n, len(obj) - 1)], -1)
        use_dst = np.zeros(B, bool)
        if self.corr_dst_target == 'next_rest' and len(obj):
            dst = np.asarray(corr.get('dst', np.zeros(len(obj), bool)), bool).reshape(-1)
            use_dst = (act >= 0) & dst[np.minimum(a0n, len(dst) - 1)]
        bi, oi = np.arange(B), np.clip(o, 0, max(n_obj - 1, 0))
        known = (o >= 0) & (o < n_obj)
        lp = px[bi, oi] if n_obj else np.full((B, 2), np.nan)
        lv = vis[bi, oi] if n_obj else np.zeros(B, bool)
        if use_dst.any():
            pd, vd = np.asarray(lab_rows['px_dst'], np.float64), np.asarray(lab_rows['vis_dst'], bool)
            lp = np.where(use_dst[:, None], pd[bi, oi], lp)
            lv = np.where(use_dst, vd[bi, oi], lv)
        xn, _ = SP.ee_coords(lp, self.corr_input, src=SP.LABEL_FRAME, crop_size=self.corr_crop, model=self.corr_model_px)
        lab = known & lv & np.isfinite(xn).all(-1)
        lab_t = torch.as_tensor(lab, device=dev)
        xo = torch.as_tensor(np.where(lab[:, None], xn, 0.0), dtype=torch.float64, device=dev)
        return xo, lab_t

    def _servo14_oracle(self, pt: dict, geo: dict, head, g, far, cosine, mean) -> Dict[str, Optional[float]]:
        """brief M12 oracle diagnostics (training with the batch label rows _corr_rows only - eval-mode validation and
        label-free runs: no key; no_grad; the label pixel never reaches the forward). The active candidate a -> its
        object corr['obj'][a] -> that object's label pixel in the row's current agentview frame, exactly the pixel the
        auxiliary correspondence loss supervises a with (_corr_aux): rows['px'] / rows['vis'] (B, n_obj, 2) / (B, n_obj),
        float pixels in the UPRIGHT 256 label frame (spatial.LABEL_FRAME; continuous edge coordinates, u = column, v = row,
        origin top-left; NaN = missing) - for a destination candidate (corr['dst']: release / transit_end) under
        corr_dst_target next_rest rows['px_dst'] / ['vis_dst'] (the object's next-rest pixel). The pixel -> the corr
        coordinates by spatial.ee_coords(src = LABEL_FRAME, the encoder's crop / model px: the frame of m) = the oracle
        point x_o (_oracle_point), back-projected by _servo14_dir like every rule's point. Oracle rows = the far valid rows
        (servo_cos_far's mask) with an active candidate whose object is known (0 <= obj < n_obj), visible and finite (the
        other rows are excluded from these statistics only):
          servo_cos_far_oracle   (with the target) the mean cosine of s_o = servo_shift_v14(g, R(theta) u_o, ...) with t_xy;
          servo_pt_err_<r>       the MEDIAN over the oracle rows (both back-projections valid) of |X_r - X_o| (m; both on
                                 the plane Z = z_c of the active candidate, so it is the horizontal error);
          servo_wrong_mode_frac  the oracle rows whose argmax patch centre (m_hard of a) is farther than
                                 SERVO_WRONG_MODE_PATCHES = 2 patch spans (2 / G in the corr coordinates) from x_o;
          servo_oracle_rows      their count.                                                         # FABLE-REVIEW
        brief M13: s_o with _servo14_gain_rot / _servo14_shift_dir (no head: g := 1, R = I; delta: x_o's relocation)."""
        rules = KF.SERVO_POINT_RULES
        vA, kf, rows, a0, P_a, ee = pt['vA'], pt['kf'], pt['rows'], pt['a0'], pt['P_a'], pt['ee']
        dev = P_a.device
        B = int(P_a.shape[0])
        xo, lab_t = self._oracle_point(kf, pt['active'], B, dev)
        orc = far & lab_t
        go = self._servo14_dir(xo, P_a, ee)
        d: Dict[str, Optional[float]] = dict(servo_oracle_rows=int(orc.sum()))
        if cosine is not None:
            g_, rot = self._servo14_gain_rot(head, g, B, dev)
            u_o, ok_o = self._servo14_shift_dir(go, P_a, ee)
            s_o = servo_shift_v14(g_, rot(u_o), self._act_scale, ok_o & lab_t, self.servo_dims, int(self.action_dim))
            d['servo_cos_far_oracle'] = mean(cosine(s_o), orc)
        for r in rules:
            okp = orc & geo[r]['ok'] & go['ok']
            err = (geo[r]['X'] - go['X']).norm(dim=-1)[okp]
            d[f'servo_pt_err_{r}'] = float(np.median(err.cpu().numpy())) if int(err.numel()) else None
        G = int(round(math.sqrt(int(vA['q'].shape[-1]))))
        dd = (vA['m_hard'].detach()[rows, a0].double() - xo).norm(dim=-1)
        d['servo_wrong_mode_frac'] = mean((dd > KF.SERVO_WRONG_MODE_PATCHES / G).float(), orc)
        return d

    # ------------------------------------------------------------------------------------------- v15 where_cond (M13)
    def _where_features(self, sv: dict) -> dict:
        """brief M13 where_cond on: f (B, WHERE_DIM) = matcher.where_features_v15(X, P_a, ee_raw, kappa_a, valid, closed)
        of _servo14's geometry. X keeps its graph (the back-projection of the correspondence point): L_diff reaches the
        correspondence through ksp11_slow.where - not detached, as it reached it through the v14 shift; kappa_a neither
        (as in the v14 phi); P_a / ee are data. Under the 'corr' knockout X = P_a: the relocation entries are 0, d = P_a -
        ee - nothing extra. + for the trace / diagnostics (no gradient): delta (B, 2) float64 = (X - P_a)_xy (m) on f's
        valid rows, 0 elsewhere, and valid (B,) = f's valid flag (an active key state with a valid target).
                                                                                                       # FABLE-REVIEW"""
        f = where_features_v15(sv['X'], sv['P_a'], sv['ee_raw'], sv['kappa'], sv['valid'], sv['closed'])
        with torch.no_grad():
            v = f[:, KF.WHERE_DIM - 2] > 0.5
            X, Pa = sv['X'].detach().to(torch.float64), sv['P_a'].detach().to(torch.float64)
            z = torch.zeros_like(X)
            dl = (torch.where(v[:, None], X, z) - torch.where(v[:, None], Pa, z))[:, :2]
        return dict(f=f, delta=dl, valid=v)

    def _where_inject(self, out: torch.Tensor, sv: Optional[dict], kf: dict, *, knocked: bool, log_now: bool):
        """brief M13 where_cond on: the U-Net global cond out (B, cond width) + ksp11_slow.where(f).to(out.dtype) on EVERY
        row (f carries the valid flag; an invalid row adds W f_invalid + b, still in the graph: DDP); the 'where'
        knockout skips the addition (out returned as is). The projection's out_features must be out's width (a
        RuntimeError otherwise: it was built from cond_layout() at construction). Train diag on log steps."""
        w = self.ksp11_slow.where
        if int(out.shape[1]) != int(w.out_features):
            raise RuntimeError(f'ksp11 where_cond: the U-Net global cond has {int(out.shape[1])} columns, the where '
                               f'projection {int(w.out_features)} (cond_layout {self.cond_layout()})')
        wv = None if sv is None else sv.get('where')
        if wv is None:
            raise RuntimeError('ksp11 where_cond on: no where features in this read (the v14 servo did not run)')
        inj = None if knocked else w(wv['f']).to(out.dtype)
        new = out if inj is None else out + inj
        if log_now and self.training:
            self._where_diag = self._where_diag_from(out, inj, sv, kf)
        return new

    def _where_diag_from(self, out: torch.Tensor, inj: Optional[torch.Tensor], sv: dict, kf: dict
                         ) -> Dict[str, Optional[float]]:
        """brief M13 train-log diagnostics of where_cond on (log steps, no_grad, NaN-safe; None where a statistic has no
        row; trace.V15_LOG_KEYS / V15_ORACLE_LOG_KEYS):
          where_W_norm          |W|_F of ksp11_slow.where's weight (0 at init; a bias-only move shows in where_inj_rms);
          where_inj_rms         the rms over rows and dims of the injected vector where(f) (0 at init / under 'where');
          where_cond_rms        the rms of the cond BEFORE the injection (where_inj_rms / where_cond_rms: how far it moved);
          where_valid_frac      the rows with a valid where feature (f's valid flag);
          where_delta_mean      the mean |X - P_a|_xy (m) over those rows (the relocation the cond is shown);
          where_delta_big_frac  their fraction with |X - P_a|_xy > WHERE_BIG (0.03 m);
        + only with the training label rows (_corr_rows, the M12 oracle machinery: _oracle_point):
          where_delta_err       the MEDIAN over the valid labelled rows (the oracle back-projection valid too) of
                                |delta_xy - delta_oracle_xy| (m), delta_oracle = X_oracle - P_a with X_oracle the label
                                pixel's back-projection exactly as _servo14_oracle computes it (= |X - X_oracle|_xy: both on
                                the plane z_c - the horizontal error of the relocation; not restricted to far rows);
          where_oracle_rows     the valid rows with a known, visible, finite label (int).                # FABLE-REVIEW"""
        with torch.no_grad():
            wv = sv['where']
            v, dl = wv['valid'], wv['delta']
            dn = dl.norm(dim=-1)
            B = int(out.shape[0])

            def mean(x, mask):
                return float(x[mask].float().mean()) if bool(mask.any()) else None
            W = self.ksp11_slow.where.weight
            d: Dict[str, Optional[float]] = dict(
                where_W_norm=float(W.detach().float().pow(2).sum().sqrt()),
                where_inj_rms=(float(inj.detach().float().pow(2).mean().sqrt()) if inj is not None and inj.numel()
                               else 0.0),
                where_cond_rms=float(out.detach().float().pow(2).mean().sqrt()) if out.numel() else 0.0,
                where_valid_frac=float(v.float().mean()) if B else 0.0,
                where_delta_mean=mean(dn, v), where_delta_big_frac=mean((dn > KF.WHERE_BIG).float(), v))
            if self.training and self._corr_rows is not None:
                P_a, ee = sv['P_a'].detach(), sv['ee_raw']
                xo, lab_t = self._oracle_point(kf, sv['active'], B, dl.device)
                go = self._servo14_dir(xo, P_a, ee)
                orc = v & lab_t
                err = (dl - (go['X'] - P_a)[:, :2]).norm(dim=-1)[orc & go['ok']]
                d.update(where_delta_err=float(np.median(err.cpu().numpy())) if int(err.numel()) else None,
                         where_oracle_rows=int(orc.sum()))
        return d

    # ------------------------------------------------------------------------------------------- v17 ee_frame (M15)
    def _ee_scale_vec(self, device) -> torch.Tensor:
        """The ee_pos normaliser's per-dim linear coefficient (3,) float64 of this call (KSP11Policy._ee_obs_scale, set
        per call); None (a direct encoder call, an unfitted normaliser) -> ones, warned once."""
        s = self._ee_scale
        if s is None:
            _warn_once(self, 'ee_scale_none', f'ksp11 ee_frame anchor: no {EE_KEY} normaliser scale for this call '
                                              '(KSP11Policy hands it over): the shift is taken as already normalised '
                                              '(scale 1)')
            return torch.ones(3, dtype=torch.float64, device=device)
        s = torch.as_tensor(s, device=device).to(torch.float64).reshape(-1)
        if int(s.numel()) != 3:
            raise ValueError(f'ksp11 ee_frame anchor: an {EE_KEY} scale of {int(s.numel())} dims (expected 3)')
        return s

    def _ee_frame(self, st: dict, receding: dict) -> dict:
        """v17 ee_frame anchor (brief M15; numpy twin keyframes.ee_frame_edit_np): from the v14 geometry of this read
        (_servo14's X (B, 3) float64 on the plane z = P_a,z, with its graph; P_a (B, 3) float64, NaN without an active
        key state; valid (B,)): X_a = X detached unless ee_frame_grad on; shift = P_a - X_a on the valid rows (z: |shift_z|
        < EE_FRAME_Z_TOL is asserted, then forced to 0), 0 elsewhere; the COPY of receding with receding[EE_KEY]
        (normalised, (B, n_obs_steps, 3)) replaced on the valid rows by N(ee) + scale * shift on every obs step (scale =
        the normaliser's per-dim coefficient: the edit of the normalised token equals N(ee - X_a + P_a) in x / y) and kept
        bit for bit on the invalid rows; the prompt side is untouched. Train diagnostics on log steps (_ee_frame_diag).
        -> dict(receding, shift (B, 3) float64, trace (numpy pieces for _slow_trace)).                  # FABLE-REVIEW"""
        res, kf = st['res'], st['kf']
        sv = res.get('servo')
        if sv is None or sv.get('X') is None:
            raise RuntimeError('ksp11 ee_frame anchor: no v14 geometry in this read (servo_version v14 did not run)')
        X = sv['X'] if self.ee_frame_grad else sv['X'].detach()
        P_a = sv['P_a'].detach().to(torch.float64)
        v = sv['valid'].to(torch.bool)
        z = torch.zeros_like(P_a)
        d = torch.where(v[:, None], P_a, z) - torch.where(v[:, None], X.to(torch.float64), z)
        with torch.no_grad():
            if bool(v.any()):
                zerr = float(d.detach()[v][:, 2].abs().max())
                if not zerr < KF.EE_FRAME_Z_TOL:
                    raise RuntimeError(f'ksp11 ee_frame anchor: |P_a,z - X_a,z| = {zerr:.3g} m on a valid row (X_a must '
                                       'lie on the plane z = P_a,z)')
        shift = torch.cat([d[:, :2], torch.zeros_like(d[:, 2:])], -1)
        r = receding.get(EE_KEY)
        B = int(v.shape[0])
        if r is None or r.dim() != 3 or int(r.shape[-1]) != 3 or int(r.shape[0]) != B:
            raise ValueError(f'ksp11 ee_frame anchor: receding[{EE_KEY!r}] must be (B={B}, n_obs_steps, 3), got '
                             f'{None if r is None else tuple(r.shape)}')
        scale = self._ee_scale_vec(r.device)
        new = torch.where(v[:, None, None], (r.to(torch.float64) + (shift * scale)[:, None, :]).to(r.dtype), r)
        rec = dict(receding)
        rec[EE_KEY] = new
        with torch.no_grad():
            vn = v.detach().cpu().numpy().astype(bool)
            nan = np.full((B, 3), np.nan)
            act = sv['active'].detach().cpu().numpy().astype(np.int64)
            cand = np.asarray(sv['cand'], np.int64).reshape(-1)
            kinds = kf['kinds'].detach().cpu().numpy().astype(np.int64) if torch.is_tensor(kf['kinds']) else \
                np.asarray(kf['kinds'], np.int64)
            kind = (np.where(act >= 0, kinds[cand[np.clip(act, 0, max(len(cand) - 1, 0))]], -1) if len(cand)
                    else np.full(B, -1, np.int64))
            trace = dict(valid=vn, shift=shift.detach()[:, :2].cpu().numpy(),
                         X=np.where(vn[:, None], X.detach().to(torch.float64).cpu().numpy(), nan),
                         P=P_a.cpu().numpy(), kind=kind)
            if self.training and st['log_now']:
                self._ee_frame_diag = self._ee_frame_diag_from(sv, kf, shift.detach(), v, X.detach())
        return dict(receding=rec, shift=shift, trace=trace)

    def _ee_frame_diag_from(self, sv: dict, kf: dict, shift: torch.Tensor, v: torch.Tensor, X: torch.Tensor
                            ) -> Dict[str, Optional[float]]:
        """brief M15 train-log diagnostics of ee_frame anchor (log steps, no_grad, NaN-safe; None where a statistic has
        no row; trace.V17_LOG_KEYS / V17_ORACLE_LOG_KEYS):
          ee_frame_valid_frac      the rows whose ee token was re-framed (a valid anchor);
          ee_frame_shift_mean      the mean |shift_xy| = |P_a - X_a|_xy (m) over them;
          ee_frame_shift_big_frac  their fraction with |shift_xy| > EE_FRAME_BIG (0.05 m);
        + only with the training label rows (_corr_rows; the M12 / M13 oracle machinery, _oracle_point -> _servo14_dir):
          ee_frame_anchor_err      the MEDIAN over the valid labelled rows (the oracle back-projection valid too) of
                                   |X_a - X_oracle|_xy (m): X_oracle = the label pixel of a's object (the destination's
                                   next-rest pixel under corr_dst_target next_rest) back-projected on the same plane z =
                                   P_a,z - numerically where_delta_err's definition;
          ee_frame_oracle_rows     the valid rows with a known, visible, finite label (int).          # FABLE-REVIEW"""
        with torch.no_grad():
            B = int(v.shape[0])
            n = shift[:, :2].norm(dim=-1)

            def mean(x, mask):
                return float(x[mask].float().mean()) if bool(mask.any()) else None
            d: Dict[str, Optional[float]] = dict(
                ee_frame_valid_frac=float(v.float().mean()) if B else 0.0, ee_frame_shift_mean=mean(n, v),
                ee_frame_shift_big_frac=mean((n > KF.EE_FRAME_BIG).float(), v))
            if self._corr_rows is not None:
                P_a = sv['P_a'].detach()
                xo, lab = self._oracle_point(kf, sv['active'], B, P_a.device)
                go = self._servo14_dir(xo, P_a, sv['ee_raw'])
                orc = v & lab
                err = (X.to(torch.float64) - go['X'])[:, :2].norm(dim=-1)[orc & go['ok']]
                d.update(ee_frame_anchor_err=float(np.median(err.cpu().numpy())) if int(err.numel()) else None,
                         ee_frame_oracle_rows=int(orc.sum()))
        return d

    def _corr_current(self, receding: dict, kf: dict) -> dict:
        """The current frames (last history frame, raw: with the robot) at corr_input for the views that have explicit
        key frames (no forward for a view without any)."""
        views = (kf.get('corr') or {}).get('views') or [None, None]
        has = [v is not None and int(v['C']) > 0 for v in views]
        return dict(A=self._phi_corr(receding[self.world_key][:, -1], self.world_key) if has[0] else None,
                    W=(self._phi_corr(receding[self.wrist_key][:, -1], self.wrist_key)
                       if (self.wrist_on and has[1]) else None))

    def _corr_aux(self, kf: dict, res: dict) -> None:
        """corr: learned_aux with the batch's label rows (KSP11Policy.compute_loss): u* = spatial.corr_targets(the
        agentview candidates' objects, ksp11_corr_px, ksp11_corr_vis) on the corr grid -> L_corr = Correspondence.aux_loss
        (the wrist view is not supervised, spec §2.9) -> _corr_out (KSP11Policy adds corr_weight L_corr).
        v11.1b corr_dst_target next_rest: the destination candidates' columns (corr['dst'], keyframes.DST_KINDS) take
        u* from ksp11_corr_px_dst / ksp11_corr_vis_dst (the object's next-rest pixel: where it will be put down, not the
        gripper that carries it) - spatial.corr_targets_dst; 'current' = the v11.1 targets exactly. n_valid / valid_frac
        over the merged targets, n_valid_dst over the destination columns."""
        vA = res['views'][0]
        corr = kf.get('corr') or {}
        if vA is None or vA.get('q') is None or not len(corr.get('obj', ())):
            return
        rows = self._corr_rows
        q = vA['q']
        B = int(q.shape[0])
        if rows['px'].shape[0] != B or rows['vis'].shape[0] != B:
            raise ValueError(f"ksp11 corr labels have {rows['px'].shape[0]} rows for {B} current rows")
        kw = dict(crop_size=self.corr_crop, model=self.corr_model_px)
        dst = None
        if self.corr_dst_target == 'next_rest':
            dst = np.asarray(corr.get('dst', np.zeros(len(corr['obj']), bool)), bool).reshape(-1)
        if dst is None or not dst.any():                  # 'current' / no destination candidate: the v11.1 call
            tgt = SP.corr_targets(corr['obj'], rows['px'], rows['vis'], self.corr_input, **kw)
        else:
            tgt = SP.corr_targets_dst(corr['obj'], dst, rows['px'], rows['vis'], rows.get('px_dst'),
                                      rows.get('vis_dst'), self.corr_input, **kw)
        loss = Correspondence.aux_loss(q, vA['kappa'], torch.as_tensor(tgt, device=q.device))
        n_valid = int((tgt >= 0).sum())
        n_valid_dst = 0 if dst is None else int((tgt[:, dst] >= 0).sum())
        self._corr_out = dict(l_corr=loss, n_valid=n_valid, valid_frac=n_valid / max(int(tgt.size), 1),
                              n_valid_dst=n_valid_dst)

    def _slow_trace(self, kf: dict, res: dict) -> dict:
        g1, g2 = res['gammas']
        vA, vW = res['views']
        tr = dict(ksp11_gates=np.asarray([float(g1), float(g2)], np.float32),
                  ksp11_a=np.asarray([float(self.ksp11_slow.a_1), float(self.ksp11_slow.a_2)], np.float32),
                  ksp11_g=kf['g'].detach().float().cpu().numpy(), ksp11_kind=kf['kinds'].detach().cpu().numpy(),
                  ksp11_chunk=np.asarray(kf['chunks'], np.int64), ksp11_budget=bool(kf['info']['budget']),
                  ksp11_n_transit=int(kf['info']['n_transit']), ksp11_n_events=int(kf['info']['n_events']))
        if res.get('ee') is not None:  # v11.2 readout_offset: the end effector the offsets were taken from  # FABLE-REVIEW
            tr['ksp11_e'] = res['ee'][0].detach().float().cpu().numpy()
            tr['ksp11_e_valid'] = res['ee'][1].detach().cpu().numpy().astype(bool)
        if res.get('servo') is not None:  # v12 Part D: the applied shift (normalised action units) and phi
            sv = res['servo']
            tr['ksp11_servo_shift'] = sv['shift'].detach().float().cpu().numpy()
            if sv.get('target') is not None:   # v14 (brief M10): the metric servo's geometry (no phi: another layout)
                v = sv['valid'].detach().cpu().numpy().astype(bool)
                tr['ksp11_servo_target'] = np.where(v[:, None], sv['target'].detach().float().cpu().numpy(),
                                                    np.nan).astype(np.float32)
                tr['ksp11_servo_u'] = sv['u'].detach().float().cpu().numpy()
                tr['ksp11_servo_dist'] = np.where(v, sv['dist'].detach().float().cpu().numpy(), np.nan).astype(np.float32)
                tr['ksp11_servo_dz'] = np.where(v, sv['dz'].detach().float().cpu().numpy(), np.nan).astype(np.float32)
                if sv.get('g') is not None:    # brief M13 servo_shift off: no head, no g
                    tr['ksp11_servo_g'] = sv['g'].detach().float().cpu().numpy()
                tr['ksp11_servo_valid'] = v
                ef = res.get('ee_frame')
                if ef is not None:                # brief M15 ee_frame anchor: the anchor geometry and the applied shift
                    tr.update(ksp11_ee_frame_valid=ef['valid'],
                              ksp11_ee_frame_shift=(ef['shift'] if ef['applied'] else np.zeros_like(ef['shift'])
                                                    ).astype(np.float32),
                              ksp11_anchor_X=ef['X'].astype(np.float32), ksp11_anchor_P=ef['P'].astype(np.float32),
                              ksp11_anchor_kind=ef['kind'].astype(np.int64), ksp11_ee_frame_applied=bool(ef['applied']))
                if sv.get('where') is not None:   # brief M13 where_cond on: the relocation the cond sees (m)
                    wv = sv['where']
                    wvd = wv['valid'].detach().cpu().numpy().astype(bool)
                    tr['ksp11_where_delta'] = np.where(wvd[:, None], wv['delta'].detach().double().cpu().numpy(),
                                                       np.nan).astype(np.float32)
                    tr['ksp11_where_valid'] = wvd
            else:
                tr['ksp11_servo_phi'] = sv['phi'].detach().float().cpu().numpy()
            if res['servo'].get('active') is not None:   # v13: the active key state as a PROMPT candidate index (aligned
                a = res['servo']['active'].detach().cpu().numpy().astype(np.int64)   # with ksp11_kind; -1 = no candidate:
                cand = np.asarray(res['servo']['cand'], np.int64)                    # phi's valid flag adds e) + phase
                tr['ksp11_servo_active'] = (np.where(a >= 0, cand[np.maximum(a, 0)], -1) if len(cand)
                                            else np.full(a.shape, -1, np.int64))                       # FABLE-REVIEW
                tr['ksp11_servo_closed'] = res['servo']['closed'].detach().cpu().numpy().astype(bool)
        n_view = (len(kf['kinds']), len(kf['wrist_idx']))
        for i, (v, suffix) in enumerate(((vA, ''), (vW, '_w'))):
            if v is None:
                continue
            if self.corr_on:                    # v11.1: (B, C_e) -> aligned with the view's frames, NaN elsewhere  # FABLE-REVIEW
                B = int(v['slots'].shape[0])
                pos = v.get('corr_pos')
                pos = np.zeros(0, np.int64) if pos is None else np.asarray(pos, np.int64)
                if v.get('kappa') is not None:
                    tr['ksp11_kappa' + suffix] = _scatter(v['kappa'], pos, n_view[i])
                    tr['ksp11_m' + suffix] = _scatter(v['m'], pos, n_view[i])
                    tr['ksp11_m_hard' + suffix] = _scatter(v['m_hard'], pos, n_view[i])
                    tr['ksp11_H' + suffix] = _scatter(v['H'], pos, n_view[i])
                    tr['ksp11_valid' + suffix] = v['valid'].detach().cpu().numpy()
                elif suffix == '':              # no explicit candidate: the contract keys stay (all NaN)
                    nan = np.full((B, n_view[0]), np.nan, np.float32)
                    tr.update(ksp11_kappa=nan, ksp11_m=np.full((B, n_view[0], 2), np.nan, np.float32),
                              ksp11_m_hard=np.full((B, n_view[0], 2), np.nan, np.float32), ksp11_H=nan.copy(),
                              ksp11_valid=np.zeros((B, self.ksp11_slow.n_slots), bool))
            elif v.get('kappa') is not None:
                tr['ksp11_kappa' + suffix] = v['kappa'].detach().float().cpu().numpy()
                tr['ksp11_m' + suffix] = v['m'].detach().float().cpu().numpy()
                tr['ksp11_valid' + suffix] = v['valid'].detach().cpu().numpy()
            if v.get('mass') is not None and suffix == '':
                B = int(v['mass'].shape[0])
                per_c = v['mass'].detach().float().reshape(B, v['C'], v['N_p']).sum(-1).cpu().numpy()   # (B, C)
                kinds = tr['ksp11_kind']
                tr['ksp11_attn_kind'] = np.stack([per_c[:, kinds == j].sum(1) for j in range(len(KIND_NAMES))],
                                                 1).astype(np.float32)
        return tr

    def _slow_diag_from(self, kf: dict, tr: dict) -> Dict[str, float]:
        """Training-log diagnostics (spec §3.4): a_1 / a_2 before tanh, gates, mean g / kappa / attention mass per kind,
        budget, candidate / transit-run / event counts; v11.1: kappa / H per kind over the explicit candidates (the NaN
        entries of the other candidates skipped), their counts and the world-view fraction of their key frames."""
        info = kf['info']
        d = dict(ksp11_a_1=float(tr['ksp11_a'][0]), ksp11_a_2=float(tr['ksp11_a'][1]),
                 ksp11_gamma_1=float(tr['ksp11_gates'][0]), ksp11_gamma_2=float(tr['ksp11_gates'][1]),
                 ksp11_budget=float(info['budget']), ksp11_C=float(info['C']), ksp11_C_wrist=float(info['C_wrist']),
                 ksp11_n_transit=float(info['n_transit']), ksp11_n_events=float(info['n_events']),
                 ksp11_tokens=float(info['tokens']))
        kinds = tr['ksp11_kind']
        for j, name in enumerate(KIND_NAMES):
            sel = kinds == j
            if not sel.any():
                continue
            d[f'ksp11_g_{name}'] = float(tr['ksp11_g'][sel].mean())
            for key, col in (('ksp11_kappa', 'kappa'), ('ksp11_H', 'H')):
                if key in tr:
                    vals = np.asarray(tr[key])[:, sel]
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        d[f'ksp11_{col}_{name}'] = float(vals.mean())
            if 'ksp11_attn_kind' in tr:
                d[f'ksp11_attn_{name}'] = float(tr['ksp11_attn_kind'][:, j].mean())
        if self.corr_on and 'corr_C' in info:
            used = info.get('corr_key_view_used') or []
            d.update(ksp11_C_corr=float(info['corr_C']), ksp11_C_corr_wrist=float(info['corr_C_wrist']),
                     ksp11_corr_world_frac=float(np.mean([u == 'world' for u in used])) if used else 0.0)
        return d

    # ------------------------------------------------------------------------------------------- training / eval
    def forward_train(self, nobs: dict, **kw):
        self._t_slow = {}
        self._slow_diag = {}
        self._corr_out = None
        self._obs_drop_diag, self._ee_diag = {}, {}          # v11.2 (empty with both switches off)
        self._gate_out, self._servo_diag = None, {}          # v12 (stay empty with both switches off)
        self._servo_out = None                               # v13 (stays None with servo_version v12 / servo off)
        self._where_diag = {}                                # v15 (stays empty with where_cond off)
        self._ee_frame_diag = {}                             # v17 (stays empty with ee_frame absolute)
        cond, diag = super().forward_train(nobs, **kw)
        diag.update(self._slow_diag)
        diag.update({f'ksp11_t_{k}': v for k, v in self._t_slow.items()})
        diag.update(self._obs_drop_diag)
        diag.update(self._ee_diag)
        diag.update(self._servo_diag)
        diag.update(self._where_diag)
        diag.update(self._ee_frame_diag)
        return cond, diag

    def _trace(self, loc: dict, meta: dict, comp: dict) -> dict:
        tr = super()._trace(loc, meta, comp)
        if self.slow:
            tr.update({k: v for k, v in meta.items() if str(k).startswith(KSP11_PREFIX)})
        return tr

    def prompt(self, prompt_dict: dict):
        super().prompt(prompt_dict)
        if self.slow and self._cache is not None and 'kf' in self._cache:
            self.compiled_info['ksp11'] = dict(self._cache['kf']['info'])

    def output_shape(self):
        """L2's (20 + 2) x D plus the slow tokens (K_s + 2 explicit_max) x D when slow is on."""
        shape = super().output_shape()
        return torch.Size([int(shape[0]), int(shape[1]) + self.n_slow * int(self.n_emb_ksp9)])

    def get_optim_groups(self, lr: float, weight_decay: float):
        """ksp10 groups + the ksp11 parameters: decay on Linear / attention weight matrices (as BPP's decoder), no decay
        on biases, norms, embeddings, a_1, a_2, log tau, alpha, beta, the Perceiver queries; Phi (frozen) in a no-decay
        group so BPP's optimizer check sees every parameter (AdamW skips parameters without gradients)."""
        groups = super().get_optim_groups(lr=lr, weight_decay=weight_decay)
        seen = {id(p) for g in groups for p in g['params']}
        decay, no_decay = [], []
        emb = set()
        if self.ksp11_slow is not None:
            for mod in self.ksp11_slow.modules():
                if isinstance(mod, (torch.nn.Embedding, torch.nn.LayerNorm)):
                    emb.update(id(p) for p in mod.parameters())
        for name, p in self.named_parameters():
            if not name.startswith(KSP11_PREFIX) or id(p) in seen:
                continue
            seen.add(id(p))
            leaf = name.rsplit('.', 1)[-1]
            if (not p.requires_grad or p.dim() < 2 or id(p) in emb or leaf in NO_DECAY_NAMES
                    or name.startswith('ksp11_spatial.')):
                no_decay.append(p)
            else:
                decay.append(p)
        if decay:
            groups.append(dict(params=decay, weight_decay=weight_decay, lr=lr))
        if no_decay:
            groups.append(dict(params=no_decay, weight_decay=0.0, lr=lr))
        return groups


def zero_new_cond_columns(unet, extra: int) -> int:
    """Fable 2026-10-19 fix (results/K11_P1_screen.md: with tanh gates at 0 the new U-Net columns W_new and the whole slow
    pathway receive no gradient - a deadlock). ControlNet-style zero WEIGHTS: the last `extra` input columns of every U-Net
    cond Linear (model.*.cond_encoder.1 = Linear(dsed + l2 + slow + explicit, C)) multiply the slow Z / explicit R dims and
    are set to 0, so step 0 = L2 exactly (P7) while Z, R are non-zero and W_new gets a gradient from the first step.
    -> the number of cond Linear layers zeroed."""
    import torch
    n = 0
    if extra <= 0:
        return 0
    for name, mod in unet.named_modules():
        if name.endswith('cond_encoder.1') and isinstance(mod, torch.nn.Linear):
            if mod.in_features <= extra:
                raise ValueError(f'{name}: in_features {mod.in_features} <= the {extra} new cond columns')
            with torch.no_grad():
                mod.weight[:, mod.in_features - extra:].zero_()
            n += 1
    if not n:
        raise ValueError('zero_weight: no U-Net cond Linear (model.*.cond_encoder.1) found')
    return n


class KSP11Policy(KSP10Policy):
    def __init__(self, *args, ksp11_train: Optional[dict] = None, ksp10_train: Optional[dict] = None, **kwargs):
        train = ksp11_train if ksp11_train is not None else ksp10_train
        train10, train11 = C.split_train(C.resolve_train(train))      # KSP10Policy validates its own keys only
        super().__init__(*args, ksp10_train=train10, **kwargs)
        self.ksp11_train_cfg = train11
        if not isinstance(self.obs_encoder, KSP11ObsEncoder):
            raise ValueError('KSP11Policy needs a KSP11ObsEncoder')
        enc = self.obs_encoder
        # v15 (brief M13): the encoder x train rules (servo_dir delta needs servo_weight 0; servo_shift off needs
        # servo_lr_scale 1) - a refused combination is an error here, never a silently unused key
        C.check_encoder_train(enc.ksp11_cfg, train11)
        self.ksp11_zeroed_cond_layers = 0
        if C.zero_init_new_cond(enc.ksp11_cfg):
            lay = enc.cond_layout()
            self.ksp11_zeroed_cond_layers = zero_new_cond_columns(self.model, int(lay['slow']) + int(lay['explicit']))
        # v11.2 Part B (spec §2.10 (b)): the agentview-feature dropout of BPP's current-observation tokens (training
        # only; nothing is installed with obs_dropout 0). Installed after BPP's output_shape() dummy pass
        p = float(train11.get('obs_dropout', 0.0))
        if p > 0.0:
            enc.set_obs_dropout(p)
        # v12 Part D (brief M6): the servo shift on the U-Net's output through a forward hook (BPP's compute_loss /
        # conditional_sample call self.model(...) themselves). A hook, not a wrapper module: self.model stays BPP's U-Net,
        # so every model.* key keeps its name (Stage 0 warm start, L2 checkpoints) and W lives in the encoder
        # (ksp11_slow.servo), where BPP's get_optimizer and the EMA (policy.parameters()) already reach it  # FABLE-REVIEW
        if enc.servo_on:
            pt = self.noise_scheduler.config.prediction_type
            if getattr(enc, 'servo_apply', 'output') == 'input':
                # v13 servo_apply input (Fable 2026-10-30): residual diffusion - a forward PRE-hook moves the U-Net's input
                # to x_t - sqrt(abar_t) s, the output stays the U-Net's (apply_servo_shift is not used). Exact for epsilon
                # prediction only: under 'sample' the residual form would also need + s on the output    # FABLE-REVIEW
                if pt != 'epsilon':
                    raise ValueError(f'ksp11 servo_apply input: prediction_type {pt!r} is not supported (epsilon only: '
                                     "the U-Net's epsilon of the residual is then the full chain's)")
                self.model.register_forward_pre_hook(self._servo_pre_hook, with_kwargs=True)
            else:
                if pt not in ('epsilon', 'sample'):
                    raise ValueError(f'ksp11 servo_residual on: prediction_type {pt!r} is not supported (epsilon | sample)')
                self.model.register_forward_hook(self._servo_hook)

    @property
    def servo_hook_installed(self) -> bool:
        return any(getattr(h, '__func__', None) is KSP11Policy._servo_hook for h in self.model._forward_hooks.values())

    def get_optimizer(self, lr, weight_decay, **kwargs):
        """BPP's optimizer (through ksp9's betas fix) with, under servo_version v13 and train servo_lr_scale != 1, the servo
        head's parameters (obs_encoder.ksp11_slow.servo13.*) moved out of the encoder's groups into their own groups at lr x
        servo_lr_scale (one per weight_decay value they had: the decay rule is unchanged). Fable 2026-10-30 (Phase 1k DDP
        smoke: under Adam a parameter moves <= lr per step, so the zero-init head reached 0.010 in 250 steps at 5e-5 and
        could not reach the O(1) chunk-mean target within a 2-ep screen; the ksp9 beta_lr_scale precedent). Done on the
        fresh optimizer before any state exists and before BPP's workspace builds the LR scheduler (LambdaLR scales every
        group's initial_lr, so warm-up / cosine apply to the servo groups too). servo_lr_scale 1 = BPP's optimizer exactly;
        with the v13 servo off the key is ignored. v14 (brief M10): the same for the v14 head (ksp11_slow.servo14.*,
        theta with the undecayed biases).                                                                # FABLE-REVIEW"""
        opt = super().get_optimizer(lr=lr, weight_decay=weight_decay, **kwargs)
        enc = self.obs_encoder
        scale = float(self.ksp11_train_cfg.get('servo_lr_scale', C.DEFAULT_TRAIN11['servo_lr_scale']))
        slow = getattr(enc, 'ksp11_slow', None)
        head = getattr(slow, 'servo13', None) or getattr(slow, 'servo14', None)
        if scale == 1.0 or not getattr(enc, 'servo_gated', getattr(enc, 'servo13_on', False)) or head is None:
            return opt
        if any(opt.state):
            raise RuntimeError('ksp11 servo_lr_scale: the optimizer already carries state')
        mine = {id(p): p for p in head.parameters()}
        moved = {}
        for g in opt.param_groups:
            keep = [p for p in g['params'] if id(p) not in mine]
            taken = [p for p in g['params'] if id(p) in mine]
            if taken:
                g['params'] = keep
                moved.setdefault(float(g['weight_decay']), []).extend(taken)
        if {id(p) for ps in moved.values() for p in ps} != set(mine):
            raise RuntimeError('ksp11 servo_lr_scale: the servo head is not (fully) in the optimizer')
        opt.param_groups[:] = [g for g in opt.param_groups if g['params']]
        for wd, ps in sorted(moved.items()):
            opt.add_param_group(dict(params=ps, lr=lr * scale, weight_decay=wd))
        self.ksp11_servo_lr = lr * scale
        _info_once(self, 'servo_lr', f'ksp11 servo_lr_scale {scale:g}: {len(mine)} servo head tensors at lr {lr * scale:g} '
                                     f'(base {lr:g}) in {len(moved)} group(s)')
        return opt

    @property
    def servo_pre_hook_installed(self) -> bool:
        """v13 servo_apply input: the U-Net carries this policy's forward pre-hook (a deep copy carries its own)."""
        return any(getattr(h, '__func__', None) is KSP11Policy._servo_pre_hook
                   for h in self.model._forward_pre_hooks.values())

    def _servo_pre_hook(self, module, args, kwargs):
        """v13 servo_apply input: U-Net forward PRE-hook (registered with_kwargs) -> the sample x_t replaced by
        matcher.servo_input_shift(x_t, t, the encoder's _servo_shift) = x_t - sqrt(abar_t) s (the noisy residual a - s);
        the timestep, the conds and the U-Net's output are untouched. The sample / timestep are read positionally (BPP
        conditional_sample: model(trajectory, t, ...); ksp9 diffusion_loss: self.model(noisy, timesteps, ...)) or as
        ConditionalUnet1D.forward's keywords sample= / timestep=. A call without a shift from the encoder's read of the
        same policy call is an error (never a silently unshifted input). s is not detached: L_diff reaches the servo head
        through the U-Net's input (as it does through the output hook). Training: BPP's loss is then the epsilon loss of
        the residual a - s with the same noise (input_pertub included) and the same target. Sampling: the scheduler steps
        x_t with the residual's epsilon, so x_{t-1} = z_{t-1} + sqrt(abar_{t-1}) s exactly for DDIM (any eta, the same
        noise; clip_sample clamps the action, i.e. the residual to [-1 - s, 1 - s]) and DDPM under leading spacing (BPP),
        ending at z_0 + s; the sampler's x_first ~ N(0, I) is the residual chain's start z_first = x_first -
        sqrt(abar_first) s (abar_45 = 0.0155 for BPP's T 50 / 16 steps: -0.124 s), the same first-step mismatch (0.124 a)
        as BPP's own chain.                                                                            # FABLE-REVIEW"""
        s = self.obs_encoder._servo_shift
        if s is None:
            raise RuntimeError('ksp11 servo_apply input: the U-Net was called without a servo shift (no encoder read in '
                               'this KSP11Policy.compute_loss / predict_action call)')
        args, kwargs = tuple(args), dict(kwargs)
        x = args[0] if len(args) >= 1 else kwargs.get('sample')
        t = args[1] if len(args) >= 2 else kwargs.get('timestep')
        if x is None or t is None:
            raise RuntimeError('ksp11 servo_apply input: the U-Net call must pass the sample and the timestep '
                               '(positionally or as sample= / timestep=)')
        x = servo_input_shift(x, t, s, self.noise_scheduler.alphas_cumprod)
        if len(args) >= 1:
            args = (x,) + args[1:]
        else:
            kwargs['sample'] = x
        return args, kwargs

    def _servo_hook(self, module, args, output):
        """v12 Part D: U-Net forward hook -> matcher.apply_servo_shift(output, t = args[1], the encoder's _servo_shift).
        Every caller passes the timestep positionally (BPP conditional_sample: model(trajectory, t, ...); ksp9
        diffusion_loss: self.model(noisy, timesteps, ...)). A call without a shift from the encoder's read of the same
        policy call is an error (never a silent unshifted action).                                  # FABLE-REVIEW"""
        enc = self.obs_encoder
        s = enc._servo_shift
        if s is None:
            raise RuntimeError('ksp11 servo_residual on: the U-Net was called without a servo shift (no encoder read in '
                               'this KSP11Policy.compute_loss / predict_action call)')
        if len(args) < 2:
            raise RuntimeError('ksp11 servo_residual: the U-Net call must pass the timestep positionally')
        out = apply_servo_shift(output, args[1], s, self.noise_scheduler.alphas_cumprod,
                                self.noise_scheduler.config.prediction_type)
        if getattr(enc, 'servo_gated', getattr(enc, 'servo13_on', False)) and self.training and \
                bool(getattr(enc, '_ksp11_log_step', False)):
            # v13 diagnostic only (the output above is the M6 hook's): the rms of the correction this call applied in the
            # U-Net's output space (epsilon: coef(t) s, coef up to ~24 at t = 0 for BPP's DDIM) -> servo_eps_rms  # FABLE-REVIEW
            with torch.no_grad():
                enc._servo_eps = float((out - output.detach().float()).pow(2).mean().sqrt())
        return out

    def cond_layout(self) -> dict:
        return self.obs_encoder.cond_layout()

    def _log(self, record: Dict) -> None:
        import json
        c = self.ksp9_train_cfg
        path = c['log_path'] or os.path.join(os.environ.get('KSP_LOG_DIR', os.getcwd()),
                                            f'ksp11_train_log.rank{_rank()}.jsonl')
        try:
            with open(path, 'a') as stream:
                stream.write(json.dumps(record, default=float) + '\n')
        except OSError:
            pass

    def _with_keyframes(self, prompt: dict, src=None) -> dict:
        """prompt dict with its ksp11_kf images normalised like the 1 Hz prompt frames (prompt normaliser of the
        camera; the v11.1 world-view frames agentview_world like agentview) and the augmentation map added (block
        src_map <- ksp9_src_chunk). Never mutates the input."""
        enc = self.obs_encoder
        meta = dict(prompt.get('metadata') or {})
        blk = meta.get(KF_META)
        if blk is None or not enc.slow:
            return prompt
        blk = dict(blk)
        norm = self.normalizer.get_prompt_normalizer()
        for field, key in (('agentview', enc.world_key), ('wrist', enc.wrist_key), ('agentview_world', enc.world_key)):
            if field == 'agentview_world' and blk.get(field) is None:
                continue
            x = _img(blk[field], self.device)
            if x.shape[0]:
                x = norm.normalize({key: x.reshape(-1, *x.shape[-3:])})[key].reshape(x.shape)
            blk[field] = x
        if blk.get('src_map') is None and src is not None:
            blk['src_map'] = src
        meta[KF_META] = blk
        out = dict(prompt, metadata=meta)
        if getattr(enc, 'servo14_on', False):             # v14: the prompt's RAW ee_pos (this prompt is not normalised yet)
            out = with_prompt_ee(out)
        return out

    @torch.inference_mode()
    def prompt(self, prompt_dict: Dict):
        meta = prompt_dict.get('metadata') or {}
        super().prompt(self._with_keyframes(prompt_dict, meta.get(SRC_META)))

    def _corr_rows(self, batch: dict) -> Optional[dict]:
        """The batch's label rows for the auxiliary correspondence loss (agent D, training with labels only):
        ksp11_corr_px (B, n_obj, 2) float pixels in the upright 256 frame of each row's LAST current agentview frame
        (NaN = missing), ksp11_corr_vis (B, n_obj) bool -> numpy dict, or None (no labels: no aux loss, warned once).
        v11.1b corr_dst_target next_rest: + px_dst / vis_dst from ksp11_corr_px_dst / ksp11_corr_vis_dst (the same
        shapes; the objects' next-rest pixels), REQUIRED once the px rows are there (ValueError naming the keys);
        corr_dst_target current ignores them (compute_loss strips every ksp11_corr_* key either way)."""
        px, vis = batch.get(CORR_PX), batch.get(CORR_VIS)
        if px is None or vis is None:
            _warn_once(self, 'corr_rows', f'ksp11 corr: learned_aux but the batch has no {CORR_PX} / {CORR_VIS}: no '
                                          'auxiliary correspondence loss on such batches (labels root not set?)')
            return None

        def as_np(p, v):
            p = (p.detach().float().cpu().numpy() if torch.is_tensor(p) else np.asarray(p, np.float32))
            v = (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(bool)
            return p, v
        px, vis = as_np(px, vis)
        if px.ndim != 3 or px.shape[-1] != 2 or vis.shape != px.shape[:2]:
            raise ValueError(f'{CORR_PX} {px.shape} / {CORR_VIS} {vis.shape}: expected (B, n_obj, 2) / (B, n_obj)')
        out = dict(px=px, vis=vis)
        if self.obs_encoder.corr_dst_target == 'next_rest':
            pd, vd = batch.get(CORR_PX_DST), batch.get(CORR_VIS_DST)
            if pd is None or vd is None:
                raise ValueError(f'ksp11 corr_dst_target next_rest: the batch has {CORR_PX} / {CORR_VIS} but no '
                                 f'{CORR_PX_DST} / {CORR_VIS_DST} (ksp11.data.KSP11Dataset adds them with the labels; '
                                 'corr_dst_target: current = the v11.1 targets)')
            pd, vd = as_np(pd, vd)
            if pd.shape != px.shape or vd.shape != vis.shape:
                raise ValueError(f'{CORR_PX_DST} {pd.shape} / {CORR_VIS_DST} {vd.shape} must have the shapes of '
                                 f'{CORR_PX} {px.shape} / {CORR_VIS} {vis.shape}')
            out.update(px_dst=pd, vis_dst=vd)
        return out

    @staticmethod
    def _ee_label_rows(batch: dict) -> Optional[dict]:
        """v11.2 readout_offset: the batch's end-effector label rows ksp11_ee_px (B, 2) (upright 256 pixels, NaN =
        missing) / ksp11_ee_vis (B,) (ksp11.data, training with labels) -> numpy dict(px, vis), or None without them
        (the encoder then projects the raw ee_pos with corr_camera)."""
        px, vis = batch.get(EE_PX), batch.get(EE_VIS)
        if px is None or vis is None:
            return None
        px = px.detach().double().cpu().numpy() if torch.is_tensor(px) else np.asarray(px, np.float64)
        vis = (vis.detach().cpu().numpy() if torch.is_tensor(vis) else np.asarray(vis)).astype(bool)
        if px.ndim != 2 or px.shape[-1] != 2 or vis.shape != px.shape[:1]:
            raise ValueError(f'{EE_PX} {px.shape} / {EE_VIS} {vis.shape}: expected (B, 2) / (B,)')
        return dict(px=px, vis=vis)

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], fixed_action_prefix: torch.Tensor = None,
                       need_weights: bool = False, average_attn_weights: bool = False) -> Dict[str, torch.Tensor]:
        """BPP's predict_action (same signature: libero_rollout inspects it); v11.2 readout_offset on: the RAW ee_pos of
        the last obs step goes to the encoder for this call (BPP normalises obs_dict before the encoder sees it)."""
        enc = self.obs_encoder
        kw = dict(fixed_action_prefix=fixed_action_prefix, need_weights=need_weights,
                  average_attn_weights=average_attn_weights)
        servo = bool(getattr(enc, 'servo_on', False))
        need_e = bool(getattr(enc, 'need_e', getattr(enc, 'readout_offset', False)))   # v13: offset readout or servo
        if not need_e and not servo:
            return super().predict_action(obs_dict, **kw)
        if need_e:
            enc._ee_raw = ee_raw_of(obs_dict)
        if getattr(enc, 'servo_gated', getattr(enc, 'servo13_on', False)):   # v13 / v14: the RAW gripper width (phase)
            enc._grip_raw = grip_width_of(obs_dict)
        if getattr(enc, 'servo14_on', False):             # v14: the action normaliser's linear scale (raw -> normalised)
            enc._act_scale = self._servo_action_scale()
        if getattr(enc, 'ee_frame_on', False):            # v17: the ee_pos normaliser's linear scale (the token edit)
            enc._ee_scale = self._ee_obs_scale()
        enc._servo_phi = enc._servo_shift = None          # v12: the shift of THIS call's read only
        try:
            return super().predict_action(obs_dict, **kw)
        finally:
            enc._ee_raw = None
            enc._grip_raw = None
            enc._servo_phi = enc._servo_shift = None
            enc._act_scale = None
            enc._ee_scale = None

    def _step_log(self, record: Dict) -> None:
        """KSP10Policy logs loss = L_diff; with the auxiliary correspondence loss of this step (corr: learned_aux +
        labels) the record carries the total loss, l_corr, corr_valid_frac, corr_n_valid, corr_n_valid_dst (v11.1b:
        labelled destination entries) and corr_weight."""
        out = getattr(self.obs_encoder, '_corr_out', None)
        if out is not None:
            w = float(self.ksp11_train_cfg.get('corr_weight', C.DEFAULT_TRAIN11['corr_weight']))
            l_corr = out['l_corr'].detach()
            record = dict(record, l_corr=l_corr, corr_valid_frac=float(out['valid_frac']),
                          corr_n_valid=int(out['n_valid']), corr_n_valid_dst=int(out.get('n_valid_dst', 0)),
                          corr_weight=w)
            record['loss'] = record['loss'] + w * l_corr
        gout = getattr(self.obs_encoder, '_gate_out', None)          # v12 Part B: the auxiliary gate target
        if gout is not None:
            w = float(self.ksp11_train_cfg.get('gate_weight', C.DEFAULT_TRAIN11['gate_weight']))
            l_gate = gout['l_gate'].detach()
            record = dict(record, l_gate=l_gate, gate_weight=w,
                          **{k: v for k, v in gout.items() if k != 'l_gate'})
            record['loss'] = record['loss'] + w * l_gate
        sout = getattr(self.obs_encoder, '_servo_out', None)         # v13 Part D: the servo head's regression loss
        if sout is not None:
            w = float(self.ksp11_train_cfg.get('servo_weight', C.DEFAULT_TRAIN11['servo_weight']))
            l_servo = sout['l_servo'].detach()
            record = dict(record, l_servo=l_servo, **{k: sout[k] for k in ('l_servo_zero', 'l_servo_const', 'servo_gain')
                                                       if k in sout}, servo_weight=w)   # v14: no servo_gain
            if w > 0.0:
                record['loss'] = record['loss'] + w * l_servo
        enc = self.obs_encoder
        if (getattr(enc, 'servo_gated', getattr(enc, 'servo13_on', False))
                and getattr(enc, 'servo_apply', 'output') == 'input'):
            record = dict(record, servo_eps_rms=None)   # the output-space correction exists under servo_apply output only
        else:
            eps = getattr(enc, '_servo_eps', None)      # v13: the output hook's output-space shift (diag)
            if eps is not None:
                record = dict(record, servo_eps_rms=eps)
        super()._step_log(record)

    def _servo_action_scale(self) -> Optional[torch.Tensor]:
        """v14: the action normaliser's per-dim LINEAR coefficient (A,) float32 on the policy's device = N(1) - N(0)
        (BPP's LinearNormalizer: N(x) = x scale + offset -> exactly scale, whatever the parametrisation), checked to be
        per-dim affine on a second probe r = (1, 2, .., A): N(r) - N(0) = coefficient * r (ValueError otherwise - the shift
        could not be carried from raw into normalised units). Logged once (dims 0-2 and their offsets). A policy without a
        fitted 'action' field (tests) -> None = scale 1 (warned once).                                  # FABLE-REVIEW"""
        A = int(self.obs_encoder.action_dim)
        try:
            f = self.normalizer['action']
        except Exception as exc:                  # noqa: BLE001 - only the field lookup (an unfitted normaliser)
            _warn_once(self, 'servo_scale_none', f'ksp11 servo v14: no action normaliser ({type(exc).__name__}: {exc}): '
                                                 'the servo shift is taken as already normalised (scale 1)')
            return None
        with torch.no_grad():
            dev = self.device
            z, o = torch.zeros(1, A, device=dev), torch.ones(1, A, device=dev)
            n0 = f.normalize(z).double().reshape(-1)
            lin = f.normalize(o).double().reshape(-1) - n0
            r = torch.arange(1, A + 1, device=dev, dtype=torch.float32).reshape(1, A)
            got = f.normalize(r).double().reshape(-1) - n0
            if int(lin.numel()) != A or not torch.allclose(got, lin * r.double().reshape(-1), rtol=1e-4, atol=1e-5):
                raise ValueError("ksp11 servo v14: normalizer['action'] is not a per-dim affine map (x scale + offset): "
                                 f'N(1) - N(0) = {lin.tolist()}, N(r) - N(0) = {got.tolist()}')
        _info_once(self, 'servo_scale', f'ksp11 servo v14: action normaliser scale dims 0-2 '
                                        f'{[round(float(x), 5) for x in lin[:3]]}, offset {[round(float(x), 5) for x in n0[:3]]}')
        return lin.float()

    def _ee_obs_scale(self) -> Optional[torch.Tensor]:
        """v17 ee_frame anchor (brief M15; the twin of _servo_action_scale): the CURRENT obs ee_pos normaliser's per-dim
        LINEAR coefficient (3,) float32 on the policy's device = N(1) - N(0) of normalizer[EE_KEY] (BPP's
        LinearNormalizer: x scale + offset), checked to be per-dim affine on r = (1, 2, 3) (ValueError otherwise: a shift in
        metres could not be carried into the normalised token). Logged once. A policy without a fitted EE_KEY field
        (tests) -> None = scale 1 (warned once).                                                       # FABLE-REVIEW"""
        try:
            f = self.normalizer[EE_KEY]
        except Exception as exc:                  # noqa: BLE001 - only the field lookup (an unfitted normaliser)
            _warn_once(self, 'ee_scale_none', f'ksp11 ee_frame anchor: no {EE_KEY} normaliser ({type(exc).__name__}: '
                                              f'{exc}): the anchor shift is taken as already normalised (scale 1)')
            return None
        with torch.no_grad():
            dev = self.device
            z, o = torch.zeros(1, 3, device=dev), torch.ones(1, 3, device=dev)
            n0 = f.normalize(z).double().reshape(-1)
            lin = f.normalize(o).double().reshape(-1) - n0
            r = torch.arange(1, 4, device=dev, dtype=torch.float32).reshape(1, 3)
            got = f.normalize(r).double().reshape(-1) - n0
            if int(lin.numel()) != 3 or not torch.allclose(got, lin * r.double().reshape(-1), rtol=1e-4, atol=1e-5):
                raise ValueError(f"ksp11 ee_frame anchor: normalizer[{EE_KEY!r}] is not a per-dim affine map (x scale + "
                                 f'offset): N(1) - N(0) = {lin.tolist()}, N(r) - N(0) = {got.tolist()}')
        _info_once(self, 'ee_scale', f'ksp11 ee_frame anchor: {EE_KEY} normaliser scale {[round(float(x), 5) for x in lin]}, '
                                     f'offset {[round(float(x), 5) for x in n0]}')
        return lin.float()

    def _servo13_target(self, batch) -> torch.Tensor:
        """v13 L_servo target (B, A) float32, no gradient: the mean over the action horizon of the SAME normalised action
        block the diffusion head models - BPP's compute_loss / ksp9 diffusion_loss nactions =
        normalizer['action'].normalize(batch['action']) (B, horizon, A), every action dim (the gripper's included).
        BPP's trajectory is the action part only: the sampler's window starts at the current (last observed) step and
        holds `horizon` steps, the segment end padded by repeating the last action (action_padding, supervised by BPP
        too); there are no observation steps in it. Taken per batch row BEFORE train_diffusion_n_samples repeats the
        rows (the hook repeats the shift the same way). ksp9's optional action_feasible step mask is not applied (no
        ksp11 data path produces it).                                                                  # FABLE-REVIEW"""
        with torch.no_grad():
            na = self.normalizer['action'].normalize(batch['action'])
            if na.dim() != 3:
                raise ValueError(f"ksp11 servo v13: batch['action'] must be (B, horizon, A), got {tuple(na.shape)}")
            return na.float().mean(1)

    def compute_loss(self, batch):
        enc = self.obs_encoder
        rows = None
        ee_rows = ee_raw = None
        grip = grip_cmd = target = None
        act_scale = ee_scale = None
        if enc.slow:
            c = self.ksp9_train_cfg
            nxt = (self._ksp_step_host if self._ksp_step_host is not None else int(self.ksp_step.item())) + 1
            enc._ksp11_log_step = bool(self.training and log_due(nxt, int(c['log_every'])))
            prompt = batch['obs']['prompt']
            meta = prompt.get('metadata') or {}
            prompt = self._with_keyframes(prompt, meta.get(SRC_META))
            batch = dict(batch, obs=dict(batch['obs'], prompt=prompt))
            if enc.corr_aux:
                rows = self._corr_rows(batch)
            if getattr(enc, 'need_e', enc.readout_offset):   # v11.2: the label rows (training with labels) + the raw
                ee_rows = self._ee_label_rows(batch)          # ee_pos; v13: also for the servo (readout_offset off)
                ee_raw = ee_raw_of(batch['obs'])
            if getattr(enc, 'servo_gated', getattr(enc, 'servo13_on', False)):   # v13 / v14: the raw gripper width
                grip = grip_width_of(batch['obs'])                                # (phase), the L_servo target
                if grip is None:
                    raise ValueError(f'ksp11 servo_version {enc.servo_version}: the batch obs has no {GRIP_KEY!r} (the '
                                     'gripper phase)')
                target = self._servo13_target(batch)
                a = batch['action']                           # the raw gripper command of the first action step (diag)
                grip_cmd = (a[:, 0, -1].detach().double().cpu().numpy() if torch.is_tensor(a)
                            else np.asarray(a, np.float64)[:, 0, -1])
            if getattr(enc, 'servo14_on', False):             # v14: the action normaliser's linear scale
                act_scale = self._servo_action_scale()
            if getattr(enc, 'ee_frame_on', False):            # v17: the ee_pos normaliser's linear scale
                ee_scale = self._ee_obs_scale()
        if any(str(k).startswith(CORR_ROW_PREFIX) for k in batch):        # labels never reach BPP  # FABLE-REVIEW
            batch = {k: v for k, v in batch.items() if not str(k).startswith(CORR_ROW_PREFIX)}
        if any(str(k).startswith(EE_ROW_PREFIX) for k in batch):          # v11.2: nor the end-effector rows
            batch = {k: v for k, v in batch.items() if not str(k).startswith(EE_ROW_PREFIX)}
        enc._corr_rows, enc._corr_out = rows, None
        enc._ee_rows, enc._ee_raw = ee_rows, ee_raw
        # v12: the gate target requested for this call (gate_mode v12; eval-mode validation losses too, as L_corr), the
        # servo shift of this call's read only                                                          # FABLE-REVIEW
        enc._gate_loss_on, enc._gate_out = bool(enc.slow and getattr(enc, 'gate_mode', 'v11') == 'v12'), None
        enc._servo_phi = enc._servo_shift = None
        # v13: the phase / target / command of this call only (None with servo_version v12 / servo off)
        enc._grip_raw, enc._grip_cmd, enc._servo_target = grip, grip_cmd, target
        enc._servo_out = enc._servo_eps = None
        if getattr(enc, 'servo14_on', False):
            enc._act_scale = act_scale
        if getattr(enc, 'ee_frame_on', False):
            enc._ee_scale = ee_scale
        try:
            loss = super().compute_loss(batch)
        finally:
            enc._corr_rows = None
            enc._ee_rows = enc._ee_raw = None
            enc._gate_loss_on = False
            enc._servo_phi = enc._servo_shift = None
            enc._grip_raw = enc._grip_cmd = enc._servo_target = None
            enc._servo_eps = None
            if getattr(enc, 'servo14_on', False):
                enc._act_scale = None
            if getattr(enc, 'ee_frame_on', False):
                enc._ee_scale = None
        out, enc._corr_out = enc._corr_out, None
        if out is not None:                           # spec §2.9: L = L_diff + lambda_corr L_corr (eval too)  # FABLE-REVIEW
            loss = loss + float(self.ksp11_train_cfg.get('corr_weight', C.DEFAULT_TRAIN11['corr_weight'])) * out['l_corr']
        gout, enc._gate_out = enc._gate_out, None
        if gout is not None:                          # v12 Part B: L += gate_weight L_gate
            loss = loss + float(self.ksp11_train_cfg.get('gate_weight', C.DEFAULT_TRAIN11['gate_weight'])) * gout['l_gate']
        sout, enc._servo_out = getattr(enc, '_servo_out', None), None
        if sout is not None:                          # v13 Part D: L += servo_weight L_servo (eval too, as L_corr)
            w = float(self.ksp11_train_cfg.get('servo_weight', C.DEFAULT_TRAIN11['servo_weight']))
            if w > 0.0:                               # servo_weight 0: logged, not trained by it     # FABLE-REVIEW
                loss = loss + w * sout['l_servo']
        return loss


__all__ = ['KSP11ObsEncoder', 'KSP11Policy', 'KF_META', 'KSP11_PREFIX', 'EE_PX', 'EE_VIS', 'EE_KEY', 'ee_raw_of',
           'KNOCKOUTS', 'GRIP_KEY', 'grip_width_of']
