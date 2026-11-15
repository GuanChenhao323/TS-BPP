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
from ksp10.policy import KSP10ObsEncoder, KSP10Policy

from . import config as C
from . import keyframes as KF
from . import spatial as SP
from .matcher import Correspondence, ROnlyPathway, SlowPathway
from .history import HISTORY_KEY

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
NO_DECAY_NAMES = ('a_1', 'a_2', 'log_tau', 'alpha', 'beta', 'queries',
                  'state_token', 'slot_queries', 'null_key')
KIND_NAMES = KF.KINDS[:-1]               # without 'query'
SLOW_SEED_SALT = 0x5EED11                # FABLE-REVIEW: slow-path RNG stream = initial_seed + salt + 7919 rank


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
        self.r_only = C.r_only(cfg)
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
        self._history_rng_state = None
        self._r_history = None
        self.history_r = cfg['r_selection'] == 'short_history'
        self._export_chunk_tokens = self.history_r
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
        self.corr_camera_P, self.corr_camera_size = None, SP.LABEL_FRAME
        self._ee_rows = None                      # set by KSP11Policy.compute_loss: the batch's ksp11_ee_* label rows
        # set by KSP11Policy.compute_loss / predict_action: the RAW ee_pos (B, 3) - the policy holds the normaliser, the
        # encoder only receives the normalised obs (stash per call rather than un-normalising here)   # FABLE-REVIEW
        self._ee_raw = None
        self._ee_diag: Dict[str, float] = {}
        if self.readout_offset:
            ee = (shape_meta.get('obs') or {}).get(EE_KEY)
            if ee is None or [int(x) for x in ee.get('shape', [])] != [3]:
                raise ValueError(f'ksp11 readout_offset on needs the proprioceptive {EE_KEY!r} (shape [3]) in '
                                 f'shape_meta obs')
            self.corr_camera_P, self.corr_camera_size = SP.load_camera(cfg['corr_camera'])
            _info_once(self, 'camera', f"ksp11 readout_offset on: corr_camera {cfg['corr_camera']} (image_size "
                                       f'{self.corr_camera_size}, P row 0 {np.round(self.corr_camera_P[0], 3).tolist()})')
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
            # Isolate all new modules so the subsequent native U-Net sees L2's RNG stream.
            with torch.random.fork_rng(devices=[]) if self.r_only else contextlib.nullcontext():
                self.ksp11_spatial = SP.FrozenSpatialBackbone(cfg['spatial_backbone'], cfg['spatial_weights'],
                                                              int(cfg['spatial_input']))
                H = int(self.prompt_with_obs_decoder.layers[0].self_attn.num_heads)
                self.ksp11_slow = (ROnlyPathway(cfg, self.ksp11_spatial.dim, D) if self.r_only else
                                  SlowPathway(cfg, self.ksp11_spatial.dim, D, perceiver_heads=H, dropout=self.p_drop))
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
        return dict(l2=self.l2_dim, slow=0 if self.r_only else int(self.ksp11_cfg['perceiver_queries']) * D,
                    explicit=2 * int(self.ksp11_cfg['explicit_max']) * D)

    def set_stage(self, stage: int) -> None:
        super().set_stage(stage)
        sp = getattr(self, 'ksp11_spatial', None)
        if sp is not None:                        # Phi is frozen everywhere (spec §2.7), also after a warm start
            for p in sp.parameters():
                p.requires_grad_(False)
            sp.eval()

    @contextlib.contextmanager
    def _slow_rng(self, device, *, history: bool = False):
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
            state_key = '_history_rng_state' if history else '_slow_rng_state'
            st = getattr(self, state_key)
            if st is None or (cuda and st[1] is None):
                seed = (int(torch.initial_seed()) + SLOW_SEED_SALT + 7919 * _rank()
                        + (0x485253 if history else 0)) % (2 ** 63)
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
                setattr(self, state_key, (torch.get_rng_state(),
                                         torch.cuda.get_rng_state(device) if cuda else None))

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
        return out

    # ------------------------------------------------------------------------------------------- prompt side
    def compile_prompt(self, prompt: dict, *, stochastic: bool, content: bool = True) -> dict:
        comp = super().compile_prompt(prompt, stochastic=stochastic, content=content)
        if self.slow and content:
            dev = prompt['obs'][self.world_key].device
            with self._slow_rng(dev):
                comp['kf'] = self._compile_keyframes(prompt, comp)
                if self.history_r:
                    self._compile_r_memory(comp)
        return comp

    def _compile_r_memory(self, comp: dict) -> None:
        kf = comp['kf']
        h = comp['chunk_tokens']
        orders = torch.as_tensor(KF.structural_event_order(kf['cands'], self.chunk_n),
                                  device=h.device, dtype=torch.long)
        chunks = torch.as_tensor(kf['chunks'], device=h.device, dtype=torch.long)
        memory = []
        for view, cv in enumerate(kf['corr']['views']):
            ids = cv['cand_t']
            cross = self.ksp11_slow.corr.cross_image
            if cross is not None and cv['keys'] is not None:
                # Semantic identity stays at the candidate chunk, including when
                # its destination image is taken from an earlier run_start.
                cv['keys']['context'] = cross.make_context(h[chunks[ids]], cv['kinds'], view)
            memory.append(self.ksp11_slow.history_reader.compile_memory(
                h[chunks[ids]], cv['region'], cv['kinds'], ids, orders[ids], view))
        kf['r_memory'] = memory
        kf['info'].update(r_selection='short_history', r_history_frames=self.ksp11_cfg['r_history_frames'],
                          r_history_seconds=self.ksp11_cfg['r_history_seconds'],
                          r_event_order=orders.detach().cpu().tolist())

    def _history_state(self, drop=None):
        history = self._r_history
        if history is None:
            raise ValueError('short_history R needs ksp11_history observations, offsets and valid mask')
        tok = self.obs_encoder
        encoder = tok.receding_obs_encoder
        names = list(encoder.get_obs_names(rgb_keys=tok.current_obs_rgb_keys,
                                           low_dim_keys=tok.current_obs_low_dim_keys))
        valid = history['valid'].bool()
        B, L = valid.shape
        # One native encoder call gives the whole window consistent augmentation;
        # no fake padding frame enters the visual backbone.
        selected = {key: history['obs'][key][valid].unsqueeze(1) for key in names}
        with torch.no_grad():
            packed, _ = encoder(selected, rgb_keys=tok.current_obs_rgb_keys,
                                 low_dim_keys=tok.current_obs_low_dim_keys)
        if packed.shape[1:] != (1, len(names), int(self.n_emb_ksp9)):
            raise ValueError('short_history requires native per-frame modality tokens')
        features = packed.new_zeros(B, L, len(names), int(self.n_emb_ksp9))
        features[valid] = packed[:, 0]
        if drop is not None:
            features[drop, :, names.index(self.world_key)] = 0
        return self.ksp11_slow.history_reader.encode_history(features, history['offsets'], valid)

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
        if self.r_only:
            cands = [c for c in cands if c['kind'] in KF.EXPLICIT_KINDS]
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
        if self.r_only:
            Wp = comp.get('Wp')
            changes = KF.patch_change_norms(Wp.detach().float().cpu().numpy()) if Wp is not None else None
            footprint = KF.footprints(changes, cands, phase, n_patches=KF.GRID_FULL ** 2,
                                      mode=self.footprint_rule, tau_hold=self.footprint_tau_hold)
            corr = self._compile_corr(prompt, blk, cands, kinds, footprint, wsel, phase, rows, frames, hw, n, dev)
            info = dict(C=Cn, C_wrist=len(wsel), budget=False, grid=self.corr_grid,
                        n_transit=len(KF.transit_runs(phase)), n_events=int(blk['n_events']),
                        tokens=(Cn + len(wsel)) * self.corr_grid ** 2,
                        kinds=[c['kind'] for c in cands], chunks=chunks.tolist(), p=p_c.tolist(),
                        native_steps=[c['step'] for c in cands], z_source='off', r_only=True,
                        r_slots_per_view=int(cfg['explicit_max']))
            info.update(corr['info'])
            return dict(kinds=kinds, chunks=chunks, cands=cands, info=info, corr=corr,
                        wrist_idx=torch.as_tensor(wsel, dtype=torch.long, device=dev))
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
        return dict(views=[vA, vW], g=g, log_g=log_g, wrist_idx=widx, kinds=kinds, chunks=chunks, p=p_c, F=F_t,
                    cands=cands, info=info, corr=corr)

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
            raise ValueError(f'ksp11 readout_offset on: no end-effector position for this call (KSP11Policy.compute_loss '
                             f'/ predict_action hand the raw {EE_KEY} over; a direct encoder call needs '
                             'encoder.set_ee_pos(raw ee_pos))')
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
        # v11.2 Part B: the rows whose agentview tokens the tokenizer hook zeroes inside the parent's read (None: no
        # dropout this call; nothing drawn)
        drop = self._draw_obs_dropout(receding)
        self._obs_drop_mask, self._obs_drop_hits = drop, 0
        try:
            out, meta, loc = super().read(receding, comp, mask=mask, need_weights=need_weights,
                                          average_attn_weights=average_attn_weights, use_ema=use_ema, world=world,
                                          world_prev=world_prev, has_prev=has_prev)
        finally:
            self._obs_drop_mask = None
        if drop is not None:                      # the hook must have rewritten exactly the one tokenizer call: a
            if self._obs_drop_hits != 1:          # dropout that silently did not happen is an error   # FABLE-REVIEW
                raise RuntimeError(f'ksp11 obs_dropout: the tokenizer output was rewritten {self._obs_drop_hits} times '
                                   'in this read (expected 1: is the forward hook installed?)')
            self._obs_drop_diag = dict(obs_dropout_frac=float(drop.float().mean()) if drop.numel() else 0.0)
        if not self.slow:
            return out, meta, loc
        kf = comp['kf']
        p_t = None
        if loc is not None and loc.get('p_t_used') is not None:
            p_t = torch.as_tensor(np.asarray(loc['p_t_used'], np.float64), device=out.device, dtype=torch.float32)
        log_now = (not self.training) or bool(getattr(self, '_ksp11_log_step', True))
        want = bool(need_weights or log_now)
        # v11.2 Part A: the end effector of every current row (deterministic: labels / camera, no random number)
        ee = self._ee_point(int(out.shape[0]), out.device) if self.readout_offset else None
        history_state = None
        if self.history_r:
            with self._slow_rng(out.device, history=True), self._timed('history'):
                history_state = self._history_state(drop)
        with self._slow_rng(out.device):
            if self.r_only:
                res = self.ksp11_slow(kf, self._corr_current(receding, kf), history_state,
                                      reference=out, timer=self._timed, ee=ee)
            else:
                cur = dict(A=self._phi(receding[self.world_key][:, -1], self.world_key, is_prompt=False),
                           W=(self._phi(receding[self.wrist_key][:, -1], self.wrist_key, is_prompt=False)
                              if self.wrist_on else None))
                cur_corr = self._corr_current(receding, kf) if self.corr_on else None
                res = self.ksp11_slow(kf, cur, p_t, want_weights=want, timer=self._timed, cur_corr=cur_corr, ee=ee,
                                      history_state=history_state)
        res['ee'] = ee
        if self.corr_aux and self._corr_rows is not None:
            self._corr_aux(kf, res)
        Z, R = res['Z'], res['R']
        ko = getattr(self, 'ksp11_knockout', 'none')    # EXEC-FIX (Fable 90a2a23 item 4b): eval-only slot knockout
        if ko in ('Z', 'both'):
            Z = torch.zeros_like(Z)
        if ko in ('R', 'both'):
            R = torch.zeros_like(R)
        out = torch.cat([out, Z.reshape(Z.shape[0], -1).to(out.dtype), R.reshape(R.shape[0], -1).to(out.dtype)], 1)
        if log_now:                                   # flat ksp11_* keys in meta (and in the eval trace)
            tr = self._slow_trace(kf, res)
            meta.update(tr)
            if self.training:
                self._slow_diag = self._slow_diag_from(kf, tr)
        return out, meta, loc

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
                  ksp11_a=np.asarray([float(g1), float(g2)] if self.r_only else
                                     [float(self.ksp11_slow.a_1), float(self.ksp11_slow.a_2)], np.float32),
                  ksp11_g=(np.full(len(kf['kinds']), np.nan, np.float32) if self.r_only else
                           kf['g'].detach().float().cpu().numpy()),
                  ksp11_r_only=self.r_only, ksp11_kind=kf['kinds'].detach().cpu().numpy(),
                  ksp11_chunk=np.asarray(kf['chunks'], np.int64), ksp11_budget=bool(kf['info']['budget']),
                  ksp11_n_transit=int(kf['info']['n_transit']), ksp11_n_events=int(kf['info']['n_events']))
        if res.get('ee') is not None:  # v11.2 readout_offset: the end effector the offsets were taken from  # FABLE-REVIEW
            tr['ksp11_e'] = res['ee'][0].detach().float().cpu().numpy()
            tr['ksp11_e_valid'] = res['ee'][1].detach().cpu().numpy().astype(bool)
        n_view = (len(kf['kinds']), len(kf['wrist_idx']))
        for i, (v, suffix) in enumerate(((vA, ''), (vW, '_w'))):
            if v is None:
                continue
            for name in ('r_weights', 'r_candidate_ids', 'r_order', 'r_candidate_valid'):
                if v.get(name) is not None:
                    tr['ksp11_' + name + suffix] = v[name].detach().cpu().numpy()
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
                elif suffix == '' or self.r_only:  # empty R-only views retain the configured invalid slots
                    nan = np.full((B, n_view[i]), np.nan, np.float32)
                    tr['ksp11_kappa' + suffix] = nan
                    tr['ksp11_m' + suffix] = np.full((B, n_view[i], 2), np.nan, np.float32)
                    tr['ksp11_m_hard' + suffix] = np.full((B, n_view[i], 2), np.nan, np.float32)
                    tr['ksp11_H' + suffix] = nan.copy()
                    tr['ksp11_valid' + suffix] = np.zeros((B, self.ksp11_slow.n_slots), bool)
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
        if self.history_r and self._r_history is not None:
            tr['ksp11_history_valid'] = self._r_history['valid'].detach().cpu().numpy()
            tr['ksp11_history_offsets'] = self._r_history['offsets'].detach().float().cpu().numpy()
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
            if not self.r_only:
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
        for suffix in ('', '_w'):
            weights = tr.get('ksp11_r_weights' + suffix)
            if weights is not None:
                d['ksp11_r_null_mass' + suffix] = float(weights[..., -1].mean())
                d['ksp11_r_entropy' + suffix] = float(
                    -(weights * np.log(np.maximum(weights, 1e-12))).sum(-1).mean())
        if 'ksp11_history_valid' in tr:
            d['ksp11_history_frames'] = float(tr['ksp11_history_valid'].sum(-1).mean())
        return d

    # ------------------------------------------------------------------------------------------- training / eval
    def forward_train(self, nobs: dict, **kw):
        self._t_slow = {}
        self._slow_diag = {}
        self._corr_out = None
        self._obs_drop_diag, self._ee_diag = {}, {}          # v11.2 (empty with both switches off)
        cond, diag = super().forward_train(nobs, **kw)
        diag.update(self._slow_diag)
        diag.update({f'ksp11_t_{k}': v for k, v in self._t_slow.items()})
        diag.update(self._obs_drop_diag)
        diag.update(self._ee_diag)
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


def expand_l2_cond_columns(unet, extra: int) -> None:
    """Keep every native L2 weight/bias and its RNG consumption; append zero R columns."""
    count = 0
    for name, layer in list(unet.named_modules()):
        if not name.endswith('cond_encoder.1') or not isinstance(layer, torch.nn.Linear):
            continue
        devices = [layer.weight.device.index] if layer.weight.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            widened = torch.nn.Linear(layer.in_features + extra, layer.out_features,
                                      bias=layer.bias is not None, device=layer.weight.device, dtype=layer.weight.dtype)
        with torch.no_grad():
            widened.weight.zero_()
            widened.weight[:, :layer.in_features].copy_(layer.weight)
            if layer.bias is not None:
                widened.bias.copy_(layer.bias)
        parent, leaf = name.rsplit('.', 1)
        unet.get_submodule(parent)._modules[leaf] = widened
        count += 1
    if not count:
        raise ValueError('R-only requires native U-Net cond_encoder.1 Linear layers')


class KSP11Policy(KSP10Policy):
    def __init__(self, *args, ksp11_train: Optional[dict] = None, ksp10_train: Optional[dict] = None, **kwargs):
        train = ksp11_train if ksp11_train is not None else ksp10_train
        train10, train11 = C.split_train(C.resolve_train(train))      # KSP10Policy validates its own keys only
        encoder = kwargs.get('obs_encoder')
        if encoder is None:
            encoder = next((a for a in args if isinstance(a, KSP11ObsEncoder)), None)
        only = encoder is not None and encoder.r_only
        if encoder is not None and encoder.corr_mode == 'action_cross' and float(train11['corr_weight']) != 0.0:
            raise ValueError('action_cross is action-loss-only and requires corr_weight=0')
        if only and float(train11.get('obs_dropout', 0.0)) != 0.0:
            raise ValueError('R-only requires obs_dropout=0 to preserve the L2 observation path')
        extra_tokens = encoder.n_slow if only else 0
        if only:
            encoder.n_slow = 0
        try:
            super().__init__(*args, ksp10_train=train10, **kwargs)
        finally:
            if only:
                encoder.n_slow = extra_tokens
        if only:
            extra = extra_tokens * int(encoder.n_emb_ksp9)
            expand_l2_cond_columns(self.model, extra)
            self.obs_feature_dim += extra
        self.ksp11_train_cfg = train11
        if not isinstance(self.obs_encoder, KSP11ObsEncoder):
            raise ValueError('KSP11Policy needs a KSP11ObsEncoder')
        enc = self.obs_encoder
        self.ksp11_zeroed_cond_layers = 0
        if C.zero_init_new_cond(enc.ksp11_cfg):
            lay = enc.cond_layout()
            self.ksp11_zeroed_cond_layers = zero_new_cond_columns(self.model, int(lay['slow']) + int(lay['explicit']))
        # v11.2 Part B (spec §2.10 (b)): the agentview-feature dropout of BPP's current-observation tokens (training
        # only; nothing is installed with obs_dropout 0). Installed after BPP's output_shape() dummy pass
        p = float(train11.get('obs_dropout', 0.0))
        if p > 0.0:
            enc.set_obs_dropout(p)

    def cond_layout(self) -> dict:
        return self.obs_encoder.cond_layout()

    def _normalize_history(self, history):
        if history is None:
            return None
        return dict(obs=self.normalizer.normalize(history['obs']),
                    valid=history['valid'], offsets=history['offsets'])

    def reset(self, action_exec_horizon=None):
        enc = getattr(self, 'obs_encoder', None)
        if enc is not None:
            enc._r_history = None
        return super().reset(action_exec_horizon=action_exec_horizon)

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
        return dict(prompt, metadata=meta)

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
        history = obs_dict.get(HISTORY_KEY)
        if HISTORY_KEY in obs_dict:
            obs_dict = {k: v for k, v in obs_dict.items() if k != HISTORY_KEY}
        enc._r_history = self._normalize_history(history) if enc.history_r else None
        enc._ee_raw = ee_raw_of(obs_dict) if enc.readout_offset else None
        try:
            return super().predict_action(obs_dict, **kw)
        finally:
            enc._ee_raw = None
            enc._r_history = None

    def _step_log(self, record: Dict) -> None:
        """KSP10Policy logs loss = L_diff; with the auxiliary correspondence loss of this step (corr: learned_aux +
        labels) the record carries the total loss, l_corr, corr_valid_frac, corr_n_valid, corr_n_valid_dst (v11.1b:
        labelled destination entries) and corr_weight."""
        record = dict(record, **getattr(self, '_action_mix_diag', {}))
        out = getattr(self.obs_encoder, '_corr_out', None)
        if out is not None:
            w = float(self.ksp11_train_cfg.get('corr_weight', C.DEFAULT_TRAIN11['corr_weight']))
            l_corr = out['l_corr'].detach()
            record = dict(record, l_corr=l_corr, corr_valid_frac=float(out['valid_frac']),
                          corr_n_valid=int(out['n_valid']), corr_n_valid_dst=int(out.get('n_valid_dst', 0)),
                          corr_weight=w)
            record['loss'] = record['loss'] + w * l_corr
        super()._step_log(record)

    def _diffusion_sample_diagnostic(self, per_step, feasible):
        mask = getattr(self, '_query_aug_mask', None)
        self._action_mix_diag = {}
        if self.obs_encoder.corr_mode != 'action_cross' or mask is None:
            return
        mask = torch.as_tensor(mask, device=per_step.device, dtype=torch.bool).repeat_interleave(
            self.train_diffusion_n_samples)
        values = per_step.mean(-1) if feasible is None else (
            (per_step * feasible).sum(-1) / feasible.sum(-1).clamp_min(1.0))
        valid = torch.ones_like(mask) if feasible is None else feasible.sum(-1) > 0
        for name, selected in (('natural', ~mask & valid), ('aug', mask & valid)):
            self._action_mix_diag['action_' + name + '_n'] = int(selected.sum())
            if selected.any():
                self._action_mix_diag['action_' + name + '_mse'] = float(values[selected].mean())
        self._action_mix_diag['auxiliary_loss_enabled'] = False

    def compute_loss(self, batch):
        enc = self.obs_encoder
        self._query_aug_mask = (batch.get('metadata') or {}).get('ksp11_query_is_aug')
        history = batch.get(HISTORY_KEY)
        if HISTORY_KEY in batch:
            batch = {k: v for k, v in batch.items() if k != HISTORY_KEY}
        rows = None
        ee_rows = ee_raw = None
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
            if enc.readout_offset:                # v11.2: the label rows (training with labels) + the raw ee_pos
                ee_rows = self._ee_label_rows(batch) if enc.corr_mode != 'action_cross' else None
                ee_raw = ee_raw_of(batch['obs'])
        if any(str(k).startswith(CORR_ROW_PREFIX) for k in batch):        # labels never reach BPP  # FABLE-REVIEW
            batch = {k: v for k, v in batch.items() if not str(k).startswith(CORR_ROW_PREFIX)}
        if any(str(k).startswith(EE_ROW_PREFIX) for k in batch):          # v11.2: nor the end-effector rows
            batch = {k: v for k, v in batch.items() if not str(k).startswith(EE_ROW_PREFIX)}
        enc._corr_rows, enc._corr_out = rows, None
        enc._ee_rows, enc._ee_raw = ee_rows, ee_raw
        enc._r_history = self._normalize_history(history) if enc.history_r else None
        try:
            loss = super().compute_loss(batch)
        finally:
            enc._corr_rows = None
            enc._ee_rows = enc._ee_raw = None
            enc._r_history = None
        out, enc._corr_out = enc._corr_out, None
        if out is not None:                           # spec §2.9: L = L_diff + lambda_corr L_corr (eval too)  # FABLE-REVIEW
            loss = loss + float(self.ksp11_train_cfg.get('corr_weight', C.DEFAULT_TRAIN11['corr_weight'])) * out['l_corr']
        return loss


__all__ = ['KSP11ObsEncoder', 'KSP11Policy', 'KF_META', 'KSP11_PREFIX', 'EE_PX', 'EE_VIS', 'EE_KEY', 'ee_raw_of']
