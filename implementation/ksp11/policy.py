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
KSP11Policy(ksp10.policy.KSP10Policy)
    Normalises the key-frame images of the ksp11_kf block with the prompt normaliser (as the 1 Hz prompt frames), adds
    the augmentation map (batch metadata ksp9_src_chunk, stripped before the encoder by strip_ksp9) and delegates to
    KSP10Policy (L_diff only); train log ksp11_train_log.rank<r>.jsonl with the slow-path diagnostics (spec §3.4).
Spec: docs/collaboration/design/v11_spec.md; brief: docs/collaboration/experiments/KSP11_IMPLEMENTATION_BRIEF.md.
Choices made by Opus are marked FABLE-REVIEW.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ksp9.policy import log_due
from ksp10.policy import KSP10ObsEncoder, KSP10Policy

from . import config as C
from . import keyframes as KF
from . import spatial as SP
from .matcher import SlowPathway

KSP11_PREFIX = 'ksp11_'
KF_META = 'ksp11_kf'                     # prompt metadata key of the key-frame block (keyframes.pack_events)
SRC_META = 'ksp9_src_chunk'
NO_DECAY_NAMES = ('a_1', 'a_2', 'log_tau', 'alpha', 'beta', 'queries')
KIND_NAMES = KF.KINDS[:-1]               # without 'query'
SLOW_SEED_SALT = 0x5EED11                # FABLE-REVIEW: slow-path RNG stream = initial_seed + salt + 7919 rank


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
            self.ksp11_slow = SlowPathway(cfg, self.ksp11_spatial.dim, D, perceiver_heads=H, dropout=self.p_drop)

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

    def _kf_block(self, prompt: dict, device) -> dict:
        meta = prompt.get('metadata', {}) or {}
        blk = meta.get(KF_META) if isinstance(meta, dict) else None
        if blk is None:
            raise ValueError(f'ksp11 slow pathway needs prompt metadata {KF_META!r} (ksp11.data.KSP11Dataset at '
                             'training, ksp11.eval.attach_keyframes at evaluation)')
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
        Fp = KF.footprints(D_ch, cands, phase, n_patches=KF.GRID_FULL ** 2, mode='v11_0')
        if pool:
            Fp = KF.pool_footprints(Fp, KF.GRID_FULL, grid)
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
                    native_steps=[None if c['step'] is None else int(c['step']) for c in cands])
        return dict(views=[vA, vW], g=g, log_g=log_g, wrist_idx=widx, kinds=kinds, chunks=chunks, p=p_c, F=F_t,
                    cands=cands, info=info)

    # ------------------------------------------------------------------------------------------- read
    def read(self, receding: dict, comp: dict, *, mask: Optional[torch.Tensor] = None, need_weights: bool = False,
             average_attn_weights: bool = False, use_ema: bool = False, world=None, world_prev=None, has_prev=None):
        out, meta, loc = super().read(receding, comp, mask=mask, need_weights=need_weights,
                                      average_attn_weights=average_attn_weights, use_ema=use_ema, world=world,
                                      world_prev=world_prev, has_prev=has_prev)
        if not self.slow:
            return out, meta, loc
        kf = comp['kf']
        p_t = None
        if loc is not None and loc.get('p_t_used') is not None:
            p_t = torch.as_tensor(np.asarray(loc['p_t_used'], np.float64), device=out.device, dtype=torch.float32)
        log_now = (not self.training) or bool(getattr(self, '_ksp11_log_step', True))
        want = bool(need_weights or log_now)
        with self._slow_rng(out.device):
            cur = dict(A=self._phi(receding[self.world_key][:, -1], self.world_key, is_prompt=False),
                       W=(self._phi(receding[self.wrist_key][:, -1], self.wrist_key, is_prompt=False)
                          if self.wrist_on else None))
            res = self.ksp11_slow(kf, cur, p_t, want_weights=want, timer=self._timed)
        Z, R = res['Z'], res['R']
        out = torch.cat([out, Z.reshape(Z.shape[0], -1).to(out.dtype), R.reshape(R.shape[0], -1).to(out.dtype)], 1)
        if log_now:                                   # flat ksp11_* keys in meta (and in the eval trace)
            tr = self._slow_trace(kf, res)
            meta.update(tr)
            if self.training:
                self._slow_diag = self._slow_diag_from(kf, tr)
        return out, meta, loc

    def _slow_trace(self, kf: dict, res: dict) -> dict:
        g1, g2 = res['gammas']
        vA, vW = res['views']
        tr = dict(ksp11_gates=np.asarray([float(g1), float(g2)], np.float32),
                  ksp11_a=np.asarray([float(self.ksp11_slow.a_1), float(self.ksp11_slow.a_2)], np.float32),
                  ksp11_g=kf['g'].detach().float().cpu().numpy(), ksp11_kind=kf['kinds'].detach().cpu().numpy(),
                  ksp11_chunk=np.asarray(kf['chunks'], np.int64), ksp11_budget=bool(kf['info']['budget']),
                  ksp11_n_transit=int(kf['info']['n_transit']), ksp11_n_events=int(kf['info']['n_events']))
        for v, suffix in ((vA, ''), (vW, '_w')):
            if v is None:
                continue
            if v.get('kappa') is not None:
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
        budget, candidate / transit-run / event counts."""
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
            if 'ksp11_kappa' in tr:
                d[f'ksp11_kappa_{name}'] = float(tr['ksp11_kappa'][:, sel].mean())
            if 'ksp11_attn_kind' in tr:
                d[f'ksp11_attn_{name}'] = float(tr['ksp11_attn_kind'][:, j].mean())
        return d

    # ------------------------------------------------------------------------------------------- training / eval
    def forward_train(self, nobs: dict, **kw):
        self._t_slow = {}
        self._slow_diag = {}
        cond, diag = super().forward_train(nobs, **kw)
        diag.update(self._slow_diag)
        diag.update({f'ksp11_t_{k}': v for k, v in self._t_slow.items()})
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
        self.ksp11_zeroed_cond_layers = 0
        if C.zero_init_new_cond(enc.ksp11_cfg):
            lay = enc.cond_layout()
            self.ksp11_zeroed_cond_layers = zero_new_cond_columns(self.model, int(lay['slow']) + int(lay['explicit']))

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
        camera) and the augmentation map added (block src_map <- ksp9_src_chunk). Never mutates the input."""
        enc = self.obs_encoder
        meta = dict(prompt.get('metadata') or {})
        blk = meta.get(KF_META)
        if blk is None or not enc.slow:
            return prompt
        blk = dict(blk)
        norm = self.normalizer.get_prompt_normalizer()
        for field, key in (('agentview', enc.world_key), ('wrist', enc.wrist_key)):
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

    def compute_loss(self, batch):
        enc = self.obs_encoder
        if enc.slow:
            c = self.ksp9_train_cfg
            nxt = (self._ksp_step_host if self._ksp_step_host is not None else int(self.ksp_step.item())) + 1
            enc._ksp11_log_step = bool(self.training and log_due(nxt, int(c['log_every'])))
            prompt = batch['obs']['prompt']
            meta = prompt.get('metadata') or {}
            prompt = self._with_keyframes(prompt, meta.get(SRC_META))
            batch = dict(batch, obs=dict(batch['obs'], prompt=prompt))
        return super().compute_loss(batch)


__all__ = ['KSP11ObsEncoder', 'KSP11Policy', 'KF_META', 'KSP11_PREFIX']
