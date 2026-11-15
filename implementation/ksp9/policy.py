"""KSP v9 (TC-BPP) encoder + policy on top of the upstream BPP classes (server only: torch, timm, behavior_prompting).

KSP9ObsEncoder(PairPromptObsEncoder)
    A' prompt chunk embedding: content token p_i = BPP's attention-pooled chunk token (two camera CLS projections
       [+ absolute proprio only with prompt_proprio='absolute'] + delta-action projection); world vector w_i from the
       arm-masked agentview through the SAME agentview ViT (shared weights; prompt raw + world images go through ONE
       augmentation call, so crop and ColorJitter parameters are identical); event extractor (ksp9.events) -> tau_i;
       memory token = p_i + PE(tau_i) (prompt_pe='task') or + BPP's absolute slot (prompt_pe='absolute'). All chunks
       are kept; 4 attention sinks as BPP.
    B' stateless localisation: current world vector w_t -> comparator s_k -> pi_t, k*, rho_t -> cross-attention logit
       bias -beta d(tau_i, tau_t) on the chunk columns (sinks unbiased), the same bias in every decoder layer.
    C  untouched: the global condition has BPP's shape and feeds the unchanged diffusion U-Net.
    Degenerate switches (prompt_pe absolute, prompt_proprio absolute, bias off, world_mask off) -> every call is the
    inherited PairPromptObsEncoder code (BPP R1 numerics).
KSP9Policy(DiffusionUnetPolicy)
    L = w_diff(t) L_diff + lambda_rec L_rec + lambda_inv L_inv + L_gate + lambda_loc L_loc with the v9 curriculum
    (Stage 0: no diffusion, ViT frozen, beta = 0; Stage 1: w_diff 0.1 -> 1 over 20 %, beta = 0 for the first 10 %).
    Degenerate config: compute_loss is the inherited native loss.
Spec: docs/collaboration/design/v9_spec.md. Ambiguities resolved by Opus are marked FABLE-REVIEW.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder
from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy
from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt

from . import config as C
from . import events as E
from . import locate as L
from . import match as M
from . import plateau as Pl
from .pe import TaskPE, normalized_event_index
from .xp import to_numpy as xp_to_np
from .world import WorldFeatures, WorldProjector, fill_masked

KSP9_PREFIX = 'ksp9_'
MASK_META = 'ksp9_mask'
STAGE0_TRAINABLE = ('ksp9_world.', 'ksp9_gate.', 'ksp9_comp.')   # v9.1: ksp9_world has no parameter when fixed
STAGE0_TRAINABLE_PLATEAU = ('ksp9_world.', 'ksp9_plateau.')     # v9.2 §15.3.5: emissions, sigmas, switch logits
WORLD_META = 'ksp9_world'                                        # v9.2 robot-invisible world images of the prompt


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get('RANK', '0'))


class GateMLP(nn.Module):
    """Boundary-gate logit l_i from adjacent world vectors (ksp9.events.gate_features); no time / action input."""

    def __init__(self, d_in: int, hidden: int = 256, bias_init: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.net[-1].bias.fill_(float(bias_init))

    def forward(self, x):
        return self.net(x.to(self.net[1].weight.dtype)).squeeze(-1).float()


def strip_ksp9(batch: dict) -> dict:
    """Batch without the ksp9 side inputs (for the native code path)."""
    out = {k: v for k, v in batch.items() if not str(k).startswith(KSP9_PREFIX)}
    obs = out.get('obs')
    if isinstance(obs, dict) and isinstance(obs.get('prompt'), dict):
        prompt = dict(obs['prompt'])
        meta = prompt.get('metadata')
        if isinstance(meta, dict):
            prompt['metadata'] = {k: v for k, v in meta.items() if not str(k).startswith(KSP9_PREFIX)}
        out['obs'] = dict(obs, prompt=prompt)
    return out


SPARSE_DIAG = ('geo_dp_within', 'geo_dp_median', 'geo_overshoot', 'geo_acc', 'geo_dp_within_obj', 'K_partner')


class CachedWorld:
    """Precomputed world features (ksp9.world_cache): W (N, d_w), Wp (N, P, r) for frames the world branch would
    otherwise compute online; `sig` = sha256 digest (uint8[32]) of the cache signature, checked against the model."""

    def __init__(self, W, Wp, sig=None):
        self.W, self.Wp, self.sig = W, Wp, sig

    def to(self, device):
        return CachedWorld(torch.as_tensor(self.W).to(device), torch.as_tensor(self.Wp).to(device), self.sig)

    def __len__(self):
        return int(self.W.shape[0])


def signature_digest(sig: dict) -> np.ndarray:
    import hashlib
    return np.frombuffer(hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).digest(), np.uint8).copy()


def cat_world(a, b):
    """Concatenate two world inputs of the same kind (images or CachedWorld) along the frame axis."""
    if isinstance(a, CachedWorld):
        return CachedWorld(torch.cat([torch.as_tensor(a.W), torch.as_tensor(b.W)], 0),
                           torch.cat([torch.as_tensor(a.Wp), torch.as_tensor(b.Wp)], 0), a.sig)
    return torch.cat([torch.as_tensor(a), torch.as_tensor(b, device=torch.as_tensor(a).device)], 0)


def world_vit_digest(state: dict) -> bytes:
    """sha256 over (name, float32 bytes) of a state dict in sorted name order (§15.13 world-ViT identity)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(torch.as_tensor(state[k]).detach().float().cpu().contiguous().numpy().tobytes())
    return h.digest()


class KSP9ObsEncoder(PairPromptObsEncoder):
    """Drop-in replacement of BPP's PairPromptObsEncoder (same constructor + `ksp9` dict)."""

    def __init__(self, shape_meta: dict, obs_encoder, ksp9: Optional[dict] = None, **kwargs):
        super().__init__(shape_meta=shape_meta, obs_encoder=obs_encoder, **kwargs)
        cfg = C.resolve(ksp9)
        self.ksp9_cfg = cfg
        self.degenerate = C.is_bpp_degenerate(cfg)
        self.use_events = C.events_enabled(cfg)
        tok = self.obs_encoder
        if not self.prompt_with_obs_decoder_enabled or self.prompt_encoder_enabled:
            raise ValueError('KSP9 requires prompt_with_obs_decoder_enabled=True and prompt_encoder_enabled=False')
        if (tok.merge_prompt_tokens != 'obs_and_action' or tok.ignore_prompt_action or tok.concat_prompt_and_receding
                or tok.only_use_last_step_of_prompt or tok.cut_first_n_steps_of_prompt != 0):
            raise ValueError('KSP9 requires the BPP LIBERO/UMI prompt tokenizer setting (merge_prompt_tokens=obs_and_action)')
        if not self.attention_sink_enabled:
            raise ValueError('KSP9 requires attention sinks (use_attention_sink=true)')
        if tok.separate_prompt_and_receding_obs_encoders:
            raise ValueError('KSP9 shares the ViT between prompt and current observations')
        if self.ignore_prompt or self.p_drop_prompt_tokens > 0:
            raise ValueError('ignore_prompt / prompt token dropout are not supported with KSP9')
        vit = tok.prompt_obs_encoder
        rgb, low = vit.get_present_ordered_keys(tok.prompt_rgb_keys, tok.prompt_low_dim_keys)
        self.rgb_keys, self.low_keys = list(rgb), list(low)
        self.n_emb_ksp9 = int(self.prompt_pos_emb.shape[-1])
        self.max_chunks = int(self.prompt_pos_emb.shape[1])
        self.world_key = cfg['world_key']
        if cfg['prompt_proprio'] == 'none' and tok.pool_modality_pos_embed is not None:
            raise ValueError("prompt_proprio='none' needs use_pool_modality_pos_embed=false (BPP config)")
        if self.use_events:
            if self.world_key not in self.rgb_keys:
                raise ValueError(f'world camera {self.world_key} is not a prompt camera {self.rgb_keys}')
            model = vit.key_model_map[self.world_key]
            dv = int(getattr(model, 'num_features', getattr(model, 'embed_dim', self.n_emb_ksp9)))
            n_patches = int(model.patch_embed.num_patches)
            self.world_prefix = int(getattr(model, 'num_prefix_tokens', 1))
            if cfg['world_proj'] == 'learned_v90':
                d_w = int(cfg['d_w'])
                self.ksp9_world = WorldProjector(dv, d_w, n_patches, int(cfg['layout_channels']))
            else:
                self.ksp9_world = WorldFeatures(dv, n_patches, int(cfg['fixed_layout_dim']), int(cfg['fixed_seed']),
                                                trainable=cfg['world_proj'] == 'trainable')
                d_w = self.ksp9_world.d_out
            self.extractor = cfg['extractor']
            if self.extractor == 'plateau':
                self.ksp9_plateau = Pl.PlateauEmission(
                    3 + int(cfg['topk_change']), int(cfg['plateau_hidden']), float(cfg['plateau_log_sig_s']),
                    float(cfg['plateau_log_ratio']), float(cfg['plateau_p_pt']), float(cfg['plateau_p_tp']),
                    float(cfg['plateau_r_max']), float(np.log(cfg['plateau_sig_min'])))
                self.ksp9_comp = L.EffectComparator(d_w, int(cfg['comp_hidden']), n_extra=4)
            else:
                self.ksp9_gate = GateMLP(3 * d_w + 1 + int(cfg['topk_change']), int(cfg['gate_hidden']),
                                         float(cfg['gate_bias_init']))
                self.ksp9_comp = L.EffectComparator(d_w, int(cfg['comp_hidden']))
            self.ksp9_beta = L.BetaBias(float(cfg['beta_init']))
            # §15.13: the world branch is a frozen MEASUREMENT - its own copy of the world camera's ViT, taken at
            # construction (= the init weights the v92c Stage 0 froze), never trained, always eval / no-grad.
            # Checkpoints without it (v92c Stage 0) are filled from their (frozen) content ViT at load time.
            self.ksp9_world_vit = None
            self.world_vit_source = None
            if cfg.get('world_vit', 'frozen_copy') == 'frozen_copy':
                self.ksp9_world_vit = copy.deepcopy(vit.key_model_map[self.world_key])
                self.world_vit_source = 'construction copy of the content ViT (init weights)'
                # sha256 of the copy's weights, saved with the checkpoint: a later cleanup can drop the weights from
                # checkpoints and reload them by hash (the copy itself stays in checkpoints for now)
                self.register_buffer('ksp9_world_vit_hash', torch.as_tensor(
                    np.frombuffer(world_vit_digest(self.ksp9_world_vit.state_dict()), np.uint8).copy()))
                self._register_load_state_dict_pre_hook(self._fill_world_vit)
            self._freeze_unused_comparator()
            self.register_buffer('ksp9_coords', torch.as_tensor(E.patch_coords(self.ksp9_world.grid),
                                                                dtype=torch.float32), persistent=False)
        if cfg['prompt_pe'] == 'task':
            self.ksp9_pe = TaskPE(self.n_emb_ksp9, int(cfg['pe_k_freqs']), int(cfg['pe_rho_freqs']),
                                  float(cfg['pe_scale']))
        # runtime state (not parameters)
        self.vit_frozen = False                  # Stage 0
        self.prompt_mask: Optional[torch.Tensor] = None     # eval: (n, h, w) masks of the prompt frames
        self.current_mask: Optional[torch.Tensor] = None    # eval: (B, h, w) mask of the current agentview frame
        self.vit_input_check = False                        # §15.6.3 diagnostics: assert CLIP-normalised ViT input
        self.prompt_world: Optional[torch.Tensor] = None    # eval (v9.2): (n, 3, H, W) robot-invisible prompt frames
        self.current_world_img: Optional[torch.Tensor] = None   # eval (v9.2): (B, 3, H, W) robot-invisible current frame
        self.world_fallbacks = 0                 # invisible renders missing -> masked fallback (counted, warned)
        self.missing_mask_calls = 0
        self.allow_missing_masks = False         # plumbing smokes only; counted in missing_mask_calls
        self.ema = L.EffectEMA(int(cfg['ema_span']))
        self._w_hist: list = []                  # §15.11 eval: world vectors of the last policy calls (per episode)
        self.world_history_stride = 1            # calls per chunk of control steps (ksp9.eval.make_engine)
        self.use_ema = True
        self._cache: Optional[dict] = None
        # NOTE: no attribute named `compiled` (ksp.eval.libero_rollout.is_ksp7 keys on it)
        self.trace: Optional[dict] = None
        self.compiled_info: Optional[dict] = None

    # ------------------------------------------------------------------------------------------- helpers
    def ksp9_parameter_names(self):
        return sorted(n for n, _ in self.named_parameters() if n.startswith(KSP9_PREFIX))

    def set_stage(self, stage: int) -> None:
        """Stage 0: only the world projector, gates and comparator train (ViT and everything else frozen)."""
        self.vit_frozen = int(stage) == 0
        self.ksp9_stage = int(stage)
        if int(stage) == 0:
            if not self.use_events:
                raise ValueError('Stage 0 needs the event branch (prompt_pe=task or bias=on)')
            prefixes = STAGE0_TRAINABLE_PLATEAU if getattr(self, 'extractor', 'gates') == 'plateau' else STAGE0_TRAINABLE
            for name, p in self.named_parameters():
                p.requires_grad_(name.startswith(prefixes))
        self._freeze_unused_comparator()

    @property
    def geometric_localizer(self) -> bool:
        """§15.10.2: the plateau extractor localises geometrically (no parameters) unless localizer = 'comparator'."""
        return (getattr(self, 'extractor', 'gates') == 'plateau' and self.use_events
                and self.ksp9_cfg.get('localizer', 'geometric') == 'geometric')

    def _freeze_unused_comparator(self) -> None:
        """The comparator stays in the state dict (v92c Stage 0 checkpoints load strictly) but is frozen and unused
        with the geometric localiser, so DDP sees no unused trainable parameters. §15.13: the world ViT copy is
        always frozen (also after the Stage 1 warm start turns every parameter on)."""
        if self.geometric_localizer and hasattr(self, 'ksp9_comp'):
            for p in self.ksp9_comp.parameters():
                p.requires_grad_(False)
        if getattr(self, 'ksp9_world_vit', None) is not None:
            for p in self.ksp9_world_vit.parameters():
                p.requires_grad_(False)
            self.ksp9_world_vit.eval()
        # §15.15 (v9.5): the HSMM is fitted in Stage 0 and FIXED in Stage 1 (hsmm_trainable_stage1: on = P2 ablation)
        if (getattr(self, 'ksp9_stage', None) == 1 and hasattr(self, 'ksp9_plateau')
                and self.ksp9_cfg.get('hsmm_trainable_stage1', 'off') != 'on'):
            for p in self.ksp9_plateau.parameters():
                p.requires_grad_(False)

    def _fill_world_vit(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Load pre-hook: a checkpoint without `ksp9_world_vit.*` (v92c Stage 0, frozen content ViT) provides the
        world ViT from its content ViT of the world camera - exactly the weights its fixed features were computed
        with. Records the source."""
        dst = prefix + 'ksp9_world_vit.'
        if any(k.startswith(dst) for k in state_dict):
            self.world_vit_source = 'checkpoint ksp9_world_vit'
        else:
            src = prefix + f'obs_encoder.prompt_obs_encoder.key_model_map.{self.world_key}.'
            found = [k for k in list(state_dict) if k.startswith(src)]
            for k in found:
                state_dict[dst + k[len(src):]] = state_dict[k]
            if found:
                self.world_vit_source = f'checkpoint content ViT ({self.world_key}) copied at load'
        sub = {k[len(dst):]: v for k, v in state_dict.items() if k.startswith(dst)}
        if sub:                                      # the hash always describes the weights actually loaded
            digest = np.frombuffer(world_vit_digest(sub), np.uint8).copy()
            stored = state_dict.get(prefix + 'ksp9_world_vit_hash')
            if stored is not None and not np.array_equal(np.asarray(torch.as_tensor(stored).cpu()), digest):
                import warnings
                warnings.warn('ksp9_world_vit_hash in the checkpoint does not match its world-ViT weights; '
                              'the recomputed hash is used')
            state_dict[prefix + 'ksp9_world_vit_hash'] = torch.as_tensor(digest)

    @property
    def world_vit_hash(self) -> Optional[str]:
        h = getattr(self, 'ksp9_world_vit_hash', None)
        return None if h is None else bytes(np.asarray(h.cpu(), np.uint8)).hex()

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, 'ksp9_world_vit', None) is not None:
            self.ksp9_world_vit.eval()                      # §15.13: the measurement never runs in train mode
        return self

    @property
    def world_vit_frozen_copy(self) -> bool:
        return getattr(self, 'ksp9_world_vit', None) is not None

    def _world_vit_forward(self, x: torch.Tensor) -> torch.Tensor:
        """World-branch ViT tokens: the frozen copy (no grad, eval) or, for the P2a ablation (world_vit: shared), the
        content ViT."""
        if not self.world_vit_frozen_copy:
            return self._vit_forward(self.world_key, x)
        vit = self.obs_encoder.prompt_obs_encoder
        with torch.no_grad():
            if vit.use_vision_norm:
                x = vit.model_normalization_transform(x)
            if self.vit_input_check:
                from .diagnostics import check_vit_input
                check_vit_input(x.detach(), f'world ViT input ({self.world_key})')
            return self.ksp9_world_vit(x)

    def _world_tokens(self, img: torch.Tensor, augment: bool) -> torch.Tensor:
        return self._world_vit_forward(self._transform(self.world_key, [img], augment and self.world_augment)[0])

    def _transform(self, key: str, imgs, augment: bool):
        """Apply the camera's BPP transform to one or more image batches of equal size with IDENTICAL random
        parameters: the torch RNG state is replayed for every batch, so crop and ColorJitter draws coincide whether
        the transform samples once per call or once per image (spec §5.1: world image uses the same ColorJitter)."""
        vit = self.obs_encoder.prompt_obs_encoder
        tf = vit.key_train_transform_map[key] if (self.training and augment) else vit.key_eval_transform_map[key]
        if len(imgs) == 1:
            return [tf(imgs[0])]
        cpu = torch.get_rng_state()
        dev = imgs[0].device
        cuda = torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None
        out = []
        for j, img in enumerate(imgs):
            if j:
                torch.set_rng_state(cpu)
                if cuda is not None:
                    torch.cuda.set_rng_state(cuda, dev)
            out.append(tf(img))
        return out

    def _vit_forward(self, key: str, x: torch.Tensor) -> torch.Tensor:
        vit = self.obs_encoder.prompt_obs_encoder
        if vit.use_vision_norm:
            x = vit.model_normalization_transform(x)
        if self.vit_input_check:                             # diagnostics (--normalize prompt): fail loudly
            from .diagnostics import check_vit_input
            check_vit_input(x.detach(), f'ViT input ({key})')
        if self.vit_frozen:
            with torch.no_grad():
                return vit.key_model_map[key](x)
        return vit.key_model_map[key](x)

    def _vit_tokens(self, key: str, img: torch.Tensor, augment: bool) -> torch.Tensor:
        """img (N, 3, H, W), policy-normalised -> full ViT tokens (N, prefix + P, C)."""
        return self._vit_forward(key, self._transform(key, [img], augment)[0])

    def _cls_token(self, key: str, out: torch.Tensor) -> torch.Tensor:
        """Native CLS -> projection (tsbpp.temporal_visual / prompt_tokenizer replicate the same order)."""
        vit = self.obs_encoder.prompt_obs_encoder
        feat = vit.key_projection_map[key](vit.aggregate_feature(out))
        return feat[:, 0] if feat.dim() == 3 else feat

    def _mask_for(self, meta, n: int, device) -> Optional[torch.Tensor]:
        mask = meta.get(MASK_META) if isinstance(meta, dict) else None
        if mask is None:
            mask = self.prompt_mask
        if mask is None:
            return None
        mask = torch.as_tensor(mask, device=device)
        mask = mask.reshape(-1, *mask.shape[-2:])          # (1, n, h, w) / (n, h, w) / collated extra dims
        if mask.shape[0] != n:
            raise ValueError(f'prompt mask has {mask.shape[0]} frames, prompt has {n} chunks')
        return mask

    def _world_images(self, img: torch.Tensor, mask: Optional[torch.Tensor], world=None) -> torch.Tensor:
        """World images for the world branch: the supplied robot-invisible renders (v9.2, resized to img), else the
        arm-masked + filled image (masked mode / fallback), else the raw image (world_mask off)."""
        cfg = self.ksp9_cfg
        if world is not None:
            world = torch.as_tensor(world, device=img.device).to(img.dtype).reshape(-1, *img.shape[1:2],
                                                                                   *world.shape[-2:])
            if world.shape[0] != img.shape[0]:
                raise ValueError(f'{world.shape[0]} world images for {img.shape[0]} frames')
            if world.shape[-2:] != img.shape[-2:]:
                world = F.interpolate(world.float(), size=img.shape[-2:], mode='bilinear', align_corners=False
                                      ).to(img.dtype)
            return world
        if cfg['world_mask'] == 'off':
            return img
        if C.world_from_images(cfg):
            self.world_fallbacks += 1
            if self.world_fallbacks in (1, 10, 100, 1000):
                import warnings
                warnings.warn(f'KSP9 world_image=invisible but no robot-invisible render was supplied '
                              f'({self.world_fallbacks} times): falling back to mask + fill')
        if mask is None:
            self.missing_mask_calls += 1
            if not self.allow_missing_masks:
                raise ValueError('world_mask=on but no robot mask was supplied (prompt metadata ksp9_mask / '
                                 'encoder.prompt_mask / encoder.current_mask)')
            return img
        return fill_masked(img, mask, dilate_px=float(cfg['mask_dilate_px']), ref_px=int(cfg['mask_ref_px']),
                           fill=cfg['fill'])

    def _world_from_tokens(self, out: torch.Tensor):
        """ViT tokens of world images -> (w_bar (N, d_w) float32, LayerNormed patch features (N, P, C) float32)."""
        if out.dim() != 3:
            raise ValueError('KSP9 needs ViT token outputs (N, prefix + P, C): BPP config global_pool must be empty')
        patches = self.ksp9_world.to_grid(out[:, self.world_prefix:])
        W = self.ksp9_world(patches).float()
        if isinstance(self.ksp9_world, WorldFeatures):
            # v9.1: fixed / released head; patch features without trainable parameters (gate top-k, reg centroid)
            Wp = F.layer_norm(patches.float(), (patches.shape[-1],))
            if self.ksp9_cfg.get('patch_space', 'full') == 'proj':
                # cacheable patch space (world_cache): every patch-level quantity (top-k change, reg, change map,
                # localiser metric) in the localiser's seeded 768 -> 16 projection
                R = torch.as_tensor(self._loc_R(int(Wp.shape[-1])), device=Wp.device, dtype=torch.float32)
                Wp = torch.einsum('npc,cr->npr', Wp, R)
            return W, Wp
        if self.ksp9_cfg['world_unit_norm']:
            W = F.normalize(W, dim=-1)
        Wp = self.ksp9_world.ln(patches.to(self.ksp9_world.ln.weight.dtype)).float()
        return W, Wp

    @contextlib.contextmanager
    def host_section(self):
        """Profiling (§15.13.4 hook): wall time of host-synchronising sections (HSMM extraction / Viterbi, Hungarian
        matching, geometric localiser, online phase), CUDA-synchronised at entry and exit, on profiled steps only."""
        if not getattr(self, '_prof_on', False) or getattr(self, '_host_depth', 0) > 0:
            yield
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        self._host_depth = 1
        try:
            yield
        finally:
            self._host_depth = 0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._t_host = getattr(self, '_t_host', 0.0) + time.perf_counter() - t

    @property
    def world_augment(self) -> bool:
        """§15.12.A: the world branch uses the deterministic eval transform unless world_augment = 'on' (ablation)."""
        return self.ksp9_cfg.get('world_augment', 'off') == 'on'

    def world_vectors(self, img: torch.Tensor, mask: Optional[torch.Tensor], augment: bool, world=None):
        """World images (invisible renders or arm-masked) -> (w_bar (N, d_w), patch features (N, P, C)). `augment` is
        honoured only with world_augment = 'on': prompt, partner, query, query_prev and eval world vectors all share
        the deterministic eval transform (§15.12.A), so sigma0, the plateau chain, L_inv and the localiser see
        un-augmented world vectors."""
        if isinstance(world, CachedWorld):                       # world_cache: no ViT, same values
            self.check_cache(world)
            return torch.as_tensor(world.W, device=img.device).float(), torch.as_tensor(world.Wp, device=img.device).float()
        return self._world_from_tokens(self._world_tokens(self._world_images(img, mask, world), augment))

    def cache_signature(self) -> dict:
        from .world_cache import signature
        return signature(self.world_vit_hash, self.ksp9_cfg)

    def check_cache(self, cw) -> None:
        """Refuse a cache whose signature (world_vit_hash, head, projection, patch space, transform) differs."""
        if cw.sig is None:
            raise ValueError('cached world features without a signature digest')
        got = np.asarray(torch.as_tensor(cw.sig).reshape(-1)[-32:].cpu(), np.uint8)
        want = getattr(self, '_cache_sig_digest', None)
        if want is None:
            want = self._cache_sig_digest = signature_digest(self.cache_signature())
        if not np.array_equal(got, want):
            raise ValueError(f'world-feature cache signature differs from the model: model {self.cache_signature()} '
                             f'(world_vit_hash {self.world_vit_hash}); rebuild the cache or use world_source: online')

    def events(self, W: torch.Tensor, Wp: torch.Tensor, stochastic: bool) -> dict:
        cfg = self.ksp9_cfg
        if getattr(self, 'extractor', 'gates') == 'plateau':
            feats = Pl.window_features(W, Wp, int(cfg['topk_change']), ends=int(cfg['plateau_sigma0_ends']),
                                       floor_rel=float(cfg['plateau_sigma0_floor_rel']),
                                       x_max=float(cfg['plateau_x_max']))
            em = self.ksp9_plateau(feats)
            with self.host_section():
                ev = Pl.extract(W, em, self.ksp9_plateau.logit_pt, self.ksp9_plateau.logit_tp, Wp=Wp,
                                coords=self.ksp9_coords, Wfix=W.detach())
            ev['sigma0'] = feats['sigma0']
            ev['sigma1'] = feats.get('sigma1')                         # prompt patch top-k scale (online phase)
            ev['polyline_p'] = L.transit_polyline_p(ev['phase'], ev['k'], ev['rho'], int(ev['K_hard']))
            self._localizer_space(ev, W, Wp)
            ev['polylines'] = ev['loc_polylines']
            ev['boundaries'] = ev['edges']
            return ev
        feats = E.gate_features(W, Wp, int(cfg['topk_change']))
        la = self.ksp9_gate(feats) if W.shape[0] > 1 else W.new_zeros(0)
        return E.extract(W, la, stochastic=stochastic, cfg=dict(cfg, lambda_g=1.0), Wp=Wp, coords=self.ksp9_coords)

    # ------------------------------------------------------------------------------------------- A': compile
    def compile_prompt(self, prompt: dict, *, stochastic: bool, content: bool = True) -> dict:
        """prompt (normalised): obs {key: (1, n, ...)}, action (1, n, 20, 10) or (1, n*20, 10), metadata [ksp9_mask]."""
        cfg = self.ksp9_cfg
        tok = self.obs_encoder
        obs = prompt['obs']
        if int(obs[self.rgb_keys[0]].shape[0]) != 1:
            raise ValueError('KSP9 compiles one prompt at a time (shared-prompt batches / by-prompt evaluation)')
        n = int(obs[self.rgb_keys[0]].shape[1])
        device = obs[self.rgb_keys[0]].device
        meta = prompt.get('metadata', {}) or {}
        comp = dict(n=n)
        out_world = None
        cached_world = None
        tokens = []
        for key in self.rgb_keys:
            img = obs[key][0]
            if key == self.world_key and self.use_events:
                pw = meta.get(WORLD_META) if isinstance(meta, dict) else None
                pw = self.prompt_world if pw is None else pw
                if isinstance(pw, CachedWorld):                       # world_cache: prompt world without the ViT
                    cached_world = pw
                    if content:
                        out_c = self._vit_tokens(key, img, augment=True)
                        tokens.append(self._cls_token(key, out_c))
                    continue
                wimg = self._world_images(img, None if pw is not None else self._mask_for(meta, n, device), pw)
                if content and self.world_vit_frozen_copy:    # §15.13: content ViT (trained) + frozen world copy
                    out_c = self._vit_tokens(key, img, augment=True)
                    out_world = self._world_tokens(wimg, augment=True)       # augment honoured only if world_augment
                elif content:                                  # world_vit: shared (P2a ablation)
                    if self.world_augment:            # ablation: shared crop / jitter draw for raw and world
                        x_raw, x_world = self._transform(key, [img, wimg], augment=True)
                    else:                             # §15.12.A: content augmented (BPP), world deterministic
                        x_raw = self._transform(key, [img], augment=True)[0]
                        x_world = self._transform(key, [wimg], augment=False)[0]
                    out = self._vit_forward(key, torch.cat([x_raw, x_world], 0))
                    out_c, out_world = out[:n], out[n:]
                else:
                    out_world = self._world_tokens(wimg, augment=True)
                    continue
            elif not content:
                continue
            else:
                out_c = self._vit_tokens(key, img, augment=True)
            tokens.append(self._cls_token(key, out_c))
        if self.use_events:
            if cached_world is not None:
                W, Wp = self.world_vectors(obs[self.world_key][0][:1], None, False, world=cached_world)
                W, Wp = W.reshape(n, -1), Wp.reshape(n, *Wp.shape[-2:])
            else:
                W, Wp = self._world_from_tokens(out_world)
            ev = self.events(W, Wp, stochastic)
            # PI decision (2026-10-16, after §15.13): the extractor outputs that feed PE(tau) and the bias are
            # DETACHED - L_diff never reaches the HSMM / extractor parameters; the task coordinate is fitted only by
            # L_seq + L_static + L_inv (no labels, no action loss), so it cannot be bent towards the action head
            comp.update(W=W, Wp=Wp, ev=ev, k=torch.as_tensor(ev['k'], device=device), rho=ev['rho'].detach(),
                        k_norm=normalized_event_index(ev['m'].detach(), ev['K_hard']), K=int(ev['K_hard']))
        if not content:
            return comp
        vit = tok.prompt_obs_encoder
        if cfg['prompt_proprio'] == 'absolute':
            for key in self.low_keys:
                tokens.append(vit.key_projection_map[key](obs[key][0].reshape(n, -1)))
        modal = torch.stack(tokens, dim=1)                                          # (n, M, D)
        act = tok.action_proj(prompt['action'].reshape(1, n, -1))[0].unsqueeze(1)    # (n, 1, D)
        flat = torch.cat([modal, act.to(modal.dtype)], dim=1)
        if tok.pool_modality_pos_embed is not None:
            flat = flat + tok.pool_modality_pos_embed
        base = tok.prompt_attention_pool(flat)                                        # (n, D)
        if cfg['prompt_pe'] == 'task':
            pe = self.ksp9_pe(comp['k_norm'], comp['rho']).to(base.dtype)
            touch = self.prompt_pos_emb.sum() * 0.0
        else:
            if n > self.max_chunks:
                raise ValueError(f'prompt has {n} chunks > {self.max_chunks} absolute slots')
            pe = self.prompt_pos_emb[0, :n].to(base.dtype)
            touch = sum(p.sum() for p in self.ksp9_pe.parameters()) * 0.0 if hasattr(self, 'ksp9_pe') else 0.0
        comp['memory'] = base + pe + touch
        return comp

    # ------------------------------------------------------------------------------------------- B': read
    def current_world(self, receding: dict, mask: Optional[torch.Tensor], world=None, with_patches: bool = False):
        """w_t from the LAST current agentview frame (masked). Training: the train augmentation with its own draw
        (the native current-obs path draws its augmentation internally, so it cannot be shared with the raw current
        image; w_t only feeds the comparator); evaluation: the deterministic eval transform.     # FABLE-REVIEW"""
        img = receding[self.world_key][:, -1]
        if world is None and not self.training:
            world = self.current_world_img
        w, wp = self.world_vectors(img, None if (mask is None or world is not None) else torch.as_tensor(mask, device=img.device),
                                   augment=self.training, world=world)
        return (w, wp) if with_patches else w

    # ------------------------------------------------------------------------------------- §15.12.B metric
    def _loc_R(self, c: int) -> np.ndarray:
        cfg = self.ksp9_cfg
        key = (int(c), int(cfg['localizer_proj_dim']), int(cfg['localizer_proj_seed']))
        if getattr(self, '_loc_R_cache', None) is None or self._loc_R_cache[0] != key:
            self._loc_R_cache = (key, L.loc_projection(*key))
        return self._loc_R_cache[1]

    def loc_embed(self, W, Wp, ev) -> np.ndarray:
        """Rows in the localiser's metric: the prompt's task-weighted patch embedding (prompt weights for every row:
        prompt chunks, partner rows, query rows) or the pooled world vector."""
        if ev.get('loc_weights') is None:
            return np.asarray(xp_to_np(W), np.float64)
        if self.ksp9_cfg.get('patch_space', 'full') == 'proj':      # Wp is already R^T LN(patch)
            X = Wp.detach().float() if isinstance(Wp, torch.Tensor) else torch.as_tensor(np.asarray(Wp)).float()
            wts = torch.as_tensor(ev['loc_weights'], device=X.device, dtype=torch.float32)
            return (X * wts[None, :, None]).reshape(X.shape[0], -1).cpu().double().numpy()
        if isinstance(Wp, torch.Tensor):              # project on the device (B x P x 768 x 16 per step), then numpy
            with torch.no_grad():
                R = torch.as_tensor(ev['loc_R'], device=Wp.device, dtype=torch.float32)
                wts = torch.as_tensor(ev['loc_weights'], device=Wp.device, dtype=torch.float32)
                e = torch.einsum('npc,cr->npr', Wp.detach().float(), R) * wts[None, :, None]
            return e.reshape(e.shape[0], -1).cpu().double().numpy()
        return L.task_weighted_embed(Wp, ev['loc_R'], ev['loc_weights'])

    def _localizer_space(self, ev, W, Wp) -> None:
        with self.host_section():                     # profiling: host-synchronising section
            return self._localizer_space_impl(ev, W, Wp)

    def _localizer_space_impl(self, ev, W, Wp) -> None:
        """Prompt vertices (posterior plateau means), transit polylines and the comparator scale in the localiser's
        metric (§15.12.B). The plateau extraction itself is unchanged (pooled W)."""
        cfg = self.ksp9_cfg
        if cfg.get('localizer_metric', 'task_weighted') == 'task_weighted' and Wp is not None:
            ev['loc_R'] = self._loc_R(int(Wp.shape[-1]))
            ev['loc_weights'] = L.patch_change_weights(Wp.detach(), float(cfg['localizer_weight_floor']))
        else:
            ev['loc_R'] = ev['loc_weights'] = None
        E_ = self.loc_embed(W.detach(), None if Wp is None else Wp.detach(), ev)          # (N, D)
        gP = np.asarray(xp_to_np(ev['gP']), np.float64)                                   # (N, K)
        w = gP / (gP.sum(0, keepdims=True) + 1e-8)
        ev['loc_S'] = w.T @ E_                                                            # (K, D) plateau means
        ev['loc_polylines'] = L.transit_polylines(E_, ev['phase'], ev['k'], ev['loc_S'])
        ev['loc_scale'] = float(np.sqrt(((E_ - E_.mean(0)) ** 2).sum(-1).mean()) + 1e-12)

    def geo_localize(self, W, Wp, ev, static=None) -> dict:
        with self.host_section():                     # profiling: host-synchronising section
            return self._geo_localize_impl(W, Wp, ev, static)

    def _geo_localize_impl(self, W, Wp, ev, static=None) -> dict:
        """Geometric localisation of rows (W, Wp) against the prompt event dict ev in the localiser's metric."""
        q = self.loc_embed(W.detach(), None if Wp is None else Wp.detach(), ev)
        return L.geometric_localize(q, ev['loc_S'], ev['loc_polylines'], ev.get('polyline_p'),
                                    static=static if self.phase_aware else None,
                                    phase_mode=self.ksp9_cfg.get('localizer_phase', 'static_only'))

    # ------------------------------------------------------------------------------------- §15.11 online phase
    @property
    def phase_aware(self) -> bool:
        return (getattr(self, 'extractor', 'gates') == 'plateau' and self.use_events
                and self.ksp9_cfg.get('localizer_phase', 'static_only') != 'off')

    def online_static(self, w_t, wp_t, w_prev, wp_prev, ev) -> np.ndarray:
        with self.host_section():                     # profiling: host-synchronising section
            return self._online_static_impl(w_t, wp_t, w_prev, wp_prev, ev)

    def _online_static_impl(self, w_t, wp_t, w_prev, wp_prev, ev) -> np.ndarray:
        """Still / changing of the CURRENT rows from their last-chunk world change, scored by the prompt's own plateau
        emission model (trained MLP + sigma_s / sigma_c, sigma0 / sigma1 of the prompt): static iff e^P > e^T.
        w_prev None -> all static (episode start: no previous chunk)."""
        B = int(w_t.shape[0])
        if w_prev is None:
            return np.ones(B, bool)
        cfg = self.ksp9_cfg
        with torch.no_grad():
            f = Pl.online_features(w_t.detach().float(), w_prev.detach().float(), float(ev['sigma0']),
                                   None if wp_t is None else wp_t.detach().float(),
                                   None if wp_prev is None else wp_prev.detach().float(), ev.get('sigma1'),
                                   int(cfg['topk_change']), float(cfg['plateau_x_max']))
            em = self.ksp9_plateau(f)
        return (em['eP'] > em['eT']).detach().cpu().numpy().astype(bool)

    def online_static_rows(self, W, Wp, ev) -> np.ndarray:
        """Online phase of a demo's own chunk sequence (diagnostics): row j against row j-1; row 0 static."""
        st = np.ones(int(W.shape[0]), bool)
        if W.shape[0] > 1:
            st[1:] = self.online_static(W[1:], None if Wp is None else Wp[1:], W[:-1],
                                        None if Wp is None else Wp[:-1], ev)
        return st

    def _eval_static(self, w_t, wp_t, ev) -> np.ndarray:
        """Evaluation: a ring buffer of the executing robot's world vectors, one entry per policy call; the entry
        `world_history_stride` calls back (>= 1 chunk of control steps, set by ksp9.eval.make_engine) is the previous
        chunk. Reset per episode (prompt / reset). Not a progress memory: only the instantaneous change is used."""
        stride = max(1, int(getattr(self, 'world_history_stride', 1)))
        hist = self._w_hist
        if hist and hist[-1][0].shape != w_t.shape:
            hist.clear()
        prev = hist[-stride] if len(hist) >= stride else None
        st = self.online_static(w_t, wp_t, None if prev is None else prev[0], None if prev is None else prev[1], ev)
        hist.append((w_t.detach(), None if wp_t is None else wp_t.detach()))
        del hist[:-stride]
        return st

    def plateau_localize(self, wt: torch.Tensor, ev: dict, use_ema: bool = False, static=None, wpt=None) -> dict:
        """Spec §15.9.3 / §15.10.2: threshold-free geometric localisation (nearest point on the prompt's path -> p_t,
        k* = floor(p_t), rho_t) in Stage 0 and, by default (localizer: geometric), in Stage 1 and at evaluation.
        localizer: comparator (ablation): the comparator MLP refines it from the geometric distances / rho / p_t - k;
        k* = its first unmet event, rho_t = rho of the nearest point on polyline k* (0 on the last plateau).
                                                                                                    # FABLE-REVIEW"""
        geo = self.geo_localize(wt, wpt, ev, static)
        K = int(ev['pre'].shape[0])
        geo = self._eval_p_controls(geo, K)
        if getattr(self, 'ksp9_stage', 1) == 0 or self.geometric_localizer:
            # §15.10.2 default: no comparator, no EMA (stateless); s_k = clip(p_t - k, 0, 1) = how much of event k is
            # done (the comparator-target convention), logged in the trace
            k_star = np.asarray(geo['k_star'], np.int64)
            pi = F.one_hot(torch.as_tensor(k_star, device=wt.device), K).float()
            rho = torch.as_tensor(geo['rho_t'], device=wt.device, dtype=torch.float32)
            s = torch.as_tensor(np.clip(geo['p_t'][:, None] - np.arange(K)[None], 0.0, 1.0), device=wt.device,
                                dtype=torch.float32)
            return dict(pi=pi, k_star=k_star, rho_t=rho, p_t=geo['p_t'], s=s, s_raw=s, geo=geo)
        extra = torch.as_tensor(L.geometric_features(geo, ev.get('loc_scale', 1.0)), device=wt.device,
                                dtype=torch.float32)
        s = self.ksp9_comp(wt, ev['pre'], ev['post'], ev['reg'], extra)
        s_raw = s
        if use_ema:
            s = self.ema(s.detach())
        pi = L.first_unmet(s)
        k_star = pi.detach().argmax(1).cpu().numpy().astype(np.int64)
        B, K = len(k_star), int(s.shape[1])
        rp = geo['rho_poly']
        rho = np.where(k_star < K - 1, rp[np.arange(B), np.clip(k_star, 0, max(rp.shape[1] - 1, 0))]
                       if rp.shape[1] else 0.0, 0.0)
        return dict(pi=pi, k_star=k_star, rho_t=torch.as_tensor(rho, device=wt.device, dtype=torch.float32),
                    p_t=k_star + rho, s=s, s_raw=s_raw, geo=geo)

    def _eval_p_controls(self, geo: dict, K: int) -> dict:
        """§16.2.3 evaluation-only p_t controls: `pt_override` (oracle p_t per row from the object-state reference,
        NaN = keep the geometric value) and `pt_noise_sigma` (Gaussian noise on p_t, clipped to [0, K - 1])."""
        if self.training:
            return geo
        ov, sig = getattr(self, 'pt_override', None), float(getattr(self, 'pt_noise_sigma', 0.0) or 0.0)
        if ov is None and sig <= 0:
            return geo
        from . import baselines as BL
        p = np.asarray(geo['p_t'], np.float64).copy()
        if ov is not None and len(ov) == len(p):
            ov = np.asarray(ov, np.float64)
            p = np.where(np.isfinite(ov), np.clip(ov, 0.0, max(K - 1.0, 0.0)), p)
        if sig > 0:
            rng = self.__dict__.setdefault('_pt_rng', np.random.default_rng(int(getattr(self, 'pt_noise_seed', 0))))
            p = BL.noisy_p(p, sig, K, rng)
        k, rho = BL.split_p(p)
        k = np.clip(k, 0, max(K - 1, 0))
        return dict(geo, p_t=p, k_star=k, rho_t=np.where(k >= K - 1, 0.0, rho), p_t_geometric=geo['p_t'])

    def read(self, receding: dict, comp: dict, *, mask: Optional[torch.Tensor] = None, need_weights: bool = False,
             average_attn_weights: bool = False, use_ema: bool = False, world=None, world_prev=None,
             has_prev=None):
        cfg = self.ksp9_cfg
        prompt_receding_tokens, receding_tokens = self.obs_encoder(receding)
        B = receding_tokens.shape[0]
        S = int(self.num_attention_sink_tokens)
        memory = comp['memory'].unsqueeze(0)
        sinks = self.attention_sink_tokens.expand(1, S, -1).to(memory.dtype)
        mem = torch.cat([sinks, memory], dim=1).expand(B, -1, -1)
        bias = None
        loc = None
        if self.use_events and cfg['bias'] == 'on':
            ev = comp['ev']
            wt, wpt = self.current_world(receding, mask, world, with_patches=True)
            if getattr(self, 'extractor', 'gates') == 'plateau':
                static = None
                if self.phase_aware:                                  # §15.11 online phase of the current rows
                    if self.training:
                        static = np.ones(int(wt.shape[0]), bool)
                        if world_prev is not None and world is not None:
                            # both frames through the SAME deterministic transform (a train-augmentation draw on
                            # one side only would read as world change); one batched no-grad forward
                            with torch.no_grad():
                                img = receding[self.world_key][:, -1]
                                both = cat_world(world, world_prev)
                                wq, wpq = self.world_vectors(torch.cat([img, img], 0), None, augment=False,
                                                             world=both)
                            Bq = int(img.shape[0])
                            static = self.online_static(wq[:Bq], wpq[:Bq], wq[Bq:], wpq[Bq:], ev)
                            if has_prev is not None:
                                static = static | ~np.asarray(has_prev, bool).reshape(-1)
                    else:
                        static = self._eval_static(wt, wpt, ev)
                loc = self.plateau_localize(wt, ev, use_ema, static=static, wpt=wpt)
                loc['static'] = static
                s, s_raw = loc['s'], loc['s_raw']
            else:
                s = self.ksp9_comp(wt, ev['pre'], ev['post'], ev['reg'])                 # (B, K)
                s_raw = s
                if use_ema:
                    s = self.ema(s.detach())
                loc = L.localize(wt, s, ev['pre'], ev['post'])
            d = L.task_distance(comp['k'].float(), comp['rho'], loc['k_star'], loc['rho_t'], float(cfg['dist_a']),
                                float(cfg['dist_b']), cfg.get('distance', 'continuous'))
            if 'p_t' not in loc:
                loc['p_t'] = np.asarray(loc['k_star'], np.float64) + loc['rho_t'].detach().float().cpu().numpy()
            beta = self.ksp9_beta.beta()
            bias = torch.cat([d.new_zeros(B, S), -beta * d], dim=1)
            loc.update(s=s, s_raw=s_raw, beta=beta, d=d, w_t=wt)
        elif self.use_events:
            beta_touch = self.ksp9_beta.theta * 0.0 + sum(p.sum() for p in self.ksp9_comp.parameters()) * 0.0
            mem = mem + beta_touch
        tgt = prompt_receding_tokens + self.prompt_current_obs_pos_emb
        ret = self.prompt_with_obs_decoder(tgt=tgt, memory=mem, tgt_mask=None,
                                           memory_key_padding_mask=None if bias is None else bias.to(torch.float32),
                                           need_weights=need_weights, average_attn_weights=average_attn_weights)
        encoded, attn = ret if need_weights else (ret, None)
        out = torch.cat([receding_tokens, encoded], dim=1)
        if self.flatten_output:
            out = out.reshape(out.shape[0], -1)
        meta = {}
        if not self.flatten_output:
            meta['token_mask'] = None
        if need_weights:
            meta['prompt_with_obs_transfomer_attention_weights'] = attn[..., S:]
            meta['attention_sink_weights'] = attn[..., :S]
        return out, meta, loc

    # ------------------------------------------------------------------------------------------- training
    def forward_train(self, nobs: dict, *, partner_img: Optional[torch.Tensor] = None,
                      partner_mask: Optional[torch.Tensor] = None, query_mask: Optional[torch.Tensor] = None,
                      diffusion: bool = True, train_cfg: Optional[dict] = None, match_mode: Optional[str] = None,
                      partner_world=None, query_world=None, static_mask=None, query_world_prev=None,
                      query_has_prev=None, partner_track=None):
        """-> (global_cond or None, losses {name: tensor}, diag {name: float})."""
        tc = C.resolve_train(train_cfg)
        prompt = nobs['prompt']
        comp = self.compile_prompt(prompt, stochastic=self.training, content=diffusion)
        if not self.use_events:                 # e.g. only prompt_proprio='none': no event losses, native read
            receding = {k: v for k, v in nobs.items() if k != 'prompt'}
            cond, _, _ = self.read(receding, comp)
            zero = cond.sum() * 0.0
            return cond, dict(l_rec=zero, l_inv=zero, l_gate=zero, l_loc=zero), dict(n=float(comp['n']))
        if getattr(self, 'extractor', 'gates') == 'plateau':
            return self._forward_train_plateau(nobs, comp, tc, partner_img=partner_img, partner_mask=partner_mask,
                                               partner_world=partner_world, query_mask=query_mask,
                                               query_world=query_world, static_mask=static_mask,
                                               diffusion=diffusion, match_mode=match_mode,
                                               query_world_prev=query_world_prev, query_has_prev=query_has_prev,
                                               partner_track=partner_track)
        ev = comp['ev']
        W = comp['W']
        losses, diag = {}, {}
        zero = W.sum() * 0.0
        detach_t = bool(tc['rec_target_detach'])
        losses['l_rec'] = E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], tc['rec_normalize'],
                                       target=W.detach() if detach_t else None)
        gate_touch = sum(p.sum() for p in self.ksp9_gate.parameters()) * 0.0     # 2-chunk prompts have no gate (DDP)
        losses['l_gate'] = float(tc['lambda_g']) * ev['l_gate'] + gate_touch
        diag.update(K=float(ev['K_hard']), K_soft=float(ev['K_soft']), n=float(comp['n']))
        rows_s, rows_t, rows_m, rows_k = [], [], [], []
        K = int(ev['K_hard'])
        s_self = self.ksp9_comp(W, ev['pre'], ev['post'], ev['reg'])
        if tc['loc_self']:
            tgt, mk, kh = L.comparator_targets(ev['k'], ev['rho'].detach(), None, K)
            rows_s.append(s_self); rows_t.append(tgt); rows_m.append(mk); rows_k.append(kh)
        losses['l_inv'] = zero
        if partner_img is not None:
            Wb, Wpb = self.world_vectors(partner_img, partner_mask, augment=True)
            evb = self.events(Wb, Wpb, self.training)
            if tc['events_on_partner']:
                losses['l_rec'] = 0.5 * (losses['l_rec'] + E.recon_loss(
                    Wb, evb['m'], evb['rho_ik'], evb['pre'], evb['post'], tc['rec_normalize'],
                    target=Wb.detach() if detach_t else None))
                losses['l_gate'] = losses['l_gate'] + float(tc['lambda_g']) * evb['l_gate']
            inv = M.inv_loss(ev, evb, tc, W, Wb, mode=match_mode or C.match_mode_at(int(tc['stage']), 1.0, tc))
            losses['l_inv'] = inv['loss']
            r2p = M.partner_to_prompt(inv['pairs'], int(evb['K_hard']))
            s_part = self.ksp9_comp(Wb, ev['pre'], ev['post'], ev['reg'])
            tgt, mk, kh = L.comparator_targets(evb['k'], evb['rho'].detach(), r2p, K)
            rows_s.append(s_part); rows_t.append(tgt); rows_m.append(mk); rows_k.append(kh)
            met = L.localization_metrics(s_part.detach(), kh, mk)
            diag.update(K_partner=float(evb['K_hard']), inv_matched=float(len(inv['pairs'])),
                        inv_unmatched=float(inv['unmatched_a'].sum() + inv['unmatched_b'].sum()),
                        inv_inversions=float(inv['n_inversions']), match_mode=inv['mode'], mu_eff=inv['mu_eff'],
                        matched_cost_median=inv['matched_cost_median'], n_unmatched=float(inv['n_unmatched']),
                        loc_acc=met['acc'], loc_overshoot=met['overshoot'],
                        loc_rows=float(met['n']))
        if rows_s:
            s_all = torch.cat(rows_s, 0)
            losses['l_loc'] = L.loc_loss(s_all, np.concatenate(rows_t, 0), np.concatenate(rows_m, 0))
        else:
            losses['l_loc'] = zero + s_self.sum() * 0.0
        cond = None
        if diffusion:
            receding = {k: v for k, v in nobs.items() if k != 'prompt'}
            cond, _, loc = self.read(receding, comp, mask=query_mask)
            if loc is not None:
                diag.update(beta=float(loc['beta'].detach()), k_star_mean=float(np.mean(loc['k_star'])),
                            rho_t_mean=float(loc['rho_t'].detach().mean()))
        return cond, losses, diag

    def _forward_train_plateau(self, nobs, comp, tc, *, partner_img, partner_mask, partner_world, query_mask,
                               query_world, static_mask, diffusion, match_mode, query_world_prev=None,
                               query_has_prev=None, partner_track=None):
        """v9.2 losses (spec §15.3.5): L_seq (both demos) + L_static (pause-inserted chunks of D) + L_inv over plateau
        descriptors (forced monotone -> adaptive mu, unmatched weighted by plateau existence) + L_loc (Stage 1 only:
        the comparator is not trained in Stage 0)."""
        ev, W = comp['ev'], comp['W']
        n = float(comp['n'])
        zero = W.sum() * 0.0
        losses = dict(l_rec=zero, l_gate=zero)
        # §15.15 (v9.5): the event losses belong to Stage 0 only; Stage 1 = L_diff (+ diagnostics without grad)
        event_losses = int(tc['stage']) == 0 or tc.get('stage1_event_losses', 'off') == 'on'
        losses['l_seq'] = -ev['logZ'] / n if event_losses else zero
        losses['l_static'] = (Pl.static_loss(ev['qP'], static_mask) if event_losses and static_mask is not None
                              else zero)
        ls, lc = self.ksp9_plateau.sigmas()
        diag = dict(K=float(ev['K_hard']), K_soft=float(ev['K_soft']), n=n, n_edges=float(len(ev['edges'])),
                    sigma_s=float(torch.exp(ls)), sigma_c=float(torch.exp(lc)), sigma0=float(ev['sigma0']),
                    p_pt=float(torch.sigmoid(self.ksp9_plateau.logit_pt)),
                    p_tp=float(torch.sigmoid(self.ksp9_plateau.logit_tp)), qP_mean=float(ev['qP'].mean()))
        if static_mask is not None and np.asarray(static_mask).any():
            diag['qP_static'] = float(ev['qP'][torch.as_tensor(np.flatnonzero(np.asarray(static_mask)),
                                                               device=W.device)].mean())
        # §15.10.2: L_loc only for the comparator ablation; default Stage 1 = L_diff + L_seq + L_static + L_inv
        stage1 = int(tc['stage']) == 1 and not self.geometric_localizer
        K = int(ev['K_hard'])
        rows_s, rows_t, rows_m = [], [], []
        if stage1 and tc['loc_self']:
            loc_self = self.plateau_localize(W, ev, wpt=comp['Wp'])
            tgt, mk, _ = L.comparator_targets(ev['k'], ev['rho'].detach(), None, K)
            rows_s.append(loc_self['s']); rows_t.append(tgt); rows_m.append(mk)
        losses['l_inv'] = zero
        if partner_img is not None or partner_world is not None:
            img = partner_img if partner_img is not None else partner_world
            Wb, Wpb = self.world_vectors(img, None if partner_world is not None else partner_mask, augment=True,
                                         world=partner_world)
            with torch.set_grad_enabled(torch.is_grad_enabled() and event_losses):   # Stage 1: diagnostics only
                evb = self.events(Wb, Wpb, self.training)
            if tc['events_on_partner'] and event_losses:
                losses['l_seq'] = 0.5 * (losses['l_seq'] - evb['logZ'] / float(Wb.shape[0]))
            # §15.6.1: plateaus made mostly of inserted pause chunks (a pause in mid transit) take no part in L_inv
            exempt = Pl.pause_plateaus(ev['phase'], ev['k'], static_mask, int(ev['K_hard']),
                                       float(self.ksp9_cfg['plateau_pause_frac']))
            with self.host_section():
                inv = M.inv_loss(dict(ev, unmatched_exempt=exempt), evb,
                                 dict(tc, lambda_state=float(tc['plateau_lambda_state'])), W, Wb,
                                 mode=match_mode or C.match_mode_at(int(tc['stage']), 1.0, tc))
            diag['n_pause_plateaus'] = float(exempt.sum())
            losses['l_inv'] = inv['loss'] if event_losses else zero
            r2p = M.partner_to_prompt(inv['pairs'], int(evb['K_hard']))
            tgt, mk, kh = L.comparator_targets(evb['k'], evb['rho'].detach(), r2p, K)
            st_b = self.online_static_rows(Wb, Wpb, ev) if self.phase_aware else None
            geo = self.geo_localize(Wb, Wpb, ev, st_b)
            e = geo['k_star'][mk] - kh[mk]
            dp = geo['p_t'][mk] - (kh[mk] + np.asarray(evb['rho'].detach().float().cpu())[mk])
            if partner_track is not None:                 # §15.12.D logging only: object-state reference p_obj
                from types import SimpleNamespace
                from .diagnostics import object_rho
                rho_obj = object_rho(SimpleNamespace(obj_pos=np.asarray(partner_track['obj_pos']),
                                                     joints=np.asarray(partner_track['joints'])),
                                     np.asarray(partner_track['frames']), np.asarray(evb['phase']),
                                     np.asarray(evb['k']))
                d_obj = geo['p_t'][mk] - (kh[mk] + rho_obj[mk])
                d_obj = d_obj[np.isfinite(d_obj)]
                diag['geo_dp_within_obj'] = float((np.abs(d_obj) <= 0.25).mean()) if len(d_obj) else None
            diag.update(K_partner=float(evb['K_hard']), inv_matched=float(len(inv['pairs'])),
                        inv_unmatched=float(inv['unmatched_a'].sum() + inv['unmatched_b'].sum()),
                        inv_inversions=float(inv['n_inversions']), match_mode=inv['mode'], mu_eff=inv['mu_eff'],
                        matched_cost_median=inv['matched_cost_median'], n_unmatched=float(inv['n_unmatched']),
                        geo_acc=float((e == 0).mean()) if len(e) else None,
                        geo_dp_median=float(np.median(np.abs(dp))) if len(dp) else None,
                        geo_dp_within=float((np.abs(dp) <= 0.25).mean()) if len(dp) else None,
                        geo_overshoot=float((dp > 0.25).mean()) if len(dp) else None, loc_rows=float(mk.sum()))
            if stage1:
                loc_b = self.plateau_localize(Wb, ev, wpt=Wpb)
                rows_s.append(loc_b['s']); rows_t.append(tgt); rows_m.append(mk)
                met = L.localization_metrics(loc_b['s'].detach(), kh, mk)
                diag.update(loc_acc=met['acc'], loc_overshoot=met['overshoot'])
        if rows_s:
            losses['l_loc'] = L.loc_loss(torch.cat(rows_s, 0), np.concatenate(rows_t, 0), np.concatenate(rows_m, 0))
        else:
            losses['l_loc'] = zero
        cond = None
        if diffusion:
            receding = {k: v for k, v in nobs.items() if k != 'prompt'}
            cond, _, loc = self.read(receding, comp, mask=query_mask, world=query_world, world_prev=query_world_prev,
                                     has_prev=query_has_prev)
            if loc is not None and loc.get('static') is not None:
                diag['query_static_frac'] = float(np.mean(loc['static']))
            if loc is not None:
                diag.update(beta=float(loc['beta'].detach()), k_star_mean=float(np.mean(loc['k_star'])),
                            rho_t_mean=float(loc['rho_t'].detach().mean()))
        return cond, losses, diag

    # ------------------------------------------------------------------------------------------- BPP interface
    def forward(self, obs_dict: Dict[str, torch.Tensor], need_weights: bool = False,
                average_attn_weights: bool = False, *args, **kwargs):
        if self.degenerate:
            return super().forward(obs_dict, need_weights, average_attn_weights, *args, **kwargs)
        if 'prompt' in obs_dict:
            if self.is_prompted:
                raise AssertionError('prompt should not be provided after `prompt` is called; call `reset` first')
            comp = self.compile_prompt(obs_dict['prompt'], stochastic=False)
            if not any(k in obs_dict for k in self.current_obs_keys):
                return comp
            cached = False
        else:
            if not self.is_prompted or self._cache is None:
                raise AssertionError('call prompt() before predicting without a prompt')
            comp, cached = self._cache, True
        receding = {k: v for k, v in obs_dict.items() if k != 'prompt'}
        out, meta, loc = self.read(receding, comp, mask=self.current_mask, need_weights=need_weights,
                                   average_attn_weights=average_attn_weights,
                                   use_ema=cached and self.use_ema and not self.training)
        if loc is not None and not self.training:
            self.trace = dict(s=loc['s'].detach().float().cpu().numpy(), s_raw=loc['s_raw'].detach().float().cpu().numpy(),
                              pi=loc['pi'].detach().float().cpu().numpy(), k_star=np.asarray(loc['k_star']),
                              rho_t=loc['rho_t'].detach().float().cpu().numpy(), beta=float(loc['beta'].detach()),
                              p_t=np.asarray(loc['p_t'], np.float64),
                              static=None if loc.get('static') is None else np.asarray(loc['static'], bool))
        return out, meta

    def prompt(self, prompt_dict: dict):
        if self.degenerate:
            return super().prompt(prompt_dict)
        self.ema.reset()
        self._w_hist.clear()
        comp = self.compile_prompt(prompt_dict, stochastic=False)
        self._cache = comp
        info = dict(n_chunks=int(comp['n']))
        if self.use_events:
            ev = comp['ev']
            info.update(K=int(ev['K_hard']), k=np.asarray(ev['k']).tolist(),
                        rho=[round(float(x), 4) for x in ev['rho'].detach().float().cpu().numpy()],
                        boundaries=(np.asarray(ev['edges']).tolist() if 'edges' in ev else E.boundaries(ev).tolist()))
        self.compiled_info = info
        self.is_prompted = True

    def reset(self) -> None:
        super().reset()
        self._cache = None
        self.trace = None
        self.compiled_info = None
        self.ema.reset()
        self._w_hist.clear()

    def output_shape(self):
        """Native output shape: the v9 read returns exactly the native token layout (current tokens + decoded query
        tokens), so the native computation is used (any dummy forward it runs takes the native path)."""
        prev = self.degenerate
        self.degenerate = True
        try:
            return super().output_shape()
        finally:
            self.degenerate = prev
            if not prev:
                PairPromptObsEncoder.reset(self)
                self._cache = None

    def get_optim_groups(self, lr: float, weight_decay: float):
        """Native groups (BPP LR rules) without the ksp9 parameters, then the ksp9 parameters (beta with
        beta_lr_scale). Frozen parameters stay in their groups (AdamW skips parameters without gradients)."""
        groups = super().get_optim_groups(lr=lr, weight_decay=weight_decay)
        if self.degenerate:
            return groups
        groups = [{**g, 'params': list(g['params'])} for g in groups]
        named = dict(self.named_parameters())
        own = {id(p) for n, p in named.items() if n.startswith(KSP9_PREFIX)}
        out, seen = [], set()
        for g in groups:
            params = [p for p in g['params'] if id(p) not in own and id(p) not in seen]
            seen.update(id(p) for p in params)
            if params:
                out.append({**g, 'params': params})
        decay, no_decay, beta = [], [], []
        for n, p in named.items():
            if not n.startswith(KSP9_PREFIX) or id(p) in seen:
                continue
            seen.add(id(p))
            if n.startswith('ksp9_beta.'):
                beta.append(p)
            elif p.dim() >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        for params, wd, scale in ((decay, weight_decay, 1.0), (no_decay, 0.0, 1.0),
                                  (beta, 0.0, float(self.ksp9_cfg['beta_lr_scale']))):
            if params:
                out.append(dict(params=params, weight_decay=wd, lr=lr * scale))
        return out


class KSP9Policy(DiffusionUnetPolicy):
    def __init__(self, *args, ksp9_train: Optional[dict] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ksp9_train_cfg = C.resolve_train(ksp9_train)
        self.register_buffer('ksp_step', torch.zeros((), dtype=torch.long))
        self.ksp_total_train_steps: Optional[int] = self.ksp9_train_cfg['total_train_steps']
        self._ksp_step_host: Optional[int] = None
        self._t_last: Optional[float] = None
        enc = self.obs_encoder
        if not isinstance(enc, KSP9ObsEncoder):
            raise ValueError('KSP9Policy needs a KSP9ObsEncoder')
        if int(self.ksp9_train_cfg['stage']) == 0:
            if enc.degenerate:
                raise ValueError('Stage 0 is undefined for the degenerate (BPP) configuration')
            enc.set_stage(0)
            for name, p in self.named_parameters():
                if not name.startswith('obs_encoder.'):
                    p.requires_grad_(False)

    # ------------------------------------------------------------------------------------------- utils
    def get_optimizer(self, lr, weight_decay, **kwargs):
        if 'betas' in kwargs:          # omegaconf ListConfig -> floats (Accelerate resume, see ksp7.policy)
            kwargs['betas'] = tuple(float(b) for b in kwargs['betas'])
        return super().get_optimizer(lr=lr, weight_decay=weight_decay, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self._ksp_step_host = None
        return super()._load_from_state_dict(*args, **kwargs)

    def ksp_progress(self) -> float:
        total = self.ksp_total_train_steps
        if not total:
            return 1.0
        if self._ksp_step_host is None:
            self._ksp_step_host = int(self.ksp_step.item())
        return min(1.0, float(self._ksp_step_host) / float(total))

    def _log(self, record: Dict) -> None:
        c = self.ksp9_train_cfg
        path = c['log_path'] or os.path.join(os.environ.get('KSP_LOG_DIR', os.getcwd()),
                                            f'ksp9_train_log.rank{_rank()}.jsonl')
        try:
            with open(path, 'a') as stream:
                stream.write(json.dumps(record) + '\n')
        except OSError:
            pass

    def diffusion_loss(self, cond: torch.Tensor, batch: dict) -> torch.Tensor:
        """BPP's epsilon / sample objective (same ops as ksp.model.policy), optional feasibility mask."""
        nactions = self.normalizer['action'].normalize(batch['action'])
        feas = batch.get('action_feasible')
        if feas is not None:
            feas = feas.to(device=nactions.device, dtype=nactions.dtype)
        if self.train_diffusion_n_samples != 1:
            r = self.train_diffusion_n_samples
            cond = torch.repeat_interleave(cond, repeats=r, dim=0)
            nactions = torch.repeat_interleave(nactions, repeats=r, dim=0)
            if feas is not None:
                feas = torch.repeat_interleave(feas, repeats=r, dim=0)
        noise = torch.randn(nactions.shape, device=nactions.device)
        noise_new = noise + self.input_pertub * torch.randn(nactions.shape, device=nactions.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (nactions.shape[0],),
                                  device=nactions.device).long()
        noisy = self.noise_scheduler.add_noise(nactions, noise_new, timesteps)
        pred = self.model(noisy, timesteps, local_cond=None, global_cond=cond)
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = nactions
        else:
            raise ValueError(f'Unsupported prediction type {pred_type}')
        per_step = F.mse_loss(pred, target, reduction='none').float().mean(dim=-1)
        diagnostic = getattr(self, '_diffusion_sample_diagnostic', None)
        if diagnostic is not None:
            diagnostic(per_step.detach(), None if feas is None else feas.detach())
        if feas is None:
            return per_step.mean()
        per_sample = (per_step * feas).sum(dim=1) / feas.sum(dim=1).clamp_min(1.0)
        weight = (feas.sum(dim=1) > 0).to(per_sample.dtype)
        return (per_sample * weight).sum() / weight.sum().clamp_min(1.0)

    # ------------------------------------------------------------------------------------------- loss
    def _step_log(self, record: Dict) -> None:
        c = self.ksp9_train_cfg
        with torch.no_grad():
            self.ksp_step += 1
        step = (self._ksp_step_host if self._ksp_step_host is not None else int(self.ksp_step.item()) - 1) + 1
        self._ksp_step_host = step
        log_every = int(c['log_every'])
        # sparse diagnostics (partner batches only in Stage 1, §15.15): averaged over the steps since the last row
        acc = self.__dict__.setdefault('_diag_acc', {})
        for k in SPARSE_DIAG:
            v = record.get(k)
            if v is not None:
                acc.setdefault(k, []).append(float(v.detach()) if isinstance(v, torch.Tensor) else float(v))
        if log_due(step, log_every):
            now = time.time()
            for k in SPARSE_DIAG:
                vals = acc.pop(k, [])
                record[k] = float(np.mean(vals)) if vals else None
                record[k + '_n'] = len(vals)
            record = {k: (float(v.detach()) if isinstance(v, torch.Tensor) else v) for k, v in record.items()}
            record.update(step=step, time=now,
                          step_seconds=None if self._t_last is None else (now - self._t_last) / max(1, log_every))
            self._t_last = now
            self._log(record)

    def normalize_world(self, x, prompt_side: bool = True):
        """v9.2 robot-invisible renders (uint8 CHW from ksp9.data / the eval env workers, or float in [0, 1]) ->
        normalised exactly like the observation images of the world camera (prompt or current normaliser)."""
        if x is None:
            return None
        if isinstance(x, CachedWorld):                           # world_cache: already features
            W, Wp = torch.as_tensor(x.W, device=self.device), torch.as_tensor(x.Wp, device=self.device)
            return CachedWorld(W.reshape(-1, W.shape[-1]), Wp.reshape(-1, *Wp.shape[-2:]), x.sig)
        x = torch.as_tensor(x, device=self.device)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        x = x.reshape(-1, *x.shape[-3:])
        norm = self.normalizer.get_prompt_normalizer() if prompt_side else self.normalizer
        key = self.obs_encoder.world_key
        return norm.normalize({key: x})[key]

    def compute_loss(self, batch):
        enc = self.obs_encoder
        if enc.degenerate:
            loss = super().compute_loss(strip_ksp9(batch))            # the BPP R1 code path
            if self.training:
                self._step_log(dict(stage='bpp', loss=loss, degenerate=True))
            return loss
        c = self.ksp9_train_cfg
        if self.training and self.ksp_total_train_steps is None:
            raise RuntimeError('KSP9 needs ksp_total_train_steps (set by the KSP9 workspace or ksp9_train)')
        prof = self._prof_begin()
        progress = self.ksp_progress() if self.training else 1.0
        sched = C.curriculum(int(c['stage']), progress, c)
        enc.ksp9_beta.frozen = bool(sched['beta_frozen'])
        partner = batch.get('ksp9_partner')
        qmask = batch.get('ksp9_query_mask')
        prompt_meta = batch['obs']['prompt'].get('metadata', {}) or {}
        pmask = prompt_meta.get(MASK_META)
        def cached(src, stem):                                   # world_cache features shipped by ksp9.data
            if src is None or src.get(stem + '_W') is None:
                return None
            return CachedWorld(src[stem + '_W'], src[stem + '_Wp'], src.get(stem + '_sig'))
        pworld = cached(prompt_meta, WORLD_META) or prompt_meta.get(WORLD_META)   # v9.2 robot-invisible renders
        qworld = cached(batch, 'ksp9_query_world') or batch.get('ksp9_query_world')
        qworld_prev = cached(batch, 'ksp9_query_world_prev') or batch.get('ksp9_query_world_prev')  # §15.11
        qhas_prev = batch.get('ksp9_query_has_prev')
        static = prompt_meta.get('ksp9_static')
        if enc.ksp9_cfg['world_mask'] == 'on':
            need_q = sched['diffusion'] and enc.ksp9_cfg['bias'] == 'on'
            if (pmask is None and pworld is None) or (need_q and qmask is None and qworld is None):  # noqa: E501
                raise ValueError('world_mask=on needs world images (prompt metadata ksp9_world / batch '
                                 'ksp9_query_world) or robot masks (ksp9_mask / ksp9_query_mask) from ksp9.data')
        norm_world = self.normalize_world

        def _np(x, nd):                                          # drop collation dims of size 1
            x = torch.as_tensor(x).cpu().numpy()
            while x.ndim > nd and x.shape[0] == 1:
                x = x[0]
            return x
        native = strip_ksp9(batch)
        nobs = normalize_obs_with_optional_prompt(native['obs'], self.normalizer)
        nobs = dict(nobs)
        nobs['prompt'] = dict(nobs['prompt'])
        nobs['prompt']['metadata'] = dict(nobs['prompt'].get('metadata', {}) or {}, **{MASK_META: pmask,
                                                                                   WORLD_META: norm_world(pworld)})
        pimg = pm = pw = None
        if partner is not None:
            key = enc.world_key
            pimg = self.normalizer.get_prompt_normalizer().normalize({key: partner[key]})[key]
            pimg = pimg.reshape(-1, *pimg.shape[-3:])
            pm = partner.get('mask')
            if pm is not None:
                pm = pm.reshape(-1, *pm.shape[-2:])
            pw = norm_world(cached(partner, 'world') or partner.get('world'))
        if static is not None:
            static = np.asarray(torch.as_tensor(static).reshape(-1).cpu().numpy()).astype(bool)
        cond, losses, diag = enc.forward_train(nobs, partner_img=pimg, partner_mask=pm,
                                               query_mask=None if qmask is None else qmask.reshape(-1, *qmask.shape[-2:]),
                                               diffusion=bool(sched['diffusion']), train_cfg=c,
                                               match_mode=sched['match_mode'], partner_world=pw,
                                               query_world=norm_world(qworld, prompt_side=False), static_mask=static,
                                               query_world_prev=norm_world(qworld_prev, prompt_side=False),
                                               query_has_prev=None if qhas_prev is None else
                                               np.asarray(torch.as_tensor(qhas_prev).cpu().numpy(), bool),
                                               partner_track=None if partner is None or 'track_obj_pos' not in partner
                                               else dict(obj_pos=_np(partner['track_obj_pos'], 3),
                                                         joints=_np(partner['track_joints'], 2),
                                                         frames=_np(partner['track_frames'], 1)))
        zero = losses['l_inv'] * 0.0
        loss = (float(c['lambda_rec']) * losses['l_rec'] + float(c['lambda_inv']) * losses['l_inv']
                + losses['l_gate'] + float(c['lambda_loc']) * losses['l_loc']
                + float(c['lambda_seq']) * losses.get('l_seq', zero) + float(c['lambda_static']) * losses.get('l_static', zero))
        l_diff = None
        if sched['diffusion']:
            l_diff = self.diffusion_loss(cond, native)
            loss = loss + float(sched['w_diff']) * l_diff
        if self.training:
            self._step_log(dict(progress=progress, stage=int(c['stage']), w_diff=sched['w_diff'],
                                beta_frozen=bool(sched['beta_frozen']), loss=loss, l_diff=l_diff, **losses, **diag,
                                beta_value=enc.ksp9_beta.value(), missing_mask_calls=enc.missing_mask_calls,
                                **self._prof_end(prof, loss)))
        return loss

    # ------------------------------------------------------------------------------------------- profiling
    def _prof_begin(self):
        """Profile hook (§15.13.4) on logged steps: t_data = time from the previous backward's end to this forward's
        start (data loading + optimizer + EMA; upper bound), t_fwd = compute_loss wall time (CUDA-synchronised),
        t_cpu_sync = its host-synchronising sections (HSMM extraction, Hungarian, localiser, online phase), t_bwd
        (logged one row later as t_bwd_prev) = loss.backward() wall time to the first trainable parameter's
        gradient. Off with ksp9_train.profile: false."""
        c = self.ksp9_train_cfg
        enc = self.obs_encoder
        enc._prof_on = False
        if not (self.training and bool(c.get('profile', True))):
            return None
        nxt = (self._ksp_step_host if self._ksp_step_host is not None else int(self.ksp_step.item())) + 1
        if not log_due(nxt, int(c['log_every'])):
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc._prof_on, enc._t_host = True, 0.0
        end = getattr(self, '_t_bwd_end', None)
        return dict(t0=t0, t_data=None if end is None else t0 - end)

    def _prof_end(self, prof, loss) -> dict:
        enc = self.obs_encoder
        if prof is None:
            return {}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        enc._prof_on = False
        out = dict(t_data=prof['t_data'], t_fwd=t1 - prof['t0'], t_cpu_sync=enc._t_host,
                   t_bwd_prev=getattr(self, '_t_bwd_last', None))
        self._arm_bwd_timer(loss)
        return out

    def remove_profile_hooks(self) -> None:
        """Remove the backward-timer hook (end of training / profiling off)."""
        st = self.__dict__.pop('_prof_state', None)
        if st is not None:
            st['handle'].remove()

    def _arm_bwd_timer(self, loss) -> None:
        if not loss.requires_grad:
            return
        if self.__dict__.get('_prof_state') is None:
            p0 = next((p for p in self.parameters() if p.requires_grad), None)
            if p0 is None or not hasattr(p0, 'register_post_accumulate_grad_hook'):
                return

            def _end(_p):
                armed = getattr(self, '_bwd_t0', None) is not None
                if armed and torch.cuda.is_available():
                    torch.cuda.synchronize()                 # only on profiled steps
                now = time.perf_counter()
                if armed:
                    self._t_bwd_last = now - self._bwd_t0
                    self._bwd_t0 = None
                self._t_bwd_end = now
            # a plain dict, NOT an nn.Module attribute: `self.x = parameter` registers a policy-level alias of p0 and
            # reorders parameters() after BPP built the EMA (EMA zip misaligned); the handle is removed at run end
            self.__dict__['_prof_state'] = dict(param=p0, handle=p0.register_post_accumulate_grad_hook(_end))

        def _start(g):
            self._bwd_t0 = time.perf_counter()
            return g
        loss.register_hook(_start)


__all__ = ['KSP9ObsEncoder', 'KSP9Policy', 'GateMLP', 'strip_ksp9', 'MASK_META']


def log_due(step: int, log_every: int) -> bool:
    """Steps 1, 1 + k, 1 + 2k, ... (the old test step % k == 1 never fired after step 1 when k == 1)."""
    return step == 1 or (step - 1) % max(1, int(log_every)) == 0
