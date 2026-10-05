"""Local prompt tokens using the existing BPP ViT and image preprocessing.

One call handles one prompt, without batch padding in the output. Input images
must already have the native dataset's orientation/resize/range; this module
then applies the *same* prompt augmentation and vision normalization as BPP.
The current-observation encoder and its CLS path are not replaced or modified.

Source timestamps and the real terminal observation are mandatory. This module
neither infers terminal frames from padded actions nor repairs the unresolved
dataset observation/action offset. A well-formed timestamp is not proof of
correct physical time alignment; the caller must supply the audited sidecar.
"""

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Mapping

import torch
from torch import Tensor, nn

from behavior_prompting.train_network.utils.shape_meta_utils import get_obs_keys_from_shape_meta


class PromptModality(IntEnum):
    VISION = 0
    PROPRIO = 1
    ACTION = 2


@dataclass
class PromptTokens:
    chunks: list[Tensor]             # each [Nj, D], no padding
    modality_ids: list[Tensor]       # each [Nj], PromptModality
    token_times: list[Tensor]        # each [Nj], explicit source seconds
    action_indices: list[Tensor]     # each [Nj], non-action=-1; action=0..T-1
    action_times: Tensor             # [T], strictly increasing valid action times
    terminal_chunk_index: int        # last chunk, observations only
    source_chunk_indices: Tensor     # original chunk indices; terminal uses input J
    source_ids: list[Tensor] | None = None  # camera/proprio key IDs; action=-1
    source_names: tuple[str, ...] = ()      # source_ids index these stable native keys
    progress_chunks: list[Tensor] | None = None  # state-only CRPA content; no action/chunk ordinal/time leakage


def _position_encoding(positions: Tensor, dim: int, dtype: torch.dtype) -> Tensor:
    """Unbounded sinusoidal ordinal encoding; no learned length cap/truncation."""
    frequencies = torch.exp(torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
                            * (-math.log(10000.0) / dim))
    angles = positions.to(torch.float32).unsqueeze(-1) * frequencies
    result = torch.empty((*positions.shape, dim), device=positions.device, dtype=torch.float32)
    result[..., 0::2] = angles.sin()
    result[..., 1::2] = angles[..., :dim // 2].cos()
    return result.to(dtype=dtype)


class LocalPromptTokenizer(nn.Module):
    """Share an existing TransformerObsEncoder; add only prompt-local modules.

    Camera/key order follows the native encoder's sorted keys, filtered by the
    real shape_meta prompt roles. ``region_grid=None`` retains the full patch
    grid; (4,4) and (7,7) use disjoint rectangular mean regions in row-major order.
    Uneven grids use floor-divided boundaries (every patch occurs exactly once).

    The shared encoder is registered by reference. A containing model's
    parameters() deduplicates aliases; when combining explicit optimizer groups,
    use new_parameters() alongside the original encoder's optimizer groups.
    """

    def __init__(self, shared_obs_encoder: nn.Module, shape_meta: Mapping,
                 region_grid=(4, 4), hidden_dim=256):
        super().__init__()
        if shared_obs_encoder.feature_aggregation != "cls":
            raise ValueError("The shared native observation encoder must retain CLS aggregation")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if region_grid is not None:
            if len(region_grid) != 2 or any(isinstance(x, bool) or not isinstance(x, int) or x < 1
                                             for x in region_grid):
                raise ValueError("region_grid must be None or two positive integers")
            region_grid = tuple(region_grid)
        keys = get_obs_keys_from_shape_meta(shape_meta, for_policy=True)
        rgb, proprio = shared_obs_encoder.get_present_ordered_keys(keys["prompt_rgb"], keys["prompt_low_dim"])
        if not rgb:
            raise ValueError("A prompt must have at least one real camera key")
        self.rgb_keys, self.proprio_keys = tuple(rgb), tuple(proprio)
        self.obs_keys = self.rgb_keys + self.proprio_keys
        self.obs_shapes = {key: tuple(shape_meta["obs"][key]["shape"]) for key in self.obs_keys}
        self.n_emb = int(shared_obs_encoder.n_emb)
        self.chunk_n_actions = int(shape_meta["prompt_chunk_n_actions"])
        action_shape = tuple(shape_meta["action"]["shape"])
        if len(action_shape) != 1 or action_shape[0] < 1 or self.chunk_n_actions < 1:
            raise ValueError("Expected a one-dimensional action shape and positive chunk size")
        self.action_dim = int(action_shape[0])
        self.region_grid = region_grid
        self.shared_obs_encoder = shared_obs_encoder  # same object/parameters, never deepcopy
        self.patch_grids = {}
        for key in self.rgb_keys:
            model = shared_obs_encoder.key_model_map[key]
            if (getattr(model, "global_pool", None) != "" or getattr(model, "num_prefix_tokens", None) != 1
                    or getattr(model, "num_classes", None) != 0):
                raise ValueError("Only the native unpooled, one-CLS-token timm ViT is supported")
            if getattr(model, "dynamic_img_size", False) or getattr(getattr(model, "patch_drop", None), "prob", 0) != 0:
                raise ValueError("Dynamic image grids and patch dropping need an explicit spatial mapping")
            grid = tuple(model.patch_embed.grid_size)
            if region_grid is not None and any(r > g for r, g in zip(region_grid, grid)):
                raise ValueError("Region grid cannot exceed the backbone patch grid")
            if self.obs_shapes[key] != tuple(shared_obs_encoder.key_shape_map[key]):
                raise ValueError(f"Image shape disagrees with native encoder for {key}")
            self.patch_grids[key] = grid
        self.proprio_mlps = nn.ModuleDict()
        for key in self.proprio_keys:
            shape = self.obs_shapes[key]
            if key == "task_language" or shape_meta["obs"][key].get("is_language", False) or len(shape) != 1:
                raise ValueError("Prompt proprioception must be a numeric vector, not language or labels")
            self.proprio_mlps[key] = nn.Sequential(nn.Linear(shape[0], hidden_dim), nn.GELU(),
                                                  nn.Linear(hidden_dim, self.n_emb))
        self.action_mlp = nn.Sequential(nn.Linear(self.action_dim, hidden_dim), nn.GELU(),
                                         nn.Linear(hidden_dim, self.n_emb))
        self.modality_embedding = nn.Embedding(3, self.n_emb)
        self.camera_embedding = nn.Embedding(len(self.rgb_keys), self.n_emb)
        # Initialize only new embeddings: applying an initializer recursively to
        # this module would overwrite the shared pretrained visual backbone.
        nn.init.normal_(self.modality_embedding.weight, std=0.02)
        nn.init.normal_(self.camera_embedding.weight, std=0.02)

    def new_parameters(self):
        shared = {id(parameter) for parameter in self.shared_obs_encoder.parameters()}
        return (parameter for parameter in self.parameters() if id(parameter) not in shared)

    def encode_camera(self, key: str, frames: Tensor) -> Tensor:
        """[F,3,H,W] -> [F,1+regions,D], before added modality/time embeddings.

        Apply forward_head as well as forward_features: native BPP calls model(),
        so bypassing a model's final norm/head dropout would change its CLS value.
        No pooling setting, module mode, or preprocessing configuration is changed.
        """
        if key not in self.rgb_keys or frames.ndim != 4 or tuple(frames.shape[1:]) != self.obs_shapes[key]:
            raise ValueError("Camera frames must match a configured native camera shape")
        encoder = self.shared_obs_encoder
        transforms = encoder.key_train_transform_map if encoder.training else encoder.key_eval_transform_map
        images = transforms[key](frames)
        return self.encode_transformed_camera(key, images)

    def encode_transformed_camera(self, key: str, images: Tensor) -> Tensor:
        """Encode an explicitly augmented temporal view using native norm/head."""
        encoder = self.shared_obs_encoder
        if encoder.use_vision_norm:
            images = encoder.model_normalization_transform(images)
        model = encoder.key_model_map[key]
        features = model.forward_features(images)
        features = model.forward_head(features)
        gh, gw = self.patch_grids[key]
        if features.ndim != 3 or features.shape[1] != 1 + gh * gw:
            raise ValueError("Backbone output no longer matches its full CLS + spatial patch grid")
        cls, patches = features[:, :1], features[:, 1:]
        if self.region_grid is not None:
            rh, rw = self.region_grid
            patches = patches.reshape(len(images), gh, gw, features.shape[-1])
            patches = torch.stack([
                patches[:, row * gh // rh:(row + 1) * gh // rh,
                        col * gw // rw:(col + 1) * gw // rw].mean(dim=(1, 2))
                for row in range(rh) for col in range(rw)
            ], dim=1)
        # Keep the CLS projection's original [F,1,C] call shape as well. A single
        # larger GEMM over CLS + regions can introduce avoidable roundoff changes.
        projection = encoder.key_projection_map[key]
        return torch.cat((projection(cls), projection(patches)), dim=1)

    @staticmethod
    def _times(value, shape, device, name):
        if not isinstance(value, Tensor) or tuple(value.shape) != tuple(shape) or not value.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor of source seconds with shape {shape}")
        if value.device != device:
            raise ValueError(f"{name} must be on the same device as actions")
        return value.detach()

    def forward(self, chunk_obs: Mapping[str, Tensor], actions: Tensor, *,
                action_valid: Tensor, chunk_valid: Tensor,
                obs_times: Mapping[str, Tensor], action_times: Tensor,
                terminal_obs: Mapping[str, Tensor], terminal_time: Tensor,
                visual_tokens: Mapping[str, Tensor] | None = None) -> PromptTokens:
        """Tokenize one prompt; inputs carry no task UID, labels, or query future.

        chunk_obs[key]: [J,*shape], one source observation per chunk/modality.
        actions: [J,Ca,Da], actual action steps, NOT [J,Ca,prediction_horizon,Da].
        action_valid: bool[J,Ca]; chunk_valid: bool[J]. True means physically valid.
        obs_times[key]: [J]; action_times: [J,Ca]; terminal_time: scalar seconds.
        terminal_obs[key]: [*shape], the independently loaded real final frame/state.
        Invalid payloads/times may contain NaNs: they are removed before encoding.
        """
        if actions.ndim != 3 or tuple(actions.shape[1:]) != (self.chunk_n_actions, self.action_dim) or not actions.is_floating_point():
            raise ValueError("actions must contain one native action vector per chunk step [J,Ca,Da]")
        count, ca, _ = actions.shape
        device = actions.device
        if (action_valid.dtype != torch.bool or action_valid.shape != (count, ca)
                or chunk_valid.dtype != torch.bool or chunk_valid.shape != (count,)
                or action_valid.device != device or chunk_valid.device != device):
            raise ValueError("action_valid/chunk_valid must be bool tensors matching actions on the same device")
        expected_keys = set(self.obs_keys)
        if set(chunk_obs) != expected_keys or set(terminal_obs) != expected_keys or set(obs_times) != expected_keys:
            raise ValueError("Observation/time mappings must contain exactly the configured prompt camera/proprio keys")
        selected = torch.nonzero(chunk_valid, as_tuple=False).flatten()
        keep_actions = action_valid & chunk_valid[:, None]
        times = self._times(action_times, (count, ca), device, "action_times")[keep_actions]
        terminal_time = self._times(terminal_time, (), device, "terminal_time")
        if (not torch.isfinite(times).all() or not torch.isfinite(terminal_time)
                or (len(times) > 1 and not (times[1:] > times[:-1]).all())):
            raise ValueError("Valid action times must be finite and strictly increasing; terminal time must be finite")
        if len(times) and terminal_time < times[-1]:
            raise ValueError("Terminal observation precedes the last valid action timestamp")
        values = actions[keep_actions]
        if not torch.isfinite(values).all():
            raise ValueError("Valid actions contain nonfinite values")
        action_features = self.action_mlp(values)
        packed_obs, packed_times = {}, {}
        for key in self.obs_keys:
            observations, terminal = chunk_obs[key], terminal_obs[key]
            shape = self.obs_shapes[key]
            if (tuple(observations.shape) != (count, *shape) or tuple(terminal.shape) != shape
                    or not observations.is_floating_point() or not terminal.is_floating_point()
                    or observations.device != device or terminal.device != device):
                raise ValueError(f"Observation tensors for {key} do not match the explicit chunk/terminal contract")
            packed_obs[key] = torch.cat((observations[selected], terminal.unsqueeze(0)), dim=0)
            if not torch.isfinite(packed_obs[key]).all():
                raise ValueError(f"Valid or terminal observations contain nonfinite values for {key}")
            source_times = self._times(obs_times[key], (count,), device, f"obs_times[{key}]")[selected]
            if (not torch.isfinite(source_times).all()
                    or (len(source_times) > 1 and not (source_times[1:] >= source_times[:-1]).all())
                    or (len(source_times) and terminal_time < source_times[-1])):
                raise ValueError(f"Source observation times are nonfinite, unordered, or beyond terminal for {key}")
            # Preserve the terminal timestamp's precision if a modality uses a
            # lower precision clock tensor; torch.cat promotes both dtypes.
            packed_times[key] = torch.cat((source_times, terminal_time.reshape(1)))
        # One batched call per camera shares native preprocessing and backbone;
        # no invalid chunk is sent through an image transform or visual model.
        visual = ({key: self.encode_camera(key, packed_obs[key]) for key in self.rgb_keys}
                  if visual_tokens is None else visual_tokens)
        if set(visual) != set(self.rgb_keys) or any(value.ndim != 3
                or value.shape[0] != len(selected) + 1 or value.shape[-1] != self.n_emb
                or not torch.isfinite(value).all() for value in visual.values()):
            raise ValueError('Explicit prompt visual tokens must cover the real packed camera frames')
        proprio = {key: self.proprio_mlps[key](packed_obs[key]) for key in self.proprio_keys}
        # CRPA prompt states must live in the SAME native observation-token
        # space as query/reference states.  Reuse the native low-dimensional
        # projection rather than the TS structure-specific proprio MLP.
        progress_proprio = {
            key: self.shared_obs_encoder.key_projection_map[key](packed_obs[key])
            for key in self.proprio_keys
        }
        original_indices = torch.cat((selected, torch.tensor([count], device=device)))
        chunks, modalities, token_times, action_indices, source_ids, progress_chunks = [], [], [], [], [], []
        source_by_key = {key: index for index, key in enumerate(self.obs_keys)}
        action_offset = 0
        for output_idx, source_idx in enumerate(original_indices.tolist()):
            parts, modes, stamps, indices, sources = [], [], [], [], []
            progress_parts = []
            for camera_idx, key in enumerate(self.rgb_keys):
                # One shared visual value is used by both branches.  The normal
                # structure branch later receives global chunk ordinal encoding;
                # the CRPA branch deliberately never receives action tokens,
                # source time, or episode/chunk ordinal.
                content = visual[key][output_idx]
                part = content + self.modality_embedding.weight[PromptModality.VISION] + self.camera_embedding.weight[camera_idx]
                parts.append(part)
                # State-progress branch uses the exact native camera CLS token,
                # with no TS modality/camera embedding or spatial-region tokens.
                progress_parts.append(content[:1])
                modes.append(torch.full((len(part),), PromptModality.VISION, device=device, dtype=torch.long))
                stamps.append(packed_times[key][output_idx].expand(len(part)))
                indices.append(torch.full((len(part),), -1, device=device, dtype=torch.long))
                sources.append(torch.full((len(part),), source_by_key[key], device=device, dtype=torch.long))
            for key in self.proprio_keys:
                part = proprio[key][output_idx:output_idx + 1] + self.modality_embedding.weight[PromptModality.PROPRIO]
                parts.append(part)
                progress_parts.append(progress_proprio[key][output_idx:output_idx + 1])
                modes.append(torch.full((1,), PromptModality.PROPRIO, device=device, dtype=torch.long))
                stamps.append(packed_times[key][output_idx:output_idx + 1])
                indices.append(torch.full((1,), -1, device=device, dtype=torch.long))
                sources.append(torch.full((1,), source_by_key[key], device=device, dtype=torch.long))
            # CRPA progress content is the native observation-token space only.
            # Capture it before action tokens and whole-prompt chunk ordinal.
            # Camera/modality identity is exactly whatever the native
            # per-key backbone/projection already encodes; no TS-specific
            # identity, source time or episode-progress embedding is added.
            if source_idx < count:
                slots = torch.nonzero(action_valid[source_idx], as_tuple=False).flatten()
                n_actions = len(slots)
                parts.append(action_features[action_offset:action_offset + n_actions]
                             + self.modality_embedding.weight[PromptModality.ACTION]
                             + _position_encoding(slots, self.n_emb, action_features.dtype))
                modes.append(torch.full((n_actions,), PromptModality.ACTION, device=device, dtype=torch.long))
                stamps.append(times[action_offset:action_offset + n_actions])
                indices.append(torch.arange(action_offset, action_offset + n_actions, device=device))
                sources.append(torch.full((n_actions,), -1, device=device, dtype=torch.long))
                action_offset += n_actions
            tokens = torch.cat(parts)
            tokens = tokens + _position_encoding(original_indices[output_idx], self.n_emb, tokens.dtype)
            chunks.append(tokens)
            progress_chunks.append(torch.cat(progress_parts))
            modalities.append(torch.cat(modes))
            token_times.append(torch.cat(stamps).detach())
            action_indices.append(torch.cat(indices))
            source_ids.append(torch.cat(sources))
        return PromptTokens(chunks, modalities, token_times, action_indices, times,
                            len(chunks) - 1, original_indices, source_ids, self.obs_keys,
                            progress_chunks=progress_chunks)
