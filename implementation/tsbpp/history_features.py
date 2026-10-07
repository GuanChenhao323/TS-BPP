"""Observed-history features using the exact native current vision encoder.

Inputs have already passed the causal index reader and native normalization.
Only the last real frame of each history anchor is encoded; the native two-frame
CURRENT branch is unchanged. Executed actions have their own actual clock slot,
not the observation's clock. Target actions are not an input to this module.
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class HistoryFeatureViews:
    """Two views of the SAME observed frames, produced by ONE native encoding.

    tokens/offsets/valid: unchanged enriched execution-history interface,
        [B,2W,M,D] / [B,2W] / [B,2W,M], including real action slots.
    native_observations/native_valid: native CLS and native proprio projections,
        [B,W,M,D] / [B,W,M]. No history MLP, history embedding or action tokens.
    Invalid entries are zero storage with a false mask, not observations.
    """
    tokens: Tensor
    offsets: Tensor
    valid: Tensor
    native_observations: Tensor
    native_valid: Tensor

    def execution_view(self):
        return self.tokens, self.offsets, self.valid


class NativeHistoryFeatures(nn.Module):
    def __init__(self, action_dim, embedding_dim, num_observation_modalities, hidden_dim=256):
        super().__init__()
        self.action_dim, self.embedding_dim = action_dim, embedding_dim
        self.action_projection = nn.Sequential(nn.Linear(action_dim, hidden_dim), nn.GELU(),
                                              nn.Linear(hidden_dim, embedding_dim))
        self.proprio_projection = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.GELU(),
                                               nn.Linear(hidden_dim, embedding_dim))
        self.modality_embedding = nn.Embedding(num_observation_modalities + 1, embedding_dim)

    def forward(self, current_encoder, obs, *, rgb_keys, low_dim_keys,
                pair_valid, observation_offsets, executed_actions,
                action_valid, action_offsets, rgb_features=None, rgb_valid=None):
        """Preserve the execution-history tuple used by training and the runner.

        This is not a fallback for progress encoding. Progress consumers must
        explicitly call encode_views and use native_observations/native_valid.
        """
        return self.encode_views(current_encoder, obs, rgb_keys=rgb_keys,
            low_dim_keys=low_dim_keys, pair_valid=pair_valid,
            observation_offsets=observation_offsets, executed_actions=executed_actions,
            action_valid=action_valid, action_offsets=action_offsets,
            rgb_features=rgb_features, rgb_valid=rgb_valid).execution_view()

    def encode_views(self, current_encoder, obs, *, rgb_keys, low_dim_keys,
                     pair_valid, observation_offsets, executed_actions,
                     action_valid, action_offsets, rgb_features=None,
                     rgb_valid=None) -> HistoryFeatureViews:
        """Return explicit native-observation and enriched-execution views.

        obs fields are [B,W,2,*shape], masks [B,W,2] and [B,W]. The first
        W slots are real observations; the next W hold one executed-action
        token each (the other modalities are padded). Invalid values are never
        fed through vision or a projection, including NaNs in padding.
        """
        if pair_valid.dtype != torch.bool or pair_valid.ndim != 3 or pair_valid.shape[-1] != 2:
            raise ValueError("Expected bool history pair validity [B,W,2]")
        batch, window, _ = pair_valid.shape
        keys = (*rgb_keys, *low_dim_keys)
        expected = set(keys) if rgb_features is None else set(low_dim_keys)
        if set(obs) not in (set(keys), expected) or not keys or not batch or not window:
            raise ValueError("History must contain exactly native current observation keys")
        observed = pair_valid[..., -1]
        if rgb_valid is None:
            rgb_valid = observed
        if rgb_valid.shape != observed.shape or rgb_valid.dtype != torch.bool or (rgb_valid & ~observed).any():
            raise ValueError('Sparse RGB validity must name actually observed history slots')
        for values, valid, name in ((observation_offsets, observed, "observation"),
                                    (action_offsets, action_valid, "executed action")):
            if (values.shape != (batch, window) or valid.shape != (batch, window)
                    or valid.dtype != torch.bool or not values.is_floating_point()
                    or not torch.isfinite(values[valid]).all() or (values[valid] > 0).any()):
                raise ValueError(name + " requires finite causal offsets and explicit validity")
        if executed_actions.shape != (batch, window, self.action_dim):
            raise ValueError("Executed actions have incompatible dimensions")
        if not torch.isfinite(executed_actions[action_valid]).all():
            raise ValueError("Valid executed actions must be finite")
        selected = {}
        for key, value in obs.items():
            if value.shape[:3] != (batch, window, 2):
                raise ValueError("History observations must be [B,W,2,...]")
            selected[key] = value[:, :, -1][observed].unsqueeze(1)
            if not torch.isfinite(selected[key]).all():
                raise ValueError("Valid history observations must be finite")
        # Native output is time-major [frames,1,M,D]; require the reviewed
        # per-frame CLS/low-dimensional setup, not arbitrary feature pooling.
        modalities, dim = len(keys), self.embedding_dim
        if modalities + 1 != self.modality_embedding.num_embeddings:
            raise ValueError("History modalities differ from the registered camera/proprio/action IDs")
        observation_tokens = executed_actions.new_zeros(batch, window, modalities, dim)
        native_observations = executed_actions.new_zeros(batch, window, modalities, dim)
        if bool(observed.any()):
            if rgb_features is None:
                features, _ = current_encoder(selected, rgb_keys=rgb_keys, low_dim_keys=low_dim_keys)
            else:
                from .temporal_visual import assemble_native_cls
                features = assemble_native_cls(current_encoder, selected,
                    {key:value[observed].unsqueeze(1) for key,value in rgb_features.items()},
                    rgb_keys=rgb_keys, low_dim_keys=low_dim_keys)
            if features.shape != (int(observed.sum()), 1, modalities, dim):
                raise ValueError("History requires native per-frame CLS and low-dimensional tokens")
            # Capture before history decorations. This is a live graph view,
            # not a second visual forward and not a detached cached feature.
            native_observations = native_observations.to(features.dtype)
            native_observations[observed] = features[:, 0]
            features = torch.cat((features[:, :, :len(rgb_keys)],
                                  self.proprio_projection(features[:, :, len(rgb_keys):])), dim=2)
            observation_tokens = observation_tokens.to(features.dtype)
            modality_ids = torch.arange(modalities, device=features.device)
            observation_tokens[observed] = features[:, 0] + self.modality_embedding(modality_ids).to(features.dtype)
        action_tokens = observation_tokens.new_zeros(batch, window, modalities, dim)
        if bool(action_valid.any()):
            action_features = (self.action_projection(executed_actions[action_valid])
                               + self.modality_embedding.weight[-1])
            action_tokens[:, :, 0][action_valid] = action_features.to(action_tokens.dtype)
        observation_mask = observed[..., None].expand(-1, -1, modalities).clone()
        observation_mask[..., :len(rgb_keys)] &= rgb_valid[..., None]
        observation_tokens = observation_tokens.masked_fill(~observation_mask[..., None], 0)
        action_mask = torch.zeros_like(observation_mask)
        action_mask[:, :, 0] = action_valid
        tokens = torch.cat((observation_tokens, action_tokens), dim=1)
        offsets = torch.cat((observation_offsets.masked_fill(~observed, 0),
                             action_offsets.masked_fill(~action_valid, 0)), dim=1)
        native_observations = native_observations.masked_fill(~observation_mask[..., None], 0)
        return HistoryFeatureViews(tokens, offsets,
            torch.cat((observation_mask, action_mask), dim=1),
            native_observations, observation_mask.clone())
