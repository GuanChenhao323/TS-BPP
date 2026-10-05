"""Ordinary BPP prompt lookup with matched observed-history input access."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from behavior_prompting.train_network.model.common.base_obs_encoder import BaseObsEncoder
from tsbpp.evidence import time_encoding
from tsbpp.history_features import NativeHistoryFeatures


@dataclass(frozen=True)
class OrdinaryPrompt:
    memory: torch.Tensor
    real_actions: int
    source_chunks: int


class HistoryMatchedObsEncoder(BaseObsEncoder):
    """Keep native pooled memory, unbiased lookup and fixed FiLM width.

    History enriches existing current queries with ordinary masked attention.
    There are no stages, effects, selection gates, oracle labels or task IDs.
    The caller owns source clocks, canonical causal indexing and normalization.
    """
    def __init__(self, native_pair_encoder, *, history_heads=8, history_layers=2):
        super().__init__()
        pair, tokenizer = native_pair_encoder, native_pair_encoder.obs_encoder
        if (not pair.flatten_output or not pair.prompt_with_obs_decoder_enabled
                or pair.ignore_prompt or tokenizer.concat_prompt_and_receding
                or tokenizer.separate_prompt_and_receding_obs_encoders
                or not tokenizer.prompt_current_obs_has_same_keys_as_current_obs
                or tokenizer.merge_prompt_tokens != 'obs_and_action'
                or tokenizer.ignore_prompt_action or tokenizer.ignore_prompt_obs
                or tokenizer.ignore_prompt_proprio or tokenizer.only_use_last_step_of_prompt
                or tokenizer.cut_first_n_steps_of_prompt):
            raise ValueError('Require the declared native pooled, shared, complete-prompt recipe')
        self.native_pair = pair
        self.n_emb = tokenizer.n_emb
        self.current_rgb_keys = tuple(tokenizer.current_obs_rgb_keys)
        self.current_low_dim_keys = tuple(tokenizer.current_obs_low_dim_keys)
        self.current_keys = self.current_rgb_keys + self.current_low_dim_keys
        self.current_count = tokenizer.receding_obs_horizon * tokenizer.num_modalities_current_obs
        if tokenizer.receding_obs_horizon != 2 or self.n_emb % 2:
            raise ValueError('Require two current observations and an even embedding width')
        action_dim = pair.shape_meta['action']['shape'][0]
        self.history_features = NativeHistoryFeatures(action_dim, self.n_emb, len(self.current_keys))
        layer = nn.TransformerEncoderLayer(self.n_emb, history_heads, 4 * self.n_emb,
            dropout=0, activation='gelu', batch_first=True, norm_first=True)
        self.history_temporal = nn.TransformerEncoder(layer, history_layers, enable_nested_tensor=False)
        self.history_readout = nn.MultiheadAttention(self.n_emb, history_heads, dropout=0, batch_first=True)
        self.history_norm = nn.LayerNorm(self.n_emb)
        self._context = None

    @property
    def current_encoder(self):
        return self.native_pair.obs_encoder.receding_obs_encoder

    def output_shape(self):
        return (1, 2 * self.current_count * self.n_emb)

    def encode_prompt(self, prompt):
        required = {'chunk_obs', 'actions', 'action_valid', 'chunk_valid', 'obs_times',
                    'action_times', 'terminal_obs', 'terminal_time'}
        if set(prompt) != required:
            raise ValueError('Require only the complete observed prompt and physical clocks')
        tokenizer = self.native_pair.obs_encoder
        actions, valid, chunks = prompt['actions'], prompt['action_valid'], prompt['chunk_valid']
        ca, da = tokenizer.shape_meta['prompt_chunk_n_actions'], tokenizer.shape_meta['action']['shape'][0]
        if (actions.ndim != 3 or actions.shape[1:] != (ca, da) or valid.dtype != torch.bool
                or valid.shape != actions.shape[:2] or chunks.dtype != torch.bool
                or chunks.shape != actions.shape[:1] or not torch.equal(chunks, valid.any(-1))):
            raise ValueError('Prompt action existence must explicitly match complete chunk validity')
        keys = set(tokenizer.prompt_obs_keys)
        if any(set(prompt[key]) != keys for key in ('chunk_obs', 'terminal_obs', 'obs_times')):
            raise ValueError('Prompt cameras/proprio and their clocks must match the native recipe')
        selected = torch.nonzero(chunks, as_tuple=False).flatten()
        if not len(selected) or not torch.isfinite(actions[valid]).all():
            raise ValueError('Require actual finite prompt actions')
        times, terminal = prompt['action_times'], prompt['terminal_time']
        if (times.shape != valid.shape or not times.is_floating_point() or terminal.shape != ()
                or not terminal.is_floating_point() or not torch.isfinite(times[valid]).all()
                or not torch.isfinite(terminal) or (times[valid][1:] <= times[valid][:-1]).any()
                or terminal < times[valid][-1]):
            raise ValueError('Prompt requires ordered physical action clocks and a real later terminal')
        packed = {}
        clocks = []
        for key in tokenizer.prompt_obs_keys:
            value, endpoint, clock = prompt['chunk_obs'][key], prompt['terminal_obs'][key], prompt['obs_times'][key]
            shape = tuple(tokenizer.shape_meta['obs'][key]['shape'])
            if (value.shape != (len(chunks), *shape) or endpoint.shape != shape
                    or clock.shape != chunks.shape or not clock.is_floating_point()
                    or not torch.isfinite(value[selected]).all() or not torch.isfinite(endpoint).all()
                    or not torch.isfinite(clock[selected]).all() or (clock[selected][1:] < clock[selected][:-1]).any()
                    or terminal < clock[selected][-1]):
                raise ValueError('Invalid physical prompt observations or availability clocks')
            packed[key] = value[selected].unsqueeze(0)
            clocks.append(clock[selected])
        # Invalid NORMALIZED action entries are padding, not physical commands.
        clean = actions[selected].masked_fill(~valid[selected, :, None], 0).unsqueeze(0)
        memory, mask = tokenizer({'prompt': {'obs': packed, 'action': clean, 'metadata': {}}})
        if mask is not None:
            raise ValueError('The selected single complete prompt must have no chunk padding mask')
        endpoint_inputs = {key: prompt['terminal_obs'][key][None, None] for key in tokenizer.prompt_obs_keys}
        endpoint, _ = tokenizer.prompt_obs_encoder(endpoint_inputs,
            rgb_keys=tokenizer.prompt_rgb_keys, low_dim_keys=tokenizer.prompt_low_dim_keys, is_prompt=True)
        endpoint = endpoint[:, 0]
        if tokenizer.pool_modality_pos_embed is not None:
            endpoint = endpoint + tokenizer.pool_modality_pos_embed[:endpoint.shape[1]]
        endpoint = tokenizer.prompt_attention_pool(endpoint).unsqueeze(1)
        origin = torch.stack([clock[0] for clock in clocks]).min().detach()
        observed_time = torch.stack([time_encoding(clock - origin, self.n_emb) for clock in clocks]).mean(0)
        action_time = time_encoding(times[selected].masked_fill(~valid[selected], origin) - origin, self.n_emb)
        action_time = (action_time * valid[selected, :, None]).sum(1) / valid[selected].sum(1)[:, None]
        memory = memory + ((observed_time + action_time) / 2).to(memory.dtype)[None]
        endpoint = endpoint + time_encoding(terminal - origin, self.n_emb).to(endpoint.dtype)[None, None]
        memory = torch.cat((memory, endpoint), 1)
        pair = self.native_pair
        if memory.shape[1] > pair.prompt_pos_emb.shape[1]:
            raise ValueError('Full prompt including terminal exceeds native positional capacity')
        memory = pair.drop_tokens(memory) + pair.prompt_pos_emb[:, :memory.shape[1]]
        if pair.prompt_encoder_enabled:
            memory = pair.prompt_encoder(memory)
        return OrdinaryPrompt(memory, int(valid.sum()), len(selected))

    def encode_history(self, history):
        required = {'history_obs', 'history_pair_valid', 'history_offsets', 'history_action_exec',
                    'history_action_valid', 'history_action_offsets'}
        if not required <= set(history):
            raise ValueError('Require the same explicit observed-history fields as TS')
        observed, action = history['history_pair_valid'][..., -1], history['history_action_valid']
        offsets, completion = history['history_offsets'], history['history_action_offsets']
        if ((action & ~observed).any() or (completion[action] > offsets[action]).any()):
            raise ValueError('An executed history action must complete by its observation anchor')
        return self.history_features(self.current_encoder, history['history_obs'],
            rgb_keys=self.current_rgb_keys, low_dim_keys=self.current_low_dim_keys,
            pair_valid=history['history_pair_valid'], observation_offsets=offsets,
            executed_actions=history['history_action_exec'], action_valid=action, action_offsets=completion)

    @contextmanager
    def condition(self, encoding, history):
        if self._context is not None or not isinstance(encoding, OrdinaryPrompt):
            raise ValueError('Require one nonnested ordinary-prompt/history call')
        self._context = (encoding, history)
        try:
            yield
        finally:
            self._context = None

    def forward(self, obs_dict, need_weights=False, average_attn_weights=False):
        if self._context is None or set(obs_dict) != set(self.current_keys):
            raise ValueError('Supply only current cameras/proprio and explicit ordinary context')
        encoding, history = self._context
        query, current = self.native_pair.obs_encoder(obs_dict)
        tokens, offsets, valid = self.encode_history(history)
        stamped = tokens + time_encoding(offsets, self.n_emb).to(tokens.dtype)[:, :, None]
        enriched = []
        for row in range(len(query)):
            sequence = stamped[row].flatten(0, 1)[valid[row].flatten()]
            if not len(sequence):
                raise ValueError('A valid current query requires an actual observed history anchor')
            contextual = self.history_temporal(sequence[None])
            readout, _ = self.history_readout(query[row:row + 1], contextual, contextual, need_weights=False)
            enriched.append(self.history_norm(query[row:row + 1] + readout))
        query = torch.cat(enriched)
        pair = self.native_pair
        memory = encoding.memory
        if pair.attention_sink_enabled:
            memory = torch.cat((pair.attention_sink_tokens.expand(memory.shape[0], -1, -1), memory), 1)
        if memory.shape[0] == 1:
            memory = memory.expand(len(query), -1, -1)
        elif memory.shape[0] != len(query):
            raise ValueError('Prompt batch must be one or match the current observation batch')
        result = pair.prompt_with_obs_decoder(query + pair.prompt_current_obs_pos_emb,
            memory, need_weights=need_weights, average_attn_weights=average_attn_weights)
        metadata = {'control': 'bpp_history_matched', 'history_observed_tokens': valid.sum().detach()}
        if need_weights:
            result, weights = result
            metadata['prompt_with_obs_transformer_attention_weights'] = (
                weights[..., pair.num_attention_sink_tokens:] if pair.attention_sink_enabled else weights)
        return torch.cat((current, result), 1).flatten(1), metadata

    def supports_prompting(self):
        return True

    def prompt(self, prompt_dict):
        raise ValueError('Use the explicit canonical prompt interface; native prompting lacks endpoint clocks')

    def reset(self):
        self._context = None
        self.native_pair.reset()

    def get_optim_groups(self, lr, weight_decay):
        # Native groups may expose one-shot parameter generators. Materialize
        # their exact ordered membership before inspecting or forwarding them.
        groups = [{**group, 'params': list(group['params'])}
                  for group in self.native_pair.get_optim_groups(lr, weight_decay)]
        seen = {id(parameter) for group in groups for parameter in group['params']}
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if id(parameter) in seen or name == '_dummy_variable':
                continue
            seen.add(id(parameter))
            (decay if parameter.ndim >= 2 and name.endswith('weight')
             and 'embedding' not in name else no_decay).append(parameter)
        return groups + [dict(params=decay, lr=lr, weight_decay=weight_decay),
                         dict(params=no_decay, lr=lr, weight_decay=0)]
