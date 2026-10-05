"""Instantiate one original backbone and decoder for the named X10.2 control."""
import hydra
from omegaconf import OmegaConf

from .history_encoder import HistoryMatchedObsEncoder
from .history_policy import HistoryMatchedDiffusionPolicy


def build_history_matched_policy(native_model_config, *, history_heads=8, history_layers=2, unroll_steps=4):
    native = (OmegaConf.to_container(native_model_config, resolve=True)
              if OmegaConf.is_config(native_model_config) else dict(native_model_config))
    if native.pop('_target_') != 'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy':
        raise ValueError('Require the original declared BPP diffusion recipe')
    shape, scheduler = native.pop('shape_meta'), native.pop('noise_scheduler')
    pair = hydra.utils.instantiate(native.pop('obs_encoder'))
    encoder = HistoryMatchedObsEncoder(pair, history_heads=history_heads, history_layers=history_layers)
    return HistoryMatchedDiffusionPolicy(shape, hydra.utils.instantiate(scheduler), encoder,
                                         unroll_steps=unroll_steps, **native)
