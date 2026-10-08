"""Build the TS modules around an already instantiated native BPP encoder.

This does not download/initialize a second backbone, change a training schedule,
or load an author policy checkpoint. The caller retains the native diffusion
scheduler/configuration and provides audited data/runtime calibration separately.
"""
from .evidence import ExecutionEvidenceEncoder, PromptEffectVerifier, PromptStateLocator
from .prompt_structure import OrderedPromptStructureEncoder
from .prompt_tokenizer import LocalPromptTokenizer
from .progress_alignment import ProgressStateEncoder
from .structured_obs_encoder import StructuredObsEncoder


def build_structured_encoder(native_pair_encoder, *, region_grid=(4, 4),
                             structure_config=None, progress_config=None,
                             evidence_config=None, locator_config=None, verifier_config=None,
                             stage_strength=1.0, stop_gradient_beta=True, locator_source='history'):
    native = native_pair_encoder.obs_encoder.receding_obs_encoder
    dim = native.n_emb
    tokenizer = LocalPromptTokenizer(native, native_pair_encoder.shape_meta, region_grid=region_grid)
    return StructuredObsEncoder(
        native_pair_encoder, tokenizer,
        OrderedPromptStructureEncoder(dim=dim, **(structure_config or {})),
        ExecutionEvidenceEncoder(dim=dim, **(evidence_config or {})),
        PromptStateLocator(dim=dim, **(locator_config or {})),
        PromptEffectVerifier(dim=dim, **(verifier_config or {})),
        progress_encoder=ProgressStateEncoder(dim=dim, **(progress_config or {})),
        stage_strength=stage_strength, stop_gradient_beta=stop_gradient_beta, locator_source=locator_source)


def build_joint_policy(native_model_config, *, encoder_config, runtime_config,
                       loss_weights, supervision_mode, unroll_steps,
                       approved_sidecars, approved_prompt_pairs,
                       progress_alignment_config=None,
                       loss_supervision_provider=None, reference_progress_view=None,
                       allow_legacy_reference_diagnostic=False):
    """Hydra entry point that constructs one native backbone and the full TS model.

    Nested native configuration must remain uninstantiated (_recursive_=False).
    Runtime thresholds and label approvals are explicit caller inputs. This
    factory changes no training reference, label eligibility or inference rule.
    """
    import hydra
    from omegaconf import OmegaConf
    from .belief import BeliefConfig
    from .structured_training import JointLossWeights, JointStructuredDiffusionPolicy

    if supervision_mode == "weak_progress" and reference_progress_view is None:
        raise ValueError("W reference semantics must be explicit; prepare the reviewed refscale-v2 configuration")
    native = (OmegaConf.to_container(native_model_config, resolve=True)
              if OmegaConf.is_config(native_model_config) else dict(native_model_config))
    runtime = BeliefConfig(**runtime_config)
    weights = JointLossWeights(**loss_weights)
    if native.pop('_target_') != (
            'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy'):
        raise ValueError('Require the declared native BPP diffusion policy recipe')
    shape_meta = native.pop('shape_meta')
    noise = native.pop('noise_scheduler')
    pair = hydra.utils.instantiate(native.pop('obs_encoder'))
    encoder = build_structured_encoder(pair, **encoder_config)
    labels = hydra.utils.instantiate(loss_supervision_provider) if loss_supervision_provider else None
    return JointStructuredDiffusionPolicy(shape_meta, hydra.utils.instantiate(noise), encoder,
        runtime_config=runtime, loss_weights=weights,
        supervision_mode=supervision_mode, unroll_steps=unroll_steps,
        approved_sidecars=approved_sidecars, approved_prompt_pairs=approved_prompt_pairs,
        progress_alignment_config=progress_alignment_config,
        reference_progress_view="native" if reference_progress_view is None else reference_progress_view,
        allow_legacy_reference_diagnostic=allow_legacy_reference_diagnostic,
        loss_supervision_provider=labels, **native)
