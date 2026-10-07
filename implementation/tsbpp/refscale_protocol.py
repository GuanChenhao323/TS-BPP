"""Explicit, non-fallback model recipes for the approved 2x2 diagnostic.

No optimizer, data selection, sampling, loss coefficients or inference thresholds
are changed. A/C reproduce old reference semantics for bounded diagnostics only.
None of the four arms is a success claim. Formal preparation accepts D only.
"""
import copy

CONTRACT_ID='MCR-20261006-REFSCALE-01'
ARMS={
    'A':('legacy_history_diagnostic','none'),
    'B':('native','none'),
    'C':('legacy_history_diagnostic','layer_norm'),
    'D':('native','layer_norm'),
}


def model_for_arm(model_config, arm):
    if arm not in ARMS:
        raise ValueError('Arm must be A, B, C or D')
    cfg=copy.deepcopy(model_config)
    if (cfg.get('_target_')!='tsbpp.structured_factory.build_joint_policy'
            or cfg.get('supervision_mode')!='weak_progress'
            or cfg.get('unroll_steps')!=1
            or cfg.get('loss_supervision_provider') is not None
            or cfg.get('approved_sidecars')):
        raise ValueError('Diagnostic requires the existing U1 W policy, no W-static/P provider')
    view,norm=ARMS[arm]
    cfg['reference_progress_view']=view
    cfg['allow_legacy_reference_diagnostic']=view!='native'
    enc=cfg['encoder_config']
    if enc.get('locator_source')!='native_current':
        raise ValueError('Native-current locator contract required')
    verifier=dict(enc.get('verifier_config') or {})
    verifier.update(interface_normalization=norm,normalization_eps=1e-5)
    enc['verifier_config']=verifier
    return cfg
