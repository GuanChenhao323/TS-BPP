"""Pure-python key policy of the Stage 0 -> v11 warm start (no torch / omegaconf: CPU-testable).

As ksp10.warmstart, plus the v11 modules: new keys under `obs_encoder.ksp11_slow.*` (the slow pathway) and
`obs_encoder.ksp11_spatial.*` (the frozen DINO backbone, filled from its local weights file at construction - the Stage 0
checkpoint has none of them) may be missing; the U-Net (`model.*`) tensors whose shape changed because the global cond
grew (22 x D -> (22 + K_s + 2 explicit_max) x D) keep their fresh init. The DINO weights must NOT come from the Stage 0
checkpoint: a missing-key list that contains them is the expected outcome and the loaded model keeps the file's weights.
v12 (brief M6): the servo head of servo_residual on lives at obs_encoder.ksp11_slow.servo.W.* - covered by the
ksp11_slow prefix (zero-initialised, never in a Stage 0 checkpoint); every U-Net key keeps its name (no wrapper).
v13 (brief M7): the servo head of servo_version v13 lives at obs_encoder.ksp11_slow.servo13.{fc1, fc2}.* - the same prefix.
v14 (brief M10): the gain head of servo_version v14 at obs_encoder.ksp11_slow.servo14.{fc1, fc2}.* + theta - the same prefix.
v15 (brief M13): where_cond on adds obs_encoder.ksp11_slow.where.{weight, bias} (the zero-initialised projection onto the
U-Net global cond) - the same prefix; servo_shift off builds no servo14.* (nothing missing there). The cond width is
unchanged, so the U-Net reshape set is v14's. No code change.
"""

from __future__ import annotations

from ksp10.warmstart import NEW_PREFIX as NEW10_PREFIX, WORLD_HEAD_PREFIX, _shape_of, split_warm_start_keys  # noqa: F401

NEW11_PREFIXES = ('obs_encoder.ksp11_slow.', 'obs_encoder.ksp11_spatial.')


def check_ksp11_keys(missing, unexpected, reshaped, source_world_proj: str) -> None:
    if unexpected:
        raise ValueError(f'Stage 0 checkpoint has unexpected keys: {sorted(unexpected)[:10]}')
    ok = set(reshaped)
    for k in missing:
        if (k.startswith(NEW10_PREFIX) or k.startswith(NEW11_PREFIXES)
                or (source_world_proj == 'fixed' and k.startswith(WORLD_HEAD_PREFIX))):
            ok.add(k)
    bad = sorted(set(missing) - ok)
    if bad:
        raise ValueError(f'Stage 0 checkpoint lacks keys that are not new v10 / v11 modules: {bad[:10]}')


def new_key_counts(missing) -> dict:
    return dict(ksp10=sum(1 for k in missing if k.startswith(NEW10_PREFIX)),
                ksp11_slow=sum(1 for k in missing if k.startswith(NEW11_PREFIXES[0])),
                ksp11_spatial=sum(1 for k in missing if k.startswith(NEW11_PREFIXES[1])))


__all__ = ['NEW11_PREFIXES', 'check_ksp11_keys', 'new_key_counts', 'split_warm_start_keys']
