"""--ksp9-world-image (EXEC-FIX, runbook Phase 1e Phase 2 item 3): the eval-time world-view override of tools/ksp/eval_run.py,
CPU only (no torch): the override helper, the flag's choices / default, and its policy-kind check."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[3] / "tools" / "ksp" / "eval_run.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_run_world_image", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ER = _load()


def test_override_changes_only_the_world_view_and_reports_both():
    enc = SimpleNamespace(ksp9_cfg=dict(world_image="invisible", patch_space="full"))
    assert ER.apply_world_image_override(enc, None) == ("invisible", "invisible")
    assert enc.ksp9_cfg == dict(world_image="invisible", patch_space="full")          # default path: unchanged
    assert ER.apply_world_image_override(enc, "masked_plate") == ("invisible", "masked_plate")
    assert enc.ksp9_cfg == dict(world_image="masked_plate", patch_space="full")
    assert ER.apply_world_image_override(enc, "invisible") == ("masked_plate", "invisible")


def test_override_rejects_other_views_and_defaults_to_masked():
    with pytest.raises(ValueError, match="world-image"):
        ER.apply_world_image_override(SimpleNamespace(ksp9_cfg=dict(world_image="invisible")), "masked")
    enc = SimpleNamespace(ksp9_cfg={})
    assert ER.apply_world_image_override(enc, None) == ("masked", "masked") and enc.ksp9_cfg == {}


def test_flag_choices_default_and_policy_kind_check():
    src = SRC.read_text()
    assert ER.WORLD_IMAGE_OVERRIDES == ("invisible", "masked_plate")
    assert '"--ksp9-world-image", choices=WORLD_IMAGE_OVERRIDES, default=None' in src
    assert 'args.ksp9_world_image is not None and args.policy_kind != "ksp9"' in src
    for kind in ("bpp", "ksp7"):
        with pytest.raises(SystemExit):
            ER.main(["--policy-kind", kind, "--ksp9-world-image", "masked_plate", "--checkpoint", "x.ckpt",
                     "--manifest", "m.json", "--out", "/nonexistent/out"])
