"""KSP7 launcher config policy (needs omegaconf only).

Regression: the K7 P1 smoke crashed at the first epoch end with UnboundLocalError: checkpoint_every in BPP
TrainPolicyWorkspace.run, because validation/rollouts are disabled but the official top-k monitor
(unseen_test_mean_score) was kept. The rule below mirrors BPP's monitor selection (train_policy_workspace.py,
`checkpoint_every` block) and checks that the KSP7 policy always assigns it and builds no top-k manager.
"""
import importlib.util
from pathlib import Path

import pytest

OmegaConf = pytest.importorskip("omegaconf").OmegaConf

TOOLS = Path(__file__).resolve().parents[3] / "tools"


def _launcher():
    spec = importlib.util.spec_from_file_location("ksp7_train_launcher", TOOLS / "ksp7" / "train_ksp7.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bpp_checkpoint_every(cfg, n_val=0):
    """Mirror of BPP's selection: returns checkpoint_every or None when BPP would leave it unassigned."""
    every = None
    key = cfg.checkpoint.topk.monitor_key
    if key in ["train_mean_score", "test_mean_score", "eval_test_mean_score"]:
        if cfg.training.rollout_every == -1:
            key = ("val" if n_val > 0 else "train") + "_action_mse_error_all"
        else:
            every = cfg.training.rollout_every
    if "action_mse_error" in key:
        if cfg.training.sample_every == -1:
            key = "val_loss"
        else:
            every = cfg.training.sample_every
    if key == "val_loss":
        if cfg.training.val_every == -1 or n_val == 0:
            key = "train_loss"
        else:
            every = cfg.training.val_every
    if key == "train_loss":
        every = 1
    return every, key


def _cfg(monitor):
    return OmegaConf.create(dict(training=dict(rollout_every=-1, sample_every=-1, val_every=-1),
                                 checkpoint=dict(topk=dict(monitor_key=monitor, mode="max", k=1))))


def test_official_monitor_leaves_checkpoint_every_unassigned():
    assert bpp_checkpoint_every(_cfg("unseen_test_mean_score"))[0] is None   # the crash


def test_ksp7_policy_assigns_checkpoint_every_and_no_topk_manager():
    cfg = _cfg("unseen_test_mean_score")
    _launcher().apply_checkpoint_policy(cfg)
    every, key = bpp_checkpoint_every(cfg)
    assert every == 1 and key == "train_loss"
    assert cfg.checkpoint.topk.monitor_key == "train_loss"     # BPP: topk_manager = None for train_loss


def test_run_end_status_accepts_stop_after_epoch():
    """Regression (K7 P1c): a run stopped by training_state.stop_after_epoch was recorded as failed
    ('Run returned before completing every epoch') although it finished as configured."""
    spec = importlib.util.spec_from_file_location("ksp_train_launcher_v5", TOOLS / "ksp" / "train_ksp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = lambda stop=None, mts=None: OmegaConf.create(dict(
        training=dict(num_epochs=13, max_train_steps=mts), training_state=dict(stop_after_epoch=stop)))
    assert mod.run_end_status(13, cfg()) == 'complete'
    assert mod.run_end_status(13, cfg(stop=2)) == 'complete'
    assert mod.run_end_status(2, cfg(stop=2)) == 'stopped_after_epoch'
    assert mod.run_end_status(1, cfg(stop=2)) is None
    assert mod.run_end_status(5, cfg()) is None
    assert mod.run_end_status(13, cfg(mts=200)) == 'complete'
