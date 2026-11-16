"""Plan-driven train/val quotas (incl. val = 0) on the formal selection path."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import hashlib
import json

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "implementation")]

import tools.data.compact_libero_hdf5 as compact  # noqa: E402
from tools.audits.audit_canonical_train_joint_time import plan_role_quotas  # noqa: E402
import tools.trainers.train_bpp_formal as train_bpp_formal  # noqa: E402

DEMOS = [f"demo_{i}" for i in range(50)]


def test_select_demos_val_zero_takes_all_and_is_rank_stable():
    full = compact.select_demos(DEMOS, "task", "train", 50, 0)
    assert full["val"] == [] and sorted(full["train"]) == sorted(DEMOS)
    low = compact.select_demos(DEMOS, "task", "train", 20, 5)
    mid = compact.select_demos(DEMOS, "task", "train", 45, 5)
    assert mid["val"] == low["val"] and mid["train"][:20] == low["train"]
    assert full["train"][:5] == low["val"] and full["train"][5:25] == low["train"]  # same seed-42 ranking
    for bad in ((50, 1), (1, 0), (50, -1)):
        with pytest.raises(ValueError):
            compact.select_demos(DEMOS, "task", "train", *bad)
    with pytest.raises(ValueError):
        compact.select_demos(DEMOS, "task", "train", 50, 5)


def test_plan_role_quotas():
    assert plan_role_quotas({"train_demos_per_task": 20, "validation_demos_per_task": 5}) == {"train": 20, "val": 5}
    assert plan_role_quotas({"train_demos_per_task": 50, "validation_demos_per_task": 0}) == {"train": 50}
    with pytest.raises(ValueError):
        plan_role_quotas({"train_demos_per_task": 50, "validation_demos_per_task": -1})


def _write(path, value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path, n_train, n_val, manifest_train=None):
    uid = "repo::task.hdf5"
    canonical = tmp_path / "task.hdf5"
    canonical.write_bytes(b"x" * 10)
    st = canonical.stat()
    m_train = n_train if manifest_train is None else manifest_train
    episodes = ([{"demo_key": f"demo_{i}", "episode_uid": f"{uid}::demo_{i}", "role": "train"} for i in range(m_train)]
                + [{"demo_key": f"demo_{100 + i}", "episode_uid": f"{uid}::demo_{100 + i}", "role": "val"}
                   for i in range(n_val)])
    manifest = tmp_path / "task.hdf5.manifest.json"
    manifest_sha = _write(manifest, {"status": "success", "verified": True, "canonical_published": True,
                                     "split": "train", "task_uid": uid, "episodes": episodes})
    plan = tmp_path / "plan.json"
    plan_sha = _write(plan, {"train_demos_per_task": n_train, "validation_demos_per_task": n_val,
                             "files": [{"task_uid": uid, "suite": "combination", "split": "train"}]})
    snap = tmp_path / "snapshot.json"
    snap_sha = _write(snap, {"plan_sha256": plan_sha, "files": [{
        "task_uid": uid, "suite": "combination", "path": str(canonical), "manifest_path": str(manifest),
        "manifest_sha256": manifest_sha, "canonical_sha256_recorded": "0" * 64,
        "source_stat": {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}}]})
    side = tmp_path / "manifest.json"
    _write(side, {"status": "complete", "source_snapshot_file": "snapshot.json", "source_snapshot_sha256": snap_sha})
    return plan, side


@pytest.mark.parametrize("n_train,n_val", [(20, 5), (50, 0)])
def test_selection_reads_quotas_from_plan(tmp_path, n_train, n_val):
    plan, side = _fixture(tmp_path, n_train, n_val)
    selected = train_bpp_formal.selection_from_snapshot(plan, side, "combination")
    assert (selected["expected_train_demos"], selected["expected_val_demos"]) == (n_train, n_val)
    assert len(selected["train_episode_uids"]) == n_train
    assert len(selected["validation_episode_uids"]) == n_val
    if (n_train, n_val) == (20, 5):
        assert selected["note"] == "Full task coverage, fixed 20/5 demos; not the author full-demonstration pool"


def test_selection_rejects_manifest_plan_mismatch(tmp_path):
    plan, side = _fixture(tmp_path, 50, 0, manifest_train=20)
    with pytest.raises(ValueError):
        train_bpp_formal.selection_from_snapshot(plan, side, "combination")
