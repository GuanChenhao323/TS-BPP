"""Feasibility sidecar round trip + (B, 16) alignment; generated R1 time contract; integration flags."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from ksp.datagen.envelope import Envelope, demo_summary, label_steps
from ksp.datagen.feasibility_sidecar import (batch_feasibility, build_logical_feasibility, feasibility_window,
                                             load_feasibility_sidecar, logical_labels, write_feasibility_sidecar)
from ksp.datagen.integration import (episode_flags_from_manifests, filter_prompt_only_queries, meta_flag_arrays,
                                     prompt_choice_probabilities, quota_counts)


@dataclass
class Ep:
    episode_uid: str
    length: int


@dataclass
class Rec:
    act_source_index: np.ndarray


def _labels(T, bad):
    a = np.zeros((T, 7))
    a[bad, 0] = 1.0
    return label_steps(a, np.zeros((T, 3)) + [0, 0, 1.0], Envelope(z_table=0.9))


def _write(tmp, specs):
    rows = []
    for uid, T, bad in specs:
        lab = _labels(T, bad)
        rows.append({"episode_uid": uid, "task_uid": "t", "role": "train", "length": T, "canonical_path": "/x",
                     "canonical_sha256": "0" * 64, "labels": lab, "summary": demo_summary(lab), "score": 0.0})
    manifest = write_feasibility_sidecar(Path(tmp) / "fs", rows, envelope={"max_dpos_m": 0.015}, provenance={})
    path = Path(tmp) / "fs" / "manifest.json"
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), manifest


def test_sidecar_round_trip_and_tamper():
    with tempfile.TemporaryDirectory() as tmp:
        path, sha, manifest = _write(tmp, [("t::demo_0", 6, [2]), ("t::demo_1", 4, [])])
        assert manifest["infeasible_episode_count"] == 1 and manifest["infeasible_step_count"] == 1
        side = load_feasibility_sidecar(path, sha)
        assert side.raw_labels("t::demo_0").tolist() == [True, True, False, True, True, True]
        try:
            load_feasibility_sidecar(path, "0" * 64)
            raise AssertionError("expected hash failure")
        except ValueError:
            pass
        npz = Path(tmp) / "fs" / side.rows["t::demo_1"]["arrays_path"]
        npz.write_bytes(npz.read_bytes() + b"x")
        try:
            side.raw_labels("t::demo_1")
            raise AssertionError("expected array hash failure")
        except ValueError:
            pass


def test_logical_alignment_r0_r1_and_window():
    raw = np.array([True, True, False, True, True, True])
    assert logical_labels(raw).tolist() == raw.tolist()
    r1 = logical_labels(raw, np.arange(1, 6))           # act_source_index = 1..T-1
    assert r1.tolist() == [True, False, True, True, True]
    w = feasibility_window(r1, 0, 5, horizon=8)
    assert w.tolist() == [True, False, True, True, True, True, True, True]   # padded with last
    w = feasibility_window(np.array([True, True, False]), 1, 3, horizon=4)
    assert w.tolist() == [True, False, False, False]
    w = feasibility_window(np.arange(10) % 3 != 0, 0, 10, horizon=3, down_sample=2)
    assert w.tolist() == [False, True, True]


def test_build_logical_and_batch_matches_action_slicing():
    with tempfile.TemporaryDirectory() as tmp:
        path, sha, _ = _write(tmp, [("t::demo_0", 6, [2]), ("t::demo_1", 4, [3])])
        side = load_feasibility_sidecar(path, sha)
        eps = [Ep("t::demo_0", 6), Ep("t::demo_1", 4), Ep("t::demo_9", 3)]   # demo_9 absent -> all True
        r0 = build_logical_feasibility(eps, side)
        assert r0.tolist() == [1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1]
        recs = [Rec(np.arange(1, 6)), Rec(np.arange(1, 4)), Rec(np.arange(1, 3))]
        r1 = build_logical_feasibility(eps, side, recs)
        assert r1.tolist() == [1, 0, 1, 1, 1, 1, 1, 0, 1, 1]
        try:
            build_logical_feasibility(eps, side, missing="error")
            raise AssertionError("expected KeyError")
        except KeyError:
            pass
        # replay meta for R1: logical lengths 5, 3, 2 -> ends 5, 8, 10
        ends, lengths = np.array([5, 8, 10]), np.array([5, 3, 2])
        actions = np.arange(10)  # stand-in logical action array
        rows = np.array([[0, 0, 0], [4, 0, 0], [1, 1, 1], [1, 2, 2]])
        masks = batch_feasibility(r1, rows, ends, lengths, horizon=4)
        for b, (within, _, task) in enumerate(rows):
            s, e = ends[task] - lengths[task] + within, ends[task]
            act = actions[s:min(e, s + 4)]
            act = np.concatenate([act, np.repeat(act[-1:], 4 - len(act))])
            assert masks[b].tolist() == r1[act].tolist()


def test_post_action_indices_match_tools_definition():
    from ksp.datagen.generated_time_contract import post_action_indices
    try:
        from causal_time_sidecar import post_action_indices as reference
    except Exception:  # tools/ not on PYTHONPATH
        print("SKIP: tools/causal_time_sidecar not importable")
        return
    for T in (1, 2, 7):
        a, b = post_action_indices(T), reference(T)
        assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)


def _published(tmp, n=2, length=5):
    root = Path(tmp)
    canonical = root / "task_demo.hdf5"
    canonical.write_bytes(b"fake hdf5 payload")
    task = "repo::demonstration_data/view/task_demo.hdf5"
    episodes = [{"demo_key": f"demo_{100000 + i}", "episode_uid": f"{task}::demo_{100000 + i}", "role": "train",
                 "length": length, "is_task_error_correction": True, "prompt_only": False,
                 "ksp_data_kind": "ec_p1_grasp_slip"} for i in range(n)]
    manifest = {"status": "success", "verified": True, "canonical_published": True, "ksp_generated": True,
                "split": "train", "task_uid": task, "canonical_path": str(canonical),
                "canonical": {"sha256": hashlib.sha256(canonical.read_bytes()).hexdigest()}, "episodes": episodes}
    mpath = root / "task_demo.hdf5.manifest.json"
    mpath.write_text(json.dumps(manifest))
    items = [{"episode_uid": e["episode_uid"], "task_uid": task, "demo_key": e["demo_key"], "role": "train",
              "length": length, "canonical_path": str(canonical), "manifest_path": str(mpath),
              "ksp_data_kind": e["ksp_data_kind"]} for e in episodes]
    return task, canonical, mpath, items


def test_generated_time_contract_and_multi():
    from ksp.datagen.generated_time_contract import (GeneratedPostActionContract, MultiCausalReplayContract,
                                                     write_generated_time_bundle)
    from tsbpp.causal_replay import CausalReplayContract
    with tempfile.TemporaryDirectory() as tmp:
        task, canonical, mpath, items = _published(tmp)
        m = write_generated_time_bundle(items, Path(tmp) / "sidecar")
        assert m["query_count"] == 8 and m["episode_count"] == 2
        path = Path(tmp) / "sidecar" / "manifest.json"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        contract = GeneratedPostActionContract(path, expected_sha256=sha)
        assert isinstance(contract, CausalReplayContract)

        @dataclass
        class Ref:
            path: str
            task_uid: str
            demo_key: str
            episode_uid: str
            role: str
            length: int

        ref = Ref(str(canonical), task, items[0]["demo_key"], items[0]["episode_uid"], "train", 5)
        rec = contract.validate_episode(ref)
        assert rec.logical_length == 4 and rec.act_source_index.tolist() == [1, 2, 3, 4]
        assert rec.obs_source_index.tolist() == [0, 1, 2, 3] and rec.terminal_obs_source_index == 4
        for bad in (dict(role="val"), dict(length=6), dict(demo_key="demo_9")):
            try:
                contract.validate_episode(Ref(**{**ref.__dict__, **bad}))
                raise AssertionError(f"expected rejection for {bad}")
            except ValueError:
                pass
        multi = MultiCausalReplayContract([contract])
        assert multi.validate_episode(ref).logical_length == 4 and multi.sha256 != contract.sha256
        try:
            MultiCausalReplayContract([contract, contract])
            raise AssertionError("expected duplicate rejection")
        except ValueError:
            pass
        canonical.write_bytes(b"changed payload!!")
        try:
            contract.validate_episode(ref)
            raise AssertionError("expected stat change rejection")
        except ValueError:
            pass
        try:
            GeneratedPostActionContract(path, expected_sha256="0" * 64)
            raise AssertionError("expected hash rejection")
        except ValueError:
            pass


def test_integration_flags_and_sampling():
    natural = {"episodes": [{"episode_uid": "t::demo_0", "role": "train"}, {"episode_uid": "t::demo_1", "role": "val"}]}
    ec = {"episodes": [{"episode_uid": "t::demo_100000", "role": "train", "is_task_error_correction": True,
                        "ksp_data_kind": "ec_p1_grasp_slip"}]}
    b2 = {"episodes": [{"episode_uid": "t::demo_200000", "role": "train", "prompt_only": True, "ksp_data_kind": "b2_detour"},
                       {"episode_uid": "t::demo_200001", "role": "train", "prompt_only": True, "ksp_data_kind": "b2_detour"}]}
    flags = episode_flags_from_manifests([natural, ec, b2])
    order = ["t::demo_0", "t::demo_100000", "t::demo_200000", "t::demo_200001", "t::demo_1"]
    meta = meta_flag_arrays(order, flags)
    assert meta["is_task_error_correction"].tolist() == [False, True, False, False, False]
    assert meta["is_task_prompt_only"].tolist() == [False, False, True, True, False]
    rows = np.array([[0, i, i] for i in range(5)] + [[1, 2, 2]])
    kept = filter_prompt_only_queries(rows, meta["is_task_prompt_only"])
    assert kept[:, 2].tolist() == [0, 1, 4]
    # prompt candidates: natural train (0) + two detours (2, 3); EC (1) is excluded upstream
    p = prompt_choice_probabilities(np.array([0, 2, 3]), meta["is_task_prompt_only"])
    assert np.allclose(p, [0.5, 0.25, 0.25])
    assert np.allclose(prompt_choice_probabilities(np.array([0, 4]), meta["is_task_prompt_only"]), [0.5, 0.5])
    q = quota_counts(["train", "train", "train", "train", "val"], [flags[u] for u in order])
    assert q == {"train": 1, "val": 1, "test": 0, "ec": 1, "prompt_only": 2}
    try:
        episode_flags_from_manifests([{"episodes": [{"episode_uid": "x", "role": "val", "prompt_only": True}]}])
        raise AssertionError("expected val rejection")
    except ValueError:
        pass
