"""Numpy-only checks of the opt-in KSP data-pipeline hooks in tsbpp.

Runs anywhere: when torch / h5py / behavior_prompting are not installed, minimal
import stubs are registered so the pure functions of tsbpp.hdf5_replay and
tsbpp.canonical_libero_dataset can be imported (no HDF5 file or tensor is ever
touched here). On the server the real modules are used and nothing is stubbed.
Full dataset/batching round trips: test_tsbpp_integration_server.py.
"""
from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np


def _missing(name):
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def _install_stubs():
    stubbed = [name for name in ("torch", "h5py", "behavior_prompting") if _missing(name)]
    for name in ("torch", "h5py"):
        if name in stubbed:
            sys.modules[name] = types.ModuleType(name)
    if "behavior_prompting" in stubbed:
        leaves = {"behavior_prompting.common.replay_buffer": {"ReplayBuffer": type("ReplayBuffer", (), {})},
                  "behavior_prompting.train_network.model.common.rotation_transformer":
                      {"RotationTransformer": type("RotationTransformer", (), {})},
                  "behavior_prompting.train_network.dataset.base_dataset": {"BaseDataset": type("BaseDataset", (), {})},
                  "behavior_prompting.train_network.dataset.libero_replay_image_dataset":
                      {"LiberoReplayImageDataset": type("LiberoReplayImageDataset", (), {})}}
        for leaf, attrs in leaves.items():
            parts = leaf.split(".")
            for i in range(1, len(parts) + 1):
                name = ".".join(parts[:i])
                if name not in sys.modules:
                    module = types.ModuleType(name)
                    module.__path__ = []
                    sys.modules[name] = module
                    if i > 1:
                        setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], module)
            for key, value in attrs.items():
                setattr(sys.modules[leaf], key, value)
    return stubbed


_STUBBED = _install_stubs()
hr = importlib.import_module("tsbpp.hdf5_replay")
cld = importlib.import_module("tsbpp.canonical_libero_dataset")
EpisodeRef = hr.EpisodeRef
if _STUBBED:
    # Keep the stubs private to this module: later imports elsewhere must still fail/skip normally.
    for _name in list(sys.modules):
        if (_name.split(".")[0] in _STUBBED
                or _name in ("tsbpp.hdf5_replay", "tsbpp.canonical_libero_dataset")):
            del sys.modules[_name]


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _natural_record(task, path, n_train=2, n_val=1, length=6, language="do x"):
    episodes = [dict(demo_key=f"demo_{i}", episode_uid=f"{task}::demo_{i}", role="train", length=length)
                for i in range(n_train)]
    episodes += [dict(demo_key=f"demo_{50 + i}", episode_uid=f"{task}::demo_{50 + i}", role="val", length=length)
                 for i in range(n_val)]
    return dict(status="success", verified=True, canonical_published=True, task_uid=task, language=language,
                canonical_path=str(path), episodes=episodes)


def _generated_record(task, path, kinds, length=5, language="do x"):
    episodes = []
    for i, kind in enumerate(kinds):
        key = f"demo_{(200000 if kind == 'b2_detour' else 100000) + i}"
        episodes.append({"demo_key": key, "episode_uid": f"{task}::{key}", "role": "train", "length": length,
                         "is_task_error_correction": kind.startswith("ec"), "prompt_only": kind == "b2_detour",
                         "ksp_data_kind": kind})
    return dict(status="success", verified=True, canonical_published=True, ksp_generated=True, split="train",
                task_uid=task, language=language, canonical_path=str(path),
                canonical={"path": str(path), "sha256": "0" * 64}, episodes=episodes)


# ---------------------------------------------------------------------------- hdf5_replay


def test_episode_ref_flags_default_and_validation():
    ref = EpisodeRef("/x.hdf5", "t", "demo_0", "t::demo_0", "train", 4)
    assert ref.is_error_correction is False and ref.prompt_only is False
    assert ref == EpisodeRef("/x.hdf5", "t", "demo_0", "t::demo_0", "train", 4, None, False, False)
    _raises(ValueError, EpisodeRef, "/x", "t", "d", "t::d", "train", 4, is_error_correction=True, prompt_only=True)
    _raises(ValueError, EpisodeRef, "/x", "t", "d", "t::d", "val", 4, is_error_correction=True)
    _raises(TypeError, EpisodeRef, "/x", "t", "d", "t::d", "train", 4, prompt_only=1)


def test_manifest_flags_and_meta_only_when_present():
    natural = _natural_record("t", "/data/t.hdf5")
    refs = hr.episode_refs_from_manifests([natural])
    assert not any(e.is_error_correction or e.prompt_only for e in refs)
    assert hr.generated_flag_meta(refs) == {}  # natural-only: replay meta unchanged
    generated = hr.episode_refs_from_manifests([_generated_record("t", "/data/g.hdf5",
                                                                  ["ec_p1_grasp_slip", "b2_detour"])])
    assert [(e.is_error_correction, e.prompt_only) for e in generated] == [(True, False), (False, True)]
    meta = hr.generated_flag_meta(refs + generated)
    assert meta["is_task_error_correction"].tolist() == [False] * 3 + [True, False]
    assert meta["is_episode_error_correction"].tolist() == meta["is_task_error_correction"].tolist()
    assert meta["is_task_prompt_only"].tolist() == [False] * 3 + [False, True]
    only_ec = hr.generated_flag_meta(refs + generated[:1])
    assert set(only_ec) == {"is_task_error_correction", "is_episode_error_correction"}
    assert set(hr.generated_flag_meta(refs + generated[1:])) == {"is_task_prompt_only"}


# ---------------------------------------------------------------------------- selection


def _selection_refs():
    natural = hr.episode_refs_from_manifests([_natural_record("t", "/data/t.hdf5"),
                                              _natural_record("u", "/data/u.hdf5")])
    generated = hr.episode_refs_from_manifests([
        _generated_record("t", "/gen/ec/t.hdf5", ["ec_p1_grasp_slip", "ec_p3_transport_drop"]),
        _generated_record("t", "/gen/b2/t.hdf5", ["b2_detour"]),
        _generated_record("v", "/gen/ec/v.hdf5", ["ec_p1_grasp_slip"])])
    return natural, generated


def test_select_default_is_unchanged_and_generated_is_appended():
    natural, generated = _selection_refs()
    args = dict(task_uids=["t"], train_episode_uids=None, expected_train_demos=2, expected_val_demos=1)
    base = cld.select_experiment_episodes(natural, **args)
    assert base == tuple(e for e in natural if e.task_uid == "t")
    combined = cld.select_experiment_episodes(natural, **args, generated_refs=generated)
    assert combined[:3] == base and [e.demo_key for e in combined[3:]] == ["demo_100000", "demo_100001",
                                                                            "demo_200000"]
    # Quotas count natural episodes only; generated episodes never satisfy them.
    _raises(ValueError, cld.select_experiment_episodes, natural, **(args | dict(expected_train_demos=5)),
            generated_refs=generated)
    picked = cld.select_experiment_episodes(natural, **args, generated_refs=generated,
                                            generated_train_episode_uids=["t::demo_200000"])
    assert [e.episode_uid for e in picked[3:]] == ["t::demo_200000"]
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_refs=generated,
            generated_train_episode_uids=["v::demo_100000"])  # unselected task
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_train_episode_uids=[])
    # Train filter still applies to natural only; expected_train_demos=None skips the train quota.
    narrowed = cld.select_experiment_episodes(natural, **(args | dict(train_episode_uids=["t::demo_0"],
                                                                     expected_train_demos=None)),
                                              generated_refs=generated)
    assert [e.episode_uid for e in narrowed] == ["t::demo_0", "t::demo_50", "t::demo_100000", "t::demo_100001",
                                                 "t::demo_200000"]
    _raises(ValueError, cld.select_experiment_episodes, natural, **(args | dict(expected_val_demos=None)))


def test_select_rejects_bad_generated_data():
    natural, generated = _selection_refs()
    args = dict(task_uids=["t"], train_episode_uids=None, expected_train_demos=2, expected_val_demos=1)
    # flagged episodes inside the natural manifests
    _raises(ValueError, cld.select_experiment_episodes, natural + generated, **args)
    same_file = hr.episode_refs_from_manifests([_generated_record("t", "/data/t.hdf5", ["ec_p1_grasp_slip"])])
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_refs=same_file)
    language = hr.episode_refs_from_manifests([_generated_record("t", "/g.hdf5", ["b2_detour"], language="other")])
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_refs=language)
    clash = (EpisodeRef("/g2.hdf5", "t", "demo_0", "t::demo_0", "train", 5, "do x", is_error_correction=True),)
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_refs=clash)
    _raises(ValueError, cld.select_experiment_episodes, natural, **args, generated_refs=generated + generated[:1])


def test_generated_manifests_are_sha_pinned_and_paths_resolve_beside_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "gen").mkdir()
        manifest = tmp / "gen" / "t.hdf5.manifest.json"
        record = _generated_record("t", "t.hdf5", ["ec_p1_grasp_slip"])
        record["canonical_path"] = "t.hdf5"
        manifest.write_text(json.dumps(record))
        refs = cld.generated_episode_refs([{"path": str(manifest), "sha256": _sha(manifest)}])
        assert refs[0].path == str((tmp / "gen" / "t.hdf5").resolve()) and refs[0].is_error_correction
        assert cld.generated_episode_refs([(str(manifest), _sha(manifest))]) == refs
        _raises(ValueError, cld.generated_episode_refs, [{"path": str(manifest), "sha256": "0" * 64}])
        _raises(ValueError, cld.generated_episode_refs, str(manifest))
        natural = tmp / "natural.json"
        natural.write_text(json.dumps(_natural_record("t", tmp / "n.hdf5")))
        _raises(ValueError, cld.generated_episode_refs, [{"path": str(natural), "sha256": _sha(natural)}])


def _write_publication(tmp, mode, task, kinds, time_sidecar_bytes=b'{"x": 1}'):
    tmp = Path(tmp)
    record = _generated_record(task, tmp / f"{mode}_{task}.hdf5", kinds)
    manifest = tmp / f"{mode}_{task}.manifest.json"
    manifest.write_text(json.dumps(record))
    sidecar = tmp / f"{mode}_time" / "manifest.json"
    sidecar.parent.mkdir()
    sidecar.write_bytes(time_sidecar_bytes)
    index = {"mode": mode, "manifests": [{"task_uid": task, "manifest_path": str(manifest),
                                          "manifest_sha256": _sha(manifest)},
                                         {"task_uid": "other", "manifest_path": "/missing.json",
                                          "manifest_sha256": "0" * 64}],
             "time_sidecar": {"manifest": str(sidecar), "sha256": _sha(sidecar)}}
    publication = tmp / f"publication_{mode}.json"
    publication.write_text(json.dumps(index))
    return {"path": str(publication), "sha256": _sha(publication)}, sidecar


def test_extend_selection_with_generated():
    with tempfile.TemporaryDirectory() as tmp:
        ec, ec_sidecar = _write_publication(tmp, "ec", "t", ["ec_p1_grasp_slip", "ec_p3_transport_drop"])
        b2, b2_sidecar = _write_publication(tmp, "b2", "t", ["b2_detour"], b'{"y": 2}')
        selection = dict(task_uids=["t"], manifest_paths=["/n.json"], train_episode_uids=["t::demo_0"],
                         validation_episode_uids=["t::demo_50"], time_protocol="r1_post_action",
                         causal_sidecar_manifest="/s.json", causal_sidecar_sha256="1" * 64)
        out = cld.extend_selection_with_generated(selection, [ec, b2])
        assert {k: selection[k] for k in selection} == {k: out[k] for k in selection}  # natural part untouched
        assert out["generated_train_episode_uids"] == ["t::demo_100000", "t::demo_100001", "t::demo_200000"]
        assert [m["sha256"] for m in out["generated_manifest_paths"]] == [
            _sha(Path(tmp) / "ec_t.manifest.json"), _sha(Path(tmp) / "b2_t.manifest.json")]
        assert out["extra_causal_sidecars"] == [{"manifest": str(ec_sidecar), "sha256": _sha(ec_sidecar)},
                                                {"manifest": str(b2_sidecar), "sha256": _sha(b2_sidecar)}]
        assert out["generated_episode_counts"] == {"ec_p1_grasp_slip": 1, "ec_p3_transport_drop": 1, "b2_detour": 1}
        assert set(cld.KSP_SELECTION_DATASET_KEYS) <= set(out)
        r0 = cld.extend_selection_with_generated(dict(selection, time_protocol="r0_native"), [ec])
        assert r0["extra_causal_sidecars"] is None and len(r0["generated_train_episode_uids"]) == 2
        none = cld.extend_selection_with_generated(dict(selection, task_uids=["u"]), [ec])
        assert none["generated_manifest_paths"] is None and none["extra_causal_sidecars"] is None
        _raises(ValueError, cld.extend_selection_with_generated, out, [ec])
        _raises(ValueError, cld.extend_selection_with_generated,
                dict(selection, train_episode_uids=["t::demo_100000"]), [ec])
        _raises(ValueError, cld.extend_selection_with_generated, selection, [ec, ec])
        ec_sidecar.write_bytes(b"tampered")
        _raises(ValueError, cld.extend_selection_with_generated, selection, [ec])


# ---------------------------------------------------------------------------- causal contracts


def test_build_causal_contract_dispatches_generated_bundles():
    from ksp.datagen.generated_time_contract import (GeneratedPostActionContract, MultiCausalReplayContract,
                                                     write_generated_time_bundle)

    class FakeNatural(cld.CausalReplayContract):
        def __init__(self, path, *, expected_sha256):
            self.sha256, self.evidence_type, self.episodes = expected_sha256, "rgb_action_replay_suite_v1", {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        canonical = tmp / "t.hdf5"
        canonical.write_bytes(b"payload")
        record = _generated_record("t", canonical, ["ec_p1_grasp_slip"])
        record["canonical"]["sha256"] = _sha(canonical)
        manifest = tmp / "t.manifest.json"
        manifest.write_text(json.dumps(record))
        e = record["episodes"][0]
        write_generated_time_bundle([dict(e, task_uid="t", canonical_path=str(canonical), manifest_path=str(manifest))],
                                    tmp / "time")
        side = tmp / "time" / "manifest.json"
        original = cld.CausalReplayContract
        cld.CausalReplayContract = FakeNatural
        try:
            plain = cld.build_causal_contract("/n.json", "a" * 64)
            assert type(plain) is FakeNatural
            multi = cld.build_causal_contract("/n.json", "a" * 64, [{"manifest": str(side), "sha256": _sha(side)}])
        finally:
            cld.CausalReplayContract = original
        assert isinstance(multi, MultiCausalReplayContract)
        assert any(isinstance(c, GeneratedPostActionContract) for c in multi.contracts)
        ref = hr.episode_refs_from_manifests([dict(record)])[0]
        assert multi.validate_episode(ref).act_source_index.tolist() == [1, 2, 3, 4]


# ---------------------------------------------------------------------------- prompt pools


def test_prompt_choice_weights():
    assert cld.prompt_choice_weights([False, True, True], None) is None
    assert cld.prompt_choice_weights([False, False], 0.5) is None   # one pool empty -> uniform
    assert cld.prompt_choice_weights([True, True], 0.5) is None
    assert np.allclose(cld.prompt_choice_weights([False, True, True], 0.5), [0.5, 0.25, 0.25])
    assert np.allclose(cld.prompt_choice_weights([False, False, True], 0.2), [0.4, 0.4, 0.2])
    for bad in (True, -0.1, 1.5, "0.5"):
        _raises(ValueError, cld.validate_prompt_only_prompt_prob, bad)
    assert cld.validate_prompt_only_prompt_prob(None) is None and cld.validate_prompt_only_prompt_prob(1) == 1.0
    from ksp.datagen.integration import prompt_choice_probabilities
    flags = np.array([False, True, False, True, True])
    assert np.allclose(cld.prompt_choice_weights(flags, 0.5), prompt_choice_probabilities(np.arange(5), flags))


def _sampler(n_episodes=5, length=4, prompt_only=None, ec=None, roles=None, mode="pair", only_prompt=False):
    roles = roles or ["train"] * n_episodes
    meta = dict(episode_uids=np.array([f"t::demo_{i}" for i in range(n_episodes)]),
                task_uids=np.array(["t"] * n_episodes), episode_roles=np.array(roles))
    if prompt_only is not None:
        meta[cld.PROMPT_ONLY_META] = np.array(prompt_only)
    replay = types.SimpleNamespace(meta=meta, n_tasks=n_episodes,
                                   is_task_error_correction=None if ec is None else np.array(ec))
    rows = np.array([(w, e, e) for e in range(n_episodes) for w in range(length)], dtype=np.int64)
    return types.SimpleNamespace(replay_buffer=replay, task_to_episode_idxs=np.arange(n_episodes),
                                 mask=np.ones(n_episodes, bool), indices=rows, prompt_indices=rows[:, 2] * 0 + 9,
                                 only_prompt=only_prompt, only_goal_image=False, use_prompting=True,
                                 prompt_sample_mode=mode, sample_type="task")


def test_filter_prompt_only_queries_rows_and_native_prompts():
    sampler = _sampler(prompt_only=[False, True, False, True, False])
    before = sampler.indices.copy()
    cld.filter_prompt_only_queries(sampler, None)
    assert sampler.indices is not None and np.array_equal(sampler.indices, before)  # untouched without flags
    sampler.prompt_indices = np.arange(len(before))
    cld.filter_prompt_only_queries(sampler, np.array([False, True, False, True, False]))
    assert sorted(set(sampler.indices[:, 2].tolist())) == [0, 2, 4]
    assert np.array_equal(sampler.prompt_indices, np.flatnonzero(~np.isin(before[:, 2], [1, 3])))
    prompt_view = _sampler(only_prompt=True)
    rows = prompt_view.indices
    cld.filter_prompt_only_queries(prompt_view, np.ones(5, bool))
    assert prompt_view.indices is rows
    _raises(NotImplementedError, cld.filter_prompt_only_queries, _sampler(mode="sequence"), np.ones(5, bool))


def test_distinct_prompts_unchanged_without_prompt_only_and_weighted_with_it():
    plain = cld._distinct_episode_prompt_indices(_sampler(), role="train", seed=3)
    assert np.array_equal(plain, cld._distinct_episode_prompt_indices(_sampler(), role="train", seed=3,
                                                                       prompt_only_prompt_prob=0.5))
    # EC segments are never prompts.
    ec = cld._distinct_episode_prompt_indices(_sampler(ec=[False, True, False, False, False]), role="train", seed=3)
    assert 1 not in set(ec.tolist())
    flags = [False, False, True, True, True]
    sampler = _sampler(n_episodes=5, length=4000, prompt_only=flags)
    cld.filter_prompt_only_queries(sampler, np.array(flags))
    uniform = cld._distinct_episode_prompt_indices(sampler, role="train", seed=5)
    weighted = cld._distinct_episode_prompt_indices(sampler, role="train", seed=5, prompt_only_prompt_prob=0.5)
    for prompts in (uniform, weighted):
        assert not (prompts == sampler.indices[:, 1]).any()  # never the query's own episode
    share = lambda p: np.isin(p, [2, 3, 4]).mean()  # noqa: E731
    # Queries are episodes 0 and 1 only; each has 3 prompt-only of 4 eligible prompts.
    assert abs(share(uniform) - 0.75) < 0.02
    assert abs(share(weighted) - 0.5) < 0.02
    unfiltered = _sampler(prompt_only=flags)
    _raises(ValueError, cld._distinct_episode_prompt_indices, unfiltered, role="train", seed=1)


# ---------------------------------------------------------------------------- feasibility


@dataclass
class _Rec:
    act_source_index: np.ndarray


def _write_feasibility(tmp, specs):
    from ksp.datagen.feasibility_sidecar import write_feasibility_sidecar
    from ksp.datagen.envelope import demo_summary
    rows = []
    for uid, task, T, bad in specs:
        ok = np.ones(T, bool)
        ok[bad] = False
        labels = dict(action_feasible=ok, dpos_ok=ok, drot_ok=np.ones(T, bool), box_ok=np.ones(T, bool),
                      commanded_dpos_m=np.zeros(T), commanded_drot_rad=np.zeros(T), achieved_dpos_m=np.zeros(T),
                      achieved_drot_rad=np.zeros(T))
        rows.append(dict(episode_uid=uid, task_uid=task, role="train", length=T, canonical_path="/x",
                         canonical_sha256="0" * 64, labels=labels, summary=demo_summary(labels)))
    write_feasibility_sidecar(Path(tmp) / "fs", rows, envelope={}, provenance={})
    path = Path(tmp) / "fs" / "manifest.json"
    return str(path), _sha(path)


def test_feasibility_window_matches_native_action_slicing_and_ksp_helper():
    from ksp.datagen.feasibility_sidecar import feasibility_window
    rng = np.random.default_rng(0)
    logical = rng.random(40) > 0.3
    actions = np.arange(40)
    for horizon, down in ((16, 1), (16, 2), (5, 3)):
        for start in range(0, 30):
            end = 30
            window = cld.action_feasibility_window(logical, start, end, horizon, down)
            # native SequenceSampler.sample_sequence_without_prompting action slice + padding
            stop = min(end, start + (horizon - 1) * down + 1)
            native = actions[start:stop:down]
            native = np.concatenate([native, np.repeat(native[-1:], horizon - len(native))])
            assert window.tolist() == logical[native].tolist()
            assert window.tolist() == feasibility_window(logical, start, end, horizon, down).tolist()


def test_logical_feasibility_and_per_sample_window_r0_r1():
    with tempfile.TemporaryDirectory() as tmp:
        path, sha = _write_feasibility(tmp, [("t::demo_0", "t", 6, [2, 5]), ("t::demo_1", "t", 4, [0])])
        episodes = (EpisodeRef("/a", "t", "demo_0", "t::demo_0", "train", 6),
                    EpisodeRef("/a", "t", "demo_1", "t::demo_1", "train", 4),
                    EpisodeRef("/a", "t", "demo_9", "t::demo_9", "train", 3))  # absent -> all feasible
        r0 = types.SimpleNamespace(episodes=episodes, _causal_indices=None,
                                   logical_episode_lengths=np.array([6, 4, 3]))
        assert cld.logical_action_feasibility(r0, path, sha).tolist() == [1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]
        records = tuple(_Rec(np.arange(1, e.length)) for e in episodes)
        r1 = types.SimpleNamespace(episodes=episodes, _causal_indices=records,
                                   logical_episode_lengths=np.array([5, 3, 2]))
        logical = cld.logical_action_feasibility(r1, path, sha)
        assert logical.tolist() == [1, 0, 1, 1, 0, 1, 1, 1, 1, 1]
        _raises(ValueError, cld.logical_action_feasibility, r1, path, "0" * 64)
        wrong = (EpisodeRef("/a", "u", "demo_0", "t::demo_0", "train", 6),)
        _raises(ValueError, cld.logical_action_feasibility,
                types.SimpleNamespace(episodes=wrong, _causal_indices=None, logical_episode_lengths=np.array([6])),
                path, sha)
        # Per-sample window through the dataset method (R1 layout: ends 5, 8, 10).
        dataset = object.__new__(cld.CanonicalLiberoDataset)
        dataset._action_feasible = logical
        dataset.replay_buffer = types.SimpleNamespace(task_data_ends=np.array([5, 8, 10]),
                                                      task_lengths=np.array([5, 3, 2]),
                                                      episode_ends=np.array([5, 8, 10]),
                                                      logical_episode_lengths=np.array([5, 3, 2]))
        dataset.sampler = types.SimpleNamespace(indices=np.array([[0, 0, 0], [3, 0, 0], [1, 1, 1], [1, 2, 2]]),
                                                key_horizon={"action": 4}, key_down_sample_steps={"action": 1})
        windows = [dataset.action_feasible_for_index(i) for i in range(4)]
        assert all(w.dtype == np.float32 and w.shape == (4,) for w in windows)
        assert [w.tolist() for w in windows] == [[1, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
        dataset.sampler.indices = np.array([[3, 0, None]], dtype=object)  # episode sampling
        assert dataset.action_feasible_for_index(0).tolist() == [1, 0, 0, 0]
