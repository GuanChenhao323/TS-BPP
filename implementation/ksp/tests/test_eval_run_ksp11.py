"""--policy-kind ksp11 in tools/ksp/eval_run.py without torch: registration, the mapping onto the ksp9 paths (as ksp10),
a ksp11 twin of every ksp10 branch, the ksp11_kf prompt hook (ksp11.eval.attach_keyframes) and the trial record
(ksp11_summary / ksp11_* npz arrays / the key-frame block summary)."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "ksp"
SRC = TOOLS / "eval_run.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_run", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # puts implementation/ and tools/ on sys.path (as for every eval_run test)
    return mod


ER = _load()

from ksp.eval import prompt_transforms as pt  # noqa: E402
from ksp.tests.test_eval_analysis import base_log  # noqa: E402
from ksp9 import augment as A9  # noqa: E402
from ksp11 import eval as E  # noqa: E402
from ksp11 import keyframes as KF  # noqa: E402

H = W = 8


def width(T=300):
    w = np.full(T, 0.08)
    w[61:71] = np.linspace(0.08, 0.01, 11)[1:]
    w[71:151] = 0.01
    w[151:161] = np.linspace(0.01, 0.08, 11)[1:]
    w[161:] = 0.08
    return w                                                     # grasp at 60, release at 150


class FakeSource:
    """ksp.eval.libero_rollout.PromptSource API used by the ksp11 hook (accessor / raw_lowdim / raw_actions / uid)."""

    def __init__(self, T=300):
        self.T = T
        self.read = []

    def accessor(self, i):
        def get(frames):
            f = np.asarray(frames, np.int64)
            self.read.append((i, f.tolist()))
            return {'agentview_rgb': np.stack([np.full((3, H, W), s / 1000.0, np.float32) for s in f]),
                    'eye_in_hand_rgb': np.stack([np.full((3, H, W), 0.5 + s / 1000.0, np.float32) for s in f])}
        return get

    def raw_lowdim(self, i, key):
        if key != 'gripper_states':
            raise KeyError(key)
        w = width(self.T)
        return np.stack([w / 2, -w / 2], 1)

    def raw_actions(self, i):
        return np.zeros((self.T, 10), np.float32)

    def episode_uid(self, i):
        return f'task_a::demo_{i}'


def actions(T=300):
    a = np.zeros((T, 10), np.float32)
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    return a


# ------------------------------------------------------------------------------------------------ registration
def test_ksp11_is_registered_next_to_ksp10():
    assert ER.POLICY_KINDS == ("bpp", "ksp", "ksp7", "ksp9", "ksp10", "ksp11")
    assert callable(ER.ksp11_prompt_keyframes)


def _run_until_manifest(tmp_path, kind, *extra):
    """main() up to the first input read (a manifest that fails validation): run.json shows the resolved kind."""
    bad = tmp_path / f"{kind}_manifest.json"
    bad.write_text(json.dumps({"split": "train"}))
    out = tmp_path / f"run_{kind}"
    argv = ["--policy-kind", kind, "--checkpoint", str(tmp_path / "x.ckpt"), "--bpp-root", str(tmp_path),
            "--manifest", str(bad), "--out", str(out), "--gpu", "0", "--allow-busy-gpu", *extra]
    with pytest.raises(ValueError):
        ER.main(argv)
    return json.loads((out / "run.json").read_text())


def test_main_maps_ksp11_onto_the_ksp9_paths_like_ksp10(tmp_path):
    r11 = _run_until_manifest(tmp_path, "ksp11", "--ksp9-no-ema")    # ksp9 flags are accepted (internal kind ksp9)
    r10 = _run_until_manifest(tmp_path, "ksp10", "--ksp9-no-ema")
    rb = _run_until_manifest(tmp_path, "bpp", "--checkpoint-sha256", "0" * 64)
    assert r11["policy_kind"] == "ksp11" and r10["policy_kind"] == "ksp10" and r11["status"] == "failed"
    for key in ("batching", "overlength", "keep_application", "transform"):
        assert r11[key] == r10[key], key
    assert r11["batching"] == "by-prompt" and rb["batching"] == "native"
    with pytest.raises(SystemExit):                                   # ksp7-only flags stay refused (as for ksp10)
        ER.main(["--policy-kind", "ksp11", "--checkpoint", "x", "--bpp-root", str(tmp_path), "--manifest", "m",
                 "--out", str(tmp_path / "never"), "--gpu", "0", "--key-swap"])
    assert not (tmp_path / "never").exists()


# ------------------------------------------------------------------------------------------------ branch wiring
def _args_attr(node, attr):
    return any(isinstance(n, ast.Attribute) and n.attr == attr and isinstance(n.value, ast.Name) and n.value.id == "args"
               for n in ast.walk(node))


def _res_get(node, key):
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args
               and isinstance(n.args[0], ast.Constant) and n.args[0].value == key for n in ast.walk(node))


def test_every_ksp10_branch_has_a_ksp11_twin():
    """Each `if args.ksp10:` (and the trial's `if res.get("ksp10")`) is followed within three statements by an
    `if args.ksp11:` / `if res.get("ksp11")`, or continues as `elif args.ksp11:`."""
    tree = ast.parse(SRC.read_text())
    sites = []
    for parent in ast.walk(tree):
        for field in ("body", "orelse", "finalbody", "handlers"):
            stmts = getattr(parent, field, None)
            if not isinstance(stmts, list):
                continue
            for i, st in enumerate(stmts):
                if not isinstance(st, ast.If):
                    continue
                for is_10, is_11 in ((lambda n: _args_attr(n, "ksp10"), lambda n: _args_attr(n, "ksp11")),
                                     (lambda n: _res_get(n, "ksp10"), lambda n: _res_get(n, "ksp11"))):
                    if is_10(st.test):
                        nxt = [s for s in stmts[i + 1:i + 4] + list(st.orelse[:1]) if isinstance(s, ast.If)]
                        sites.append((st.lineno, any(is_11(s.test) for s in nxt)))
    assert len(sites) >= 5, sites                                     # kind, run.json, task PE, engine, trial
    assert all(ok for _, ok in sites), [ln for ln, ok in sites if not ok]
    text = SRC.read_text()
    assert 'args.ksp10 = args.policy_kind == "ksp10"' in text        # the ksp10 lines themselves are unchanged
    assert "k11e.make_engine" in text and "trace_summary11(k11, inserted=meta.get(\"prompt_inserted_chunks\"))" in text
    assert "_k11e.choose_state_key(args.state_key" in text and "_k11e.check_target(" in text


# ------------------------------------------------------------------------------------------------ prompt hook
def prompt_dict(n):
    return {"obs": {"agentview_rgb": np.zeros((1, n, 3, H, W), np.float32),
                    "eye_in_hand_rgb": np.zeros((1, n, 3, H, W), np.float32)},
            "action": np.zeros((1, n, 20, 10), np.float32), "metadata": {"task_indices": np.array([[0]])}}


def test_ksp11_prompt_keyframes_attaches_the_block():
    src = FakeSource()
    enc = SimpleNamespace(slow=True, ksp11_cfg=dict(kf_grip_delta=0.01), world_key="agentview_rgb",
                          wrist_key="eye_in_hand_rgb", wrist_on=True)
    policy = SimpleNamespace(obs_encoder=enc)
    cp = pt.apply_transform("pause_long", actions(), seed=pt.transform_seed(2, "task_a", "task_a::demo_3"))
    plan = dict(prompt_index=3, prompt_episode_uid="task_a::demo_3", cp=cp)
    prompt = prompt_dict(cp.n_chunks)
    out, info = ER.ksp11_prompt_keyframes(policy, src, plan, prompt, 20)
    blk = out["metadata"][E.KF_META]
    assert E.KF_META not in prompt["metadata"] and out["metadata"]["task_indices"] is prompt["metadata"]["task_indices"]
    assert blk["src_map"].tolist() == A9.chunk_source_chunks(cp).tolist() and len(blk["src_map"]) == cp.n_chunks
    assert KF.unpack_events(blk) == [(60, "grasp"), (150, "release")]
    assert src.read == [(3, [60, 150])]                               # the plan's own prompt demo, native steps
    assert np.allclose(blk["agentview"][0], 0.06) and np.allclose(blk["wrist"][1], 0.65)
    assert np.array_equal(blk["seed"], KF.seed_from_uid("task_a::demo_3"))
    assert info["events"] == [[60, "grasp"], [150, "release"]] and info["n_events"] == 2
    assert not info["src_map_identity"] and info["n_chunks"] == cp.n_chunks
    json.dumps(info)                                                  # goes into every trial json
    enc.wrist_on = False                                              # kf_wrist none: wrist slots empty
    out_nw, _ = ER.ksp11_prompt_keyframes(policy, src, plan, prompt, 20)
    assert not out_nw["metadata"][E.KF_META]["wrist"].any()
    enc.slow = False                                                  # slow off (= L2): nothing attached
    out_off, info_off = ER.ksp11_prompt_keyframes(policy, src, plan, prompt, 20)
    assert out_off is prompt and info_off is None
    # v11.1 defaults: no world key -> has_world False recorded, no labels -> no 'labels' entry
    assert info["has_world"] == [False, False] and info["n_has_world"] == 0 and info["world_key"] is None
    assert "labels" not in info and not set(E.LABEL_FIELDS) & set(blk)


def test_ksp11_world_key_rule():
    assert ER.ksp11_world_key("invisible", "agentview_world_256") == "agentview_world_256"
    assert ER.ksp11_world_key("invisible", "my_world") == "my_world"
    assert ER.ksp11_world_key("masked_plate", "agentview_world_256") == "agentview_plate_256"   # = the loop's rule
    assert ER.ksp11_world_key("masked_plate", "custom_plate") == "custom_plate"
    assert ER.ksp11_world_key("masked", "agentview_world_256") is None
    text = SRC.read_text()                                            # the 1 Hz prompt-world rule it mirrors
    assert 'wk = "agentview_plate_256"' in text and "world_key=wv11" in text


def _write_labels(root, uid, T=300):
    """Synthetic label npz (tools/ksp11/labels.py layout): the end effector sits at object 0 before step 100, at
    object 1 after; z = t / 1000."""
    t = np.arange(T, dtype=np.float32)
    pos = np.zeros((T, 2, 3), np.float32)
    pos[..., 0] = [0.0, 1.0]
    pos[..., 2] = (t / 1000.0)[:, None]
    ee = np.stack([np.where(t < 100, 0.05, 0.98), np.zeros(T), t / 1000.0], 1).astype(np.float32)
    px = np.full((T, 2, 2), 64.0, np.float32)
    p = Path(root) / (uid.replace("::", "__") + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, obj_names=np.array(["bowl", "plate"]), obj_pos=pos, obj_px=px, ee_pos=ee,
             obj_vis=np.ones((T, 2), bool))


def test_ksp11_prompt_keyframes_world_view_and_label_record(tmp_path, monkeypatch):
    src = FakeSource()
    calls = []
    raw = np.random.default_rng(0).integers(0, 256, (300, 16, 16, 3)).astype(np.uint8)

    def fake_prompt_world(psource, cp, srcs, world_key):              # = ksp9_prompt_world's contract
        calls.append((np.asarray(cp.sources).tolist(), np.asarray(cp.frames).tolist(), list(srcs), world_key))
        if world_key == "missing_key":
            return None
        return np.ascontiguousarray(raw[np.asarray(cp.frames)].transpose(0, 3, 1, 2)[..., ::-1, :])
    monkeypatch.setattr(ER, "ksp9_prompt_world", fake_prompt_world)
    enc = SimpleNamespace(slow=True, ksp11_cfg=dict(kf_grip_delta=0.01), world_key="agentview_rgb",
                          wrist_key="eye_in_hand_rgb", wrist_on=True)
    policy = SimpleNamespace(obs_encoder=enc)
    cp = pt.apply_transform("pause_long", actions(), seed=pt.transform_seed(2, "task_a", "task_a::demo_3"))
    plan = dict(prompt_index=3, prompt_episode_uid="task_a::demo_3", cp=cp)
    _write_labels(tmp_path, "task_a::demo_3")
    store = ER.ksp11_label_store(tmp_path)
    assert ER.ksp11_label_store(tmp_path) is store and ER.ksp11_label_store(None) is None
    out, info = ER.ksp11_prompt_keyframes(policy, src, plan, prompt_dict(cp.n_chunks), 20,
                                          world_key="agentview_world_256", labels=store)
    assert calls == [([0, 0], [60, 150], [3], "agentview_world_256")]  # the primary demo at its native event steps
    blk = out["metadata"][E.KF_META]
    assert blk["has_world"].tolist() == [True, True] + [False] * 6 and blk["agentview_world"].shape == (8, 3, H, W)
    want = E.world_like_prompt(fake_prompt_world(None, SimpleNamespace(sources=[0, 0], frames=[60, 150]), [3], "k"),
                               (3, H, W))
    assert np.allclose(blk["agentview_world"][:2], want) and 0 <= blk["agentview_world"].min() <= 1
    # the policy sees images only: no label field in the block, no ksp11_corr_* key
    assert not set(E.LABEL_FIELDS) & set(blk) and not any(k.startswith("ksp11_corr") for k in out)
    assert info["has_world"] == [True, True] and info["n_has_world"] == 2 and info["world_key"] == "agentview_world_256"
    lab = info["labels"]
    assert lab["obj_names"] == ["bowl", "plate"] and lab["obj_idx"] == [0, 1] and lab["obj"] == ["bowl", "plate"]
    assert lab["n_obj"] == 2 and lab["ee_obj_dist_m"] == [0.05, 0.02]
    frames = E.prompt_chunk_frames(cp.n_chunks, cp, 20)
    assert lab["chunk_frames"] == frames.tolist() and len(lab["obj_pos_chunks"]) == cp.n_chunks
    assert lab["ee_pos_chunks"][1][2] == round(float(frames[1]) / 1000.0, 4)
    json.dumps(info, allow_nan=False)                                 # strict JSON (NaN -> null) in every trial json
    # a prompt file without the world key: has_world False, loudly (once per process)
    E._WARNED.discard("ksp11_eval_no_world")
    with pytest.warns(UserWarning, match="world-view key"):
        out2, info2 = ER.ksp11_prompt_keyframes(policy, src, plan, prompt_dict(cp.n_chunks), 20,
                                                world_key="missing_key")
    assert info2["n_has_world"] == 0 and not out2["metadata"][E.KF_META]["agentview_world"].any()
    # a prompt demo without a label file: loud, with the uid
    plan_x = dict(plan, prompt_episode_uid="task_a::demo_8")
    with pytest.raises(FileNotFoundError, match="task_a::demo_8"):
        ER.ksp11_prompt_keyframes(policy, src, plan_x, prompt_dict(cp.n_chunks), 20, labels=store)


def test_assert_no_label_inputs_guards_the_policy_input():
    blk = KF.pack_events([(60, "grasp")], np.zeros((1, 3, H, W)), np.zeros((1, 3, H, W)), seed=np.zeros(8, np.uint8))
    E.assert_no_label_inputs(dict(obs={}, metadata={E.KF_META: blk}))
    with pytest.raises(AssertionError, match="obj_idx"):
        E.assert_no_label_inputs(dict(obs={}, metadata={E.KF_META: dict(blk, obj_idx=np.zeros(8, np.int64))}))
    with pytest.raises(AssertionError, match="ksp11_corr_px"):
        E.assert_no_label_inputs(dict(obs={}, metadata={"ksp11_corr_px": 0}))
    with pytest.raises(AssertionError, match="ksp11_corr_vis"):
        E.assert_no_label_inputs(dict(ksp11_corr_vis=0, metadata={}))
    text = SRC.read_text()
    assert "k11e.assert_no_label_inputs(out)" in text                  # on every ksp11 prompt of the evaluator


def test_main_ksp11_labels_flag_rules(tmp_path):
    base = ["--checkpoint", str(tmp_path / "x.ckpt"), "--bpp-root", str(tmp_path), "--manifest", "m", "--gpu", "0"]
    with pytest.raises(SystemExit):                                   # only for ksp11
        ER.main(["--policy-kind", "ksp10", *base, "--out", str(tmp_path / "a"), "--ksp11-labels", str(tmp_path)])
    with pytest.raises(SystemExit):                                   # must be a directory
        ER.main(["--policy-kind", "ksp11", *base, "--out", str(tmp_path / "b"), "--ksp11-labels",
                 str(tmp_path / "none")])
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    r = _run_until_manifest(tmp_path, "ksp11", "--ksp11-labels", str(tmp_path))      # accepted (fails at the manifest)
    assert r["status"] == "failed" and r["policy_kind"] == "ksp11"


# ------------------------------------------------------------------------------------------------ trial record
def test_write_trial_records_the_ksp11_trace(tmp_path, monkeypatch):
    seen = []

    def fake_summary(arr, inserted=None):
        seen.append((sorted(arr), inserted))
        return dict(calls=int(len(arr["gates"])))
    monkeypatch.setattr(E, "trace_summary11", fake_summary)
    cp = pt.apply_transform("pause_long", actions(), seed=pt.transform_seed(2, "task_a", "ep0"))
    kf_info = dict(n_events=2, n_packed=2, events=[[60, "grasp"], [150, "release"]], seed="00" * 8)
    plan = dict(init_index=0, prompt_index=0, prompt_episode_uid="ep0", status="ok", reason=None, cp=cp, partner=None,
                ksp11_kf=kf_info)
    res = dict(success=True, max_reward=1.0, env_steps_total=40, first_action=np.zeros((16, 10)), ksp_compiled=None,
               log=dict(arrays=base_log(40), describe={}, errors={}, perturbation=None),
               ksp10=dict(t=np.array([0, 12], np.int32), p_t=np.array([0.2, 0.4], np.float32),
                          static=np.array([True, False]), K=np.array([3, 3], np.int16)),
               ksp11=dict(t=np.array([0, 12], np.int32), gates=np.zeros((2, 2), np.float32),
                          kind=np.array([0, 4], np.int16), g=np.array([0.12, 0.12], np.float32)))
    args = SimpleNamespace(wrong_task_prompt=False, policy_kind="ksp9", policy_kind_requested="ksp11", seed=2)
    task_dir = tmp_path / "trials" / "task_a_demo"
    task_dir.mkdir(parents=True)
    meta = ER.write_trial(task_dir, dict(task_uid="task_a"), plan, res, args, "pause_long", "pause_long", {}, None,
                          [], "task_a")
    saved = json.loads((task_dir / "init_000.json").read_text())
    assert saved["policy_kind"] == "ksp11" and saved["ksp11_summary"] == dict(calls=2)
    assert saved["ksp11_kf"] == kf_info and "ksp10_summary" in saved            # the fast path's trace as ksp10
    assert seen == [(["g", "gates", "kind", "t"], meta["prompt_inserted_chunks"])]
    assert any(meta["prompt_inserted_chunks"])                                  # pause_long inserts chunks
    z = np.load(task_dir / "init_000.npz")
    assert {"ksp11_t", "ksp11_gates", "ksp11_kind", "ksp11_g", "ksp10_p_t"} <= set(z.files)
    assert z["ksp11_gates"].shape == (2, 2) and "ksp11_obj_names" not in saved
    # v11.1: --ksp11-labels -> the task's object order in the trial metadata (from the record's labels entry)
    plan9 = dict(plan, init_index=9, ksp11_kf=dict(kf_info, has_world=[True, True], n_has_world=2,
                                                   labels=dict(obj_names=["bowl", "plate"], obj_idx=[0, 1])))
    m9 = ER.write_trial(task_dir, dict(task_uid="task_a"), plan9, res, args, "c", "pause_long", {}, None, [], "task_a")
    assert m9["ksp11_obj_names"] == ["bowl", "plate"] and m9["ksp11_kf"]["n_has_world"] == 2
    # a trial without the ksp11 trace (any other kind) is unchanged: no ksp11 keys
    res.pop("ksp11")
    plan.pop("ksp11_kf")
    plan["init_index"] = 1
    m2 = ER.write_trial(task_dir, dict(task_uid="task_a"), plan, res, args, "c", "pause_long", {}, None, [], "task_a")
    assert "ksp11_summary" not in m2 and "ksp11_kf" not in m2
    assert not [k for k in np.load(task_dir / "init_001.npz").files if k.startswith("ksp11_")]


def test_write_trial_with_the_real_trace_summary(tmp_path):
    pytest.importorskip("ksp11.trace")                                # agent A's trace.py (present after the merge)
    from ksp11 import trace as T
    rows = [dict(ksp11_gates=np.array([0.0, 0.0], np.float32), ksp11_a=np.zeros(2, np.float32),
                 ksp11_g=np.array([0.12, 0.2], np.float32), ksp11_kind=np.array([0, 6]), ksp11_chunk=np.array([3, 9]),
                 ksp11_budget=False, ksp11_n_transit=1, ksp11_n_events=2,
                 ksp11_kappa=np.full((1, 2), 0.3), ksp11_m=np.full((1, 2, 2), 0.5))] * 2
    arr = T.summarize_trace11([0, 12], rows, 0)
    cp = pt.apply_transform("identity", actions(), seed=0)
    plan = dict(init_index=0, prompt_index=0, prompt_episode_uid="ep0", status="ok", reason=None, cp=cp, partner=None)
    res = dict(success=False, max_reward=0.0, env_steps_total=40, first_action=np.zeros((16, 10)), ksp_compiled=None,
               log=dict(arrays=base_log(40), describe={}, errors={}, perturbation=None), ksp11=arr)
    args = SimpleNamespace(wrong_task_prompt=False, policy_kind="ksp9", policy_kind_requested="ksp11", seed=2)
    task_dir = tmp_path / "t"
    task_dir.mkdir()
    meta = ER.write_trial(task_dir, dict(task_uid="task_a"), plan, res, args, "clean", "identity", {}, None, [], "t")
    s = meta["ksp11_summary"]
    assert s["calls"] == 2 and s["n_candidates"] == 2 and s["count_by_kind"]["random"] == 1
    assert s["n_inserted_candidates"] == 0                            # identity: no inserted chunk
