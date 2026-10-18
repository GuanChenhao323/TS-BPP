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
    assert z["ksp11_gates"].shape == (2, 2)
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
