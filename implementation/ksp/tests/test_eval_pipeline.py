"""Sandbox-runnable check of eval_run.write_trial / summarize -> eval_analyze subcommands on fake rollouts
(no torch, no simulator). Server-only parts (rollout, model loading) are not exercised here."""

import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ksp.eval import oracle_events as oe
from ksp.eval import prompt_transforms as pt
from ksp.tests.test_eval_analysis import base_log

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "ksp"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_run(root: Path, label: str, *, transform="identity", params=None, success_fn=lambda i: i % 2 == 0,
             perturb=False, attention=True):
    er = _load("eval_run")
    run_dir = root / label
    task_dir = run_dir / "trials" / "task_a_demo"
    task_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    actions = rng.normal(0, 0.01, (200, 10)).astype(np.float32)
    actions[:, 3:9] = [1, 0, 0, 0, 1, 0]
    oracle_rec = oe.build_prompt_oracle(
        n_frames=200, gripper_command=np.where((np.arange(200) > 60) & (np.arange(200) < 140), 1.0, -1.0),
        stage_values=np.stack([(np.arange(200) >= 61) & (np.arange(200) < 140), np.arange(200) >= 141], 1),
        stages=["Grasp bowl_1", "Place bowl_1 plate_1"])
    oracle = {"ep0": oracle_rec}
    args = SimpleNamespace(wrong_task_prompt=False, policy_kind="bpp", seed=2)
    record = dict(task_uid="task_a")
    rows = []
    for i in range(6):
        cp = pt.apply_transform(transform, actions, seed=pt.transform_seed(2, "task_a", "ep0"), params=params,
                                event_steps=oracle_rec["event_steps"] if transform != "keep" or (params or {}).get("method") != "gripper_event" else oracle_rec["gripper_event_steps"])
        plan = dict(init_index=i, prompt_index=0, prompt_episode_uid="ep0", status="ok", reason=None, cp=cp, partner=None)
        log = base_log(240)
        log["stage_values"][30:, 0] = True
        res = dict(success=success_fn(i), max_reward=float(success_fn(i)), env_steps_total=240,
                   first_action=np.full((16, 10), float(i % 3)), ksp_compiled=None,
                   log=dict(arrays=log, describe=dict(stages=["Grasp bowl_1", "Place bowl_1 plate_1"],
                                                     object_names=["bowl_1", "plate_1", "cheese_1"],
                                                     place_target_names=["plate_1"], goal_atoms=[["on", "bowl_1", "plate_1"]],
                                                     alt_goal_atoms=[]),
                            errors={}, perturbation=dict(kind="P1", applied=True, triggered=True, trigger_step=100,
                                                         stage_index=0) if perturb else None))
        if attention:
            n = cp.n_chunks
            a = np.full((20, n), 0.02, np.float32)
            a[:, min(3, n - 1)] = 0.5
            res.update(attn_t=np.arange(20) * 12, attn_chunks=a, attn_sink=np.full(20, 0.25, np.float32))
        rows.append(er.write_trial(task_dir, record, plan, res, args, label, transform, oracle, None,
                                   ["Grasp bowl_1", "Place bowl_1 plate_1"], "task_a"))
    na = dict(init_index=6, prompt_index=0, prompt_episode_uid="ep0", status="not_applicable", reason="overlength", cp=None, partner=None)
    rows.append(er.write_trial(task_dir, record, na, None, args, label, transform, oracle, None, [], "task_a"))
    summary = er.summarize(rows, label, 200)
    (run_dir / "run.json").write_text(json.dumps(dict(label=label)))
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir, summary


def test_write_trial_and_analyze_end_to_end():
    ea = _load("eval_analyze")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean, s = fake_run(root, "clean")
        assert s["n_applicable"] == 6 and s["n_not_applicable"] == 1
        assert abs(s["overall"]["mean"] - 0.5) < 1e-12 and abs(s["overall_strict"]["mean"] - 3 / 7) < 1e-12
        meta = json.loads((clean / "trials/task_a_demo/init_000.json").read_text())
        assert meta["attention_summary"]["argmax"][0] == 3 and len(meta["prompt_event_mask"]) == 10
        keep, _ = fake_run(root, "keep", transform="keep", params=dict(method="gripper_event", fraction=0.3),
                           success_fn=lambda i: i < 2)
        km = json.loads((keep / "trials/task_a_demo/init_000.json").read_text())
        assert km["keep_gripper_event_recall"]["recall"] == 1.0
        pert, _ = fake_run(root, "p1", perturb=True, success_fn=lambda i: False)
        out = root / "o.json"
        for argv in (["summary", str(clean), str(keep)],
                     ["compare", "--ref", str(clean), "--runs", str(keep)],
                     ["taxonomy", str(pert)],
                     ["attention", str(clean), "--clean", str(clean)],
                     ["recovery", str(pert)],
                     ["rd", str(clean), str(keep), "--csv", str(root / "rd.csv")],
                     ["mi", str(keep), "--n-perm", "10"],
                     ["attention-scores", str(clean)]):
            ea.main(["--out", str(out), "--n-boot", "100"] + argv)
            res = json.loads(out.read_text())
            assert res, argv
        ea.main(["--out", str(out), "--n-boot", "100", "compare", "--ref", str(clean), "--runs", str(keep)])
        res = json.loads(out.read_text())["keep"]
        assert res["n_pairs"] == 6 and abs(res["mean"] - (2 / 6 - 3 / 6)) < 1e-12
        ea.main(["--out", str(out), "--n-boot", "100", "recovery", str(pert)])
        rec = json.loads(out.read_text())["p1"]
        assert rec["applied"] == 6 and rec["RSR"]["mean"] == 0.0
        ea.main(["--out", str(out), "attention-scores", str(clean)])
        sc = json.loads(out.read_text())["scores"]["ep0"]
        assert int(np.argmax(sc)) == 3
        import shutil
        shutil.copytree(clean, root / "sharded" / "shard0")
        shutil.copytree(keep, root / "sharded" / "shard1")
        ea.main(["--out", str(out), "--n-boot", "100", "summary", str(root / "sharded")])
        sh = json.loads(out.read_text())["clean"]
        assert sh["applicable"]["trials"] == 12 and sh["n_not_applicable"] == 2
        ea.main(["--out", str(out), "--n-boot", "100", "taxonomy", str(pert)])
        tax = json.loads(out.read_text())["p1"]
        assert tax["failures"] == 6 and sum(tax["primary"].values()) == 6
