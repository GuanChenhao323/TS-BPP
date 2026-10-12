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
             perturb=False, attention=True, belief=False, task="task_a"):
    er = _load("eval_run")
    run_dir = root / label
    task_dir = run_dir / "trials" / f"{task}_demo"
    task_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    actions = rng.normal(0, 0.01, (200, 10)).astype(np.float32)
    actions[:, 3:9] = [1, 0, 0, 0, 1, 0]
    oracle_rec = oe.build_prompt_oracle(
        n_frames=200, gripper_command=np.where((np.arange(200) > 60) & (np.arange(200) < 140), 1.0, -1.0),
        stage_values=np.stack([(np.arange(200) >= 61) & (np.arange(200) < 140), np.arange(200) >= 141], 1),
        stages=["Grasp bowl_1", "Place bowl_1 plate_1"])
    oracle = {"ep0": oracle_rec}
    args = SimpleNamespace(wrong_task_prompt=False, policy_kind="ksp" if belief else "bpp", seed=2)
    if belief:
        args.belief_effective = dict(requested=dict(mode="filter", params=dict(eps=0.0)), use_belief=True,
                                     eval_mode="filter", filter=dict(eps=0.0))
    record = dict(task_uid=task)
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
        if belief:
            from ksp.eval.attention import summarize_belief_calls
            n = cp.n_chunks
            kept = list(range(0, n, 2))
            # belief on key 0 (chunk 0, stage-0 segment) before step 30, then key 3 (chunk 6, stage-1 segment)
            bs = [np.eye(len(kept))[0 if c * 12 <= 30 else 3] * 0.9 + 0.1 / len(kept) for c in range(20)]
            qs = [np.full(len(kept), 1.0 / len(kept)) for _ in range(20)]
            res["belief"] = summarize_belief_calls(np.arange(20) * 12, qs, bs, kept, n)
            res["ksp_compiled"] = dict(keep=[k in kept for k in range(n)], kept_indices=kept, n_chunks=n)
        rows.append(er.write_trial(task_dir, record, plan, res, args, label, transform, oracle, None,
                                   ["Grasp bowl_1", "Place bowl_1 plate_1"], task))
    na = dict(init_index=6, prompt_index=0, prompt_episode_uid="ep0", status="not_applicable", reason="overlength", cp=None, partner=None)
    rows.append(er.write_trial(task_dir, record, na, None, args, label, transform, oracle, None, [], task))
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


def test_belief_logging_and_v5_analysis_commands():
    ea = _load("eval_analyze")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        k1, _ = fake_run(root, "k1_clean", belief=True, success_fn=lambda i: i < 5)
        k1p, _ = fake_run(root, "k1_p1", belief=True, perturb=True, success_fn=lambda i: i < 4)
        a1, _ = fake_run(root, "a1_clean", success_fn=lambda i: i < 3)
        a1p, _ = fake_run(root, "a1_p1", perturb=True, success_fn=lambda i: i < 1)
        stove, _ = fake_run(root, "k1_stove", belief=True, task="turn_on_the_stove", success_fn=lambda i: True)
        meta = json.loads((k1 / "trials/task_a_demo/init_000.json").read_text())
        bs = meta["belief_summary"]
        assert bs["argmax_key"][:3] == [0, 0, 0] and bs["argmax_key"][3] == 3 and bs["argmax_chunk"][3] == 6
        assert bs["argmax_source_chunk"][3] == 6 and len(bs["entropy"]) == 20
        assert meta["belief_settings"]["requested"]["params"] == {"eps": 0.0}
        z = np.load(k1 / "trials/task_a_demo/init_000.npz")
        assert z["belief_b"].dtype == np.float16 and z["belief_b"].shape == (20, 10)
        assert z["belief_q0"].shape == (20, 10) and list(z["belief_t"][:2]) == [0, 12]
        assert "belief_b" not in np.load(a1 / "trials/task_a_demo/init_000.npz")
        out = root / "o.json"
        ea.main(["--out", str(out), "--n-boot", "100", "relocalize", str(k1), str(a1)])
        res = json.loads(out.read_text())
        # stage 0 achieved from row 30 on (nu: 0 for calls at steps <= 24, 1 afterwards); belief moves from chunk 0
        # (stage-0 segment [0, 3]) to chunk 6 (stage-1 segment [3, 7]) at step 36 -> every call correct
        bel = res["k1_clean"]["sources"]["belief"]
        np.testing.assert_allclose(bel["accuracy"]["mean"], 1.0)
        assert bel["wrong_stage_rate"]["mean"] == 0.0
        assert "belief" not in res["a1_clean"]["sources"] and "attention" in res["a1_clean"]["sources"]
        ea.main(["--out", str(out), "--n-boot", "100", "relocalize", str(k1p), "--sources", "belief", "offline_filter",
                 "--offline-param", "kappa=0", "--per-trial"])
        res = json.loads(out.read_text())["k1_p1"]
        assert res["sources"]["belief"]["time_to_relocalize_steps"]["n"] == 6 and len(res["per_trial"]) == 6
        assert "offline_filter" not in res["sources"]          # no ksp_readout_chunks logged in this fake run
        ea.main(["--out", str(out), "pace", str(a1p)])
        tax = json.loads(out.read_text())["a1_p1"]
        (k1p / "run.json").write_text(json.dumps(dict(label="a1_p1")))       # same label from another model
        ea.main(["--out", str(out), "pace", str(a1p), str(k1p)])
        assert set(json.loads(out.read_text())) == {"a1_p1@a1_p1", "a1_p1@k1_p1"}
        assert tax["failures"] == 5 and sum(tax["primary"].values()) == 5 and "wrong_stage_rate" in tax
        csv_path = root / "x.csv"
        ea.main(["--out", str(out), "--n-boot", "100", "crossover", "--col", "A1", str(a1), str(a1p),
                 "--col", "K1", str(k1), str(k1p), str(stove), "--ref", "A1", "--csv", str(csv_path)])
        t = json.loads(out.read_text())
        assert t["columns"] == ["A1", "K1"] and t["reference"] == "A1"
        assert t["cells"]["clean"]["A1"]["trials"] == 6 and t["cells"]["clean"]["K1"]["trials"] == 12
        assert t["cells"]["regression:P1"]["K1"]["successes"] == 4
        assert t["cells"]["aliasing"]["K1"]["trials"] == 6 and t["cells"]["aliasing"]["A1"]["trials"] == 0
        assert t["cells"]["clean"]["K1"]["reloc_sources"] == {"belief": 12}
        assert t["cells"]["clean"]["A1"]["reloc_sources"] == {"attention": 6}
        d = t["paired"]["regression:P1"]["K1"]["success"]
        assert d["n_pairs"] == 6 and abs(d["mean"] - 3 / 6) < 1e-12
        assert csv_path.read_text().count("\n") == 1 + 2 * len(t["rows"])


def test_eval_run_labels_overlength_and_belief_settings():
    er = _load("eval_run")
    base = dict(keep_method=None, keep_fraction=None, prompt_transform="identity", wrong_task_prompt=False,
                perturbation="none")
    assert er.condition_label(SimpleNamespace(**base)) == "clean"       # old namespaces still work
    assert er.condition_label(SimpleNamespace(**dict(base, prompt_transform="speed_0.25", overlength="resample"))) == \
        "speed_0.25+resample"
    assert er.condition_label(SimpleNamespace(**dict(base, keep_method="arclength", keep_fraction=0.3))) == \
        "keep-arclength-0.3"
    lab = er.condition_label(SimpleNamespace(**dict(base, perturbation="P1", belief_mode="history",
                                                    belief_param=["eps=0", "kappa=0.5"])))
    assert lab == "P1+belief-history,eps=0,kappa=0.5"
    assert er.condition_label(SimpleNamespace(**dict(base, belief_mode=None, belief_param=["eps=0"]))) == \
        "clean+belief-ckpt,eps=0"

    class Enc:
        def __init__(self, use_belief):
            self.ksp_cfg = dict(use_belief=use_belief, belief_eval_mode="filter", belief_filter=None)
            self.calls = []

        def set_belief_filter(self, mode=None, **params):
            self.calls.append((mode, params))
            if mode is not None:
                self.ksp_cfg["belief_eval_mode"] = mode
            if params:
                self.ksp_cfg["belief_filter"] = {**(self.ksp_cfg["belief_filter"] or {}), **params}
    pol = SimpleNamespace(obs_encoder=Enc(True))
    eff = er.apply_belief_settings(pol, "history", dict(eps=0.0))
    assert pol.obs_encoder.calls == [("history", {"eps": 0.0})]
    assert eff["eval_mode"] == "history" and eff["filter"]["eps"] == 0.0 and eff["filter"]["p_stay"] == 0.6
    assert eff["history_kappa_zero"] and eff["requested"] == dict(mode="history", params={"eps": 0.0})
    pol = SimpleNamespace(obs_encoder=Enc(True))
    eff = er.apply_belief_settings(pol, None, {})                         # no flags: checkpoint setting, no call
    assert pol.obs_encoder.calls == [] and eff["eval_mode"] == "filter" and eff["use_belief"]
    for bad in (SimpleNamespace(obs_encoder=SimpleNamespace()), SimpleNamespace(obs_encoder=Enc(False))):
        try:
            er.apply_belief_settings(bad, "off", {})
        except ValueError as exc:
            assert "belief" in str(exc)
        else:
            raise AssertionError("belief flag accepted by an encoder without a belief filter")
    assert er.apply_belief_settings(SimpleNamespace(obs_encoder=SimpleNamespace()), None, {})["use_belief"] is False
    common = ["--checkpoint", "c.ckpt", "--bpp-root", ".", "--manifest", "m.json", "--gpu", "0"]
    with tempfile.TemporaryDirectory() as tmp:
        for extra in (["--policy-kind", "bpp", "--checkpoint-sha256", "x", "--belief-mode", "off"],
                      ["--policy-kind", "ksp", "--belief-param", "bogus=1"]):
            out = Path(tmp) / "never"
            try:
                er.main(common + extra + ["--out", str(out)])
            except SystemExit:
                pass
            else:
                raise AssertionError(f"accepted {extra}")
            assert not out.exists()
