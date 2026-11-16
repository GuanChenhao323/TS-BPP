"""Launch one complete published LIBERO-Gen reference on idle task shards.

This finite launcher is not a timer. It never trains or overwrites a run.
The pinned official checkpoint's own training seed is recorded and used as the
global evaluation seed; native environment and prompt RNG conventions remain.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import json
import os
import subprocess

from tools.checks.check_native_policy import idle_gpu
from tools.evaluation.evaluate_author_bpp import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("combination", "chain"), required=True)
    parser.add_argument("--checkpoint-plan", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data/guanchenhao/ts_bpp/data/canonical"))
    parser.add_argument("--bpp-root", type=Path, default=Path("/home/guanchenhao/BPP"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if (args.out.exists() or not 1 <= len(args.gpus) <= 6
            or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0):
        raise ValueError("Require a fresh output and 1..6 distinct physical GPUs")
    task, repo, split = {
        "combination": ("liberogen_spatial_combination", "libero_gen_spatial_combination_hdf5",
                        "libero_spatial_selected_combinations_view"),
        "chain": ("liberogen_goal_chain", "libero_gen_goal_chain_hdf5",
                  "libero_goal_chain_selected_view")}[args.suite]
    plan = json.loads(args.checkpoint_plan.read_text())
    if len(plan["files"]) != 1:
        raise ValueError("One explicitly pinned author behavior-prompting checkpoint is required")
    item = plan["files"][0]
    filename = task + "_behavior_prompting.ckpt"
    if item["repo"] != "austinpatel/" + task or item["local_relative"] != filename:
        raise ValueError("Pinned author checkpoint does not match the selected reference suite")
    checkpoint = Path(plan["remote_root"]) / filename
    if checkpoint.stat().st_size != item["bytes"] or sha256(checkpoint) != item["sha256"]:
        raise ValueError("Author checkpoint has not completed pinned size/hash validation")
    paths = sorted((args.data_root / repo / "demonstration_data" / split).glob("*.hdf5.manifest.json"))
    if len(paths) != 10:
        raise ValueError("Expected exactly ten fixed unseen-task manifests")
    records = [json.loads(path.read_text()) for path in paths]
    if any(record["split"] != "test" or record.get("verified") is not True for record in records):
        raise ValueError("Every reference manifest must be a verified held-out task")
    # Verify the known official file before unpickling it. No model is created.
    import dill
    import torch
    payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
    if payload["cfg"].task.name != task:
        raise ValueError("Serialized model task differs from the pinned suite")
    seed = int(payload["cfg"].training.seed)
    max_steps = int(payload["cfg"].task.env_runner.max_steps)
    del payload
    checks = [idle_gpu(gpu) for gpu in args.gpus]
    args.out.mkdir(parents=True, exist_ok=False)
    tool = Path(__file__).with_name("evaluate_author_bpp.py")
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                       HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    record = dict(status="launching", started_utc=datetime.now(timezone.utc).isoformat(),
                  command=sys.argv, seed=seed, checkpoint_training_seed=seed,
                  purpose="Single published author model reference; no fitting or model selection",
                  checkpoint_plan_sha256=sha256(args.checkpoint_plan),
                  checkpoint_sha256=item["sha256"], checkpoint_revision=item["revision"],
                  reference_protocol=dict(seed=seed, checkpoint_task=task,
                                          checkpoint_sha256=item["sha256"], max_steps=max_steps,
                                          n_inits=50, n_envs=10),
                  expected_trials=500, expected_task_uids=[r["task_uid"] for r in records],
                  physical_gpus=args.gpus, gpu_checks=checks, workers=[],
                  task_distribution="sorted tasks, round robin; same native task-shard convention",
                  tool_sha256=sha256(tool), launcher_sha256=sha256(__file__),
                  environment={key: environment.get(key) for key in
                               ("PYTHONPATH", "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME",
                                "HF_HUB_OFFLINE", "PYTHONDONTWRITEBYTECODE")})
    launch_path = args.out / "launch.json"
    for rank, gpu in enumerate(args.gpus):
        output = args.out / f"rank{rank}"
        command = [sys.executable, str(tool), "--checkpoint", str(checkpoint),
                   "--checkpoint-sha256", item["sha256"], "--checkpoint-revision", item["revision"],
                   "--bpp-root", str(args.bpp_root), "--out", str(output), "--gpu", str(gpu),
                   "--purpose", "reference_evaluation", "--n-inits", "50", "--n-envs", "10",
                   "--seed", str(seed), "--manifest", *map(str, paths[rank::len(args.gpus)])]
        with (args.out / f"rank{rank}.log").open("xb") as log:
            child = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record["workers"].append(dict(rank=rank, physical_gpu=gpu, pid=child.pid, command=command,
                                      result=str(output / "result.json"),
                                      log=str(args.out / f"rank{rank}.log")))
        launch_path.write_text(json.dumps(record, indent=2) + "\n")
    record["status"] = "launched"
    launch_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
