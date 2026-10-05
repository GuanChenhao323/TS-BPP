"""Launch the already frozen seven-epoch Chain run after full evaluation.

One-shot launcher, not a timer. Uses existing six-GPU settings and monitor.
Does not change a training configuration or delete experiment artifacts.
"""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from check_native_policy import idle_gpu
from inspect_formal_training import inspect_runs

ROOT = Path("/data/guanchenhao/ts_bpp")
RUN_NAME = "bpp_r1_chain311_7epochs_seed0_20261001"
RUN = ROOT / "runs" / RUN_NAME
SOURCE = Path("/home/guanchenhao/TS_BPP/run_sources") / RUN_NAME


def main():
    with (RUN / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / "launch.json").exists() or list(RUN.glob("progress.rank*.json")):
            raise RuntimeError("This prepared run already has launch/progress records")
        result_path = ROOT / "audit/formal_combination_eval_20261001_v1/result.json"
        evaluation = json.loads(result_path.read_text())
        if (evaluation.get("status") != "completed_evaluation"
                or evaluation.get("trials") != 500 or len(evaluation.get("tasks", [])) != 10
                or evaluation.get("normalizer_unchanged") is not True
                or evaluation.get("checkpoint_sha256") !=
                "768fd2702d68bde9365d7afc33801c2c66b97296599a67891071f3ac0953b540"):
            raise RuntimeError("Complete fixed-checkpoint Combination evaluation is required")
        states = inspect_runs(ROOT, {})
        if states[RUN_NAME]["status"] != "prepared" or any(
                row["status"] not in {"prepared", "complete"} for row in states.values()):
            raise RuntimeError("Another formal run is active or requires review")
        config_sha = hashlib.sha256((RUN / "resolved_config.yaml").read_bytes()).hexdigest()
        if config_sha != "4f04f023ad2bf0ea5cc3286357ef3e29f5117f60c7c2ac1a9258f2625698ae2b":
            raise RuntimeError("Prepared Chain configuration changed")
        used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        # Same state tensor shapes as completed Combination. Account explicitly
        # for two full states plus three inference files, retaining old artifacts.
        estimated_new_peak = 2 * 8_307_093_182 + 3 * 2_078_991_579 + 2_000_000_000
        if used + estimated_new_peak > 200_000_000_000 or shutil.disk_usage(ROOT).free < estimated_new_peak:
            raise RuntimeError("Insufficient project allowance for planned checkpoint peak")
        env_updates = dict(CUDA_VISIBLE_DEVICES="1,2,3,4,5,6",
            PYTHONPATH=f"{SOURCE}/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic",
            HF_HOME="/data/guanchenhao/hf_cache", XDG_CACHE_HOME="/data/guanchenhao/xdg_cache",
            TORCH_HOME="/data/guanchenhao/torch_cache", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            WANDB_MODE="disabled", MUJOCO_GL="egl", PYNPUT_BACKEND="dummy",
            LIBERO_CONFIG_PATH=str(RUN / "libero_config"), OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
        command = ["/data/guanchenhao/envs/bpp-cu128/bin/python", "-m", "torch.distributed.run",
                   "--standalone", "--nnodes=1", "--nproc_per_node=6",
                   str(SOURCE / "tools/train_bpp_formal.py"), "--worker", "--out", str(RUN)]
        gpu_checks = [idle_gpu(index) for index in range(1, 7)]
        record = dict(status="launching", utc=datetime.now(timezone.utc).isoformat(),
            physical_gpus=list(range(1, 7)), gpu_checks=gpu_checks, command=command,
            environment=env_updates, config_sha256=config_sha, formal_epochs=7,
            max_train_steps=None, project_bytes_before=used,
            estimated_new_checkpoint_peak_bytes=estimated_new_peak,
            combination_evaluation_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
            launcher_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        with (RUN / "launch.json").open("x") as receipt:
            json.dump(record, receipt, indent=2)
        try:
            with (RUN / "stdout.log").open("xb") as log:
                process = subprocess.Popen(command, cwd="/home/guanchenhao/BPP",
                    env={**os.environ, **env_updates}, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record.update(status="launched_initializing", launcher_pid=process.pid)
        except Exception as exc:
            record.update(status="launch_failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            (RUN / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
