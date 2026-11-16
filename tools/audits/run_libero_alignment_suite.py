"""Run a fixed, bounded train/val replay plan; no training or dataset changes."""

import sys
from pathlib import Path


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import resource
import subprocess


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_check(index):
    command = ["nvidia-smi", "-i", str(index),
               "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    state = subprocess.check_output(command, text=True).strip()
    gpu, uuid, memory, utilization = [part.strip() for part in state.split(",")]
    compute = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    pmon = subprocess.check_output(["nvidia-smi", "pmon", "-i", str(index), "-c", "1"], text=True)
    rows = [line.split() for line in pmon.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not rows or any(len(row) < 3 or row[0] != str(index) or row[1] != "-" for row in rows):
        raise RuntimeError("GPU graphics/compute process monitor is occupied or unrecognized")
    # This driver reserves 4 MiB even when every card has no C/G processes.
    # Keep a small explicit baseline allowance; both process checks remain mandatory.
    if int(gpu) != index or not 0 <= int(memory) <= 8 or int(utilization) != 0 or uuid in compute:
        raise RuntimeError("Requested physical GPU is occupied; no replay launched")
    return {"checked_utc": now(), "physical_gpu": index, "uuid": uuid,
            "gpu_query": state, "compute_processes": compute, "graphics_and_compute_pmon": pmon}


def verify_task(task, role="train"):
    if role not in ("train", "val"):
        raise ValueError("Only explicit train or val roles are allowed; test is forbidden")
    manifest_path = Path(task["manifest_path"])
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != task["manifest_sha256"]:
        raise ValueError("Published manifest differs from fixed selection snapshot")
    record = json.loads(raw)
    if (task["split"] != "train" or record["split"] != "train"
            or record["status"] != "success" or record["verified"] is not True
            or record["task_uid"] != task["task_uid"]
            or record["canonical"]["sha256"] != task["canonical_sha256_recorded"]):
        raise ValueError("Require a verified train canonical with matching task/source identity")
    source = Path(task["canonical_path"])
    if source.is_symlink() or source.stat().st_size != record["canonical"]["bytes"]:
        raise ValueError("Canonical file size/type differs from manifest")
    episodes = {episode["episode_uid"]: episode for episode in record["episodes"]}
    count = 2 if role == "train" else 5
    if len(task["episodes"]) != count or len({e["episode_uid"] for e in task["episodes"]}) != count:
        raise ValueError(f"Each task must select exactly {count} distinct {role} demos")
    for episode in task["episodes"]:
        expected = episodes[episode["episode_uid"]]
        if expected["role"] != role or expected != episode:
            raise ValueError("Selected demo is not the exact published episode and role")
    if not Path(task["bddl_path"]).is_file():
        raise FileNotFoundError(task["bddl_path"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--bpp-root", required=True, type=Path)
    args = parser.parse_args()
    raw_plan = args.plan.read_bytes()
    plan = json.loads(raw_plan)
    physical_gpu = plan["physical_gpu"]
    if type(physical_gpu) is not int or not 1 <= physical_gpu <= 7 or not 1 <= len(plan["tasks"]) <= 8:
        raise ValueError("Require one explicit physical GPU 1..7 (never GPU 0), and 1..8 tasks")
    role = plan.get("episode_role", "train")
    if plan["steps"] != 2 or plan["settle_steps"] != 0 or plan["anchors"] != "0,1,5,6,mid,last":
        raise ValueError("Unexpected replay extent; require the fixed six-anchor, two-step plan")
    if len({task["task_uid"] for task in plan["tasks"]}) != len(plan["tasks"]):
        raise ValueError("Repeated task UID")
    for task in plan["tasks"]:
        verify_task(task, role)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    report = {"started_utc": now(), "runner_pid": os.getpid(), "plan_sha256": hashlib.sha256(raw_plan).hexdigest(),
              "plan": plan, "command": sys.argv, "runs": [], "status": "running",
              "source_validation": "fixed manifest SHA, published canonical SHA record and actual file stat; no fresh full-file SHA",
              "labels_generated": False, "test_arrays_accessed": False}
    summary = args.out_dir / "suite.json"
    probe = Path(__file__).with_name("libero_alignment_probe.py")
    report["probe_sha256"] = hashlib.sha256(probe.read_bytes()).hexdigest()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(physical_gpu), MUJOCO_EGL_DEVICE_ID=str(physical_gpu), MUJOCO_GL="egl",
               PYOPENGL_PLATFORM="egl", PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        import h5py

        for task_index, task in enumerate(plan["tasks"]):
            for episode in task["episodes"]:
                verify_task(task, role)
                stem = f"task{task_index}_{episode['demo_key']}"
                output, log = args.out_dir / (stem + ".json"), args.out_dir / (stem + ".log")
                markers = []
                with h5py.File(task["canonical_path"], "r") as source:
                    xml = source[f"data/{episode['demo_key']}"].attrs.get("model_file", "")
                    if isinstance(xml, bytes):
                        xml = xml.decode()
                    if "/chiliocosm/assets/" in xml:
                        markers.append("/chiliocosm/assets/")
                command = [sys.executable, "-B", str(probe), task["canonical_path"],
                           "--bddl", task["bddl_path"], "--bpp-root", str(args.bpp_root),
                           "--demo", episode["demo_key"], "--indices", plan["anchors"],
                           "--steps", str(plan["steps"]), "--settle-steps", "0", "--rgb", "--out", str(output)]
                for marker in markers:
                    command.extend(["--libero-asset-marker", marker])
                run = {"task_uid": task["task_uid"], "episode_uid": episode["episode_uid"],
                       "role": episode["role"], "started_utc": now(), "command": command,
                       "gpu_before_use": gpu_check(physical_gpu), "output": str(output), "log": str(log)}
                report["runs"].append(run)
                summary.write_text(json.dumps(report, indent=2) + "\n")
                print(f"START {stem}: {episode['length']} source frames", flush=True)
                with log.open("x") as stream:
                    completed = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                run.update(exit_code=completed.returncode, finished_utc=now())
                if completed.returncode:
                    raise RuntimeError(f"Replay {stem} failed with exit {completed.returncode}; see retained log/report")
                result = json.loads(output.read_text())
                if result["status"] != "completed_diagnostic_only" or not result["source_stat_unchanged"]:
                    raise ValueError(f"Unexpected source/report status in {stem}")
                run["report_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
                print(f"DONE {stem}", flush=True)
        report["status"] = "completed_diagnostic_only"
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["finished_utc"] = now()
        summary.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
