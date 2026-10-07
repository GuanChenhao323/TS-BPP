from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path


SOURCE_ROOT = Path("/home/guanchenhao/TS_BPP/review_sources/refscale_20261007")
EVIDENCE_ROOT = Path("/data/guanchenhao/ts_bpp/audit/refscale_20261007")
RUN_ROOT = Path(
    "/data/guanchenhao/ts_bpp/runs/"
    "ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu"
)
PYTHON = Path("/data/guanchenhao/envs/bpp-cu128/bin/python")
BPP_ROOT = Path("/home/guanchenhao/BPP")
HF_HOME = Path("/data/guanchenhao/hf_cache")
TORCH_HOME = Path("/data/guanchenhao/torch_cache")
XDG_CACHE_HOME = Path("/data/guanchenhao/xdg_cache")
GPU = 7
UPDATES = 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def executed_package() -> dict[str, object]:
    root = SOURCE_ROOT / "implementation" / "tsbpp"
    return {
        "schema": "tsbpp-executed-package-1",
        "files": {
            path.relative_to(root).as_posix(): sha256(path)
            for path in sorted(root.rglob("*.py"))
        },
    }


def assert_bound_sources(
    protocol: dict[str, object], plan: Path, tool: Path
) -> None:
    current = {
        "source_config_sha256": sha256(RUN_ROOT / "resolved_config.yaml"),
        "source_plan_sha256": sha256(plan),
        "normalizer_sha256": sha256(RUN_ROOT / "normalizer.pkl"),
        "tool_sha256": sha256(tool),
    }
    for field, value in current.items():
        if protocol[field] != value:
            raise RuntimeError(f"Bound source changed: {field}")
    if protocol["executed_package"] != executed_package():
        raise RuntimeError("The complete executed TS package changed after short20")


def child_environment() -> dict[str, str]:
    environment = os.environ.copy()
    inherited = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(SOURCE_ROOT / "implementation"),
            str(BPP_ROOT),
            *([inherited] if inherited else []),
        ]
    )
    environment.update(
        HF_HOME=str(HF_HOME),
        TORCH_HOME=str(TORCH_HOME),
        XDG_CACHE_HOME=str(XDG_CACHE_HOME),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
    )
    return environment


def gpu_state() -> dict[str, object]:
    xml = subprocess.check_output(
        ["nvidia-smi", "-i", str(GPU), "-q", "-x"], text=True
    )
    gpu = ET.fromstring(xml).find("gpu")
    return {
        "time": time.time(),
        "pids": [
            int(process.findtext("pid"))
            for process in gpu.findall("processes/process_info")
        ],
        "memory_mib": int(gpu.findtext("fb_memory_usage/used").split()[0]),
        "utilization_percent": int(gpu.findtext("utilization/gpu_util").split()[0]),
    }


def wait_for_idle(progress: dict[str, object], arm: str) -> list[dict[str, object]]:
    observations = []
    consecutive = 0
    deadline = time.monotonic() + 6 * 60 * 60
    while time.monotonic() < deadline:
        state = gpu_state()
        observations.append(state)
        idle = (
            not state["pids"]
            and state["memory_mib"] <= 8
            and state["utilization_percent"] == 0
        )
        consecutive = consecutive + 1 if idle else 0
        progress["waiting"] = {
            "arm": arm,
            "latest_gpu_state": state,
            "consecutive_idle_observations": consecutive,
            "observations": len(observations),
        }
        (EVIDENCE_ROOT / "short100_progress.json").write_text(
            json.dumps(progress, indent=2) + "\n"
        )
        if consecutive >= 2:
            return observations
        time.sleep(5)
    raise RuntimeError("GPU 7 did not become idle within six hours")


def main() -> None:
    analysis = json.loads((EVIDENCE_ROOT / "short20_analysis.json").read_text())
    if not analysis["gate"]["bounded_engineering_gate_pass"]:
        raise RuntimeError("The 20-update engineering gate did not pass")
    regression = json.loads(
        (EVIDENCE_ROOT / "related_native_cuda_final.exit.json").read_text()
    )
    if regression["exit_code"] != 0:
        raise RuntimeError("The native CUDA regression gate did not pass")

    reference_protocol = json.loads(
        (EVIDENCE_ROOT / "short20_A" / "protocol.json").read_text()
    )
    for arm in "ABCD":
        arm_dir = EVIDENCE_ROOT / f"short20_{arm}"
        for name in ("protocol.json", "summary.json", "updates.jsonl"):
            if sha256(arm_dir / name) != analysis["source_hashes"][arm][name]:
                raise RuntimeError(f"Short20 evidence changed: {arm}/{name}")
        arm_protocol = json.loads((arm_dir / "protocol.json").read_text())
        if arm_protocol["executed_package"] != reference_protocol["executed_package"]:
            raise RuntimeError(f"Short20 executed package differs for arm {arm}")
    for field in (
        "common_initial_parameters_sha256",
        "source_config_sha256",
        "source_plan_sha256",
        "normalizer_sha256",
        "tool_sha256",
    ):
        values = analysis["identity"][field]
        if not values["all_equal"] or values["values"]["A"] != reference_protocol[field]:
            raise RuntimeError(f"Short20 analysis is not bound to protocol field {field}")

    plan = EVIDENCE_ROOT / "short_source_plan.json"
    plan_payload = json.loads(plan.read_text())
    if len(plan_payload["plans"]) < UPDATES:
        raise RuntimeError("The preregistered source plan has fewer than 100 updates")
    plan_hash = sha256(plan)
    tool = SOURCE_ROOT / "tools" / "run_refscale_short.py"
    tool_hash = sha256(tool)
    assert_bound_sources(reference_protocol, plan, tool)
    common = analysis["identity"]["common_initial_parameters_sha256"]["values"]["A"]

    for arm in "ABCD":
        for target in (
            EVIDENCE_ROOT / f"short100_{arm}",
            EVIDENCE_ROOT / f"short100_{arm}.log",
            EVIDENCE_ROOT / f"short100_{arm}.exit.json",
        ):
            if target.exists():
                raise RuntimeError(f"Refusing to overwrite {target.name}")
    preflight_log = EVIDENCE_ROOT / "short100_model_preflight.log"
    for target in (
        EVIDENCE_ROOT / "short100_progress.json",
        EVIDENCE_ROOT / "short100_matrix_summary.json",
        preflight_log,
    ):
        if target.exists():
            raise RuntimeError(f"Refusing to overwrite {target.name}")

    preflight_environment = child_environment()
    preflight_environment["CUDA_VISIBLE_DEVICES"] = ""
    with preflight_log.open("w") as stream:
        subprocess.run(
            [
                str(PYTHON),
                "-c",
                (
                    "import hydra; "
                    "from omegaconf import OmegaConf; "
                    "from tsbpp.refscale_protocol import model_for_arm; "
                    f"cfg=OmegaConf.load({str(RUN_ROOT / 'resolved_config.yaml')!r}); "
                    "policy=hydra.utils.instantiate(OmegaConf.create("
                    "model_for_arm(OmegaConf.to_container(cfg.model, resolve=True), 'A'))); "
                    "print(sum(p.numel() for p in policy.parameters()))"
                ),
            ],
            cwd=SOURCE_ROOT,
            env=preflight_environment,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )

    progress: dict[str, object] = {
        "schema": "tsbpp-refscale-short100-launch-1",
        "status": "waiting_for_gpu",
        "gpu": GPU,
        "updates_per_arm": UPDATES,
        "fresh_process_per_arm": True,
        "resumed_from_short20": False,
        "common_initial_parameters_sha256": common,
        "source_plan_sha256": plan_hash,
        "tool_sha256": tool_hash,
        "launcher_sha256": sha256(Path(__file__)),
        "child_pythonpath_prefix": [
            str(SOURCE_ROOT / "implementation"),
            str(BPP_ROOT),
        ],
        "child_cache_paths": {
            "HF_HOME": str(HF_HOME),
            "TORCH_HOME": str(TORCH_HOME),
            "XDG_CACHE_HOME": str(XDG_CACHE_HOME),
        },
        "steps": [],
    }
    (EVIDENCE_ROOT / "short100_progress.json").write_text(
        json.dumps(progress, indent=2) + "\n"
    )

    for arm in "ABCD":
        readiness = wait_for_idle(progress, arm)
        assert_bound_sources(reference_protocol, plan, tool)
        destination = EVIDENCE_ROOT / f"short100_{arm}"
        arguments = [
            str(PYTHON),
            "-u",
            str(tool),
            "--run",
            str(RUN_ROOT),
            "--source-plan",
            str(plan),
            "--source-plan-sha256",
            plan_hash,
            "--arm",
            arm,
            "--gpu",
            str(GPU),
            "--updates",
            str(UPDATES),
            "--out",
            str(destination),
            "--common-initial-sha256",
            common,
        ]
        started = time.time()
        progress["status"] = "running"
        progress["active_arm"] = arm
        progress.pop("waiting", None)
        (EVIDENCE_ROOT / "short100_progress.json").write_text(
            json.dumps(progress, indent=2) + "\n"
        )
        with (EVIDENCE_ROOT / f"short100_{arm}.log").open("w") as stream:
            result = subprocess.run(
                arguments,
                cwd=SOURCE_ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=child_environment(),
            )
        receipt = {
            "arm": arm,
            "exit_code": result.returncode,
            "started_at": started,
            "finished_at": time.time(),
            "readiness": readiness,
            "args": arguments,
            "weights_resumed": False,
        }
        (EVIDENCE_ROOT / f"short100_{arm}.exit.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        progress["steps"].append(receipt)
        progress.pop("active_arm", None)
        (EVIDENCE_ROOT / "short100_progress.json").write_text(
            json.dumps(progress, indent=2) + "\n"
        )
        if result.returncode != 0:
            progress["status"] = "failed"
            (EVIDENCE_ROOT / "short100_progress.json").write_text(
                json.dumps(progress, indent=2) + "\n"
            )
            raise RuntimeError(f"100-update diagnostic failed for arm {arm}")
        summary = json.loads((destination / "summary.json").read_text())
        if (
            summary["optimizer_updates"] != UPDATES
            or summary["ema_updates"] != UPDATES
            or summary["common_initial_parameters_sha256"] != common
        ):
            raise RuntimeError(f"Update, EMA, or initialization gate failed for {arm}")

    progress["status"] = "complete"
    progress["formal_training_started"] = False
    (EVIDENCE_ROOT / "short100_progress.json").write_text(
        json.dumps(progress, indent=2) + "\n"
    )
    (EVIDENCE_ROOT / "short100_matrix_summary.json").write_text(
        json.dumps(
            {
                "status": "four_arm_100_updates_complete",
                "common_initial_parameters_sha256": common,
                "tool_sha256": tool_hash,
                "source_plan_sha256": plan_hash,
                "arms": list("ABCD"),
                "updates_per_arm": UPDATES,
                "physical_gpu": GPU,
                "fresh_process_per_arm": True,
                "resumed_from_short20": False,
                "formal_training_started": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
