from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch
from matplotlib import pyplot as plt


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: object) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return True


def _effect_tensors(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(f"Expected one effect capture in {path}, got {type(payload)}")
    return payload[0]


def _tensor_difference(
    left: torch.Tensor, right: torch.Tensor
) -> dict[str, object]:
    if left.shape != right.shape:
        return {
            "shape_equal": False,
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
            "max_abs": None,
        }
    if left.dtype == torch.bool or right.dtype == torch.bool:
        maximum = float((left != right).sum().item())
    else:
        maximum = float((left.float() - right.float()).abs().max().item())
    return {
        "shape_equal": True,
        "left_shape": list(left.shape),
        "right_shape": list(right.shape),
        "max_abs": maximum,
    }


def _activation_summary(diagnostic: dict[str, object]) -> dict[str, float | int | bool]:
    activations = diagnostic["activations"]
    hidden = activations["score_hidden"]
    channels = activations["hidden_channels"]
    logits = diagnostic["effects"]
    return {
        "all_finite": all(item["finite"] for item in hidden) and _finite(logits),
        "score_hidden_max_abs": max(item["max_abs"] for item in hidden),
        "score_hidden_rms_max": max(item["rms"] for item in hidden),
        "positive_channels_min": min(item["positive_channels"] for item in channels),
        "maximum_energy_fraction": max(
            item["maximum_energy_fraction"] for item in channels
        ),
        "effect_logit_min": min(item["logit_min"] for item in logits),
        "effect_logit_max": max(item["logit_max"] for item in logits),
        "effect_logit_span": max(item["logit_max"] for item in logits)
        - min(item["logit_min"] for item in logits),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefix", default="short20")
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.plot.exists():
        raise FileExistsError("Refusing to overwrite an existing analysis or plot")

    arms = "ABCD"
    protocols = {}
    summaries = {}
    rows = {}
    diagnostics = {}
    tensors = {}
    for arm in arms:
        arm_dir = args.root / f"{args.prefix}_{arm}"
        protocols[arm] = json.loads((arm_dir / "protocol.json").read_text())
        summaries[arm] = json.loads((arm_dir / "summary.json").read_text())
        rows[arm] = [
            json.loads(line)
            for line in (arm_dir / "updates.jsonl").read_text().splitlines()
            if line.strip()
        ]
        diagnostics[arm] = {
            update: json.loads(
                (arm_dir / f"diagnostic.update{update:03d}.json").read_text()
            )
            for update in (1, args.updates)
        }
        tensors[arm] = {
            update: _effect_tensors(
                arm_dir / f"actual_effect_tensors.update{update:03d}.pt"
            )
            for update in (1, args.updates)
        }

    identity_fields = (
        "common_initial_parameters_sha256",
        "source_config_sha256",
        "source_plan_sha256",
        "normalizer_sha256",
        "tool_sha256",
    )
    identity = {
        field: {
            "values": {arm: protocols[arm][field] for arm in arms},
            "all_equal": len({protocols[arm][field] for arm in arms}) == 1,
        }
        for field in identity_fields
    }

    parity = {}
    for update in (1, args.updates):
        randomness = {
            arm: diagnostics[arm][update]["diffusion_randomness"] for arm in arms
        }
        parity[str(update)] = {
            "diffusion_randomness_capture_count": {
                arm: len(randomness[arm]) for arm in arms
            },
            "all_diffusion_randomness_captures_equal": all(
                randomness[arm] == randomness["A"] for arm in arms
            ),
            "effect_tensor_parity": {
                pair: {
                    key: _tensor_difference(
                        tensors[pair[0]][update][key],
                        tensors[pair[1]][update][key],
                    )
                    for key in ("targets", "weights", "valid")
                }
                for pair in ("AC", "BD", "AB")
            },
        }

    arm_metrics = {}
    for arm in arms:
        arm_rows = rows[arm]
        noninstrumented = [row for row in arm_rows if not row["instrumented"]]
        losses = [row["loss"] for row in arm_rows]
        effect_losses = [row["losses"]["match"] for row in arm_rows]
        gradients = [row["gradient_norm_before_clip"] for row in arm_rows]
        effect_gradients = [
            row["effect_gradient_summary"]["obs_encoder.verifier"]["grad_l2"]
            for row in arm_rows
        ]
        arm_metrics[arm] = {
            "updates": len(arm_rows),
            "source_plan_indices_exact": [row["source_plan_index"] for row in arm_rows]
            == list(range(args.updates)),
            "all_json_values_finite": _finite(arm_rows),
            "loss_first5_mean": sum(losses[:5]) / 5,
            "loss_last5_mean": sum(losses[-5:]) / 5,
            "effect_loss_first5_mean": sum(effect_losses[:5]) / 5,
            "effect_loss_last5_mean": sum(effect_losses[-5:]) / 5,
            "gradient_norm_max": max(gradients),
            "gradient_norm_last5_mean": sum(gradients[-5:]) / 5,
            "clip_fraction": sum(row["clip_scale"] < 1.0 for row in arm_rows)
            / len(arm_rows),
            "verifier_effect_grad_max": max(effect_gradients),
            "verifier_effect_grad_last5_mean": sum(effect_gradients[-5:]) / 5,
            "median_noninstrumented_seconds": median(
                row["seconds"] for row in noninstrumented
            ),
            "median_noninstrumented_compute_seconds": median(
                row["seconds"] - row["data_seconds"] for row in noninstrumented
            ),
            "diagnostics": {
                str(update): _activation_summary(diagnostics[arm][update])
                for update in (1, args.updates)
            },
        }

    complete = all(
        summaries[arm]["status"] == "bounded_updates_complete"
        and summaries[arm]["optimizer_updates"] == args.updates
        and summaries[arm]["ema_updates"] == args.updates
        and len(rows[arm]) == args.updates
        for arm in arms
    )
    common_identity = all(item["all_equal"] for item in identity.values())
    randomness_equal = all(
        parity[str(update)]["all_diffusion_randomness_captures_equal"]
        for update in (1, args.updates)
    )
    target_contract = all(
        parity["1"]["effect_tensor_parity"][pair][key]["shape_equal"]
        and parity["1"]["effect_tensor_parity"][pair][key]["max_abs"] == 0.0
        for pair in ("AC", "BD")
        for key in ("targets", "weights", "valid")
    )
    finite = all(item["all_json_values_finite"] for item in arm_metrics.values())
    hidden_not_single_channel_concentrated = all(
        diagnostic["positive_channels_min"] > 1
        and diagnostic["maximum_energy_fraction"] < 0.5
        for item in arm_metrics.values()
        for diagnostic in item["diagnostics"].values()
    )
    nonconstant_effect_scores = all(
        diagnostic["effect_logit_span"] > 1e-6
        for item in arm_metrics.values()
        for diagnostic in item["diagnostics"].values()
    )
    fixed_source_order = all(
        item["source_plan_indices_exact"] for item in arm_metrics.values()
    )
    bounded_effect_gradients = all(
        item["verifier_effect_grad_max"] < 10.0 for item in arm_metrics.values()
    )
    gate = {
        "complete": complete,
        "common_identity": common_identity,
        "randomness_equal_at_instrumented_updates": randomness_equal,
        "paired_target_contract_exact_at_common_initialization": target_contract,
        "fixed_source_plan_order": fixed_source_order,
        "all_recorded_values_finite": finite,
        "hidden_activity_not_single_channel_concentrated": (
            hidden_not_single_channel_concentrated
        ),
        "effect_scores_nonconstant_at_instrumented_updates": nonconstant_effect_scores,
        "verifier_effect_gradient_below_10": bounded_effect_gradients,
        "all_steps_globally_clipped": all(
            item["clip_fraction"] == 1.0 for item in arm_metrics.values()
        ),
    }
    gate["bounded_engineering_gate_pass"] = all(
        gate[key]
        for key in (
            "complete",
            "common_identity",
            "randomness_equal_at_instrumented_updates",
            "paired_target_contract_exact_at_common_initialization",
            "fixed_source_plan_order",
            "all_recorded_values_finite",
            "hidden_activity_not_single_channel_concentrated",
            "effect_scores_nonconstant_at_instrumented_updates",
            "verifier_effect_gradient_below_10",
        )
    )
    gate["scientific_success_claimed"] = False
    gate["formal_training_authorized"] = False

    output = {
        "schema": "tsbpp-refscale-short-matrix-analysis-1",
        "prefix": args.prefix,
        "updates": args.updates,
        "identity": identity,
        "parity": parity,
        "arms": arm_metrics,
        "gate": gate,
        "source_hashes": {
            arm: {
                name: _sha256(args.root / f"{args.prefix}_{arm}" / name)
                for name in ("protocol.json", "summary.json", "updates.jsonl")
            }
            for arm in arms
        },
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    series = (
        ("loss", "Total loss", False),
        (("losses", "match"), "Effect loss", False),
        ("gradient_norm_before_clip", "Gradient norm before clip", True),
        (
            ("effect_gradient_summary", "obs_encoder.verifier", "grad_l2"),
            "Verifier effect gradient L2",
            True,
        ),
    )
    for axis, (path, title, logarithmic) in zip(axes.flat, series):
        keys = (path,) if isinstance(path, str) else path
        for arm in arms:
            values = []
            for row in rows[arm]:
                value = row
                for key in keys:
                    value = value[key]
                values.append(value)
            axis.plot(range(1, args.updates + 1), values, label=arm, linewidth=1.5)
        axis.set_title(title)
        axis.set_xlabel("Optimizer update")
        axis.grid(alpha=0.25)
        if logarithmic:
            axis.set_yscale("log")
    axes[0, 0].legend(ncol=4)
    figure.suptitle(
        f"TS-BPP reference-scale matrix: {args.updates} bounded updates",
        fontsize=14,
    )
    figure.savefig(args.plot, dpi=180)
    plt.close(figure)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
