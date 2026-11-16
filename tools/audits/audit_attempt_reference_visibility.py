"""Read-only identifiability probe of actual TS-BPP attempt-reference routing.

Synthetic observed feature tensors and predicted initialization points exercise
the public runtime and real evidence/verifier modules. No physical success,
trained-model error rate, policy execution or corrected architecture is claimed.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from tsbpp.belief import BeliefConfig
from tsbpp.evidence import ExecutionEvidenceEncoder, PromptEffectVerifier
from tsbpp.structured_obs_encoder import StructuredContext
from tsbpp.structured_runtime import RuntimeStep, StructuredRuntime
from tsbpp.structured_training import JointStructuredDiffusionPolicy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attempt_context(reference_index, tokens, offsets, valid):
    config = BeliefConfig(min_quality=0.5, min_locator_probability=0.7,
                         max_locator_entropy=0.8, min_completion_support=0.8,
                         min_candidate_mass=1e-8, max_uncertain_steps=4,
                         max_attempt_steps=20, max_elapsed_observations=100, retry_budget=2)
    runtime = StructuredRuntime(config, training=False)
    runtime.bind_prompt("probe", "same-prompt", "synthetic-identifiability-only",
                        state_valid=torch.ones(2, dtype=torch.bool),
                        transition_valid=torch.ones(1, dtype=torch.bool))
    for index in range(4):
        runtime.append_observation("probe", observation_index=index, observation_time=index * 0.05,
                                   tokens=tokens[0, index], valid=valid[0, index])
        if index == reference_index:
            runtime.step("probe", RuntimeStep(index, torch.tensor([0.99, 0.01]),
                         torch.tensor([-10.0]), torch.ones(1, dtype=torch.bool), 1.0, True))
    context = StructuredContext(tokens, offsets, valid, torch.ones(1, dtype=torch.bool),
                                torch.zeros_like(offsets, dtype=torch.bool))
    result = JointStructuredDiffusionPolicy.append_runtime_history(runtime, context,
        observation_index=torch.tensor([4]), observation_time=torch.tensor([0.2], dtype=torch.float64),
        query_valid=torch.ones(1, dtype=torch.bool), env_ids=("probe",))
    history = runtime.history("probe", 4)
    return result, {"attempt_start_observation_index": runtime.state("probe").attempt_start_observation_index,
                    "reference_mask": history.reference_mask[0].tolist(),
                    "observed_indices": list(history.observation_indices),
                    "effect_window": runtime.new_effect_window("probe", 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Preserve existing audit output")
    torch.set_num_threads(2)
    torch.manual_seed(51)
    tokens = torch.randn(1, 5, 2, 32)
    offsets = torch.tensor([[-0.2, -0.15, -0.1, -0.05, 0]], dtype=torch.float64)
    valid = torch.ones(1, 5, 2, dtype=torch.bool)
    a, meta_a = attempt_context(0, tokens, offsets, valid)
    b, meta_b = attempt_context(2, tokens, offsets, valid)
    equal = {name: bool(torch.equal(getattr(a, name), getattr(b, name)))
             for name in ("history_tokens", "history_offsets", "history_valid", "reference_mask")}
    encoder = ExecutionEvidenceEncoder(dim=32, heads=2, layers=1, evidence_queries=2).eval()
    verifier = PromptEffectVerifier(dim=32, heads=2, layers=1, hidden=16).eval()
    interactions = torch.randn(1, 1, 2, 32)
    with torch.no_grad():
        evidence_a = encoder(a.history_tokens, a.history_offsets, a.history_valid, a.reference_mask)
        evidence_b = encoder(b.history_tokens, b.history_offsets, b.history_valid, b.reference_mask)
        logits_a = verifier(interactions, evidence_a["evidence"], torch.ones(1, 1, dtype=torch.bool),
                            evidence_a["usable"][:, None].expand(1, 2))["logits"]
        logits_b = verifier(interactions, evidence_b["evidence"], torch.ones(1, 1, dtype=torch.bool),
                            evidence_b["usable"][:, None].expand(1, 2))["logits"]
    implementation = Path(__file__).resolve().parents[2] / "implementation/tsbpp"
    report = {"schema": "attempt-reference-routing-check-3",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "synthetic routing counterexample, not measured robot failure",
              "construction": "chronological observation append and prediction at the current index",
              "torch_version": torch.__version__, "seed": 51, "cpu_threads": torch.get_num_threads(),
              "case_a": meta_a, "case_b": meta_b, "input_equality": equal,
              "evidence_equal": bool(torch.equal(evidence_a["evidence"], evidence_b["evidence"])),
              "state_readout_equal": bool(torch.equal(evidence_a["state"], evidence_b["state"])),
              "effect_logits_equal": bool(torch.equal(logits_a, logits_b)),
              "effect_logits_max_abs_difference": float((logits_a - logits_b).abs().max()),
              "source_hashes": {str(p): sha(p) for p in [Path(__file__), *[implementation / name for name in
                    ("evidence.py", "structured_runtime.py", "structured_training.py", "structured_obs_encoder.py",
                     "belief.py", "types.py")]]},
              "formal_training_started": False, "new_controller_actions": 0,
              "architecture_changed": True}
    report["attempt_marker_lost_when_reference_already_recent"] = (
        meta_a["reference_mask"] != meta_b["reference_mask"] and all(equal.values())
        and report["evidence_equal"] and report["effect_logits_equal"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    fig, ax = plt.subplots(figsize=(8, 3))
    for row, start, label in ((1, 0, "Attempt begins at observation 0"),
                              (0, 2, "Attempt begins at observation 2")):
        ax.plot(range(5), [row] * 5, "o-", color="0.65")
        ax.plot([start, 4], [row, row], color="tab:blue", linewidth=4)
        ax.scatter([start], [row], marker="s", color="tab:red", s=85, zorder=3)
        ax.text(0, row + 0.15, label)
    ax.set(xlabel="Synthetic observed frame index", yticks=[], ylim=(-0.3, 1.5), xticks=range(5))
    ax.set_title("Current attempt reference role reaches effect scoring")
    fig.tight_layout()
    fig.savefig(args.output_dir / "attempt_reference_collision.png", dpi=150)
    plt.close(fig)
    report["plot_sha256"] = sha(args.output_dir / "attempt_reference_collision.png")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("input_equality", "evidence_equal", "effect_logits_equal",
                                           "attempt_marker_lost_when_reference_already_recent")}))


if __name__ == "__main__":
    main()
