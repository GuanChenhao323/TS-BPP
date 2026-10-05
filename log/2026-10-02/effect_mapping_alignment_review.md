# Effect-supervision alignment concern before joint effect training

The preceding goal turn made concrete progress: the real two-demonstration P
structure/localization diagnostic completed 100 optimizer updates. The full
LIBERO TS-BPP research objective remains incomplete. This review does not redefine
that objective around this diagnostic.

## Remote access status

The last command of the preceding turn failed with `Remote side unexpectedly
closed network connection`. This continuation rechecked the same server once;
the result was `Network error: Connection reset by peer`. No current server state
was inferred from the failed observation, and no training was restarted. Local
run evidence records the earlier diagnostic as completed. Live GPU/process/disk
state and additional server synchronization are currently unverified.

## What the current source does

`implementation/tsbpp/structured_supervision.py:368` assigns predicted transition
intervals to annotated transition intervals independently of the state endpoint
assignment. Lines 390-392 transfer the externally supplied effect target and
weight it by confidence and temporal IoU. The mapper does not require the
predicted transition's before/after state evidence to correspond to the annotated
required before/after conditions.

Method M9 defines the verifier as a comparison between a specific required
effect and actual evidence. M11.3 requires temporal overlap *and credible
correspondence* when prediction-owned segmentation differs from the labels.
Temporal overlap alone does not establish the required condition correspondence.

## Executable narrow witness

The local Python runtime has NumPy but no Torch or native BPP dependencies. The
witness extracts and executes the actual production `_best_path` function from
its source AST, without importing or modifying the production module. It does
not execute the full Torch mapper, neural model or a robot.

Suppose the annotated required transition runs from time 4 to time 10, with its
outcome evidence at time 10. A prediction splits the prompt as follows:

| Prediction interval | Temporal IoU with [4,10] | Contains outcome at 10? |
|---|---:|---|
| [0,5] | 0.10 | No |
| [5,8] | 0.50 | No |
| [8,12] | 0.25 | Yes |

The actual DP uniquely selects [5,8]. Removing that edge reduces the optimum
from 0.50 to 0.25, so the public matcher's ambiguity check cannot reject this
edge as a tie. The selected interval excludes the stipulated outcome-evidence
time. Source inspection shows its effect target would still be transferred with
an IoU weight of 0.50.

```mermaid
flowchart LR
    A[Annotated requirement: state at 4 to outcome at 10]
    B[Predicted middle interval: 5 to 8]
    C[Highest temporal overlap: 0.50]
    D[Outcome evidence at 10 lies outside selected interval]
    A --> C
    B --> C
    C --> D
```

Evidence: [witness.json](../../audit/effect_window_mapping_witness_20261002/witness.json).
Source SHA256:
`d4425d7b03166194f35e58c5b20316551946596536f4778b9aebf48a5b87ef4c`.
This is a constructed algorithm witness, not a measured failure in the LIBERO
dataset. The evidence time 10 is a stipulated annotation assumption, not a
physical fact recovered from a demonstration. Earlier observations might
already establish the same required outcome; exclusion of this time alone does
not prove the selected transition has an incorrect effect label. The witness
establishes the absence of a directed-condition correspondence guarantee, not
that every temporal assignment is wrong. Endpoint containment alone would not
establish this guarantee either. The frequency and training impact remain
unmeasured. Temporal mapping can be a noisy weak-label heuristic, but that
interpretation needs explicit justification and an error audit before it is
treated as trusted P effect supervision.

## Why this matters for the requested research objective

If a middle transport segment receives a full placement-success target while
its endpoints describe another change, the locator and verifier can learn
inconsistent meanings. Runtime conflict checks may reject that prediction, but
they cannot make the incompatible supervision targets correct. This undermines
the claimed shared representation of task requirements, observed effects and
subsequent execution.

The completed P pilot had empty effect targets and zero match weights. This
concern does not invalidate its documented action, boundary and locator
gradient evidence, and no effect accuracy was claimed from it.

## Concrete direction for discussion

Before enabling effect supervision, establish correspondence of the annotated
directed before/after conditions to the prediction-owned transition's endpoint
evidence. Only then use temporal overlap for loss weighting. Unknown or
unmatched condition correspondence remains unsupervised and its coverage is
reported. Ground truth remains outside forward boundary prediction, belief,
lookup, actor and inference inputs.

The main alternative is retaining temporal overlap as deliberately noisy
supervision, accompanied by explicit physical-label error measurement. This
would be a scientific design choice, not a demonstrated equivalent to the
condition-aware mapping. No production criterion has been changed in this
review. User alignment is required for the serious interpretation/criterion
choice.

## Independent review and resource instruction

The independent reviewer reproduced the production DP result and confirmed the
source-line interpretation. The finding is a conditional high-severity blocker
before semantic effect loss is enabled; the current effect-zero pilot is
unaffected. No full Torch mapper, model or robot execution was performed for
this witness. No production criterion or supervision weight has been changed.

The user's current resource instruction authorizes background training on all
idle GPUs. This remains the launch policy; it does not establish which GPUs
are currently idle. SSH failures prevent live verification and new launches.
This local review has not been synchronized to the inaccessible server.
