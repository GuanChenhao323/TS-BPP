"""Expose an explicit, finite canonical joint-batch plan to a DataLoader.

This adapter does not choose tasks, prompts, query starts, epoch lengths or weak
labels. The caller supplies the complete request sequence and a role-specific
CanonicalJointBatchAdapter. Use DataLoader(dataset, batch_size=None): every item
is already one shared-prompt U-step batch. Train and validation need separate
adapters and plans; the canonical reader continues to enforce their UID masks.

The selection digest records only request order/identity, not a scientific
protocol or a source-integrity certificate. Per-read clock/source receipts and
formal_ready=False remain owned by CanonicalJointBatchAdapter. A formal joint
workspace, matched sampling budgets, reviewed W and calibrated online quality
are separate requirements; this module does not claim to provide them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import operator

from torch.utils.data import Dataset

from .canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart


@dataclass(frozen=True)
class JointBatchRequest:
    prompt_uid: str
    queries: tuple[QueryStart, ...]

    def __post_init__(self):
        if not isinstance(self.prompt_uid, str) or not self.prompt_uid:
            raise ValueError("Each request needs an explicit nonempty prompt UID")
        if (not isinstance(self.queries, tuple) or not self.queries
                or any(not isinstance(query, QueryStart) for query in self.queries)):
            raise ValueError("Queries must be an immutable nonempty tuple of QueryStart objects")
        for query in self.queries:
            if (not isinstance(query.episode_uid, str) or not query.episode_uid
                    or type(query.start_query) is not int or query.start_query < 0):
                raise ValueError("Each query needs an explicit UID and nonnegative logical integer start")
            if query.episode_uid == self.prompt_uid:
                raise ValueError("Prompt and query must use different episode UIDs")


class JointBatchRequestDataset(Dataset):
    """Map-style access to complete, caller-selected batches without resampling.

    Repeated requests stay repeated; no UID or query is silently dropped or
    padded here. Iteration order/sharding is the DataLoader caller's choice.
    Sources and role/task/query masks are checked by the adapter on every read.
    This class deliberately has no native per-sample collate or workspace hook.
    """

    def __init__(self, adapter, requests):
        if not isinstance(adapter, CanonicalJointBatchAdapter):
            raise TypeError("An explicit CanonicalJointBatchAdapter is required")
        if (not isinstance(requests, Sequence) or not requests
                or any(not isinstance(request, JointBatchRequest) for request in requests)):
            raise ValueError("Supply a finite nonempty sequence of JointBatchRequest objects")
        self.adapter = adapter
        self.requests = tuple(requests)
        encoded = json.dumps(self.selection_manifest(), sort_keys=True, separators=(",", ":"))
        self.selection_sha256 = hashlib.sha256(encoded.encode()).hexdigest()

    def selection_manifest(self):
        """Return independent JSON-compatible request identities, in plan order."""
        return {"schema": "tsbpp-joint-batch-selection-1", "requests": [
            {"prompt_uid": request.prompt_uid, "queries": [
                {"episode_uid": query.episode_uid, "start_query": query.start_query}
                for query in request.queries]}
            for request in self.requests]}

    def __len__(self):
        return len(self.requests)

    def __getitem__(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError("Joint batch request index is outside the explicit plan")
        request = self.requests[index]
        batch = self.adapter.build_batch(request.prompt_uid, request.queries)
        batch["request_metadata"] = {"index": index, "selection_sha256": self.selection_sha256,
                                     "plan_length": len(self)}
        return batch
