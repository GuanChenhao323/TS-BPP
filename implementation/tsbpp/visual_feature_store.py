"""Step-local feature routing without one autograd Select node per frame.

This is an execution-only mapping. It contains no learned state, cached weights,
observations from another step, or semantic labels. Duplicate source rows are
intentional: index_select backward adds all consumer contributions to that row.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import Tensor


class VisualFeatureRows(Mapping):
    """Read-only legacy position->feature view, backed by one feature table.

    Iteration/index access is for diagnostics. Production uses gather(), which
    never iterates over individual differentiable feature tensors. The source
    table remains live until the enclosing optimizer step has backpropagated.
    """

    def __init__(self, table: Tensor, positions_to_rows: dict[int, int]):
        if not isinstance(table, Tensor) or table.ndim < 2:
            raise ValueError('Visual feature table must have a row and feature axis')
        mapping = dict(positions_to_rows)
        if any(type(p) is not int or p < 0 or type(r) is not int
               or not 0 <= r < len(table) for p, r in mapping.items()):
            raise ValueError('Visual routing requires valid integer positions/source rows')
        self.table = table
        self._rows = mapping

    def __getitem__(self, position):
        return self.table[self._rows[position]]

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def gather(self, shape, positions) -> Tensor:
        shape = tuple(shape)
        if not shape or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError('Branch shape must have nonnegative integer dimensions')
        positions = tuple(positions)
        if (len(set(positions)) != len(positions) or set(positions) != set(self._rows)
                or any(type(p) is not int or not 0 <= p < math.prod(shape) for p in positions)):
            raise ValueError('Branch positions must exactly cover the registered feature routes')
        tail = tuple(self.table.shape[1:])
        if not positions:
            return self.table.new_zeros((*shape, *tail))
        source = torch.tensor([self._rows[p] for p in positions],
                              dtype=torch.long, device=self.table.device)
        selected = self.table.index_select(0, source)
        # Dense frame pools and prompts need no scatter at all.
        if len(positions) == math.prod(shape) and positions == tuple(range(len(positions))):
            return selected.reshape(*shape, *tail)
        destination = torch.tensor(positions, dtype=torch.long, device=self.table.device)
        output = self.table.new_zeros((math.prod(shape), *tail))
        return output.index_copy(0, destination, selected).reshape(*shape, *tail)


def register_feature_table(features, table, groups, *, deduplicate):
    """Bind camera/view output rows to branches using integer metadata only.

    groups use StepVisualBatch's existing (transformed, chosen, members) layout.
    No device readback and no per-frame feature indexing occurs here.
    """
    if type(deduplicate) is not bool:
        raise ValueError('Require explicit visual deduplication mode')
    routes = {}
    offset = 0
    for _, chosen, members in groups:
        source_rows = {member[2]: row for row, member in enumerate(chosen)} if deduplicate else None
        if deduplicate and len(source_rows) != len(chosen):
            raise ValueError('Deduplicated source frame indices must be unique within a group')
        if not deduplicate and len(chosen) != len(members):
            raise ValueError('Repeated reference requires one encoded row per occurrence')
        for occurrence, (branch, position, index, _) in enumerate(members):
            row = offset + (source_rows[index] if deduplicate else occurrence)
            mapping = routes.setdefault(branch, {})
            if position in mapping:
                raise ValueError('A branch destination was registered more than once')
            mapping[position] = row
        offset += len(chosen)
    if offset != len(table):
        raise ValueError('Encoded table row count differs from the recorded source groups')
    if set(routes) & set(features):
        raise ValueError('A branch cannot be bound to different camera/view tables')
    for branch, mapping in routes.items():
        features[branch] = VisualFeatureRows(table, mapping)
