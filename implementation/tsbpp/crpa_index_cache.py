"""Bounded, process-local cache of CRPA integer topology, never model outputs.

Keys contain shape, concrete device and CUDA stream. Values have only long/bool
indices; no image, prompt, score, posterior, parameter, RNG or autograd state is
cached. Build outside inference mode so an eval-built plan is usable in training.
"""
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import torch

_MAX_ENTRIES = 32
_MAX_BYTES = 32 * 1024 * 1024
_CACHE = OrderedDict()
_BYTES = 0
_HITS = 0
_MISSES = 0
_LOCK = RLock()


@dataclass(frozen=True)
class LatticePlan:
    # Per band: left/right/prior indices, score i/j indices, three invalid masks.
    bands: tuple
    reassemble: torch.Tensor


def _device_key(device):
    device = torch.device(device)
    if device.type == 'cuda':
        index = torch.cuda.current_device() if device.index is None else device.index
        device = torch.device('cuda', index)
        return device, (device.type, index, torch.cuda.current_stream(device).cuda_stream)
    return device, (device.type, device.index, None)


def _cached(key, build):
    global _BYTES, _HITS, _MISSES
    with _LOCK:
        if key in _CACHE:
            _HITS += 1
            value, size = _CACHE.pop(key)
            _CACHE[key] = (value, size)
            return value
        _MISSES += 1
        with torch.inference_mode(False), torch.no_grad():
            value, size = build()
        if size <= _MAX_BYTES:
            while _CACHE and (len(_CACHE) >= _MAX_ENTRIES or _BYTES + size > _MAX_BYTES):
                _, (_, removed) = _CACHE.popitem(last=False)
                _BYTES -= removed
            _CACHE[key] = (value, size)
            _BYTES += size
        return value


def clear_alignment_index_cache():
    global _BYTES, _HITS, _MISSES
    with _LOCK:
        _CACHE.clear()
        _BYTES = _HITS = _MISSES = 0


def alignment_index_cache_info():
    with _LOCK:
        return dict(entries=len(_CACHE), bytes=_BYTES, hits=_HITS, misses=_MISSES,
                    max_entries=_MAX_ENTRIES, max_bytes=_MAX_BYTES,
                    cached_content='integer_boolean_topology_only')


def lattice_plan(n, m, device):
    if type(n) is not int or type(m) is not int or min(n, m) < 1:
        raise ValueError('CRPA topology requires positive integer dimensions')
    device, key = _device_key(device)

    def build():
        starts, lengths, offsets = [0], [1], [0]
        indices, masks, spans = [[] for _ in range(5)], [[] for _ in range(3)], []
        cursor = 0
        for d in range(1, n + m + 1):
            first, last = max(0, d - m), min(n, d)
            spans.append((cursor, cursor + last - first + 1))
            for i in range(first, last + 1):
                j = d - i
                clip = lambda x, count: min(max(x, 0), count - 1)
                row = (clip(i - 1 - starts[-1], lengths[-1]),
                       clip(i - starts[-1], lengths[-1]),
                       clip(i - 1 - starts[-2], lengths[-2]) if d >= 2 else 0,
                       clip(i - 1, n), clip(j - 1, m))
                for column, value in zip(indices, row):
                    column.append(value)
                for column, value in zip(masks, (i == 0, j == 0, i == 0 or j == 0)):
                    column.append(value)
            offsets.append(offsets[-1] + lengths[-1])
            starts.append(first)
            lengths.append(last - first + 1)
            cursor += lengths[-1]
        packed = torch.tensor(indices, dtype=torch.long, device='cpu').to(device)
        invalid = torch.tensor(masks, dtype=torch.bool, device='cpu').to(device)
        bands = tuple((*packed[:, a:b].unbind(0), *invalid[:, a:b].unbind(0))
                      for a, b in spans)
        lookup = [[offsets[i + j] + i - starts[i + j] for j in range(m + 1)]
                  for i in range(n + 1)]
        reassemble = torch.tensor(lookup, dtype=torch.long, device='cpu').to(device)
        size = sum(t.numel() * t.element_size() for t in (packed, invalid, reassemble))
        return LatticePlan(bands, reassemble), size

    return _cached(('lattice', n, m, *key), build)


def endpoint_plan(m, device):
    if type(m) is not int or m < 1:
        raise ValueError('Endpoint topology requires a positive integer dimension')
    device, key = _device_key(device)

    def build():
        positions = torch.arange(m, dtype=torch.long, device='cpu')
        upper = (positions[:, None] < positions[None, :]).to(device)
        gaps = (positions[None, :] - positions[:, None] - 1).to(device)
        size = upper.numel() * upper.element_size() + gaps.numel() * gaps.element_size()
        return (upper, gaps), size

    return _cached(('endpoint', m, *key), build)
