"""Isolated compiled-band candidate; never changes production lattice dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch._dynamo.utils import counters

from tsbpp.crpa_execution import _forward_lattice


def band(previous, prior, scores, drop, i, j, previous_start, prior_start):
    n, m = scores.shape
    left_index = (i - 1 - previous_start).clamp(0, len(previous) - 1)
    right_index = (i - previous_start).clamp(0, len(previous) - 1)
    left = (previous[left_index] + drop).masked_fill(i == 0, -torch.inf)
    right = (previous[right_index] + drop).masked_fill(j == 0, -torch.inf)
    match_index = (i - 1 - prior_start).clamp(0, len(prior) - 1)
    match = prior[match_index] + scores[(i - 1).clamp(0, n - 1),
                                       (j - 1).clamp(0, m - 1)]
    match = match.masked_fill((i == 0) | (j == 0), -torch.inf)
    return torch.logsumexp(torch.stack((left, right, match)), dim=0)


def candidate(scores, drop, operation):
    n, m = scores.shape
    bands, starts, offsets = [scores.new_zeros(1)], [0], [0]
    for diagonal in range(1, n + m + 1):
        start, stop = max(0, diagonal - m), min(n, diagonal)
        i = torch.arange(start, stop + 1, device=scores.device)
        j = diagonal - i
        previous = bands[-1]
        if diagonal == 1:
            left = (previous[(i - 1).clamp(0, 0)] + drop).masked_fill(i == 0, -torch.inf)
            right = (previous[i.clamp(0, 0)] + drop).masked_fill(j == 0, -torch.inf)
            match = scores.new_full(i.shape, -torch.inf)
            value = torch.logsumexp(torch.stack((left, right, match)), dim=0)
        else:
            value = operation(previous, bands[-2], scores, drop, i, j, starts[-1], starts[-2])
        offsets.append(offsets[-1] + len(previous))
        starts.append(start)
        bands.append(value)
    i = torch.arange(n + 1, device=scores.device)[:, None]
    j = torch.arange(m + 1, device=scores.device)[None, :]
    diagonal = i + j
    index = torch.tensor(offsets, device=scores.device)[diagonal] + i
    index = index - torch.tensor(starts, device=scores.device)[diagonal]
    return torch.cat(bands)[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    compiled = torch.compile(band, dynamic=True, fullgraph=True)
    rows = []
    for n, m, offset in ((7, 9, 0.), (13, 13, 0.), (9, 10, 0.),
                         (1, 1, 0.), (1, 5, 0.), (5, 1, 0.),
                         (7, 9, -80.), (7, 9, 80.)):
        scores = (-torch.rand(n, m, device='cuda', dtype=torch.float32)).requires_grad_()
        scores = (scores.detach() + offset).requires_grad_()
        drop = torch.tensor(-.1, device='cuda', requires_grad=True)
        reference = _forward_lattice(scores, drop)
        weight = torch.randn_like(reference)
        reference_grad = torch.autograd.grad((reference * weight).sum(), (scores, drop))
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.autocast('cuda', enabled=False):
                actual = candidate(scores, drop, compiled)
                gradients = torch.autograd.grad((actual * weight).sum(), (scores, drop))
        torch.cuda.synchronize()
        compile_check_seconds = time.perf_counter() - started
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)
        for value, expected in zip(gradients, reference_grad):
            torch.testing.assert_close(value, expected, rtol=2e-5, atol=2e-5)
        latency = {}
        for label, function in (('original', _forward_lattice),
                                ('compiled_band', lambda x, d: candidate(x, d, compiled))):
            times = []
            for step in range(12):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    with torch.autocast('cuda', enabled=False):
                        value = function(scores, drop)
                        torch.autograd.grad((value * weight).sum(), (scores, drop))
                torch.cuda.synchronize()
                if step >= 2:
                    times.append(time.perf_counter() - begin)
            latency[label] = statistics.median(times)
        row = dict(shape=[n, m], score_offset=offset, output_dtype=str(actual.dtype),
                   output_max_abs=float((actual - reference).abs().max()),
                   gradient_max_abs=[float((v - e).abs().max()) for v, e in zip(gradients, reference_grad)],
                   cold_or_specialization_and_check_seconds=compile_check_seconds,
                   warm_forward_backward_seconds=latency,
                   compiler_counters={key:dict(value) for key,value in counters.items()})
        rows.append(row)
        (args.out / 'results.json').write_text(json.dumps(dict(status='checking', rows=rows), indent=2) + '\n')
        print(json.dumps(row), flush=True)
    (args.out / 'results.json').write_text(json.dumps(dict(status='isolated_candidate_checked',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        production_source_changed=False, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
