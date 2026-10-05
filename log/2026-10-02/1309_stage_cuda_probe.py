"""Small synthetic CUDA dtype regression for active native stage lookup only."""
import json
import os
from pathlib import Path
import sys
import traceback

sys.path[:0] = ['/home/guanchenhao/TS_BPP/tools', '/home/guanchenhao/TS_BPP/implementation',
               '/home/guanchenhao/TS_BPP/implementation/tests', '/home/guanchenhao/BPP']
from check_native_policy import idle_gpu
report = {'gpu_before': idle_gpu(2), 'scope': 'synthetic numerical test; not W/quality calibration'}
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import torch
from test_stage_bias import native_decoder, structure
from tsbpp.stage_lookup import StageAwarePromptLookup
torch.set_num_threads(2)
torch.manual_seed(11)
report['cases'] = []
for weights, average in [(False, False), (True, False), (True, True)]:
    row = dict(need_weights=weights, average_attn_weights=average)
    try:
        lookup = StageAwarePromptLookup(native_decoder().cuda(), 2)
        query = torch.randn(2, 3, 8, device='cuda', requires_grad=True)
        memory = torch.randn(1, 6, 8, device='cuda', requires_grad=True)
        prompt = structure(memory)
        prompt.token_type = prompt.token_type.cuda()
        prompt.token_transition_id = prompt.token_transition_id.cuda()
        prompt.memory_key_padding_mask = prompt.memory_key_padding_mask.cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = lookup(query, prompt, torch.tensor([[.9, .1], [.2, .8]], device='cuda'),
                active_mask=torch.tensor([True, False], device='cuda'),
                need_weights=weights, average_attn_weights=average)
            loss = result.tokens.square().mean()
        loss.backward()
        assert result.valid_rows.tolist() == [True, False]
        assert torch.isfinite(query.grad).all() and torch.isfinite(memory.grad).all()
        assert query.grad[0].abs().sum() > 0 and query.grad[1].abs().sum() == 0
        row.update(status='passed', token_dtype=str(result.tokens.dtype),
                   weights_dtype=None if not weights else str(result.attention_weights.dtype))
    except Exception as exc:
        row.update(status='failed', error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
    report['cases'].append(row)
report['all_passed'] = all(r['status'] == 'passed' for r in report['cases'])
path = Path(sys.argv[1])
with path.open('x') as output:
    json.dump(report, output, indent=2)
print(json.dumps(report), flush=True)
