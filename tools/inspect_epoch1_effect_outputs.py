"""Read captured real-batch tensors; compare native-reference targets at fixed logits.

This is an offline counterfactual, not a training update or an effect-accuracy test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def inspect(folder):
    report = json.loads((folder / 'diagnosis.json').read_text())
    arrays = np.load(folder / 'actual_effect_tensors.npz')
    captured = torch.load(folder / 'actual_verifier_inputs.pt', map_location='cpu', weights_only=False)
    logits = torch.from_numpy(arrays['logits']).float()
    valid = torch.from_numpy(arrays['valid']).bool()
    target = torch.from_numpy(arrays['effect_target']).float()
    weight = torch.from_numpy(arrays['effect_weight']).float()
    native_target, native_weight = torch.zeros_like(target), torch.zeros_like(weight)
    indices = torch.from_numpy(arrays['counterfactual_reference_rows']).long()
    native_target[indices] = torch.from_numpy(arrays['counterfactual_native_effect_target'])
    native_weight[indices] = torch.from_numpy(arrays['counterfactual_native_effect_weight'])
    coefficient = report['analytic_and_route_checks']['coefficient']
    result = dict(batch=folder.name, original={}, native_reference_counterfactual={})
    for label, y, w in (('original', target, weight),
                        ('native_reference_counterfactual', native_target, native_weight)):
        active = valid & (w > 0)
        ww = w[active]
        denominator = ww.sum().clamp_min(1e-8)
        derivative = torch.zeros_like(logits)
        derivative[active] = coefficient * ww / denominator * (logits[active].sigmoid() - y[active])
        per = torch.nn.functional.binary_cross_entropy_with_logits(logits[active], y[active], reduction='none')
        entropy = -(y[active] * y[active].clamp_min(1e-8).log()
                    + (1 - y[active]) * (1 - y[active]).clamp_min(1e-8).log())
        selected_derivative = derivative[captured['valid']]
        result[label] = dict(bce=float((per * ww).sum() / denominator),
            target_entropy_baseline=float((entropy * ww).sum() / denominator),
            weight_sum=float(ww.sum()), active=int(active.sum()),
            weighted_target_mean=float((y[active] * ww).sum() / denominator),
            final_weight89_unrounded_gradient=float((captured['hidden'][:, 89] * selected_derivative).sum()),
            final_bias_unrounded_gradient=float(selected_derivative.sum()))
    result['old_actual_BF16_coordinate_gradient'] = report['verifier_gradient']['maximum_coordinate']['value']
    result['hidden89_nonzero_count'] = int((captured['hidden'][:, 89] != 0).sum())
    result['other_hidden_channels_positive_count'] = int((captured['hidden'][:, [i for i in range(256) if i != 89]] > 0).sum())
    readable = dict(logits=logits.tolist(), valid=valid.tolist(), target=target.tolist(), weight=weight.tolist(),
        logit_gradient=captured['logit_gradient'].tolist(),
        hidden_channel89=captured['hidden'][:, 89].tolist(),
        native_reference_target=native_target.tolist(), native_reference_weight=native_weight.tolist())
    (folder / 'readable_effect_tensors.json').write_text(json.dumps(readable, indent=2), encoding='utf8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = [inspect(args.input / f'batch_{i:02d}') for i in range(3)]
    report = dict(scope='Same frozen logits/evidence/parameters; native-reference target replacement only. '
                  'No optimizer or future-training success claim. FP32 hidden-dot estimates are not bit-exact BF16 gradients.',
                  batches=results)
    (args.input / 'counterfactual_gradient.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
