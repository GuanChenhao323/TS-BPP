"""Zero-update real-batch attribution at saved epoch-one raw parameters.

Captures the actual production objective/tensors without nested capture, changing
supervision, or invoking an optimizer. PERF15 execution leaves W semantics intact.
"""
import argparse
import copy
from contextlib import ExitStack
import json
import pickle
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import hydra
import numpy as np
import torch
from torch.utils.data import DataLoader
from accelerate.utils import send_to_device
from omegaconf import OmegaConf

from train_ts_crpa_fullscale import prepared_record, save_json, sha
from check_perf08_joint_reference import check_arrays, snapshot_gradients, direct_joint, rng_receipt
from check_perf15_saved_state import restore_diagnostic_rng
from tsbpp import structured_training, temporal_visual
from tsbpp.epoch_resume import configuration_identity, verify_state_directory
from tsbpp.joint_workspace import JointTrainPolicyWorkspace, joint_execution_source_receipt
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from tsbpp.progress_alignment import weak_progress_targets


def json_ready(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key:json_ready(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [json_ready(item) for item in value]
    return value


def state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.detach().cpu(), right.detach().cpu()))
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(state_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(state_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def statistics(value):
    x = value.detach().float()
    if not x.numel():
        return dict(shape=list(x.shape), count=0)
    return dict(shape=list(x.shape), dtype=str(value.dtype), count=x.numel(),
                finite=bool(torch.isfinite(x).all()), rms=float(x.square().mean().sqrt()),
                mean=float(x.mean()), std=float(x.std(unbiased=False)), max_abs=float(x.abs().max()))


def analytic_effect_gradient(z, y, w, valid, coefficient, eps=1e-8):
    active = valid & (w > 0)
    derivative = torch.zeros_like(z, dtype=torch.float32)
    if bool(active.any()):
        weight = w[active].detach().float()
        derivative[active] = (coefficient * weight / weight.sum().clamp_min(eps)
                              * (z[active].detach().float().sigmoid() - y[active].detach().float()))
    return derivative


def gradient_parameters(named, gradients):
    rows = []
    for (name, parameter), gradient in zip(named, gradients):
        if gradient is None or not gradient.numel():
            continue
        g = gradient.detach().float()
        flat = int(g.abs().flatten().argmax())
        index = list(np.unravel_index(flat, g.shape))
        rows.append(dict(name=name, shape=list(g.shape), finite=bool(torch.isfinite(g).all()),
                         l2=float(g.norm()), max_abs=float(g.abs().max()), index=[int(x) for x in index],
                         value=float(g.flatten()[flat])))
    rows.sort(key=lambda row: row['l2'], reverse=True)
    return dict(l2=sum(row['l2'] ** 2 for row in rows) ** .5,
                maximum_coordinate=max(rows, key=lambda row: row['max_abs']) if rows else None,
                top_parameters=rows[:20], tensors_with_gradient=len(rows))


class Recorder:
    def __init__(self, policy, raw, output):
        self.policy, self.raw, self.output = policy, raw, output
        self.objectives, self.effects, self.assemblies = [], [], []
        self.activations, self.verifier_calls = [], []
        self.history_count = 0
        self.in_history = False
        self.native_reference = None
        self.reference_mask = None
        self.contract = None
        self.backward_checks = None
        self.named_verifier = [('obs_encoder.verifier.' + n, p)
                               for n, p in policy.obs_encoder.verifier.named_parameters()]
        self.verifier_parameters = [p for _, p in self.named_verifier]
        self.original_capture = policy.capture_training_objective
        self.original_history = policy.encode_history
        self.original_assemble = temporal_visual.assemble_native_cls
        self.original_weak = structured_training.weak_locator_effect_loss
        self.original_auxiliary = policy._weak_progress_auxiliary
        self.current_call = None
        self.current_auxiliary = None
        self.evidence_trace = []

    def capture(self, receiver):
        def dispatch(objective):
            self.objectives.append(objective)
            receiver(objective)
        return self.original_capture(dispatch)

    def assemble(self, *args, **kwargs):
        result = self.original_assemble(*args, **kwargs)
        if self.in_history:
            self.assemblies.append(result)
        return result

    def history(self, history):
        self.assemblies = []
        self.in_history = True
        result = self.original_history(history)
        self.in_history = False
        is_reference = self.history_count == 0 and 'comparison_reference' in self.raw
        self.history_count += 1
        if is_reference:
            observed = history['history_pair_valid'][:, 0, -1]
            self.reference_mask = result[2][:, 0]
            if not bool(observed.any()):
                self.contract = dict(status='all_reference_rows_legitimately_absent')
                return result
            if len(self.assemblies) != 1 or history['history_pair_valid'].shape[1] != 1:
                raise ValueError('Reference native assembly does not identify one actual observation')
            native = self.assemblies[0][:, 0]
            full = native.new_zeros(len(observed), *native.shape[1:])
            full[observed] = native
            self.native_reference = full.masked_fill(~self.reference_mask[..., None], 0)
            normalized = self.policy.normalizer.normalize(history['history_obs'])
            same_obs = {key: value[:, 0, -1][observed].unsqueeze(1).expand(-1, 2, *value.shape[3:])
                        for key, value in normalized.items()}
            same_rgb = {key: value[:, 0][observed].unsqueeze(1).expand(-1, 2, -1)
                        for key, value in history['rgb_features'].items()}
            with torch.no_grad():
                direct = self.policy.obs_encoder.encode_current_observation(same_obs, rgb_features=same_rgb)
                direct = direct.reshape(len(native), 2, native.shape[1], native.shape[2])[:, -1]
            self.contract = dict(status='measured_same_observation_same_augmented_visual_features',
                supported_rows=int(observed.sum()), no_additional_backbone_forward=True,
                native_current_vs_captured_reference_max_abs=float((direct - native).detach().abs().max()),
                modalities={key:dict(native=statistics(native[:, i]),
                    enriched=statistics(result[0][:, 0][observed, i]),
                    difference=statistics(result[0][:, 0][observed, i] - native[:, i]))
                    for i, key in enumerate(self.policy.obs_encoder.current_keys)})
        return result

    def auxiliary(self, step, encoding, scores, current_tokens):
        self.current_auxiliary = (step, encoding, current_tokens, step.query_valid & scores["evidence"]["usable"])
        return self.original_auxiliary(step, encoding, scores, current_tokens)

    def weak(self, locator_logits, effect_logits, targets, **kwargs):
        result = self.original_weak(locator_logits, effect_logits, targets, **kwargs)
        self.effects.append(dict(logits=effect_logits, targets=targets,
                                 valid=kwargs['effect_valid'], loss=result[0]['match'],
                                 auxiliary=self.current_auxiliary, eps=kwargs.get('eps', 1e-8)))
        return result

    def verifier_pre(self, module, inputs):
        self.current_call = dict(index=len(self.verifier_calls), interactions=statistics(inputs[0]),
                                 evidence=statistics(inputs[1]), layers=[], hidden=None,
                                 saved_inputs=[x.detach().cpu().clone() for x in inputs])

    def verifier_post(self, module, inputs, output):
        self.current_call['logits_id'] = id(output['logits'])
        self.current_call['valid'] = output['valid'].detach().cpu()
        self.current_call['saved_logits'] = output['logits'].detach().cpu()
        self.current_call['logits'] = statistics(output['logits'][output['valid']])
        self.verifier_calls.append(self.current_call)
        self.current_call = None

    def layer_hook(self, index):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            self.current_call['layers'].append(dict(layer=index, output=statistics(value)))
        return hook

    def score_input(self, module, inputs):
        self.current_call['score_input'] = statistics(inputs[0])

    def hidden(self, module, inputs, output):
        self.current_call['hidden'] = output.detach().float().cpu()
        self.current_call['hidden_statistics'] = statistics(output)

    def evidence_pre(self, module, inputs, kwargs):
        self.evidence_trace.append(dict(module='evidence_encoder_input', tokens=statistics(inputs[0][inputs[2]]),
            current_tokens=statistics(kwargs['current_tokens']) if kwargs.get('current_tokens') is not None else None))

    def evidence_hook(self, name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            self.evidence_trace.append(dict(module=name, input=statistics(inputs[0]), output=statistics(value)))
        return hook

    def norm_hook(self, name):
        def hook(module, inputs, output):
            value = inputs[0].detach().float()
            self.evidence_trace.append(dict(module=name, input=statistics(value),
                feature_std_min=float(value.std(-1, unbiased=False).min()),
                feature_std_mean=float(value.std(-1, unbiased=False).mean()),
                weight=statistics(module.weight), bias=statistics(module.bias)))
        return hook

    def install(self, stack):
        for obj, name, function in ((self.policy, 'capture_training_objective', self.capture),
            (self.policy, 'encode_history', self.history), (temporal_visual, 'assemble_native_cls', self.assemble),
            (structured_training, 'weak_locator_effect_loss', self.weak),
            (self.policy, '_weak_progress_auxiliary', self.auxiliary)):
            stack.enter_context(patch.object(obj, name, function))
        verifier = self.policy.obs_encoder.verifier
        handles = [verifier.register_forward_pre_hook(self.verifier_pre),
                   verifier.register_forward_hook(self.verifier_post),
                   verifier.score[0].register_forward_pre_hook(self.score_input),
                   verifier.score[1].register_forward_hook(self.hidden)]
        handles += [layer.register_forward_hook(self.layer_hook(i))
                    for i, layer in enumerate(verifier.compare.layers)]
        evidence = self.policy.obs_encoder.evidence_encoder
        handles.append(evidence.register_forward_pre_hook(self.evidence_pre, with_kwargs=True))
        handles += [layer.register_forward_hook(self.evidence_hook('temporal.'+str(i)))
                    for i, layer in enumerate(evidence.temporal.layers)]
        handles += [layer.register_forward_hook(self.evidence_hook('readout.'+str(i)))
                    for i, layer in enumerate(evidence.readout.layers)]
        handles += [module.register_forward_hook(self.norm_hook(name))
                    for name, module in self.policy.obs_encoder.named_modules()
                    if isinstance(module, torch.nn.LayerNorm) and name.startswith(('evidence_encoder.', 'verifier.'))]
        for handle in handles:
            stack.callback(handle.remove)

    def backward(self, loss, **kwargs):
        if len(self.objectives) != 1 or len(self.effects) != 1:
            raise ValueError('Require one actual U=1 objective and effect tensor capture')
        objective, effect = self.objectives[0], self.effects[0]
        coefficient = objective.weights['match']
        z, targets, valid = effect['logits'], effect['targets'], effect['valid']
        derivative = torch.autograd.grad(coefficient * objective.components['match'], z,
                                         retain_graph=True)[0]
        if 'effect_target' in targets:
            analytic = analytic_effect_gradient(z, targets['effect_target'], targets['effect_weight'],
                                               valid, coefficient, effect['eps'])
        else:
            analytic = torch.zeros_like(z, dtype=torch.float32)
        routes = {}
        weighted_effect = None
        for key, component in objective.components.items():
            gradients = torch.autograd.grad(component * objective.weights[key], self.verifier_parameters,
                                             retain_graph=True, allow_unused=True)
            routes[key] = gradient_parameters(self.named_verifier, gradients)
            if key == 'match':
                weighted_effect = gradients
        total_gradient = torch.autograd.grad(loss, self.verifier_parameters,
                                             retain_graph=True, allow_unused=True)
        compare = check_arrays(
            {n:None if g is None else g.detach().cpu() for (n, _), g in zip(self.named_verifier, total_gradient)},
            {n:None if g is None else g.detach().cpu() for (n, _), g in zip(self.named_verifier, weighted_effect)},
            .02, .02)
        bias_index = [n for n, _ in self.named_verifier].index('obs_encoder.verifier.score.2.bias')
        bias = float(total_gradient[bias_index].abs().max()) if total_gradient[bias_index] is not None else 0.
        self.backward_checks = dict(coefficient=coefficient, unscaled=True, clipped=False,
            precision='BF16 forward, FP32 effect BCE, no GradScaler',
            logit_gradient_l1=float(derivative.float().abs().sum()),
            analytic_max_abs_error=float((derivative.float() - analytic).abs().max()),
            logit_bound_pass=float(derivative.float().abs().sum()) <= coefficient + 1e-5,
            final_bias_gradient=bias, bf16_bias_bound_tolerance=.002,
            final_bias_bound_pass=bias <= coefficient + .002,
            actual_logit_gradient=statistics(derivative), routes=routes,
            joint_vs_weighted_match_verifier_gradient=compare)
        self.actual_derivative = derivative.detach().cpu()
        loss.backward(**kwargs)

    def export(self, report):
        effect = self.effects[0]
        targets, z = effect['targets'], effect['logits']
        valid = effect['valid']
        if 'effect_target' in targets:
            w, y = targets['effect_weight'], targets['effect_target']
            active = valid & (w > 0)
            weight = w[active].float()
            per = torch.nn.functional.binary_cross_entropy_with_logits(z[active].float(), y[active].float(), reduction='none')
            entropy = -(y[active].float() * y[active].float().clamp_min(1e-8).log()
                        + (1-y[active].float()) * (1-y[active].float()).clamp_min(1e-8).log())
            self.backward_checks['supported_bce'] = float(((per * weight).sum() / weight.sum().clamp_min(1e-8)).detach())
            self.backward_checks['constant_half_bce'] = float(np.log(2)) if bool(active.any()) else None
            self.backward_checks['target_entropy_bce'] = float((entropy * weight).sum() / weight.sum().clamp_min(1e-8))
            self.backward_checks['active_entries'] = int(active.sum())
            self.backward_checks['weight_sum'] = float(weight.sum())
        else:
            self.backward_checks.update(supported_bce=None, constant_half_bce=None,
                target_entropy_bce=None, active_entries=0, weight_sum=0.,
                effect_supervision_status='legitimately_absent_no_targets_synthesized')
        arrays = {name:value.detach().float().cpu().numpy() for name, value in targets.items() if isinstance(value, torch.Tensor)}
        arrays.update(logits=z.detach().float().cpu().numpy(), valid=valid.detach().cpu().numpy(),
                      logit_gradient=self.actual_derivative.numpy())
        if self.native_reference is not None:
            step, encoding, current_tokens, query_supported = effect['auxiliary']
            rows = self.reference_mask.any(-1).nonzero(as_tuple=True)[0]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                raw_progress = self.policy.obs_encoder.encode_current_progress(
                    self.native_reference[rows], valid_mask=self.reference_mask[rows])
                current_progress = self.policy.obs_encoder.encode_current_progress(current_tokens, native_horizon=True)
                alternative = weak_progress_targets(current_progress[rows], encoding.diagnostics['progress_embeddings'][0],
                    encoding.diagnostics['state_chunk_support'][0], reference_progress=raw_progress,
                    reference_valid=torch.ones(len(rows), dtype=torch.bool, device=rows.device),
                    temperature=self.policy.progress_alignment_config.target_temperature,
                    state_support_weight=encoding.diagnostics['state_expected_evidence_count'],
                    transition_support_weight=encoding.diagnostics['transition_expected_evidence_count'])
            alternative['effect_weight'] = alternative['effect_weight'] * query_supported[rows, None].to(alternative['effect_weight'].dtype)
            self.contract['counterfactual_scope'] = 'Native reference view only; no change to targets used for loss/backward'
            for key in ('reference_state_posterior', 'effect_target', 'effect_weight'):
                arrays['counterfactual_native_' + key] = alternative[key].detach().float().cpu().numpy()
                self.contract[key + '_difference'] = statistics(alternative[key] - targets[key][rows])
            arrays['counterfactual_reference_rows'] = rows.cpu().numpy()
        np.savez_compressed(self.output/'actual_effect_tensors.npz', **arrays)
        actual_call = next(call for call in self.verifier_calls if call['logits_id'] == id(z))
        torch.save(dict(inputs=actual_call['saved_inputs'], hidden=actual_call['hidden'],
                        valid=actual_call['valid'], logits=actual_call['saved_logits'],
                        logit_gradient=self.actual_derivative), self.output/'actual_verifier_inputs.pt')
        hidden = actual_call['hidden']
        selected_derivative = self.actual_derivative[actual_call['valid']].float()
        coordinate = float((hidden[:, 89] * selected_derivative).sum()) if hidden is not None else None
        replay = (self.replay_verifier(actual_call) if hidden is not None else
                  dict(status='not_applicable_no_valid_verifier_outputs', valid_entries=0))
        calls = []
        for call in self.verifier_calls:
            calls.append({k:v for k,v in call.items() if k not in ('hidden','logits_id','saved_inputs','valid','saved_logits')})
            calls[-1]['used_by_actual_effect_loss'] = call['logits_id'] == id(z)
        named = list(self.policy.named_parameters())
        return dict(status='zero_optimizer_updates_completed', reference_contract=self.contract,
            analytic_and_route_checks=self.backward_checks, verifier_calls=calls,
            evidence_trace=self.evidence_trace, same_input_precision_replay=replay,
            final_weight_89_analytic_gradient=coordinate,
            hidden_channel_89=statistics(hidden[:,89]) if hidden is not None else None,
            coordinate_estimate_scope='FP32 dot of captured BF16 hidden and FP32 logit derivative; not bit-exact BF16 GEMM gradient',
            joint_gradient=gradient_parameters(named, [p.grad for _, p in named]),
            verifier_gradient=gradient_parameters(self.named_verifier, [p.grad for _, p in self.named_verifier]),
            training_report=report,
            provenance=dict(query_uids=list(self.raw['query_uids']),
                adapter_diagnostics=self.raw['adapter_diagnostics'],
                query_meta={k:v.detach().cpu().tolist() if isinstance(v,torch.Tensor) else v
                            for k,v in self.raw['steps'][0]['meta'].items()},
                reference_metadata={k:v.detach().cpu().tolist() if isinstance(v,torch.Tensor) else
                    [None if x is None else vars(x) for x in v] if k=='identities' else v
                    for k,v in self.raw['comparison_reference'].items() if k!='history'}))

    def replay_verifier(self, call):
        verifier = self.policy.obs_encoder.verifier
        inputs = [value.to('cuda') for value in call['saved_inputs']]
        before = rng_receipt()
        rows = {}
        for precision, enabled in (('bf16', True), ('fp32', False)):
            captured = []
            handle = verifier.score[1].register_forward_hook(lambda module, args, out:captured.append(out.detach().float()))
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=enabled):
                replay_inputs = inputs if enabled else [x.float() if x.is_floating_point() else x for x in inputs]
                output = verifier(*replay_inputs)
            handle.remove()
            rows[precision] = dict(logits=statistics(output['logits'][output['valid']]),
                                   hidden_channel_89=statistics(captured[0][:,89]))
            if precision == 'bf16':
                baseline = output['logits'].detach().clone()
                torch.testing.assert_close(baseline.cpu(), call['saved_logits'], rtol=0, atol=0)
                rows['production_bf16_replay_exact'] = True
            else:
                rows['logits_precision_difference'] = statistics(output['logits'] - baseline)
        if rng_receipt() != before:
            raise AssertionError('Verifier replay consumed random state')
        rows['same_actual_inputs_masks_parameters_and_training_mode'] = True
        rows['original_input_dtypes'] = [str(value.dtype) for value in inputs]
        rows['rng_unchanged'] = True
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','state','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--batches', type=int, choices=(1,2,3,4), default=3)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Require fresh diagnostic output')
    torch.set_num_threads(4)
    prepared = prepared_record(args.run)
    cfg = OmegaConf.load(args.run/'resolved_config.yaml')
    if sha(args.run/'resolved_config.yaml') != prepared['config_sha256']:
        raise ValueError('Original training configuration changed')
    verify_state_directory(args.state, identity=configuration_identity(cfg,6), output_dir=args.run,world_size=6)
    original_root = Path(prepared['source_root'])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(original_root/relative) != expected:
            raise ValueError('Original frozen source changed: '+relative)
    args.out.mkdir()
    torch.manual_seed(int(cfg.training.seed));np.random.seed(int(cfg.training.seed));random.seed(int(cfg.training.seed))
    policy = hydra.utils.instantiate(cfg.model)
    initial = torch.load(args.state/'pytorch_model.bin',map_location='cpu',weights_only=False)
    # Native BPP consumes its split metadata with pop(); preserve the baseline mapping.
    policy.load_state_dict(dict(initial))
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    policy.register_training_split_info(dataset.get_training_split_info())
    with (args.run/'normalizer.pkl').open('rb') as stream:policy.set_normalizer(pickle.load(stream))
    saved = torch.load(args.state/'rng_rank_0.pt',map_location='cpu',weights_only=False)
    policy.runtime_config = type(policy.runtime_config)(**saved['training_progress']['workspace_metadata']['runtime_settings'])
    counters = saved['training_progress']['counters']
    adapter, loader_cfg = JointTrainPolicyWorkspace.make_train_batch_dataset(
        SimpleNamespace(cfg=cfg,_adapter=lambda ds:JointTrainPolicyWorkspace._adapter(SimpleNamespace(cfg=cfg),ds)),
        cfg,dataset,OmegaConf.to_container(cfg.dataloader,resolve=True),None)
    restore_diagnostic_rng(saved)
    loader = iter(DataLoader(adapter.source,**loader_cfg))
    policy.cuda().train()
    cases = []
    visual = dict(global_seed=int(cfg.training.seed),optimizer_step=counters['global_step'],
                  deduplicate=cfg.joint_training.visual_protocol.deduplicate,
                  checkpoint_frames=cfg.joint_training.visual_protocol.checkpoint_frames)
    for index in range(args.batches):
        raw = send_to_device(next(loader),'cuda')
        if len(raw['query_uids']) != 100:raise ValueError('Require full real TRAIN batch100')
        output = args.out/f'batch_{index:02d}';output.mkdir()
        start_rng = dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),
                         torch_cuda=[torch.cuda.get_rng_state()])
        recorder = Recorder(policy,raw,output)
        policy.zero_grad(set_to_none=True)
        with ExitStack() as stack:
            recorder.install(stack)
            result = backward_joint_logical_batch(policy,policy,raw,microbatch_size=100,
                autocast=lambda:torch.autocast('cuda',dtype=torch.bfloat16),
                backward=recorder.backward,visual_protocol=visual)
        production_end_rng = rng_receipt()
        report = recorder.export(result)
        production_verifier = {n:p.grad.detach().cpu().clone() if p.grad is not None else None
                               for n,p in recorder.named_verifier}
        # Direct independent full-graph reference at the same parameters/input/RNG.
        restore_diagnostic_rng(start_rng)
        policy.zero_grad(set_to_none=True)
        reference = direct_joint(policy,raw,visual,temporal_visual.StepVisualBatch)
        reference_verifier = {n:p.grad.detach().cpu().clone() if p.grad is not None else None
                              for n,p in recorder.named_verifier}
        report['production_vs_direct_verifier_gradients'] = check_arrays(production_verifier,reference_verifier,.02,.02)
        report['direct_reference_loss'] = reference['loss']
        report['production_vs_direct_rng_identical'] = rng_receipt() == production_end_rng
        if not report['production_vs_direct_rng_identical']:
            raise AssertionError('Diagnostic hooks changed random-state consumption')
        save_json(output/'diagnosis.json',json_ready(report))
        cases.append(dict(batch=index,reference_contract=report['reference_contract'],
                          checks=report['analytic_and_route_checks'],
                          verifier_gradient=report['verifier_gradient'],joint_gradient=report['joint_gradient'],
                          production_vs_direct_verifier_gradients=report['production_vs_direct_verifier_gradients']))
        print('DIAGNOSIS_BATCH',index,json.dumps(dict(effect_bce=report['analytic_and_route_checks']['supported_bce'],
            verifier_maximum=report['verifier_gradient']['maximum_coordinate'],joint_norm=report['joint_gradient']['l2'])),flush=True)
        del raw, recorder, production_verifier, reference_verifier, report, result, reference
        policy.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    unchanged = state_equal(policy.state_dict(), initial)
    if not unchanged:raise AssertionError('Zero-update diagnostic changed model state')
    summary=dict(status='real_epoch1_zero_update_diagnostic_completed',optimizer_updates=0,raw_model_unchanged=unchanged,
        restored_counters=counters,batches=cases,executed_package=joint_execution_source_receipt(),
        diagnostic_sha256=sha(Path(__file__)),original_source_root=prepared['source_root'],
        scope='New local-rank diagnostic at epoch-one raw weights. PERF15 execution-only equivalence already verified; original W reference semantics unchanged. Not historical spike replay, DDP attribution or physical effect accuracy.')
    save_json(args.out/'summary.json',json_ready(summary))
    dataset.replay_buffer.close()


if __name__=='__main__':
    main()
