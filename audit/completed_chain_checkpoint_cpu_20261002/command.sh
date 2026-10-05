set -eu
ulimit -c 0
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic /data/guanchenhao/envs/bpp-cu128/bin/python -B -u - <<'CHECKPOINT_CPU_AUDIT'
from pathlib import Path
from datetime import datetime, timezone
import copy, gc, hashlib, importlib.metadata, inspect, json, os, resource, sys, time
import yaml
from evaluate_formal_bpp import choose_validation_checkpoint, bound_evaluation_plan, state_hash
from inspect_formal_training import inspect_one, state_identity

OUT = Path('/data/guanchenhao/ts_bpp/audit/completed_chain_checkpoint_cpu_20261002')
RUN = Path('/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001')
GUARD = Path('/data/guanchenhao/ts_bpp/audit/completed_chain_checkpoint_cpu_20261002/completion_guard.json')
GUARD_SHA = '176ccb74819e2ecaefeb60af4a5dc15461f2bffe9f897aad64f2563393b707b4'
if not OUT.is_dir() or (OUT / 'result.json').exists() or (OUT / 'tensor_comparison.json').exists():
    raise ValueError('Require a prepared fresh audit directory without existing outputs')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()

def stat(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)

def phase(name):
    print(json.dumps(dict(phase=name, utc=now(), pid=os.getpid())), flush=True)

def tensor_only(values):
    result = {}
    for key, value in values.items():
        if key == '_extra_training_split_info':
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError('Unknown non-tensor policy state member: ' + key)
        result[key] = value
    return result

def tensor_comparison(actual, expected):
    extra = '_extra_training_split_info'
    if (extra in actual) != (extra in expected) or actual.get(extra) != expected.get(extra):
        raise ValueError('Saved training split metadata differs after native restore')
    actual, expected = tensor_only(actual), tensor_only(expected)
    if set(actual) != set(expected):
        raise ValueError('State tensor key sets differ')
    rows = []
    for key in actual:
        a, b = actual[key], expected[key]
        equal = a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
        rows.append(dict(name=key, shape=list(a.shape), dtype=str(a.dtype),
                         elements=a.numel(), exactly_equal=equal))
    return rows

def strict_restore(model, values):
    # BasePolicy consumes its known non-tensor training-split key in place.
    # Preserve the checkpoint dictionary while still using the native loader.
    original_keys = list(values)
    result = model.load_state_dict(copy.copy(values), strict=True)
    if list(values) != original_keys:
        raise ValueError('Checkpoint input dictionary was unexpectedly mutated')
    rows = tensor_comparison(model.state_dict(), values)
    if result.missing_keys or result.unexpected_keys or not all(r['exactly_equal'] for r in rows):
        raise ValueError('Strict restore did not reproduce every saved tensor')
    return dict(missing_keys=result.missing_keys, unexpected_keys=result.unexpected_keys,
                tensors=len(rows), all_tensors_exact=True,
                training_split_metadata_exact=True,
                training_split_metadata_sha256=hashlib.sha256(json.dumps(values.get('_extra_training_split_info'), sort_keys=True).encode()).hexdigest(),
                training_split_metadata_entries=len(values.get('_extra_training_split_info') or {}))

start = time.monotonic()
record = dict(status='started', started_utc=now(), pid=os.getpid(), command_source='recorded command.sh',
    environment={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
        'OPENBLAS_NUM_THREADS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HOME', 'TORCH_HOME',
        'XDG_CACHE_HOME', 'LIBERO_CONFIG_PATH', 'PYTHONPATH')},
    adapted_from='completed_combination_checkpoint_cpu_20261001/attempt2/command.sh; only suite, 7-epoch constants, output and pinned completion guard changed; original native restore semantics retained.',
    no_fitting=True, no_rollout=True, test_arrays_read=False, gpu_used=False, optimizer_payload_read=False)
inputs = {}
try:
    phase('guard_and_frozen_identity')
    if sha(GUARD) != GUARD_SHA:
        raise ValueError('Pinned completion guard changed')
    guard = json.loads(GUARD.read_text())['formal_runs'][RUN.name]
    if not guard['completion_validated']:
        raise ValueError('Guard did not fully validate completion')
    prep = json.loads((RUN / 'preparation.json').read_text())
    completed = inspect_one(RUN, prep, {RUN.name: guard})
    if not completed['completion_validated'] or not completed['verification_cache_hit']:
        raise ValueError('Terminal metadata no longer matches the fully hashed pinned guard')
    cfg_dict = yaml.safe_load((RUN / 'resolved_config.yaml').read_text())
    identity = state_identity(cfg_dict, completed['world_size'])
    parent_sha = bound_evaluation_plan(RUN, cfg_dict, 'chain')
    state = Path(completed['final_state'])
    complete = json.loads((state / 'complete.json').read_text())
    if complete['identity'] != identity or complete['next_epoch'] != 7:
        raise ValueError('Final state identity/epoch changed')
    record.update(completion_guard=dict(path=str(GUARD), sha256=GUARD_SHA),
        current_completion=completed, frozen_state_identity=identity,
        approved_parent_plan_sha256=parent_sha, complete_json_sha256=sha(state / 'complete.json'))
    import dill, hydra, numpy as np, torch
    from omegaconf import OmegaConf
    from diffusers.training_utils import EMAModel
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    record.update(python=sys.version, software={p: importlib.metadata.version(p) for p in
        ('torch', 'torchvision', 'diffusers', 'accelerate', 'timm', 'hydra-core', 'omegaconf', 'dill', 'numpy')},
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        cuda_initialized_before=torch.cuda.is_initialized())
    if torch.cuda.is_initialized():
        raise ValueError('CUDA initialized in a CPU-only audit')

    def checked_state_member(name):
        path = state / name
        expected = complete['files'][name]
        before = stat(path)
        digest = sha(path)
        if before['bytes'] != expected['bytes'] or digest != expected['sha256']:
            raise ValueError('Input state member hash changed: ' + name)
        inputs[str(path)] = dict(**before, sha256=digest)
        return path

    progress = torch.load(checked_state_member('custom_checkpoint_0.pkl'), map_location='cpu', weights_only=False)
    selected, val_loss, selected_epoch = choose_validation_checkpoint(RUN, cfg_dict, progress, 7)
    inputs[str(selected)] = dict(**stat(selected), sha256=sha(selected))
    latest = Path(completed['latest_checkpoint'])
    inputs[str(latest)] = dict(**stat(latest), sha256=sha(latest))
    if inputs[str(latest)]['sha256'] != completed['inference_sha256']:
        raise ValueError('Latest inference checkpoint no longer matches the completion guard')
    record.update(training_progress=progress, selected_checkpoint=str(selected),
        selected_checkpoint_sha256=inputs[str(selected)]['sha256'], selected_epoch_zero_based=selected_epoch,
        selected_completed_epoch=selected_epoch+1, selection_validation_loss=val_loss,
        selection_validation_loss_repr=repr(val_loss),
        selection_rule='Saved minimum raw-model validation loss epoch; that epoch EMA weights',
        latest_checkpoint=str(latest), latest_checkpoint_sha256=inputs[str(latest)]['sha256'])
    phase('strict_selected_model_and_normalizer_restore')
    payload = torch.load(selected, map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    if state_identity(OmegaConf.to_container(cfg, resolve=True), 6) != identity:
        raise ValueError('Selected checkpoint configuration differs from the frozen run')
    if dill.loads(payload['pickles']['epoch']) != selected_epoch:
        raise ValueError('Saved selected epoch differs from the validation manager')
    policy = hydra.utils.instantiate(cfg.model)
    restored = strict_restore(policy, payload['state_dicts']['model'])
    policy.eval()
    normalizer = policy.normalizer.state_dict()
    prompt_normalizer = policy.normalizer.get_prompt_normalizer().state_dict()
    if not normalizer or not prompt_normalizer:
        raise ValueError('Checkpoint normalizer or prompt normalizer is empty')
    if not all(torch.isfinite(t).all().item() for t in tensor_only(policy.state_dict()).values()):
        raise ValueError('Nonfinite selected model or normalizer tensor')
    selected_model_hash = state_hash(tensor_only(policy.state_dict()))
    record.update(selected_strict_restore=restored, selected_model_tensor_sha256=selected_model_hash,
        normalizer=dict(tensors=len(normalizer), prompt_tensors=len(prompt_normalizer),
            sha256=state_hash(normalizer), prompt_sha256=state_hash(prompt_normalizer),
            keys=list(normalizer), prompt_keys=list(prompt_normalizer), fitted=False),
        model_class=type(policy).__module__+'.'+type(policy).__name__)
    sources = [Path(inspect.getfile(type(policy))), Path(inspect.getfile(type(policy.normalizer))),
        Path(inspect.getfile(EMAModel)), Path(inspect.getfile(choose_validation_checkpoint)),
        Path(inspect.getfile(state_identity)), Path(prep['bpp_root']) / 'behavior_prompting/train_network/workspace/train_policy_workspace.py',
        Path(prep['source_root']) / 'implementation/tsbpp/epoch_resume.py',
        Path(prep['bpp_root']) / 'behavior_prompting/train_network/model/common/base_policy.py']
    record['source_files'] = {str(path): sha(path) for path in sources}
    frozen = cfg_dict['training_state']['protocol']
    if sha(sources[5]) != frozen['native_workspace_sha256']:
        raise ValueError('Native workspace differs from frozen training source')
    if sha(sources[6]) != frozen['implementation_files']['implementation/tsbpp/epoch_resume.py']:
        raise ValueError('Epoch resume differs from frozen training source')
    record['frozen_native_and_resume_source_verified'] = True
    del payload, normalizer, prompt_normalizer
    gc.collect()

    phase('restore_final_raw_state_and_original_ema_order')
    raw_state = torch.load(checked_state_member('pytorch_model.bin'), map_location='cpu', weights_only=False)
    record['raw_strict_restore'] = strict_restore(policy, raw_state)
    del raw_state
    gc.collect()
    # Native order: model with its persisted normalizer -> model.parameters()
    # -> cfg.ema -> load persisted EMA -> official copy_to(model.parameters()).
    # DDP preserves the wrapped module's parameter order; no FSDP was used.
    parameter_order = [(name, list(value.shape), str(value.dtype)) for name, value in policy.named_parameters()]
    ema = hydra.utils.instantiate(cfg.ema, parameters=policy.parameters())
    saved_ema = torch.load(checked_state_member('custom_checkpoint_1.pkl'), map_location='cpu', weights_only=False)
    if len(saved_ema['shadow_params']) != len(parameter_order):
        raise ValueError('EMA shadow parameter count differs from original model order')
    for (name, shape, dtype), shadow in zip(parameter_order, saved_ema['shadow_params']):
        if shape != list(shadow.shape) or dtype != str(shadow.dtype):
            raise ValueError('EMA shadow shape/dtype differs from parameter: '+name)
    if saved_ema['optimization_step'] != progress['counters']['num_grad_steps']:
        raise ValueError('EMA optimization step differs from the completed training counter')
    record['ema'] = dict(parameter_count=len(parameter_order),
        parameter_order_sha256=hashlib.sha256(json.dumps(parameter_order).encode()).hexdigest(),
        parameter_order=parameter_order,
        scalar_state={k: v for k, v in saved_ema.items() if k != 'shadow_params'},
        copy_method='diffusers.training_utils.EMAModel.copy_to(policy.parameters())',
        shape_dtype_order_verified=True)
    ema.load_state_dict(saved_ema)
    del saved_ema
    gc.collect()
    final_payload = torch.load(latest, map_location='cpu', pickle_module=dill)
    if state_identity(OmegaConf.to_container(final_payload['cfg'], resolve=True), 6) != identity:
        raise ValueError('Latest checkpoint configuration differs from the frozen run')
    latest_epoch = dill.loads(final_payload['pickles']['epoch'])
    if latest_epoch != 6:
        raise ValueError('Final inference checkpoint is not the seventh epoch')
    latest_state = final_payload['state_dicts']['model']
    raw_comparison = tensor_comparison(policy.state_dict(), latest_state)
    raw_different = [r['name'] for r in raw_comparison if not r['exactly_equal']]
    record.update(latest_epoch_zero_based=latest_epoch, raw_vs_latest_differing_tensors=raw_different,
                  raw_is_ema=not bool(raw_different))
    phase('copy_official_ema_and_compare_every_latest_tensor')
    ema.copy_to(policy.parameters())
    rows = tensor_comparison(policy.state_dict(), latest_state)
    with (OUT/'tensor_comparison.json').open('x') as f:
        json.dump(dict(kind='latest_vs_final_raw_model_after_official_ema_copy', tensors=rows), f, indent=2)
    if not all(r['exactly_equal'] for r in rows):
        raise ValueError('Latest checkpoint does not exactly equal reconstructed final EMA')
    reconstructed_hash = state_hash(tensor_only(policy.state_dict()))
    latest_hash = state_hash(tensor_only(latest_state))
    if reconstructed_hash != latest_hash:
        raise ValueError('Final EMA state digest differs despite per-tensor comparison')
    record.update(final_ema_comparison=dict(all_tensors_exact=True, tensor_count=len(rows),
        parameter_count=len(parameter_order), buffer_count=len(list(policy.named_buffers())),
        elements=sum(r['elements'] for r in rows), reconstructed_sha256=reconstructed_hash,
        latest_model_sha256=latest_hash, selected_latest_model_equal=selected_model_hash==latest_hash,
        report=str(OUT/'tensor_comparison.json'), report_sha256=sha(OUT/'tensor_comparison.json')),
        latest_normalizer_sha256=state_hash(policy.normalizer.state_dict()))
    if record['latest_normalizer_sha256'] != record['normalizer']['sha256']:
        raise ValueError('Selected and final normalizer differ')
    if any(stat(path) != {k: value[k] for k in ('bytes','mtime_ns')} for path,value in inputs.items()):
        raise ValueError('An input checkpoint changed during this audit')
    if sha(GUARD) != GUARD_SHA or sha(state/'complete.json') != record['complete_json_sha256']:
        raise ValueError('Pinned completion records changed during this audit')
    if torch.cuda.is_initialized():
        raise ValueError('CUDA unexpectedly initialized')
    record.update(status='passed', inputs=inputs, source_stats_unchanged=True,
                  cuda_initialized_after=False)
except BaseException as exc:
    record.update(status='failed', error=type(exc).__name__+': '+str(exc), inputs=inputs)
    raise
finally:
    record.update(finished_utc=now(), elapsed_seconds=time.monotonic()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with (OUT/'result.json').open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False)
print(json.dumps(dict(status=record['status'], selected=str(selected), val_loss=val_loss,
    latest_ema_all_tensors_exact=True, selected_latest_model_equal=record['final_ema_comparison']['selected_latest_model_equal'],
    raw_different_tensors=len(raw_different), elapsed_seconds=record['elapsed_seconds'],
    peak_rss_bytes=record['peak_rss_bytes'])), flush=True)
CHECKPOINT_CPU_AUDIT
