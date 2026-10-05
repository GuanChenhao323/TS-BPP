"""Compare full native BPP GPU training to a process restart at epoch boundary.

Fixed engineering selection only. Uses a complete native model and original
batch/optimizer/EMA loop; produces no benchmark or TS-BPP performance claim.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from check_native_policy import idle_gpu
from train_bpp_shared import compose_config, read_selection, sha256


def training_source_hashes(bpp_root):
    project = Path(__file__).resolve().parents[1]
    files = [*bpp_root.joinpath('behavior_prompting/train_network/model').rglob('*.py'),
             *bpp_root.joinpath('behavior_prompting/train_network/dataset').glob('*.py'),
             *bpp_root.joinpath('behavior_prompting/train_network/common').glob('*.py'),
             *project.joinpath('implementation/tsbpp').glob('*.py'),
             Path(__file__).resolve(), project / 'tools/train_bpp_shared.py']
    return {str(path): sha256(path) for path in sorted(files)}


def state_digest(value):
    import torch
    digest = hashlib.sha256()

    def visit(obj):
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().contiguous().cpu()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(obj, dict):
            for key in sorted(obj, key=lambda x: (str(type(x)), str(x))):
                digest.update(repr(key).encode())
                visit(obj[key])
        elif isinstance(obj, (list, tuple)):
            digest.update(str(type(obj)).encode())
            for item in obj:
                visit(item)
        else:
            digest.update(repr(obj).encode())
    visit(value)
    return digest.hexdigest()


def run_phase(args):
    selection, receipts = read_selection(args.selection)
    gpu = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled')
    out = args.out / ('full' if args.phase == 'full' else 'split')
    if args.phase != 'resumed':
        out.mkdir(exist_ok=False)
    elif not (out / 'training_state/epoch_000001/complete.json').is_file():
        raise ValueError('Require the preceding complete interrupted-phase checkpoint')
    if (out / f'{args.phase}.json').exists():
        raise FileExistsError('Never overwrite an experiment phase report')
    import dill
    import torch
    import yaml
    from omegaconf import OmegaConf, open_dict
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    private = out / 'libero_config'
    if not private.exists():
        private.mkdir()
        root = args.bpp_root / 'deps/LIBERO/libero/libero'
        native = args.bpp_root / 'behavior_prompting/train_network/env/libero'
        (private / 'config.yaml').write_text(yaml.safe_dump(dict(
            benchmark_root=str(root), assets=str(root / 'assets'), bddl_files=str(native / 'bddl_files'),
            init_states=str(native / 'init_files'), datasets=str(args.out.parent.parent / 'data/canonical'))))
    os.environ['LIBERO_CONFIG_PATH'] = str(private)
    from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace
    cfg = compose_config(args.bpp_root, selection, out, steps=2, batch_size=8, seed=23)
    with open_dict(cfg):
        cfg._target_ = 'tsbpp.resumable_workspace.ResumableCrossEpisodeTrainPolicyWorkspace'
        cfg.training.num_epochs = 2
        cfg.training.lr_scheduler = 'cosine'
        cfg.training_state = dict(from_state=str(out / 'training_state/epoch_000001') if args.phase == 'resumed' else None,
                                  stop_after_epoch=1 if args.phase == 'interrupted' else None,
                                  save_every=0, save_final=False,
                                  protocol=dict(selection_sha256=sha256(args.selection), manifests=receipts,
                                                time_sidecar_sha256=selection['causal_sidecar_sha256'],
                                                source_files=training_source_hashes(args.bpp_root),
                                                deterministic_algorithms=True, cudnn_benchmark=False))
    OmegaConf.save(cfg, out / f'{args.phase}.config.yaml')
    workspace = ResumableCrossEpisodeTrainPolicyWorkspace(cfg, output_dir=str(out))
    losses = []

    def observe(module, inputs, result):
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite native loss')
        item = dict(training=module.training, loss=float(result.detach()), epoch=workspace.epoch,
                    learning_rates=[group['lr'] for group in workspace.optimizer.param_groups])
        losses.append(item)
        with (out / f'{args.phase}.losses.jsonl').open('a') as stream:
            stream.write(json.dumps(item) + '\n')

    hook = workspace.model.register_forward_hook(observe)
    report = dict(status='running', phase=args.phase, command=sys.argv, gpu_before_import=gpu,
                  selection_sha256=sha256(args.selection), manifest_receipts=receipts,
                  python=sys.executable, torch=torch.__version__, config_sha256=sha256(out / f'{args.phase}.config.yaml'),
                  tool_sha256=sha256(__file__), source_root=str(args.bpp_root))
    report_path = out / f'{args.phase}.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    started = time.monotonic()
    try:
        report['gpu_before_training'] = idle_gpu(args.gpu, allow_self=True)
        torch.cuda.reset_peak_memory_stats()
        workspace.run()
        hook.remove()
        torch.cuda.synchronize()
        report.update(status='complete', seconds=time.monotonic() - started, losses=losses,
                      epoch=workspace.epoch, global_step=workspace.global_step, num_grad_steps=workspace.num_grad_steps,
                      raw_model_sha256=state_digest(workspace.model.state_dict()),
                      optimizer_sha256=state_digest(workspace.optimizer.state_dict()),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        checkpoint = out / 'checkpoints/latest.ckpt'
        if checkpoint.exists():
            payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
            report['native_ema_model_sha256'] = state_digest(payload['state_dicts']['model'])
            report['native_checkpoint_sha256'] = sha256(checkpoint)
            report['native_checkpoint_bytes'] = checkpoint.stat().st_size
            report['native_checkpoint'] = str(checkpoint)
            if set(payload['state_dicts']) != {'model'}:
                raise ValueError('Unexpected duplicate optimizer in inference checkpoint')
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        hook.remove()
        report_path.write_text(json.dumps(report, indent=2) + '\n')


def run_comparison(args):
    args.out.mkdir(parents=True, exist_ok=False)
    project = args.out.parent.parent
    sizes = {part.name: sum(p.stat().st_size for p in part.rglob('*') if p.is_file()) if part.is_dir()
             else part.stat().st_size for part in project.iterdir()}
    category = sum(size for name, size in sizes.items() if name not in ('data', 'staging', 'tmp'))
    if category + 13_000_000_000 > 30_000_000_000 or sum(sizes.values()) + 13_000_000_000 > 200_000_000_000:
        raise ValueError('Need 13 GB free within checkpoint/project budget before the full-model comparison')
    record = dict(status='running', created_utc=datetime.now(timezone.utc).isoformat(), budget_before=sizes,
                  reserved_bytes=13_000_000_000, phases=[])
    result_path = args.out / 'comparison.json'
    result_path.write_text(json.dumps(record, indent=2) + '\n')
    try:
        for phase in ('full', 'interrupted', 'resumed'):
            gpu = idle_gpu(args.gpu)
            command = [sys.executable, str(Path(__file__).resolve()), '--phase', phase,
                       '--selection', str(args.selection), '--bpp-root', str(args.bpp_root),
                       '--out', str(args.out), '--gpu', str(args.gpu)]
            with (args.out / f'{phase}.stdout.log').open('xb') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                entry = dict(phase=phase, command=command, pid=process.pid, gpu=gpu)
                record['phases'].append(entry)
                result_path.write_text(json.dumps(record, indent=2) + '\n')
                entry['exit_code'] = process.wait()
            if entry['exit_code']:
                raise RuntimeError(f'{phase} phase failed; all logs/state retained')
            if phase == 'full':
                # Disposable comparison copy created by this very run. Keep its
                # exact tensor/checkpoint receipts; the resumed EMA is retained.
                report = json.loads((args.out / 'full/full.json').read_text())
                checkpoint = args.out / 'full/checkpoints/latest.ckpt'
                if report['status'] != 'complete' or sha256(checkpoint) != report['native_checkpoint_sha256']:
                    raise ValueError('Cannot clean unverified temporary comparison checkpoint')
                checkpoint.unlink()
                record['temporary_full_checkpoint_removed_after_digest'] = report['native_checkpoint_sha256']
        full = json.loads((args.out / 'full/full.json').read_text())
        before = json.loads((args.out / 'split/interrupted.json').read_text())
        after = json.loads((args.out / 'split/resumed.json').read_text())
        comparisons = {key: full[key] == after[key] for key in
                       ('raw_model_sha256', 'optimizer_sha256', 'native_ema_model_sha256',
                        'epoch', 'global_step', 'num_grad_steps')}
        comparisons['losses_and_learning_rates'] = full['losses'] == before['losses'] + after['losses']
        if not all(comparisons.values()):
            record['comparisons'] = comparisons
            raise RuntimeError('Continuous and restarted native GPU training differ')
        record.update(status='success', comparisons=comparisons, finished_utc=datetime.now(timezone.utc).isoformat(),
                      interpretation='Full native BPP GPU engineering restart check, not formal task performance')
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result_path.write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('all', 'full', 'interrupted', 'resumed'), default='all')
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    if args.phase == 'all':
        run_comparison(args)
    else:
        run_phase(args)


if __name__ == '__main__':
    main()
