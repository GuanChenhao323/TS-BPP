"""Focused six-rank wall phases; fences make this a diagnostic, not throughput."""
import hashlib
from pathlib import Path
import time

import torch

import benchmark_perf08_full_lifecycle as benchmark
from tsbpp import logical_batch_gradients


class PhaseWorkspace(benchmark.BoundedJointWorkspace):
    def on_training_ready(self, *, accelerator, dataset, ema_model, checkpoint_managers):
        super().on_training_ready(accelerator=accelerator, dataset=dataset,
                                 ema_model=ema_model, checkpoint_managers=checkpoint_managers)
        self.phase_rows = []
        self.phase_previous = time.perf_counter()
        original = logical_batch_gradients._synchronize_logical_gradients

        def timed_sync(model, policy):
            self.phase_mean_calls += 1
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.current_phase['forward_backward_before_gradient_mean'] = start - self.phase_start
            original(model, policy)
            torch.cuda.synchronize()
            self.phase_synced = time.perf_counter()
            self.current_phase['gradient_mean_packing_nccl_and_rank_wait'] = self.phase_synced - start

        logical_batch_gradients._synchronize_logical_gradients = timed_sync
        if accelerator.is_main_process:
            path = Path(__file__).resolve()
            benchmark.save_json(Path(self.output_dir) / 'phase_protocol.json', dict(
                source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='diagnostic wall phases with explicit CUDA fences',
                reduction='unchanged manual32MB mean, including rank wait and packing',
                batch_ready='includes previous callback tail, logging, loader wait, pinning and H2D',
                no_model_target_or_sampling_changes=True,
                pure_kernel_busy_time=False, normal_throughput_comparison=False))

    def backward_training_batch(self, accelerator, batch):
        torch.cuda.synchronize()
        self.phase_start = time.perf_counter()
        self.phase_mean_calls = 0
        self.current_phase = dict(
            callback_tail_loader_wait_pin_and_h2d=self.phase_start - self.phase_previous)
        result = super().backward_training_batch(accelerator, batch)
        assert self.phase_mean_calls == 1
        torch.cuda.synchronize()
        self.phase_backward_end = time.perf_counter()
        self.current_phase['post_mean_gradient_diagnostics'] = self.phase_backward_end - self.phase_synced
        return result

    def on_optimizer_update(self, *, accelerator, batch, metrics):
        torch.cuda.synchronize()
        end = time.perf_counter()
        self.current_phase['clip_optimizer_scheduler_ema_and_native_metrics'] = end - self.phase_backward_end
        self.phase_rows.append(dict(update=self.num_grad_steps, rank=accelerator.process_index,
            gradient_mean_calls=self.phase_mean_calls,
            warmup=self.num_grad_steps <= self.benchmark_warmup,
            seconds=end - self.phase_previous, phases=self.current_phase))
        benchmark.save_json(Path(self.output_dir) / f'phases.rank{accelerator.process_index}.json',
                            dict(rows=self.phase_rows))
        super().on_optimizer_update(accelerator=accelerator, batch=batch, metrics=metrics)
        self.phase_previous = time.perf_counter()


if __name__ == '__main__':
    benchmark.BoundedJointWorkspace = PhaseWorkspace
    benchmark.main()
