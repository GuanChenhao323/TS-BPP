"""One post-warmup rank-zero trace in the actual native NCCL training lifecycle."""
import hashlib
from pathlib import Path

import torch

import benchmark_perf08_full_lifecycle as benchmark


class TraceWorkspace(benchmark.BoundedJointWorkspace):
    def backward_training_batch(self, accelerator, batch):
        if accelerator.is_main_process and self.num_grad_steps == 60:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=False, profile_memory=False,
                                        with_stack=False) as profiler:
                result = super().backward_training_batch(accelerator, batch)
                torch.cuda.synchronize()
            root = Path(self.output_dir)
            profiler.export_chrome_trace(str(root / 'rank0.update61.trace.json'))
            rows = [dict(name=event.key, calls=event.count,
                         self_cpu_us=event.self_cpu_time_total,
                         cpu_total_us=event.cpu_time_total,
                         self_device_us=event.self_device_time_total,
                         device_total_us=event.device_time_total)
                    for event in profiler.key_averages()]
            benchmark.save_json(root / 'rank0.update61.operators.json', dict(
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='rank-zero backward_training_batch at update61; other ranks unprofiled',
                world_size=accelerator.num_processes,
                caveat='profiler overhead and trace export affect intervals; not normal throughput',
                rows=rows))
            return result
        return super().backward_training_batch(accelerator, batch)


if __name__ == '__main__':
    benchmark.BoundedJointWorkspace = TraceWorkspace
    benchmark.main()
