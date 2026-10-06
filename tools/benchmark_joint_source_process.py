"""Six-rank diagnostic: one spawned CPU source worker per rank and epoch."""
import hashlib
from pathlib import Path

import benchmark_perf08_full_lifecycle as benchmark
from joint_source_process_probe import ProcessMaterializationDataset
from tsbpp import joint_workspace


class ProcessWorkspace(benchmark.BoundedJointWorkspace):
    def on_training_ready(self, *, accelerator, dataset, ema_model, checkpoint_managers):
        super().on_training_ready(accelerator=accelerator, dataset=dataset,
            ema_model=ema_model, checkpoint_managers=checkpoint_managers)
        if accelerator.is_main_process:
            root = Path(__file__).parent
            benchmark.save_json(Path(self.output_dir) / 'process_loader_protocol.json', dict(
                diagnostic_only=True, production_source_changed=False,
                source_factory='joint_source_process_probe.ProcessMaterializationDataset',
                child_scope='CPU-only fixed-plan materialization; source sent once per epoch',
                main_scope='unchanged planning RNG, Accelerate lookahead, pinning and H2D',
                tool_sha256={name:hashlib.sha256((root / name).read_bytes()).hexdigest()
                    for name in ('benchmark_joint_source_process.py', 'joint_source_process_probe.py')},
                sampling_objectives_model_and_optimizer_unchanged=True))


if __name__ == '__main__':
    joint_workspace.JointMaterializationDataset = ProcessMaterializationDataset
    benchmark.BoundedJointWorkspace = ProcessWorkspace
    benchmark.main()
