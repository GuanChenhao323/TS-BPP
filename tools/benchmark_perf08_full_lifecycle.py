"""Bounded NCCL timing using the complete native TS training lifecycle."""
import argparse
import json
import math
import os
import shutil
import statistics
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from train_ts_crpa_fullscale import prepared_record, save_json, sha
from tsbpp.joint_workspace import ResumableJointTrainPolicyWorkspace, joint_execution_source_receipt

class BenchmarkComplete(Exception):
    """The explicitly bounded engineering update budget has completed."""

class BoundedJointWorkspace(ResumableJointTrainPolicyWorkspace):
    def backward_training_batch(self, accelerator, batch):
        self.benchmark_backward_started=time.perf_counter()
        result=super().backward_training_batch(accelerator,batch)
        self.benchmark_backward_ended=time.perf_counter()
        return result

    def on_training_ready(self,*,accelerator,dataset,ema_model,checkpoint_managers):
        super().on_training_ready(accelerator=accelerator,dataset=dataset,
            ema_model=ema_model,checkpoint_managers=checkpoint_managers)
        if torch.distributed.get_backend()!="nccl" or accelerator.device.index!=int(os.environ["LOCAL_RANK"]):
            raise AssertionError("Require NCCL and one local CUDA device per rank")
        self.benchmark_accelerator=accelerator
        self.benchmark_ema=ema_model
        self.benchmark_rows=[]
        self.benchmark_alignments=0
        def count_alignment(module,inputs,output):
            self.benchmark_alignments+=1
        accelerator.unwrap_model(self.model).progress_aligner.register_forward_hook(count_alignment)
        accelerator.wait_for_everyone()
        torch.cuda.synchronize()
        self.benchmark_previous=time.perf_counter()

    def on_optimizer_update(self,*,accelerator,batch,metrics):
        report=self._last_joint_batch
        if report["query_rows"]!=100 or report["query_forward_calls"]!=1:
            raise AssertionError("Require complete local batch100 and one query forward")
        if report["dynamic_gradient_calls"]!=0 or report["gradient_injection_backward_calls"]!=0:
            raise AssertionError("Require approved single-microbatch fast path")
        if self.benchmark_alignments!=3:
            raise AssertionError("Expected exactly three actual triplet alignments")
        if self.benchmark_ema.optimization_step!=self.num_grad_steps:
            raise AssertionError("EMA and real update counts disagree")
        super().on_optimizer_update(accelerator=accelerator,batch=batch,metrics=metrics)
        torch.cuda.synchronize()
        end=time.perf_counter()
        row=dict(update=self.num_grad_steps,seconds=end-self.benchmark_previous,
            rank=accelerator.process_index,warmup=self.num_grad_steps<=self.benchmark_warmup,
            batch_ready_host_interval=self.benchmark_backward_started-self.benchmark_previous,
            logical_backward_host_interval=self.benchmark_backward_ended-self.benchmark_backward_started,
            post_backward_host_interval=end-self.benchmark_backward_ended,
            loss=float(metrics["train_loss"]),gradient_norm=float(metrics["grad_norm"]),
            query_rows=report["query_rows"],backend=torch.distributed.get_backend(),
            alignment_calls=self.benchmark_alignments,
            query_forward_calls=report["query_forward_calls"],
            dynamic_gradient_calls=report["dynamic_gradient_calls"],
            gradient_injection_backward_calls=report["gradient_injection_backward_calls"],
            ema_updates=self.benchmark_ema.optimization_step,
            memory_allocated=torch.cuda.memory_allocated(),
            peak_memory_allocated=torch.cuda.max_memory_allocated(),
            prompt_uid=batch["prompt_uid"],paired_prompt_uid=batch.get("paired_prompt_uid"),
            third_prompt_uid=batch.get("third_prompt_uid"),
            prompt_chunks={prefix or "primary":batch[prefix+"prompt"]["chunk_valid"].numel()
                for prefix in ("","paired_","third_")},
            effect_denominator=report["denominators"]["match"],
            locator_denominator=report["denominators"]["locator"])
        self.benchmark_rows.append(row)
        path=Path(self.output_dir)/("benchmark.rank"+str(accelerator.process_index)+".json")
        save_json(path,dict(status="measuring",rows=self.benchmark_rows))
        print("BENCHMARK",json.dumps(row),flush=True)
        self.benchmark_alignments=0
        self.benchmark_previous=time.perf_counter()
        if self.num_grad_steps>=self.benchmark_updates:
            save_json(path,dict(status="completed_bounded_updates",rows=self.benchmark_rows,
                optimizer_step_counts=sorted({int(value["step"]) for value in self.optimizer.state.values() if "step" in value})))
            raise BenchmarkComplete()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-training-dir",dest="run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--updates",type=int,default=40)
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--checkpoint-frames",type=int)
    parser.add_argument("--expected-world-size",type=int,choices=(2,6),default=6)
    args=parser.parse_args()
    if args.warmup<1 or args.updates<=args.warmup:
        raise ValueError("Require a positive warmup and at least one measured update")
    if args.checkpoint_frames is not None and args.checkpoint_frames < 1:
        raise ValueError("Visual execution chunks must be positive")
    original=prepared_record(args.run)
    torch.set_num_threads(4)
    rank=int(os.environ["RANK"])
    world=int(os.environ["WORLD_SIZE"])
    if world!=args.expected_world_size:
        raise ValueError("Actual NCCL world size differs from the explicit benchmark budget")
    cfg=OmegaConf.load(args.run/"resolved_config.yaml")
    if sha(args.run/"resolved_config.yaml")!=original["config_sha256"]:
        raise ValueError("Original full training config changed")
    cfg.training_state.protocol.executed_ts_package=joint_execution_source_receipt()
    original_visual_chunk=int(cfg.joint_training.visual_protocol.checkpoint_frames)
    if args.checkpoint_frames is not None:
        cfg.joint_training.visual_protocol.checkpoint_frames=args.checkpoint_frames
    root=Path(__file__).resolve().parents[1]
    for relative in cfg.training_state.protocol.implementation_files:
        cfg.training_state.protocol.implementation_files[relative]=sha(root/relative)
    cfg.logging.name=f"ts_bpp_W_CRPA_{world}gpu_benchmark{args.updates}_20261006"
    cfg.training_state.from_state=None
    if rank==0:
        args.out.mkdir(parents=True,exist_ok=False)
        OmegaConf.save(cfg,args.out/"resolved_config.yaml")
        shutil.copy2(args.run/"normalizer.pkl",args.out/"original_normalizer.pkl")
        save_json(args.out/"benchmark_protocol.json",dict(
            original_config_sha256=original["config_sha256"],source_root=str(root),
            executed_ts_package=joint_execution_source_receipt(),world_size=world,
            per_rank_batch=100,global_batch=100*world,epochs=7,
            updates=args.updates,warmup=args.warmup,measured=args.updates-args.warmup,
            production_scheduler=True,production_optimizer=True,production_ema=True,
            original_visual_checkpoint_frames=original_visual_chunk,
            executed_visual_checkpoint_frames=int(cfg.joint_training.visual_protocol.checkpoint_frames),
            checkpoint_policy="engineering_only_no_final_epoch_checkpoint",
            heavy_profiler=False,training_long_run=False,step_time_target=[2.,3.5]))
    else:
        deadline=time.perf_counter()+120.
        while not (args.out/"benchmark_protocol.json").is_file():
            if time.perf_counter()>deadline:
                raise TimeoutError("Rank zero did not publish fresh benchmark protocol")
            time.sleep(.1)
    workspace=BoundedJointWorkspace(cfg,output_dir=str(args.out))
    workspace.benchmark_updates=args.updates
    workspace.benchmark_warmup=args.warmup
    try:
        workspace.run()
    except BenchmarkComplete:
        workspace.benchmark_accelerator.wait_for_everyone()
        if rank==0:
            ranks=[json.loads((args.out/("benchmark.rank"+str(i)+".json")).read_text())
                   for i in range(world)]
            maximums=[max(r["rows"][i]["seconds"] for r in ranks) for i in range(args.updates)]
            measured=maximums[args.warmup:]
            ordered=sorted(measured)
            p90=ordered[math.ceil(.9*len(ordered))-1]
            summary=dict(status="nccl_bounded_updates_completed",world_size=world,updates=args.updates,
                warmup_updates=args.warmup,measured_updates=len(measured),per_rank_batch=100,global_batch=100*world,
                max_rank_update_seconds=maximums,p50=statistics.median(measured),
                p90=p90,mean=statistics.mean(measured),
                maximum=max(measured),minimum=min(measured),
                target_maximum_accepted=3.5,
                p90_within_user_budget=p90<=3.5,
                peak_allocated_by_rank=[max(row["peak_memory_allocated"] for row in r["rows"]) for r in ranks],
                ema_updates_by_rank=[r["rows"][-1]["ema_updates"] for r in ranks],
                optimizer_step_counts_by_rank=[r["optimizer_step_counts"] for r in ranks],
                formal_training_started=False,completed_epochs=0)
            save_json(args.out/"benchmark_summary.json",summary)
            print("NCCL_BENCHMARK_SUMMARY",json.dumps(summary),flush=True)
        workspace.benchmark_accelerator.end_training()

if __name__=="__main__":
    main()
