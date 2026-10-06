"""Real LIBERO PERF08 acceptance; no method or production schedule changes."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from train_ts_crpa_fullscale import prepared_record, save_json, sha
from tsbpp.joint_workspace import JointTrainPolicyWorkspace
from tsbpp.joint_task_batching import JointMaterializationDataset, take_single_joint_batch
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from tsbpp.temporal_visual import StepVisualBatch

def cpu_state(policy):
    return copy.deepcopy(policy.state_dict())

def check_arrays(left,right,atol,rtol):
    mismatch=0
    maximum=0.
    squared=scale=0.
    supported=0
    for name,a in left.items():
        b=right[name]
        if (a is None)!=(b is None):
            raise AssertionError("Gradient support differs: "+name)
        if a is None or not a.numel():
            continue
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            raise AssertionError("Nonfinite value: "+name)
        a,b=a.double(),b.double()
        difference=(a-b).abs()
        mismatch+=int((difference>atol+rtol*b.abs()).sum())
        maximum=max(maximum,float(difference.max()))
        squared+=float(difference.square().sum())
        scale+=float(b.square().sum())
        supported+=a.numel()
    return dict(mismatching_coordinates=mismatch,max_abs=maximum,
                relative_l2=(squared/max(scale,1e-300))**.5,coordinates=supported)

def snapshot_gradients(policy):
    return {n:None if p.grad is None else p.grad.detach().cpu().clone()
            for n,p in policy.named_parameters()}


def rng_receipt():
    return {name:hashlib.sha256(payload).hexdigest() for name,payload in (
        ("torch_cpu",torch.get_rng_state().numpy().tobytes()),
        ("torch_cuda",torch.cuda.get_rng_state().cpu().numpy().tobytes()),
        ("python",pickle.dumps(random.getstate())),
        ("numpy",pickle.dumps(np.random.get_state())))}

def direct_joint(policy,batch,visual,visual_class):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        raw,visual_report=visual_class(policy,batch,**visual).encode()
        encodings={prefix:policy.encode_training_prompt(raw[prefix+"prompt"])
                   for prefix in ("","paired_","third_")}
        typed=policy.prepare_training_batch(raw,encoding=encodings[""])
        typed["paired_training_prompt_encoding"]=encodings["paired_"]
        typed["third_training_prompt_encoding"]=encodings["third_"]
        captured=[]
        with policy.capture_training_objective(captured.append):
            policy(typed)
        if len(captured)!=1:
            raise AssertionError("Expected one independent objective")
        obj=captured[0]
        loss=sum(v*(obj.weights[k] if obj.denominators[k]>0 else 0.)
                 for k,v in obj.components.items())
    loss.backward()
    return dict(loss=float(loss.detach()),losses={k:float(v.detach()) for k,v in obj.components.items()},
                denominators=obj.denominators,microbatch_reports=[policy.get_training_report()],
                temporal_visual=visual_report)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--world-size",type=int,default=6)
    parser.add_argument("--candidate-checkpoint-frames",type=int)
    parser.add_argument("--reference-visual-source",type=Path)
    args=parser.parse_args()
    if args.candidate_checkpoint_frames is not None and args.candidate_checkpoint_frames < 1:
        raise ValueError("Candidate visual execution chunks must be positive")
    record=prepared_record(args.run)
    reference_visual_class=StepVisualBatch
    reference_visual_sha256=sha(Path(__file__).resolve().parents[1]/"implementation/tsbpp/temporal_visual.py")
    if args.reference_visual_source is not None:
        source=args.reference_visual_source.resolve(strict=True)
        spec=importlib.util.spec_from_file_location("tsbpp_reference_temporal_visual",source)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        reference_visual_class=module.StepVisualBatch
        reference_visual_sha256=sha(source)
    if args.out.exists():
        raise ValueError("Require fresh acceptance output")
    args.out.mkdir(parents=True)
    cfg=OmegaConf.load(args.run/"resolved_config.yaml")
    if sha(args.run/"resolved_config.yaml")!=record["config_sha256"]:
        raise ValueError("Original configuration changed")
    torch.set_num_threads(4)
    torch.manual_seed(int(cfg.training.seed))
    random.seed(int(cfg.training.seed))
    np.random.seed(int(cfg.training.seed))
    policy=hydra.utils.instantiate(cfg.model)
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    policy.register_training_split_info(dataset.get_training_split_info())
    with (args.run/"normalizer.pkl").open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    initial=cpu_state(policy)
    adapter,loader_cfg=JointTrainPolicyWorkspace.make_train_batch_dataset(
        SimpleNamespace(cfg=cfg,_adapter=lambda ds:JointTrainPolicyWorkspace._adapter(SimpleNamespace(cfg=cfg),ds)),
        cfg,dataset,OmegaConf.to_container(cfg.dataloader,resolve=True),None)
    if not isinstance(adapter,JointMaterializationDataset):
        raise TypeError("Require explicit fixed-source training materialization")
    loader=DataLoader(adapter.source,**loader_cfg)
    raw=next(iter(loader))
    if len(raw["query_uids"])!=100 or "third_pair_supervision" not in raw:
        raise AssertionError("Require native real batch100 with all three prompts")
    receipt={"prompt_uid":raw["prompt_uid"],"paired_prompt_uid":raw["paired_prompt_uid"],
             "third_prompt_uid":raw["third_prompt_uid"],"query_uids":raw["query_uids"],
             "task_uid":raw["adapter_diagnostics"]["task_uid"]}
    save_json(args.out/"batch_source.json",receipt)
    from accelerate.utils import send_to_device
    batch=send_to_device(raw,"cuda")
    optimizer_cfg=OmegaConf.to_container(cfg.optimizer,resolve=True)
    for key in ("lr","obs_encoder_lr"):
        if key in optimizer_cfg:optimizer_cfg[key]*=args.world_size
    visual=cfg.joint_training.visual_protocol
    visual=dict(global_seed=int(cfg.training.seed),optimizer_step=0,
                deduplicate=bool(visual.deduplicate),checkpoint_frames=int(visual.checkpoint_frames))
    prior=None
    summary={"scope":"Real native batch100 triplet. Isolated nominal process-scaled optimizer update; production scheduler is exercised separately in the six-rank benchmark.",
             "config_sha256":record["config_sha256"],"source_root":str(Path(__file__).resolve().parents[1]),
             "source_sha256":sha(Path(__file__)),"optimizer_config":optimizer_cfg,
             "reference_visual_source_sha256":reference_visual_sha256,
             "reference_visual_source":str(args.reference_visual_source.resolve()) if args.reference_visual_source else None,
             "candidate_visual_source_sha256":sha(Path(__file__).resolve().parents[1]/"implementation/tsbpp/temporal_visual.py"),
             "reference":"independent_full_graph_weighted_joint_backward",
             "scheduler_exercised":False,"cases":{}}
    for mode in ("direct_joint","fast"):
        executed_visual=dict(visual)
        if mode=="fast" and args.candidate_checkpoint_frames is not None:
            executed_visual["checkpoint_frames"]=args.candidate_checkpoint_frames
        policy.load_state_dict(initial)
        policy.cuda().train()
        policy.zero_grad(set_to_none=True)
        optimizer=policy.get_optimizer(**optimizer_cfg)
        ema=hydra.utils.instantiate(cfg.ema,parameters=policy.parameters())
        ema.to("cuda")
        torch.manual_seed(271)
        np.random.seed(271)
        random.seed(271)
        torch.cuda.synchronize()
        started=time.perf_counter()
        if mode=="direct_joint":
            result=direct_joint(policy,batch,executed_visual,reference_visual_class)
        else:
            result=backward_joint_logical_batch(policy,policy,batch,microbatch_size=100,
                autocast=lambda:torch.autocast("cuda",dtype=torch.bfloat16),visual_protocol=executed_visual)
            if result["query_forward_calls"]!=1 or result["dynamic_gradient_calls"]!=0 or result["gradient_injection_backward_calls"]!=0:
                raise AssertionError("Fast execution organization differs from approval")
        torch.cuda.synchronize()
        forward_backward_seconds=time.perf_counter()-started
        end_rng=rng_receipt()
        grads=snapshot_gradients(policy)
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),float(cfg.training.clip_grad_norm))
        clipped=snapshot_gradients(policy)
        optimizer.step()
        ema.step(policy.parameters())
        params={n:p.detach().cpu().clone() for n,p in policy.named_parameters()}
        shadows={str(i):p.detach().cpu().clone() for i,p in enumerate(ema.shadow_params)}
        current=dict(raw=grads,clipped=clipped,params=params,ema=shadows)
        summary["cases"][mode]=dict(loss=result["loss"],losses=result["losses"],
            visual_execution_protocol=executed_visual,
            end_rng_sha256=end_rng,
            denominators=result["denominators"],raw_gradient_norm=float(norm),
            forward_backward_seconds=forward_backward_seconds,ema_optimization_step=ema.optimization_step,
            reference_support=[step.get("supervision",{}).get("reference_support")
                for micro in result["microbatch_reports"] for step in micro["steps"]],
            temporal_visual=result["temporal_visual"])
        save_json(args.out/(mode+"_report.json"),summary["cases"][mode])
        if prior is not None:
            reference_case=summary["cases"]["direct_joint"]
            if reference_case["end_rng_sha256"]!=end_rng:
                raise AssertionError("Execution chunks changed end CPU/CUDA RNG states")
            for key in ("forward_frame_references","unique_augmented_frames","groups","branches"):
                if reference_case["temporal_visual"][key]!=result["temporal_visual"][key]:
                    raise AssertionError("Execution chunks changed physical evidence or augmentation: "+key)
            comparisons={key:check_arrays(prior[key],current[key],.02,.02) for key in ("raw","clipped")}
            comparisons.update({key:check_arrays(prior[key],current[key],3e-4,.02) for key in ("params","ema")})
            if prior_denominators!=result["denominators"]:
                raise AssertionError("Actual effective denominators differ")
            for key,value in summary["cases"]["direct_joint"]["losses"].items():
                if not np.isclose(value,result["losses"][key],atol=.02,rtol=.02):
                    raise AssertionError("Actual loss differs: "+key)
            summary["comparisons"]=comparisons
            save_json(args.out/"acceptance.json",summary)
            if any(value["mismatching_coordinates"] for value in comparisons.values()):
                raise AssertionError("Joint-reference numerical tolerance failed; inspect acceptance.json")
        else:
            prior=current
            prior_denominators=result["denominators"]
        del optimizer,ema,result,grads,clipped,params,shadows,current
        policy.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    summary["status"]="real_batch100_joint_reference_optimizer_and_production_ema_passed"
    save_json(args.out/"acceptance.json",summary)
    dataset.replay_buffer.close()
    print(summary["status"],flush=True)

if __name__=="__main__":
    main()
