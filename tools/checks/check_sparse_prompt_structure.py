"""CPU-only full-reference sparse-observation structure engineering check.

Uses an explicitly hash-pinned existing BPP checkpoint for its native visual
weights/normalizer. All TS prompt/structure heads are seed-0 RANDOM weights.
No training, rollout, semantic accuracy, fair Gen initialization, or success
claim is made. A fixed plan and audited temporal bundle bind every TRAIN UID.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import resource
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):value.update(block)
    return value.hexdigest()


def tensor_sha(value):
    value=value.detach().cpu().contiguous()
    digest=hashlib.sha256(str((tuple(value.shape),value.dtype)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def module_sha(module):
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        digest.update(name.encode());digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def serial(value):
    import torch
    if isinstance(value,torch.Tensor):
        if value.numel()>2500:
            return {'shape':list(value.shape),'dtype':str(value.dtype),'sha256':tensor_sha(value),'large_tensor_omitted':True}
        return serial(value.detach().cpu().tolist())
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def chain_validity(states,transitions):
    import torch
    if states.ndim!=1 or transitions.shape!=(len(states)-1,):raise ValueError('Invalid chain dimensions')
    edges=states[:-1]&transitions&states[1:]
    suffix=torch.zeros_like(states);suffix[-1]=states[-1]
    for i in range(len(edges)-1,-1,-1):suffix[i]=edges[i]&suffix[i+1]
    return edges,suffix


def full_prompt(row,tokenizer,normalizer,cfg,contract):
    """All R1 actions, native chunk observations and separate real terminal."""
    import h5py
    import numpy as np
    import torch
    from tools.data.extract_weak_window_features import checked_json,source_stat
    from tsbpp.hdf5_replay import Hdf5ReplayView,episode_refs_from_manifests
    from tsbpp.canonical_libero_dataset import replay_options_from_shape_meta
    from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw

    task,episode,timing=row['task'],row['episode'],row['timing'];uid=episode['episode_uid']
    before=source_stat(task['canonical_path'])
    if before!=timing['source_stat']:raise ValueError('Source changed before prompt read')
    replay_report=checked_json(timing['replay_report'],timing['replay_report_sha256'])
    if (replay_report['source_path']!=task['canonical_path'] or replay_report['demo']!=episode['demo_key']
            or replay_report['input_contract']['demo_length']!=episode['length']):
        raise ValueError('Replay timing evidence names another source')
    hz=float(replay_report['input_contract']['control_hz'])
    refs=[r for r in episode_refs_from_manifests([task['manifest_path']]) if r.episode_uid==uid and r.role=='train']
    if len(refs)!=1:raise ValueError('Need exactly the declared TRAIN episode')
    replay=Hdf5ReplayView(refs,roles=['train'],time_protocol='r1_post_action',causal_contract=contract,
        **replay_options_from_shape_meta(cfg.shape_meta,1))
    try:
        indices=replay.get_causal_indices(uid);n=indices.logical_length;ca=tokenizer.chunk_n_actions
        starts=np.arange(0,n,ca,dtype=np.int64);j=len(starts)
        terminal=replay.get_terminal_observation(uid)
        if terminal.action_source_index is not None or terminal.success is not None:raise ValueError('Terminal must have no invented action/success')
        observations={};frame_hashes={}
        for key in tokenizer.obs_keys:
            packed=np.concatenate((replay[key][starts],terminal.obs[key][None]),axis=0)
            frame_hashes[key]=hashlib.sha256(np.ascontiguousarray(packed).tobytes()).hexdigest()
            if key in tokenizer.rgb_keys:packed=_receding_rgb_numpy_thwc_to_float_chw(packed)
            observations[key]=torch.from_numpy(np.asarray(packed).copy())
        observations=normalizer.normalize(observations)
        action_key='action' if cfg.shape_meta['action']['rep']=='delta' else 'abs_action'
        native_actions=torch.from_numpy(np.asarray(replay[action_key][:]).copy())
        normalized=normalizer['action'].normalize(native_actions)
        if normalized.shape!=(n,10):raise ValueError('Expected independent real native action vectors [T-1,10]')
        actions=torch.full((j,ca,10),float('nan'));valid=torch.zeros(j,ca,dtype=torch.bool)
        actions.view(-1,10)[:n]=normalized;valid.view(-1)[:n]=True
        with h5py.File(task['canonical_path'],'r') as handle:
            times=handle['data/'+episode['demo_key']+'/states'][:,0]
        if (times.shape!=(episode['length'],) or not np.isfinite(times).all() or not np.isfinite(hz)
                or hz<=0 or not np.allclose(np.diff(times),1/hz,atol=1e-8,rtol=0)):
            raise ValueError('Actual saved clock disagrees with audited control time')
        actual_times=times[indices.act_source_index]
        action_times=torch.full((j,ca),float('nan'),dtype=torch.float64)
        action_times.view(-1)[:n]=torch.from_numpy(actual_times.copy())
        obs_times=torch.from_numpy(actual_times[starts].copy())
        terminal_time=torch.tensor(times[-1]+1/hz,dtype=torch.float64)
        inputs={'chunk_obs':{k:v[:-1] for k,v in observations.items()},'actions':actions,
            'action_valid':valid,'chunk_valid':torch.ones(j,dtype=torch.bool),
            'obs_times':{k:obs_times.clone() for k in tokenizer.obs_keys},'action_times':action_times,
            'terminal_obs':{k:v[-1] for k,v in observations.items()},'terminal_time':terminal_time}
        provenance={'uid':uid,'task_uid':task['task_uid'],'role':'train','demo_key':episode['demo_key'],
            'source_path':task['canonical_path'],'source_stat_before':before,'manifest_sha256':task['manifest_sha256'],
            'canonical_sha256_recorded_not_rehashed':task['canonical_sha256_recorded'],
            'source_array_receipts':'converter receipt + fixed source stat; selected prompt frame payload hashes below',
            'raw_length':episode['length'],'retained_actions':n,'raw_action_source_indices':indices.act_source_index.tolist(),
            'chunk_observation_source_indices':indices.obs_source_index[starts].tolist(),
            'terminal_observation_source_index':terminal.obs_source_index,'terminal_success':None,
            'chunk_valid_action_counts':valid.sum(1).tolist(),'selected_replay_values_before_rgb_preprocessing_sha256':frame_hashes,
            'native_action_values_sha256':tensor_sha(native_actions),'normalized_action_values_sha256':tensor_sha(normalized),
            'control_hz_from_audited_env':hz,'measured_state_dt_min_max':[float(np.diff(times).min()),float(np.diff(times).max())],
            'chunk_observation_control_times':obs_times.tolist(),'terminal_control_time':float(terminal_time),
            'time_contract':'obs[k-1] at saved states[k,0] precedes action[k], k>=1; terminal at states[-1,0]+1/audited_hz. Derived macro times, not native sensor timestamps.',
            'source_stat_after':source_stat(task['canonical_path'])}
        if before!=provenance['source_stat_after']:raise ValueError('Source changed during read')
        return inputs,provenance
    finally:replay.close()


def describe(result,prompt,provenance):
    import torch
    d=result.diagnostics;mask=d['state_source_masks'];transition_mask=d['transition_source_masks']
    gate=d['gate'];times=torch.cat(prompt.token_times);sources=torch.cat(prompt.source_ids)
    if (mask&(sources<0)).any():raise ValueError('Action tokens cannot count as state observations')
    terminal=torch.zeros(len(times),dtype=torch.bool);terminal[-len(prompt.chunks[-1]):]=True
    valid=d['state_valid'][0];gvalid=d['transition_valid'][0]
    source_valid=mask.any(1);gsource_valid=transition_mask.any(1)
    source_edges,source_suffix=chain_validity(source_valid,gsource_valid)
    edges,suffix=chain_validity(valid,gvalid)
    for key,expected in {'source_chain_edge_valid':source_edges,'postselection_chain_edge_valid':edges,
        'source_path_to_terminal':source_suffix,'postselection_path_to_terminal':suffix}.items():
        actual=d[key].reshape(-1)
        if not torch.equal(actual,expected):raise ValueError('Independent chain check failed: '+key)
    if mask[:-1,terminal].any() or mask[-1,~terminal].any():raise ValueError('Terminal leaked into internal state evidence')
    if not torch.equal((mask&(gate>0)).any(1),valid):raise ValueError('State valid differs from actual selected support')
    frame_times=provenance['chunk_observation_control_times']+[provenance['terminal_control_time']]
    frame_indices=provenance['chunk_observation_source_indices']+[provenance['terminal_observation_source_index']]
    lookup=dict(zip(frame_times,frame_indices));states=[];reuse={}
    for i,boundary in enumerate(d['boundary_times']):
        def frames(keep):
            unique=sorted({(int(sources[k]),float(times[k])) for k in keep.nonzero().flatten().tolist()})
            return [{'source_id':source,'source_name':prompt.source_names[source],'raw_obs_index':lookup[stamp],
                     'control_time':stamp,'offset_seconds':stamp-float(boundary)} for source,stamp in unique]
        available=frames(mask[i]);selected=frames(mask[i]&(gate>0))
        for frame in selected:
            key=(frame['source_id'],frame['raw_obs_index']);reuse[key]=reuse.get(key,0)+1
        states.append({'state_index':i,'boundary_time':float(boundary),'terminal':i==len(mask)-1,
            'pre_gate_token_count':int(mask[i].sum()),'post_gate_token_count':int((mask[i]&(gate>0)).sum()),
            'source_available':bool(source_valid[i]),'state_valid':bool(valid[i]),
            'available_distinct_source_frames':available,'selected_distinct_source_frames':selected,
            'max_abs_selected_time_distance_seconds':max((abs(x['offset_seconds']) for x in selected),default=None)})
    return {'boundary_times':d['boundary_times'].tolist(),'internal_boundary_action_indices':d['internal_boundary_action_indices'].tolist(),
        'boundary_logits':d['boundary_logits'].tolist(),'state_window_mode':d['state_window_mode'],
        'state_evidence_windows':serial(d['state_evidence_windows']),'state_selected_time_bounds':serial(d['state_selected_time_bounds']),
        'source_available_states':int(source_valid.sum()),'selected_valid_states':int(valid.sum()),'states_count':len(valid),
        'source_chain_edge_valid':source_edges.tolist(),'postselection_chain_edge_valid':edges.tolist(),
        'source_path_to_terminal':source_suffix.tolist(),'postselection_path_to_terminal':suffix.tolist(),
        'edges':[{'index':i,'left_state_valid':bool(valid[i]),'interaction_valid':bool(gvalid[i]),
                  'right_state_valid':bool(valid[i+1]),'chain_edge_valid':bool(edges[i])} for i in range(len(gvalid))],
        'selected_frame_reuse_across_states':[{'source_name':prompt.source_names[source],'raw_obs_index':raw,'state_uses':count}
            for (source,raw),count in sorted(reuse.items()) if count>1],
        'states':states,'selected_fraction_by_modality':serial(d['selected_fraction_by_modality']),
        'gate_min_max':[float(gate.min()),float(gate.max())],
        'invariant_tensor_sha256':{key:tensor_sha(d[key]) for key in ('gate','boundary_logits','local_payload','selector_context')}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','time-bundle','checkpoint','bpp-root','report'):parser.add_argument('--'+name,type=Path,required=True)
    for name in ('plan-sha256','time-bundle-sha256','expected-checkpoint-sha256','checkpoint-provenance'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.threads<=4 or args.report.exists():raise ValueError('Require 1..4 CPU threads and a new report')
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
        OMP_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads),OPENBLAS_NUM_THREADS=str(args.threads),
        PYTHONDONTWRITEBYTECODE='1')
    report={'status':'starting','started_utc':utc(),'pid':os.getpid(),'command':sys.argv,'script_sha256':sha(__file__),
        'engineering_only':True,'optimizer_steps':0,'gpu_used':False,'downloads':False,'test_arrays_accessed':False,
        'checkpoint_provenance':args.checkpoint_provenance,'new_heads':'random seed 0, untrained',
        'environment':{k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','HF_HOME','TORCH_HOME','XDG_CACHE_HOME',
            'LIBERO_CONFIG_PATH','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OMP_NUM_THREADS','MKL_NUM_THREADS')},'episodes':[]}
    with args.report.open('x') as stream:
        try:
            print(json.dumps({'status':'starting_cpu_only','pid':os.getpid(),'utc':utc(),'threads':args.threads}),flush=True)
            import dill
            import hydra
            import numpy as np
            from omegaconf import OmegaConf
            import torch
            from tools.data.extract_weak_window_features import load_fixed_train_sources
            from tsbpp.causal_replay import CausalReplayContract
            from tsbpp.prompt_tokenizer import LocalPromptTokenizer
            from tsbpp.prompt_structure import OrderedPromptStructureEncoder
            import behavior_prompting.train_network.model.vision.transformer_obs_encoder as native_source
            import tsbpp.prompt_tokenizer as token_source
            import tsbpp.prompt_structure as structure_source
            import tsbpp.selection as selection_source
            import tsbpp.state_evidence_windows as windows_source
            torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
            if torch.cuda.is_initialized():raise ValueError('CUDA must never initialize in this diagnostic')
            if not (Path(os.environ.get('LIBERO_CONFIG_PATH',''))/'config.yaml').is_file():
                raise ValueError('An existing LIBERO config is required; do not create one')
            if not Path(native_source.__file__).resolve().is_relative_to(args.bpp_root.resolve()):
                raise ValueError('Imported native encoder differs from the explicit BPP root')
            sources=load_fixed_train_sources(args.plan,args.plan_sha256,args.time_bundle,args.time_bundle_sha256)
            if len(sources)!=10:raise ValueError('This engineering check requires the exact 10 TRAIN prompts')
            contract=CausalReplayContract(args.time_bundle,expected_sha256=args.time_bundle_sha256)
            if set(contract.episodes)!={row['episode']['episode_uid'] for row in sources}:raise ValueError('Plan/time UID sets differ')
            if sha(args.checkpoint)!=args.expected_checkpoint_sha256:raise ValueError('Unapproved checkpoint SHA')
            print(json.dumps({'status':'checkpoint_sha_verified','utc':utc()}),flush=True)
            OmegaConf.register_new_resolver('eval',eval,replace=True)
            payload=torch.load(args.checkpoint,map_location='cpu',pickle_module=dill)
            cfg=payload['cfg'];policy=hydra.utils.instantiate(cfg.model)
            restored=policy.load_state_dict(payload['state_dicts']['model'],strict=True)
            policy.eval();shared=policy.obs_encoder.obs_encoder.prompt_obs_encoder
            normalizer=policy.normalizer.get_prompt_normalizer()
            del payload,policy;gc.collect()
            print(json.dumps({'status':'native_policy_strictly_restored_cpu','utc':utc()}),flush=True)
            shared_before=module_sha(shared);normalizer_before=module_sha(normalizer)
            torch.manual_seed(0);np.random.seed(0)
            tokenizer=LocalPromptTokenizer(shared,cfg.shape_meta,region_grid=(4,4)).eval().requires_grad_(False)
            encoder=OrderedPromptStructureEncoder(dim=768,heads=8,interaction_queries=8,local_layers=2,
                alternating_pairs=3,state_window_mode='fixed',state_max_distance_seconds=1.).eval().requires_grad_(False)
            if tokenizer.n_emb!=768 or tokenizer.chunk_n_actions!=20 or tokenizer.action_dim!=10:
                raise ValueError('Require real 768-dimensional, 20-action, native-10 input contract')
            if tuple(map(len,(encoder.encoder.local,encoder.encoder.chunk,encoder.encoder.global_blocks)))!=(2,3,3):
                raise ValueError('Require full 8-Block architecture')
            report.update(checkpoint=str(args.checkpoint),checkpoint_sha256=args.expected_checkpoint_sha256,
                checkpoint_bytes=args.checkpoint.stat().st_size,checkpoint_task=str(cfg.task.name),
                strict_missing_keys=restored.missing_keys,strict_unexpected_keys=restored.unexpected_keys,
                shared_visual_sha256=shared_before,prompt_normalizer_sha256=normalizer_before,
                plan=str(args.plan),plan_sha256=args.plan_sha256,time_bundle=str(args.time_bundle),time_bundle_sha256=args.time_bundle_sha256,
                native_model_config_sha256=hashlib.sha256(OmegaConf.to_yaml(cfg.model,resolve=True).encode()).hexdigest(),
                structure_config={'dim':768,'heads':8,'Kg':8,'local_layers':2,'alternating_pairs':3,'block_total':8,
                    'region_grid':[4,4],'state_window_fixed_seconds':[-.1,.1],'state_max_distance_seconds':1.},
                source_files={name:sha(module.__file__) for name,module in [('prompt_tokenizer',token_source),('prompt_structure',structure_source),('selection',selection_source),('state_evidence_windows',windows_source),('native_visual_encoder',native_source)]},
                parameter_counts={'shared_native_encoder':sum(p.numel() for p in shared.parameters()),
                    'new_tokenizer':sum(p.numel() for p in tokenizer.new_parameters()),'structure':sum(p.numel() for p in encoder.parameters())},
                python=sys.version.split()[0],torch=torch.__version__,torch_cpu_threads=torch.get_num_threads())
            initial_encoder_sha=module_sha(encoder)
            with torch.inference_mode():
                for row in sources:
                    started=time.monotonic();inputs,provenance=full_prompt(row,tokenizer,normalizer,cfg,contract)
                    prompt=tokenizer(**inputs)  # One native visual tokenization shared by both modes.
                    if prompt.source_ids is None or prompt.chunks[0].shape[-1]!=768:raise ValueError('Need real keyed 768-dimensional tokens')
                    token_time=time.monotonic()-started
                    expected=torch.arange(provenance['retained_actions'])
                    all_ids=torch.cat(prompt.action_indices)
                    if not torch.equal(all_ids[all_ids>=0],expected):raise ValueError('Full reference actions were lost/repeated')
                    results={};mode_times={}
                    for mode in ('fixed','nearest_observed'):
                        encoder.state_window_mode=mode;t0=time.monotonic();results[mode]=encoder.forward_tokens(prompt)
                        mode_times[mode]=time.monotonic()-t0
                    comparisons={key:torch.equal(results['fixed'].diagnostics[key],results['nearest_observed'].diagnostics[key])
                        for key in ('gate','boundary_logits','local_payload','selector_context')}
                    if not all(comparisons.values()):raise ValueError('Window mode changed common prediction/local evidence')
                    entry={**provenance,'token_shapes':[list(x.shape) for x in prompt.chunks],
                        'total_tokens':sum(len(x) for x in prompt.chunks),'source_names':prompt.source_names,
                        'common_tokens_sha256':tensor_sha(torch.cat(prompt.chunks)),
                        'invariant_bitwise_equal':comparisons,'tokenize_and_read_seconds':token_time,'structure_seconds':mode_times,
                        'modes':{mode:describe(result,prompt,provenance) for mode,result in results.items()}}
                    report['episodes'].append(entry)
                    print(json.dumps({'uid':provenance['uid'],'status':'completed_full_prompt','tokens':entry['total_tokens'],
                        'seconds':time.monotonic()-started,'fixed_valid_states':entry['modes']['fixed']['selected_valid_states'],
                        'nearest_valid_states':entry['modes']['nearest_observed']['selected_valid_states']}),flush=True)
                    del inputs,prompt,results;gc.collect()
            if module_sha(shared)!=shared_before or module_sha(normalizer)!=normalizer_before or module_sha(encoder)!=initial_encoder_sha:
                raise ValueError('Read-only forward changed weights/normalizer')
            if torch.cuda.is_initialized():raise ValueError('Unexpected CUDA initialization')
            report.update(status='completed_engineering_only',weights_unchanged=True,normalizer_unchanged=True,
                limitations=['Visual/normalizer weights come from the declared self-trained original LIBERO130 checkpoint, not a fair Gen/TS training initialization.',
                    'Tokenizer projections, selector, boundary and structure heads are random seed 0; boundaries and reachability have no semantic accuracy claim.',
                    'No optimizer, rollout, completion label, success-rate measurement, GPU, weights/image cache or TEST observation access.',
                    'Same sparse native input tokens and full predicted boundaries are compared; nearest mode does not add observations.',
                    'Times are derived macro control timestamps; source frame identity does not establish precise sensor acquisition time.'])
        except Exception as error:
            report.update(status='failed',error=type(error).__name__+': '+str(error));raise
        finally:
            report.update(finished_utc=utc(),peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024)
            json.dump(serial(report),stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n');stream.flush()


if __name__=='__main__':main()
