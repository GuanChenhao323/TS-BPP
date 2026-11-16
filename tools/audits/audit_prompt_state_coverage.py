"""Read-only time support of one-observation-per-20-action reference prompts.

Restricted to the fixed 10 previously RGB/action-audited TRAIN episodes. Reads
only HDF5 states[:,0], plus field shapes and existing JSON/NPZ provenance. No
vision, model, CUDA, labels or modified data. Output is JSON on stdout; an
optional --out creates one new report exclusively, never overwriting a report.
"""

import sys
from pathlib import Path

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json

import h5py
import numpy as np


BUNDLE_SHA256 = '60e13380e1c8ebcc383b62d0998f4b327d0ae60e2374da958411a9e201e143a3'
TIME_TOLERANCE = 1e-9  # Float64 accumulation only; never a widened 0.1 s window.


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stat(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Require a regular nonsymlink source: '+str(path))
    value=path.stat()
    return {'size_bytes':value.st_size,'mtime_ns':value.st_mtime_ns}


def stats(values):
    values=np.asarray(values,dtype=np.float64)
    return {'count':int(values.size),'min':float(values.min()),
            'median':float(np.median(values)),'max':float(values.max())} if values.size else {'count':0}


def time_support(saved_times, control_hz):
    """Use measured control times, never assume nominal 20 Hz to make an axis.

    R1 retains actions k=1..T-1, whose observed pre-state is obs[k-1]. Chunks
    start at k=1,21,41,...; only those corresponding observations are retained.
    Terminal is a separate actual obs[T-1], assigned a derived control time.
    It is excluded from all internal state support, matching prompt_structure.
    """
    times=np.asarray(saved_times,dtype=np.float64)
    if times.ndim!=1 or len(times)<3 or not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError('Require finite strictly increasing real saved state times')
    if not np.isfinite(control_hz) or control_hz<=0:
        raise ValueError('Audited control frequency is unavailable')
    delta=np.diff(times)
    if not np.allclose(delta,1/control_hz,rtol=0,atol=1e-8):
        raise ValueError('Measured state clock disagrees with audited environment control time')
    action_indices=np.arange(1,len(times),dtype=np.int64)
    action_times=times[action_indices]
    chunk_action_indices=action_indices[::20]
    obs_times=times[chunk_action_indices]
    terminal_time=float(times[-1]+1/control_hz)
    start=float(action_times[0]);end=terminal_time

    def counts(tolerance):
        legal=((action_times>start)&(action_times<end)&
               (action_times-start>=.2-tolerance)&(end-action_times>=.2-tolerance))
        candidates=action_indices[legal]; ct=action_times[legal]
        distance=np.abs(ct[:,None]-obs_times[None,:])
        nearest=distance.min(axis=1)
        # Match prompt_structure's two comparisons exactly in literal mode;
        # abs(obs-boundary)<=window can differ at float64 equality boundaries.
        supported=((obs_times[None,:]>=ct[:,None]-.1-tolerance)&
                   (obs_times[None,:]<=ct[:,None]+.1+tolerance)).any(axis=1)
        before=((obs_times[None,:]<ct[:,None]-tolerance)&
                (obs_times[None,:]>=ct[:,None]-.1-tolerance)).any(axis=1)
        at_or_after=((obs_times[None,:]>=ct[:,None]-tolerance)&
                     (obs_times[None,:]<=ct[:,None]+.1+tolerance)).any(axis=1)
        return {'legal_candidates':int(len(candidates)),'supported':int(supported.sum()),
            'unsupported':int((~supported).sum()),
            'support_fraction':float(supported.mean()) if len(candidates) else None,
            'before_supported':int(before.sum()),'at_or_after_supported':int(at_or_after.sum()),
            'both_sides_supported':int((before&at_or_after).sum()),
            'candidate_action_source_indices':candidates.tolist(),
            'supported_action_source_indices':candidates[supported].tolist(),
            'unsupported_action_source_indices':candidates[~supported].tolist(),
            'nearest_nonterminal_observation_seconds':stats(nearest)}
    return {'raw_length':len(times),'retained_actions':len(action_indices),
        'saved_time_start':float(times[0]),'saved_time_end':float(times[-1]),
        'measured_saved_state_intervals_seconds':stats(delta),'audited_control_hz':float(control_hz),
        'chunk_action_source_indices':chunk_action_indices.tolist(),
        'chunk_observation_source_indices':(chunk_action_indices-1).tolist(),
        'chunk_observation_control_times':obs_times.tolist(),
        'nonterminal_observation_intervals_seconds':stats(np.diff(obs_times)),
        'prompt_start_control_time':start,'terminal_observation_source_index':len(times)-1,
        'terminal_derived_control_time':terminal_time,'terminal_time_is_native_sensor_timestamp':False,
        'terminal_used_for_internal_support':False,'terminal_success':None,
        'last_nonterminal_to_terminal_seconds':float(terminal_time-obs_times[-1]),
        'inclusive_float64_tolerance':counts(TIME_TOLERANCE),
        'literal_current_model_float64_comparisons':counts(0.)}


def audit(bundle_path):
    bundle_path=Path(bundle_path)
    raw=bundle_path.read_bytes()
    if digest(raw)!=BUNDLE_SHA256:
        raise ValueError('This diagnostic is restricted to the fixed reviewed 10 TRAIN bundle')
    manifest=json.loads(raw)
    jsonl=bundle_path.parent/manifest['episodes_jsonl'];raw_jsonl=jsonl.read_bytes()
    if digest(raw_jsonl)!=manifest['episodes_jsonl_sha256']:
        raise ValueError('Episode JSONL differs from the fixed bundle')
    episodes=[json.loads(line) for line in raw_jsonl.splitlines() if line]
    if len(episodes)!=10 or len({e['source_uid'] for e in episodes})!=10:
        raise ValueError('Require exactly the 10 distinct reviewed UIDs')
    rows=[]
    for episode in episodes:
        if episode['split']!='train' or episode.get('role','train')!='train':
            raise ValueError('Only the approved TRAIN role may be read')
        source=Path(episode['source_path']);before=stat(source)
        if before!=episode['source_stat']:
            raise ValueError('Source stat changed since the reviewed replay')
        published_raw=Path(episode['manifest_path']).read_bytes();published=json.loads(published_raw)
        if digest(published_raw)!=episode['source_hash'] or published['canonical']['sha256']!=episode['canonical_sha256_recorded']:
            raise ValueError('Published source identity changed')
        selected=[e for e in published['episodes'] if e['episode_uid']==episode['source_uid']]
        if len(selected)!=1 or selected[0]['role']!='train' or selected[0]['length']!=episode['raw_length']:
            raise ValueError('Canonical TRAIN episode identity differs from the allowlist')
        demo_key=selected[0]['demo_key'];length=episode['raw_length']
        npz_raw=(bundle_path.parent/episode['arrays_path']).read_bytes()
        if digest(npz_raw)!=episode['arrays_sha256']:raise ValueError('Index array SHA mismatch')
        with np.load(io.BytesIO(npz_raw),allow_pickle=False) as arrays:
            if (not np.array_equal(arrays['obs_source_index'],np.arange(length-1))
                or not np.array_equal(arrays['act_source_index'],np.arange(1,length))
                or int(arrays['terminal_obs_source_index'])!=length-1):
                raise ValueError('The explicit reviewed R1 index contract differs')
        replay_raw=Path(episode['replay_report']).read_bytes()
        if digest(replay_raw)!=episode['replay_report_sha256']:raise ValueError('Replay report hash changed')
        replay=json.loads(replay_raw)
        if (replay['source_path']!=str(source) or replay['demo']!=demo_key
                or replay['input_contract']['demo_length']!=length):
            raise ValueError('Replay evidence names another source/demo')
        with h5py.File(source,'r') as handle:
            base='data/'+demo_key
            # Field metadata only; RGB/proprio/action payloads are not read.
            shapes={key:list(handle[base+'/'+key].shape) for key in (
                'states','actions','obs/agentview_rgb','obs/eye_in_hand_rgb',
                'obs/ee_pos','obs/ee_ori','obs/gripper_states')}
            if any(shape[0]!=length for shape in shapes.values()):
                raise ValueError('Observation/action field lengths differ from the reviewed episode')
            times=handle[base+'/states'][:,0]
        result=time_support(times,float(replay['input_contract']['control_hz']))
        after=stat(source)
        if before!=after:raise ValueError('Read-only source changed during inspection')
        rows.append({'source_uid':episode['source_uid'],'source_path':str(source),'demo_key':demo_key,
            'role':'train','source_stat_before':before,'source_stat_after':after,
            'published_manifest_sha256':digest(published_raw),
            'canonical_sha256_recorded_not_rehashed':episode['canonical_sha256_recorded'],
            'replay_report':episode['replay_report'],'replay_report_sha256':digest(replay_raw),
            'causal_array_sha256':digest(npz_raw),'source_field_shapes_metadata_only':shapes,**result})
    totals={}
    for mode in ('inclusive_float64_tolerance','literal_current_model_float64_comparisons'):
        total={key:sum(row[mode][key] for row in rows) for key in (
            'legal_candidates','supported','unsupported','before_supported','at_or_after_supported','both_sides_supported')}
        total['support_fraction']=total['supported']/total['legal_candidates']
        totals[mode]=total
    return {'schema':'tsbpp-prompt-state-time-support-1','status':'completed_diagnostic_only',
        'created_utc':datetime.now(timezone.utc).isoformat(),'command':sys.argv,
        'environment':{'python':sys.version.split()[0],'numpy':np.__version__,'h5py':h5py.__version__},
        'bundle_manifest':str(bundle_path),'bundle_manifest_sha256':digest(raw),
        'episodes_jsonl':str(jsonl),'episodes_jsonl_sha256':digest(raw_jsonl),
        'contract':{'chunk_actions':20,'chunk_start_source_actions':'1,21,41,... < T',
            'chunk_observation':'real obs[k-1] at the macro control time states[k,0]',
            'action_time':'source action[k] at saved states[k,0], k>=1',
            'terminal':'separate real obs[T-1], time derived as states[T-1,0]+1/audited_control_hz',
            'candidate_rule':'every retained action time >=0.2 s from prompt start and independent terminal end; no boundary logits/peak filtering',
            'support_rule':'at least one nonterminal sampled RGB/proprio observation within inclusive +/-0.1 s',
            'numeric_tolerance_seconds':TIME_TOLERANCE,'terminal_internal_evidence_allowed':False},
        'totals':totals,'episodes':rows,'hdf5_array_payloads_read':['states[:,0]'],
        'source_full_hash_recomputed':False,'test_arrays_accessed':False,'gpu_used':False,
        'labels_generated':False,'limitations':[
            'This is available timestamp support before learned selection, not boundary error or success rate.',
            'RGB/proprio timestamps are derived macro control times, not native sensor capture timestamps.',
            'Actual image/proprio values, visual quality, observability and selector gates were not evaluated.',
            'Only these 10 reviewed TRAIN UIDs; no extrapolation to every task or future collector.',
            'Terminal is used only to define the real prompt endpoint; it never supplies internal-state evidence.',
            'Literal float comparisons are separately reported; tolerance only removes float64 clock accumulation artifacts.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.out is not None and args.out.exists():raise ValueError('Output already exists')
    report=audit(args.bundle_manifest)
    payload=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    if args.out is not None:
        with args.out.open('x') as stream:stream.write(payload)
    else:print(payload,end='')


if __name__=='__main__':main()
