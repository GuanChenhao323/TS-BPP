"""Read-only stored-trajectory validation and diagnostic exports (CPU only)."""
import hashlib,json,pathlib,sys
import cv2,h5py,numpy as np,yaml
from scipy.spatial.transform import Rotation
root=pathlib.Path('/data/guanchenhao/ts_bpp/audit/recovery_first_trial_20261001T055447Z_retry02')
manifest=json.loads((root/'trial_002/manifest.json').read_text());plan=json.loads((root/'fixed_plan.json').read_text());data=pathlib.Path(plan['data_root'])/'trial_002/trajectory.hdf5';out=root/'validation';out.mkdir(exist_ok=False)
with h5py.File(data,'r') as f,h5py.File(root/'trial_002/audit.hdf5','r') as a:
 n=len(f['actions']);actions=f['actions'][:];abs_actions=f['abs_actions'][:];times=f['observation_times'][:];actiontimes=f['action_times'][:]
 assert all(len(ds)==n+1 for ds in f['obs'].values());assert len(times)==n+1
 assert np.array_equal(actiontimes,times[:-1]);assert np.allclose(np.diff(times),.05,rtol=0,atol=1e-8);assert f['action_valid'][:].all();assert len(a['states'])==n+1
 assert set(f['obs'])=={'agentview_image','robot0_eye_in_hand_image','robot0_eef_pos','robot0_eef_quat','robot0_joint_pos','robot0_gripper_qpos'}
 expected=np.concatenate([a['controller_goal_pos'][:],Rotation.from_matrix(a['controller_goal_ori'][:]).as_rotvec(),actions[:,-1:]],axis=1)
 assert np.array_equal(abs_actions,expected)
 report={'status':'passed','actions':n,'observations':n+1,'terminal_index':int(f.attrs['terminal_observation_index']),'obs_before_action_and_terminal_contract':True,'action_time_equals_preobs_time':True,'dt_min':float(np.diff(times).min()),'dt_max':float(np.diff(times).max()),'sim_state_time_equals_observation_time':bool(np.array_equal(a['states'][:,0],times)),'abs_command_recomputed_from_recorded_native_goals_max_error':float(np.max(np.abs(expected-abs_actions))),'abs_command_bitwise_equal':True,'all_commands_actually_executed_valid':bool(f['action_valid'][:].all()),'native_done_count':int(a['native_done'][:].sum()),'native_rewards_sum':float(a['native_reward'][:].sum()),'grasp_contact_frames':int(a['grasp_contact'][:].sum()),'task_goal_frames':int(a['task_goal'][:].sum()),'outcome':manifest['result'],'image_convention':manifest['image_convention'],'reset_during_recorded_episode':False,'continuity_evidence':'Recorder checked full flattened sim state equals previous post-state before every action, plus strictly increasing physical time; selected native movement call chain has no reset/restore.'}
 events=[json.loads(line) for line in (root/'trial_002/events.jsonl').read_text().splitlines()];start=next(e['action_index'] for e in events if e['event']=='offset_start')
 xyz=f['obs/robot0_eef_pos'][:];quat=f['obs/robot0_eef_quat'][:];target=xyz[start].copy();target[:2]+=[.02,0.]
 spec=yaml.safe_load(pathlib.Path('/home/guanchenhao/BPP/behavior_prompting/train_network/scripts/libero/generate_demonstrations_configs/generate_spec.yaml').read_text());maximum=spec['max_height']['libero_goal'];target[2]=min(target[2],maximum)
 rotation=Rotation.from_quat(quat[start]).as_matrix();current=Rotation.from_quat(quat[start:]).as_matrix();rotvec=Rotation.from_matrix(rotation@current.transpose(0,2,1)).as_rotvec();errors=target-xyz[start:];dist=np.linalg.norm(errors,axis=1);angle=np.linalg.norm(rotvec,axis=1)
 # Independently reproduce the upstream controller's actual delta command formula.
 p=6*errors[:-1];norm=np.linalg.norm(p,axis=1);p*=np.minimum(1,.5/np.maximum(norm,1e-30))[:,None]
 scale=np.minimum(1,spec['rot_gain_position_scaling']/np.maximum(dist[:-1],1e-6));r=2*scale[:,None]*rotvec[:-1];rn=np.linalg.norm(r,axis=1);r*=np.minimum(1,.5/np.maximum(rn,1e-30))[:,None]
 predicted=np.concatenate([p,r,-np.ones((len(p),1))],axis=1);command_error=np.max(np.abs(predicted-actions[start:]))
 curve={'observation_index':list(range(start,n+1)),'position_error_m':dist.tolist(),'rotation_error_rad':angle.tolist(),'actual_eef_xyz':xyz[start:].tolist(),'native_abs_goal_xyz':a['controller_goal_pos'][start:].tolist(),'grasp_contact':a['grasp_contact'][start:].astype(bool).tolist(),'position_error_xyz_m':errors.tolist()}
 (out/'offset_error_curve.json').write_text(json.dumps(curve,indent=2))
 report['offset_diagnosis']={'start_index':start,'executed_steps':n-start,'reference_xyz':xyz[start].tolist(),'target_xyz':target.tolist(),'final_xyz':xyz[-1].tolist(),'target_quat_xyzw':quat[start].tolist(),'final_quat_xyzw':quat[-1].tolist(),'initial_position_error_m':float(dist[0]),'final_position_error_m':float(dist[-1]),'minimum_position_error_m':float(dist.min()),'initial_rotation_error_rad':float(angle[0]),'final_rotation_error_rad':float(angle[-1]),'maximum_rotation_error_rad':float(angle.max()),'position_pass_count':int((dist<.002).sum()),'rotation_pass_count':int((angle<.05).sum()),'joint_pass_count':int(((dist<.002)&(angle<.05)).sum()),'native_delta_formula_max_error':float(command_error),'last20_position_error_range_m':[float(dist[-20:].min()),float(dist[-20:].max())],'last20_rotation_error_range_rad':[float(angle[-20:].min()),float(angle[-20:].max())],'last20_mean_delta_xyz':actions[-20:,:3].mean(axis=0).tolist(),'max_height_clip_applied':bool(xyz[start,2]>maximum),'object_xyz_before_after_offset':[a['object_pose'][start,:3].tolist(),a['object_pose'][-1,:3].tolist()],'grasp_contact_during_offset':int(a['grasp_contact'][start:].sum()),'general_geom_contact_not_recorded':True}
 report['visual_review_pending']=True
 report['camera_unique_frames']={k:len({hashlib.sha256(row.tobytes()).hexdigest() for row in f['obs/'+k]}) for k in ('agentview_image','robot0_eye_in_hand_image')}
 writer=cv2.VideoWriter(str(out/'trajectory_both_cameras.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(512,288));assert writer.isOpened()
 selected=sorted({0,start,min(start+1,n),min(start+25,n),min(start+50,n),n});contact_sheet=[]
 for index in range(n+1):
  rgb=np.concatenate([f['obs/agentview_image'][index],f['obs/robot0_eye_in_hand_image'][index]],axis=1)
  # Store exact raw camera pixels in individual PNGs; video display is also raw.
  if index in selected:
   cv2.imwrite(str(out/f'raw_cameras_{index:04d}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));contact_sheet.append(rgb)
  canvas=np.zeros((288,512,3),dtype=np.uint8);canvas[:256]=cv2.resize(rgb,(512,256),interpolation=cv2.INTER_NEAREST)
  stage='approach' if index<start else 'offset attempt (open gripper)'
  cv2.putText(canvas,f'obs {index}/{n}; t={times[index]-times[0]:.2f}s; {stage}',(5,276),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
  writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
 writer.release()
 cv2.imwrite(str(out/'raw_camera_sheet.png'),cv2.cvtColor(np.concatenate(contact_sheet,axis=0),cv2.COLOR_RGB2BGR))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(3,1,figsize=(8,8),sharex=True);ts=np.arange(len(dist))*.05
 ax[0].plot(ts,dist*1000);ax[0].axhline(2,color='r',ls='--');ax[0].set_ylabel('Position error (mm)')
 ax[1].plot(ts,angle);ax[1].axhline(.05,color='r',ls='--');ax[1].set_ylabel('Rotation error (rad)')
 for k,label in enumerate('xyz'):ax[2].plot(ts,errors[:,k]*1000,label=label)
 ax[2].set_ylabel('Target minus EEF (mm)');ax[2].set_xlabel('Seconds after offset starts');ax[2].legend();fig.tight_layout();fig.savefig(out/'offset_errors.png',dpi=140);plt.close(fig)
 report['artifacts']={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in out.iterdir()}
 (out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
