"""CPU-only independent audit and review export for frozen trial_003."""
import hashlib,json,pathlib
import cv2,h5py,numpy as np
from scipy.spatial.transform import Rotation
root=pathlib.Path('/data/guanchenhao/ts_bpp/audit/recovery_first_trial_20261001T055447Z_protocol_v2');plan=json.loads((root/'fixed_plan.json').read_text());m=json.loads((root/'trial_003/manifest.json').read_text());events=[json.loads(x) for x in (root/'trial_003/events.jsonl').read_text().splitlines()];out=root/'validation';out.mkdir(exist_ok=False)
with h5py.File(pathlib.Path(plan['data_root'])/'trial_003/trajectory.hdf5','r') as f,h5py.File(root/'trial_003/audit.hdf5','r') as a:
 n=len(f['actions']);actions=f['actions'][:];times=f['observation_times'][:];xyz=f['obs/robot0_eef_pos'][:];obj=a['object_pose'][:,:3];contact=a['grasp_contact'][:]
 assert all(len(ds)==n+1 for ds in f['obs'].values());assert len(times)==n+1 and len(a['states'])==n+1
 assert np.array_equal(f['action_times'][:],times[:-1]);assert np.allclose(np.diff(times),.05,rtol=0,atol=1e-8);assert np.array_equal(a['states'][:,0],times)
 expected=np.concatenate([a['controller_goal_pos'][:],Rotation.from_matrix(a['controller_goal_ori'][:]).as_rotvec(),actions[:,-1:]],axis=1);assert np.array_equal(expected,f['abs_actions'][:]);assert f['action_valid'][:].all()
 for key in ('actions','abs_actions'):assert np.isfinite(f[key][:]).all()
 for key in f['obs']:assert len(f['obs/'+key])==n+1
 assert set(f['obs'])=={'agentview_image','robot0_eye_in_hand_image','robot0_eef_pos','robot0_eef_quat','robot0_joint_pos','robot0_gripper_qpos'}
 named={e['event']:e for e in events};start=named['offset_start']['action_index'];stop=named['offset_end']['action_index'];attempt=named['attempt_start']['action_index'];attempt_end=named['attempt_audit']['action_index'];place=named['place_start']['action_index']
 displacement=xyz[stop]-xyz[start];assert .01<=np.linalg.norm(displacement)<=.03 and .01<=np.linalg.norm(displacement[:2])<=.03
 target=xyz[start]+np.array([.02,0.,0.]);rot=Rotation.from_quat(f['obs/robot0_eef_quat'][start]).as_matrix();rotation_errors=Rotation.from_matrix(rot@Rotation.from_quat(f['obs/robot0_eef_quat'][start:stop+1]).as_matrix().transpose(0,2,1)).as_rotvec();errors=target-xyz[start:stop+1];dist=np.linalg.norm(errors,axis=1)
 predicted=np.concatenate([6*errors[:-1],2*rotation_errors[:-1],-np.ones((stop-start,1))],axis=1)
 # This short offset remains below both native speed clips and inside rot-gain scale=1.
 assert np.max(np.linalg.norm(predicted[:,:3],axis=1))<.5 and np.max(dist)<=.0200000001
 assert np.allclose(predicted,actions[start:stop],rtol=0,atol=1e-12)
 window=slice(attempt_end-9,attempt_end+1);eef_lift=xyz[window,2]-xyz[attempt,2];obj_lift=obj[window,2]-obj[attempt,2];drift=np.linalg.norm((obj[window]-xyz[window])-(obj[attempt]-xyz[attempt]),axis=1)
 held=bool(contact[window].all() and obj_lift.min()>=.015 and eef_lift.min()>=.025 and drift.max()<=.012)
 assert held and m['result']['intervention_audit']['classification']=='stable_grasp_audit'
 assert a['left_finger_contact'][window].all() and a['right_finger_contact'][window].all()
 last10=slice(n-9,n+1);goal_window_motion=float(np.max(np.linalg.norm(obj[last10]-obj[n-9],axis=1)))
 stable_goal=bool(a['task_goal'][last10].all() and a['place_predicate'][last10].all() and not contact[last10].any() and goal_window_motion<=.003)
 assert stable_goal==m['result']['stable_goal_audit']
 # Native placement returns before final ten explicitly open-gripper audit steps.
 placement_return=n-10
 transitions=[{'obs_index':i,'grasp_contact':bool(contact[i]),'eef_xyz':xyz[i].tolist(),'object_xyz':obj[i].tolist(),'left_contact':bool(a['left_finger_contact'][i]),'right_contact':bool(a['right_finger_contact'][i]),'robot_contact_count':int(a['robot_contact_count'][i])} for i in range(1,n+1) if contact[i]!=contact[i-1]]
 report={'schema':'tsbpp-recovery-trial-numeric-audit-1','status':'passed_numeric_contracts_visual_review_pending','actions':n,'observations':n+1,'terminal_index':int(f.attrs['terminal_observation_index']),'dt_min':float(np.diff(times).min()),'dt_max':float(np.diff(times).max()),'action_times_equal_preobs_times':True,'sim_time_equal_obs_times':True,'abs_command_bitwise_native_goal_match':True,'abs_max_error':0.0,'offset_command_native_formula_max_error':float(np.max(np.abs(predicted-actions[start:stop]))),'no_reset_recorded':True,'actual_offset_xyz_m':displacement.tolist(),'actual_offset_xy_m':float(np.linalg.norm(displacement[:2])),'actual_offset_3d_m':float(np.linalg.norm(displacement)),'offset_target_error_m':float(dist[-1]),'offset_rotation_error_rad':float(np.linalg.norm(rotation_errors[-1])),'independent_stable_grasp_check':{'bilateral_contact_all_10_frames':True,'min_eef_lift_m':float(eef_lift.min()),'min_object_lift_m':float(obj_lift.min()),'max_relative_drift_m':float(drift.max()),'result':held},'independent_stable_goal_check':{'goal_frames_last10':int(a['task_goal'][last10].sum()),'place_predicate_frames_last10':int(a['place_predicate'][last10].sum()),'grasp_contact_frames_last10':int(contact[last10].sum()),'object_motion_m':goal_window_motion,'result':stable_goal},'native_done_count':int(a['native_done'][:].sum()),'native_reward_sum':float(a['native_reward'][:].sum()),'contact_transitions':transitions,'place_start_index':place,'native_place_return_index':placement_return,'native_place_action_count':placement_return-place,'native_place_last_command':actions[placement_return-1].tolist(),'contact_at_native_place_return':bool(contact[placement_return]),'both_fingers_at_native_place_return':[bool(a['left_finger_contact'][placement_return]),bool(a['right_finger_contact'][placement_return])],'goal_at_native_place_return':bool(a['task_goal'][placement_return]),'all_results_preserved':True,'result':m['result'],'source_manifest_sha256':plan['task']['manifest_sha256'],'protocol_revision':plan['protocol_revision'],'visual_review_pending':True}
 curve={'obs_index':list(range(start,stop+1)),'position_error_m':dist.tolist(),'rotation_error_rad':np.linalg.norm(rotation_errors,axis=1).tolist()};(out/'offset_error_curve.json').write_text(json.dumps(curve,indent=2))
 report['camera_unique_frames']={key:len({hashlib.sha256(row.tobytes()).hexdigest() for row in f['obs/'+key]}) for key in ('agentview_image','robot0_eye_in_hand_image')}
 selected=sorted({0,start,stop,attempt_end,placement_return,n});sheet=[];writer=cv2.VideoWriter(str(out/'upright_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(512,288));assert writer.isOpened()
 for i in range(n+1):
  raw=np.concatenate([f['obs/agentview_image'][i],f['obs/robot0_eye_in_hand_image'][i]],axis=1);rgb=raw[::-1]
  frame=np.zeros((288,512,3),np.uint8);frame[:256]=cv2.resize(rgb,(512,256),interpolation=cv2.INTER_NEAREST)
  phase='approach' if i<start else ('offset' if i<stop else ('grasp/lift' if i<place else 'place / audit'))
  cv2.putText(frame,f'{i}/{n} {times[i]-times[0]:.2f}s {phase} contact={int(contact[i])}',(4,276),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1);writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
  if i in selected:
   sheet.append(frame);cv2.imwrite(str(out/f'raw_cameras_{i:04d}.png'),cv2.cvtColor(raw,cv2.COLOR_RGB2BGR))
 writer.release();cv2.imwrite(str(out/'upright_review_sheet.png'),cv2.cvtColor(np.concatenate([np.concatenate(sheet[:3],axis=1),np.concatenate(sheet[3:],axis=1)],axis=0),cv2.COLOR_RGB2BGR))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(3,1,figsize=(9,8),sharex=True);t=times-times[0];ax[0].plot(t,xyz[:,2],label='EEF z');ax[0].plot(t,obj[:,2],label='Object z');ax[0].legend();ax[0].set_ylabel('World z (m)');ax[1].plot(t,a['left_finger_contact'][:],label='left pad');ax[1].plot(t,a['right_finger_contact'][:],label='right pad',ls='--');ax[1].legend();ax[1].set_ylabel('Contact audit');ax[2].plot(t,a['task_goal'][:],label='task goal');ax[2].plot(t,a['robot_contact_count'][:],label='robot contact count');ax[2].legend();ax[2].set_xlabel('Seconds');
 for axes in ax:
  for step in (start,stop,place,placement_return):axes.axvline(t[step],color='gray',alpha=.4,ls=':')
 fig.tight_layout();fig.savefig(out/'physical_audit_curves.png',dpi=140);plt.close(fig)
 report['display_transform']='Review video/sheet only: vertically reverse original OpenGL pixels, 2x nearest enlarge, overlay audit text. Original HDF5 untouched.'
 (out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
