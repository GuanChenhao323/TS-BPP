"""Final numerical cross-trial audit and upright human-review exports, CPU only."""
import hashlib,json,pathlib
import h5py,numpy as np,cv2
base=pathlib.Path('/data/guanchenhao/ts_bpp');tag='recovery_first_trial_20261001T055447Z';old=base/'audit'/f'{tag}_retry01';new=base/'audit'/f'{tag}_retry02';out=new/'validation'
plan=json.loads((new/'fixed_plan.json').read_text());report=json.loads((out/'validation.json').read_text())
checks={}
with h5py.File(base/'data/recovery'/f'{tag}_retry01'/'trial_001/trajectory.hdf5') as before,h5py.File(base/'data/recovery'/f'{tag}_retry02'/'trial_002/trajectory.hdf5') as after,h5py.File(old/'trial_001/audit.hdf5') as a,h5py.File(new/'trial_002/audit.hdf5') as b:
 for key in ('actions','abs_actions','action_times','observation_times','action_valid','obs/robot0_eef_pos','obs/robot0_eef_quat','obs/robot0_joint_pos','obs/robot0_gripper_qpos'):checks[key]=bool(np.array_equal(before[key][:],after[key][:]))
 for key in ('states','object_pose','grasp_contact','task_goal','controller_goal_pos','controller_goal_ori'):checks['audit/'+key]=bool(np.array_equal(a[key][:],b[key][:]))
 assert all(checks.values())
 report2={'schema':'tsbpp-recovery-engineering-validation-1','source_plan_sha256':hashlib.sha256((new/'fixed_plan.json').read_bytes()).hexdigest(),'trial_000':'headless keyboard import failed before env/action; preserved','trial_001':'181-action negative result, RGB invalid due GL lifecycle bug; preserved, excluded from use','trial_002':'GL lifecycle fixed; same 181 physical actions/lowdim states and same negative result; no intervention closure, no missed-grasp, no recovery success claimed','cross_trial_bitwise_equal':checks,'contact_audit_reference':str(old/'validation/restored_contact_geometry.json'),'contact_audit_applies_because_all_states_identical':True,'no_dataset_registration_or_training':True,'shared_methods':['BPP','TS-BPP'],'true_recovery_collected':False,'execution_continuity_numeric_checks':report,'output_scope':'single fixed train task/demo; engineering retries only; no outcome-based sample selection'}
 manifest=json.loads((new/'trial_002/manifest.json').read_text());config=manifest['native_env_info']['controller_configs'];report2['native_osc_config']=config
 report2['offset_first_command']=after['actions'][81].tolist();report2['offset_last_command']=after['actions'][-1].tolist();report2['offset_first_absolute_goal']=after['abs_actions'][81].tolist();report2['offset_last_absolute_goal']=after['abs_actions'][-1].tolist()
 report2['last_absolute_goal_minus_post_eef_m']=(after['abs_actions'][-1,:3]-after['obs/robot0_eef_pos'][-1]).tolist()
 # Upright is solely a documented human-review display transform, never source data.
 n=len(after['actions']);times=after['observation_times'][:];writer=cv2.VideoWriter(str(out/'upright_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(512,288));assert writer.isOpened()
 sheet=[]
 for i in range(n+1):
  rgb=np.concatenate([after['obs/agentview_image'][i][::-1],after['obs/robot0_eye_in_hand_image'][i][::-1]],axis=1)
  frame=np.zeros((288,512,3),np.uint8);frame[:256]=cv2.resize(rgb,(512,256),interpolation=cv2.INTER_NEAREST)
  cv2.putText(frame,f'obs {i}/{n}; {times[i]-times[0]:.2f}s; open gripper; display flipped',(4,276),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1)
  writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
  if i in (0,81,82,106,131,181):sheet.append(frame)
 writer.release();image=np.concatenate([np.concatenate(sheet[:3],axis=1),np.concatenate(sheet[3:],axis=1)],axis=0);cv2.imwrite(str(out/'upright_review_sheet.png'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
 report2['display_transform']='For upright_review files only: reverse image row axis (OpenGL->human-view orientation), nearest-neighbor 2x enlarge, label. HDF5 bytes untouched.'
 report2['sampled_frame_visual_review']='Human/agent inspected raw 0,81,82,106,131,181: recognizable scene and both cameras, no colored noise or black stripes after GL lifecycle fix. Not a semantic grasp/success label.'
 report2['diagnosis']='Position error decreased 20mm -> 2.26665mm, last20 range 2.26665..2.29706mm. Rotation always below 0.05rad. Native command formula and absolute conversion exact. No robot contacts in restored geometry; controller approaches a small tracking residual over this finite window, not proof of an unreachable state. No control/scientific thresholds changed to force acceptance.'
 report2['input_source_bytes']=sum(p.stat().st_size for parent in (base/'data/recovery'/tag,base/'data/recovery'/f'{tag}_retry01',base/'data/recovery'/f'{tag}_retry02',base/'audit'/tag,old,new) if parent.exists() for p in parent.rglob('*') if p.is_file())
 assert report2['input_source_bytes']<1_000_000_000
 (out/'engineering_summary.json').write_text(json.dumps(report2,indent=2));print(json.dumps({k:report2[k] for k in ('cross_trial_bitwise_equal','offset_first_command','offset_last_command','offset_last_absolute_goal','last_absolute_goal_minus_post_eef_m','input_source_bytes','diagnosis')}))
