"""CPU-only geometry audit from recorded states; no stepping, no RGB rendering."""
import collections,hashlib,json,os,pathlib,sys
import h5py,numpy as np
sys.path.insert(0,'/home/guanchenhao/TS_BPP/tools')
from collect_libero_recovery import native_import
root=pathlib.Path('/data/guanchenhao/ts_bpp/audit/recovery_first_trial_20261001T055447Z_protocol_v2');plan=json.loads((root/'fixed_plan.json').read_text());manifest=json.loads((root/'trial_003/manifest.json').read_text())
with h5py.File(root/'trial_003/audit.hdf5','r') as a:
 indices=[147,190,201,202,203,206,207,220,230,240,250,260];states=a['states'][indices];xml=a.attrs['model_file'];recorded_eef=a['eef_pos'][indices]
report={'input_audit_sha256':hashlib.sha256((root/'trial_003/audit.hdf5').read_bytes()).hexdigest(),'method':'Same BDDL/XML and recorded post-action qpos/qvel restored, mj_forward only; zero env.step calls, cameras and renderers disabled. Geometric contacts, not forces or weak training labels.','original_observation_indices':indices,'rows':[]}
with native_import(pathlib.Path('/home/guanchenhao/BPP')) as native:
 config=json.loads(json.dumps(manifest['native_env_info']))
 env=native.TASK_MAPPING[manifest['problem_info']['problem_name']](bddl_file_name=plan['task']['bddl_path'],**config,has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,ignore_done=True,reward_shaping=True,control_freq=20)
 try:
  env.reset_from_xml_string(xml)
  assert env.sim._render_context_offscreen is None
  for i,state in enumerate(states):
   native.set_sim_state_from_flattened_with_update(env,state)
   contacts=[]
   for contact in env.sim.data.contact[:env.sim.data.ncon]:
    names=[]
    for geom in (contact.geom1,contact.geom2):
     body=int(env.sim.model.geom_bodyid[geom]);names.append({'geom':env.sim.model.geom_id2name(int(geom)),'body':env.sim.model.body_id2name(body)})
    robot=any(any(part in ((item['geom'] or '')+' '+(item['body'] or '')) for part in ('robot0','gripper0')) for item in names)
    contacts.append({'pair':names,'distance_m':float(contact.dist),'robot_involved':robot})
   eef=native.get_robot_poses_at_current_state(env)[:3]
   report['rows'].append({'observation_index':indices[i],'contacts':contacts,'eef_restored_minus_recorded_m':(eef-recorded_eef[i]).tolist(),'qvel_norm':float(np.linalg.norm(env.sim.data.qvel))})
 finally:env.close()
counts=collections.Counter();robot_rows=[]
for row in report['rows']:
 robot=[c for c in row['contacts'] if c['robot_involved']]
 if robot:robot_rows.append(row['observation_index'])
 for c in robot:counts[tuple((item['geom'] or item['body']) for item in c['pair'])]+=1
report['summary']={'robot_contact_frame_count':len(robot_rows),'robot_contact_frame_indices':robot_rows,'robot_contact_pairs':[{'pair':list(k),'contact_point_records':v} for k,v in counts.items()],'max_eef_restore_difference_m':float(max(np.linalg.norm(r['eef_restored_minus_recorded_m']) for r in report['rows'])),'last_qvel_norm':report['rows'][-1]['qvel_norm'],'notes':'Contact geometry after forward is an offline audit. Controller torques and warm-start solver state are not serialized, so no contact-force/obstruction causality is inferred.'}
out=root/'validation/restored_contact_geometry.json';out.write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']))
