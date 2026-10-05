"""Bounded CPU-only inspection of frozen trial004; no replay or labels."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path('/data/guanchenhao/ts_bpp/audit/recovery_transport_drop_trial_20261001T110620Z')
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
policy_path = Path('/data/guanchenhao/ts_bpp/data/recovery/recovery_transport_drop_trial_20261001T110620Z/trial_004/trajectory.hdf5')
audit_path = root / 'trial_004/audit.hdf5'
old_path = Path('/data/guanchenhao/ts_bpp/data/recovery/recovery_first_trial_20261001T055447Z_protocol_v2/trial_003/trajectory.hdf5')
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
events = [json.loads(line) for line in (root/'trial_004/events.jsonl').read_text().splitlines()]
call = next(e for e in events if e['event'] == 'native_call_end' and e['phase'] == 'retry_grasp')
start, end = call['start_action_index'], call['end_action_index']
indices = sorted(set([250, 260, start] + np.linspace(start + 1, end, 9, dtype=int).tolist()))
report = {'kind': 'read_only_retry_review', 'script_sha256': digest(Path(__file__)),
          'inputs': {str(p): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in (policy_path, audit_path, old_path)},
          'native_call': call, 'frame_selection': '250/260/native retry start plus 9 evenly spaced real retry observations; no score or predicate filtering',
          'weak_labels_generated': False, 'bc_validity_assigned': False, 'frames': []}
with h5py.File(policy_path, 'r') as f, h5py.File(audit_path, 'r') as a, h5py.File(old_path, 'r') as previous:
    commands = f['actions'][start:end]
    contact = {key: a[key][start:end+1].astype(bool) for key in ('left_finger_contact', 'right_finger_contact', 'grasp_contact', 'task_goal', 'place_predicate')}
    xyz = f['obs/robot0_eef_pos'][start:end+1]
    obj = a['object_pose'][start:end+1, :3]
    report['retry'] = {
        'action_start_inclusive': start, 'action_end_exclusive': end, 'real_action_count': end-start,
        'observations_inclusive': [start, end],
        'gripper_commands_counts': {str(value): int((commands[:, -1] == value).sum()) for value in np.unique(commands[:, -1])},
        'first_closed_command_index': int(start + np.flatnonzero(commands[:, -1] > 0)[0]) if (commands[:, -1] > 0).any() else None,
        'last_action': commands[-1].tolist(),
        'eef_start_xyz': xyz[0].tolist(), 'eef_end_xyz': xyz[-1].tolist(),
        'object_start_xyz': obj[0].tolist(), 'object_end_xyz': obj[-1].tolist(),
        'eef_xyz_min': xyz.min(axis=0).tolist(), 'eef_xyz_max': xyz.max(axis=0).tolist(),
        'object_motion_from_retry_start_max_m': float(np.linalg.norm(obj-obj[0], axis=1).max()),
        'eef_object_distance_start_m': float(np.linalg.norm(xyz[0]-obj[0])),
        'eef_object_distance_end_m': float(np.linalg.norm(xyz[-1]-obj[-1])),
        'true_observation_counts': {key: int(value.sum()) for key, value in contact.items()},
        'last_controller_goal_pos': a['controller_goal_pos'][end-1].tolist(),
        'last_controller_goal_ori': a['controller_goal_ori'][end-1].tolist(),
        'limitation': 'Top-level native Grasp returns False. Inner native controller target/return branch was not separately instrumented; geometry or timeout cause cannot be established solely from this summary.'}
    report['rgb_prefix_differences'] = {}
    for key in ('agentview_image', 'robot0_eye_in_hand_image'):
        unequal, channel_count, max_error, total_error = [], 0, 0, 0
        for index in range(251):
            delta = np.abs(f['obs/'+key][index].astype(np.int16)-previous['obs/'+key][index].astype(np.int16))
            if delta.any(): unequal.append(index)
            channel_count += int(np.count_nonzero(delta))
            max_error = max(max_error, int(delta.max()))
            total_error += int(delta.sum())
        denominator = 251 * int(np.prod(f['obs/'+key].shape[1:]))
        report['rgb_prefix_differences'][key] = {'observations_checked': 251, 'different_observation_count': len(unequal),
            'first_difference': unequal[0] if unequal else None, 'max_channel_absolute_error': max_error,
            'different_channel_values': channel_count, 'total_channel_values': denominator,
            'mean_channel_absolute_error': total_error/denominator,
            'cause': 'not established; raw pixels not bitwise equal despite equal physical states/actions in independent prefix report'}
    fig, axes = plt.subplots(4, 3, figsize=(15, 11))
    for axis, index in zip(axes.flat, indices):
        cameras = [f['obs/'+key][index] for key in ('agentview_image', 'robot0_eye_in_hand_image')]
        axis.imshow(np.concatenate([raw[::-1] for raw in cameras], axis=1), interpolation='nearest')
        axis.axis('off')
        axis.set_title(f'obs {index}; t={float(f["observation_times"][index]):.3f}s; L/R={int(a["left_finger_contact"][index])}/{int(a["right_finger_contact"][index])}; goal={int(a["task_goal"][index])}', fontsize=9)
        report['frames'].append({'obs_index': index, 'sim_time': float(f['observation_times'][index]),
            'eef_xyz': f['obs/robot0_eef_pos'][index].tolist(), 'object_pose': a['object_pose'][index].tolist(),
            'raw_camera_sha256': [hashlib.sha256(raw.tobytes()).hexdigest() for raw in cameras]})
    fig.suptitle('Trial004 real retry: external | wrist; expert/audit review only, no W or BC qualification')
    fig.subplots_adjust(top=.94, bottom=.025, left=.02, right=.98, hspace=.25, wspace=.03)
    fig.savefig(out/'retry_both_cameras.png', dpi=120)
    plt.close(fig)
report['display_transform'] = 'Read only native RGB, vertical flip each camera, nearest rendering; no original data writes.'
report['output_png_sha256'] = digest(out/'retry_both_cameras.png')
(out/'retry_review.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({'output': str(out), 'retry': report['retry'], 'rgb': report['rgb_prefix_differences']}))
