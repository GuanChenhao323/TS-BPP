"""Compare existing original RGB/proprio with saved-state renderings, without actions.

This bounded source diagnostic cannot label a missing physical endpoint or prove
visual observability. Inverse Euler geometry is only a cached-render candidate,
not a reconstructed full preceding physical state or a new training label.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import importlib.metadata
import json

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets
from tools.data.prepare_original_physical_pilot import source_time_mapping


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def image_error(actual, expected):
    if actual.shape != expected.shape or actual.dtype != np.uint8 or expected.dtype != np.uint8:
        raise ValueError('Require native equally shaped uint8 RGB arrays')
    delta = actual.astype(np.int16) - expected.astype(np.int16)
    return dict(mae=float(np.abs(delta).mean()),
        unequal_pixel_fraction=float(np.any(delta != 0, axis=-1).mean()),
        max_abs=int(np.abs(delta).max()))


def compare(raw, source):
    errors = {}
    for name, raw_name in (('joint_states', 'robot0_joint_pos'),
                           ('gripper_states', 'robot0_gripper_qpos'),
                           ('ee_pos', 'robot0_eef_pos')):
        actual, expected = np.asarray(raw[raw_name]), source[name]
        if (actual.shape != expected.shape or not np.isfinite(actual).all()
                or not np.isfinite(expected).all()):
            raise ValueError('Require finite shape-matched native proprioception')
        errors[name] = dict(max_abs=float(np.max(np.abs(actual - expected))))
    for name, raw_name in (('agentview_rgb', 'agentview_image'),
                           ('eye_in_hand_rgb', 'robot0_eye_in_hand_image')):
        errors[name] = dict(native=image_error(np.asarray(raw[raw_name]), source[name]),
            vertical_flip=image_error(np.asarray(raw[raw_name])[::-1], source[name]))
    return errors


def audit_episode(record, source_root, bpp_root, output):
    arrays_path = source_root / record['arrays_path']
    if digest(arrays_path) != record['arrays_sha256']:
        raise ValueError('Immutable predicate arrays changed')
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = {key: stored[key].copy() for key in stored.files}
    values = arrays['predicate_values']
    flips = np.flatnonzero(np.any(values[1:] != values[:-1], axis=1)) + 1
    if values.shape[1] != 1 or len(flips) != 1 or not bool(values[flips[0], 0]):
        raise ValueError('This bounded audit requires the actual monotone drawer source')
    flip = int(flips[0])
    prompt_before = (flip // 20) * 20
    prompt_after = prompt_before + 20
    indices = sorted({0, prompt_before, flip - 1, flip, prompt_after, len(values) - 1})
    if any(index < 0 or index >= len(values) for index in indices):
        raise ValueError('Requested real observation index has no restored physical state')
    source = Path(record['source_path'])
    bddl = Path(record['bddl_path'])
    if digest(source) != record['source_sha256'] or digest(bddl) != record['bddl_sha256']:
        raise ValueError('Immutable source or native task changed')
    wrapper, process_xml = load_environment_dependencies(bpp_root)
    rows, panels = [], []
    with h5py.File(source, 'r') as handle:
        demo_key = record['episode_uid'].rsplit('::', 1)[-1]
        demo = handle['data/' + demo_key]
        states = np.asarray(demo['states'])
        joints = np.asarray(demo['obs/joint_states'])
        _, state_indices, joint_error = source_time_mapping(states, joints)
        if (not np.array_equal(arrays['observation_index'], np.arange(len(state_indices)))
                or not np.array_equal(arrays['observation_time'], states[state_indices, 0])
                or arrays['predicate_values'].shape != (len(state_indices), 1)
                or arrays['predicate_known'].shape != (len(state_indices), 1)):
            raise ValueError('Predicate rows and clocks differ from exact original physical mapping')
        xml = demo.attrs['model_file']
        if isinstance(xml, bytes):
            xml = xml.decode('utf-8')
        xml, remaps = relocate_libero_assets(process_xml(xml, {}),
            bpp_root / 'deps/LIBERO/libero/libero/assets',
            markers=('/chiliocosm/assets/', '/libero/libero/assets/'))
        image_shape = demo['obs/agentview_rgb'].shape[1:]
        if image_shape != demo['obs/eye_in_hand_rgb'].shape[1:] or image_shape != (128, 128, 3):
            raise ValueError('Require the source native two-camera 128x128 RGB configuration')
        env = wrapper(bddl_file_name=str(bddl), use_camera_obs=True,
            has_renderer=False, has_offscreen_renderer=True, control_delta=True,
            control_freq=20, ignore_done=True, initialization_noise=None,
            camera_names=['robot0_eye_in_hand', 'agentview'],
            camera_heights=128, camera_widths=128, camera_depths=False)
        try:
            env.seed(record['reconstruction_seed'])
            env.env.reset()
            env.reset_from_xml_string(xml)
            env.sim.reset()
            model = env.sim.model._model
            if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
                raise ValueError('Cached geometry comparison requires native Euler integration')
            dt = float(model.opt.timestep)
            if not 0 < dt < 0.05 or len(env.sim.get_state().flatten()) != states.shape[1]:
                raise ValueError('Source physical dimensions or physics step disagree')
            scratch = mujoco.MjData(model)
            for index in indices:
                raw_source = {name: np.asarray(demo['obs/' + name][index]) for name in
                    ('joint_states', 'gripper_states', 'ee_pos', 'agentview_rgb', 'eye_in_hand_rgb')}
                state_index = int(state_indices[index])
                current = env.regenerate_obs_from_state(states[state_index])
                goal = bool(env.env._check_success())
                if goal != bool(values[index, 0]):
                    raise ValueError('Existing native predicate and actual restored state disagree')
                row = dict(observation_index=index, state_index=state_index,
                    physical_time=float(states[state_index, 0]), native_goal=goal,
                    stable_known=bool(arrays['predicate_known'][index, 0]),
                    current=compare(current, raw_source))
                current_images = {name: np.array(current[name], copy=True) for name in
                    ('agentview_image', 'robot0_eye_in_hand_image')}
                if row['current']['joint_states']['max_abs'] > 1e-8:
                    raise ValueError('Current source joints do not match the restored state')
                scratch.qpos[:] = env.sim.data.qpos
                if not np.array_equal(states[state_index, 1:1 + model.nq], env.sim.data.qpos):
                    raise ValueError('Saved flattened qpos layout differs from actual native state')
                mujoco.mj_integratePos(model, scratch.qpos, env.sim.data.qvel, -dt)
                cached_state = states[state_index].copy()
                cached_state[1:1 + model.nq] = scratch.qpos
                cached = env.regenerate_obs_from_state(cached_state)
                row['cached_geometry_candidate'] = compare(cached, raw_source)
                cached_images = {name: np.array(cached[name], copy=True) for name in current_images}
                previous = env.regenerate_obs_from_state(states[state_index - 1])
                row['previous_control_state'] = compare(previous, raw_source)
                rows.append(row)
                if index in {flip - 1, flip, prompt_after}:
                    panels.append((index, row['physical_time'], goal, raw_source,
                                   current_images, cached_images))
            # Restore the actual state, never leave the inverse geometry as physical truth.
            env.regenerate_obs_from_state(states[state_indices[indices[-1]]])
        finally:
            env.close()
        terminal_index = len(states) - 1
        terminal = {name: np.asarray(demo['obs/' + name][terminal_index]) for name in
            ('agentview_rgb', 'eye_in_hand_rgb')}
    fig, axes = plt.subplots(len(panels) + 1, 6, figsize=(12, 2.25 * (len(panels) + 1)))
    titles = ['Source agent', 'Current geometry', 'Cached candidate',
              'Source hand', 'Current geometry', 'Cached candidate']
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=9)
    for row_index, (index, time, goal, source_obs, current, cached) in enumerate(panels):
        images = [source_obs['agentview_rgb'], current['agentview_image'], cached['agentview_image'],
                  source_obs['eye_in_hand_rgb'], current['robot0_eye_in_hand_image'],
                  cached['robot0_eye_in_hand_image']]
        for axis, rgb in zip(axes[row_index], images):
            axis.imshow(rgb[::-1]); axis.set_xticks([]); axis.set_yticks([])
        axes[row_index, 0].set_ylabel(f'obs{index}, t={time:.2f}\nnative goal={int(goal)}', fontsize=9)
    for column, name in ((0, 'agentview_rgb'), (3, 'eye_in_hand_rgb')):
        axes[-1, column].imshow(terminal[name][::-1])
    axes[-1, 0].set_ylabel(f'obs{terminal_index}\nphysical truth missing', fontsize=9)
    for axis in axes[-1]:
        axis.set_xticks([]); axis.set_yticks([])
    for column in (1, 2, 4, 5):
        axes[-1, column].text(.5, .5, 'No saved successor state', ha='center', va='center', fontsize=9)
    fig.suptitle(f'{demo_key}: zero executed actions; display vertically flipped; metrics use native pixels')
    fig.tight_layout()
    plot_path = output / (demo_key + '_clock.png')
    fig.savefig(plot_path, dpi=140); plt.close(fig)
    if (digest(source) != record['source_sha256'] or digest(bddl) != record['bddl_sha256']
            or digest(arrays_path) != record['arrays_sha256']):
        raise ValueError('Original evidence changed during rendering')
    return dict(episode_uid=record['episode_uid'], role=record['role'], source_sha256=record['source_sha256'],
        arrays_sha256=record['arrays_sha256'], native_bddl_sha256=record['bddl_sha256'],
        joint_mapping_max_abs_error=joint_error, physics_step_seconds=dt, asset_remap_count=len(remaps),
        renderer_config=dict(camera_names=['robot0_eye_in_hand', 'agentview'], resolution=[128, 128],
            source_orientation_assumption='native OpenGL; flipped comparison separately reported',
            mujoco_version=importlib.metadata.version('mujoco'),
            robosuite_version=importlib.metadata.version('robosuite')),
        compared_observations=len(rows), final_source_observation_index=terminal_index,
        endpoint_physical_truth='missing_not_inferred', rows=rows,
        plot=plot_path.name, plot_sha256=digest(plot_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predicate-manifest', required=True, type=Path)
    parser.add_argument('--predicate-sha256', required=True)
    parser.add_argument('--bpp-root', required=True, type=Path)
    parser.add_argument('--episodes', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if digest(args.predicate_manifest) != args.predicate_sha256:
        raise ValueError('Original predicate manifest changed')
    manifest = json.loads(args.predicate_manifest.read_text())
    if manifest['status'] != 'complete' or manifest['new_executed_actions'] != 0:
        raise ValueError('Require existing completed offline source evidence')
    source_root = args.predicate_manifest.parent
    receipts = source_root / 'episodes.jsonl'
    if digest(receipts) != manifest['episodes_sha256']:
        raise ValueError('Original episode receipts changed')
    records = [json.loads(line) for line in receipts.read_text().splitlines()]
    requested = args.episodes.split(',')
    if not 1 <= len(requested) <= 3 or len(set(requested)) != len(requested):
        raise ValueError('Choose one to three unique original TRAIN/VAL episodes')
    chosen = [record for record in records if record['episode_uid'].rsplit('::', 1)[-1] in requested]
    if len(chosen) != len(requested) or any(record['role'] not in {'train', 'val'} for record in chosen):
        raise ValueError('Requested episodes differ from immutable TRAIN/VAL receipts')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema='tsbpp-original-observation-clock-audit-1',
        predicate_manifest_sha256=args.predicate_sha256, tool_sha256=digest(Path(__file__)),
        executed_actions=0, optimizer_steps=0, training_labels_modified=False,
        physical_availability_unchanged=True, observations=[])
    for record in chosen:
        observation = audit_episode(record, source_root, args.bpp_root, args.output)
        report['observations'].append(observation)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
        print(json.dumps(dict(episode_uid=observation['episode_uid'],
            compared_observations=observation['compared_observations'])), flush=True)
    report['status'] = 'complete'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
    print(json.dumps(dict(status='complete', output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
