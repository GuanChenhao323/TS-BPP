"""Offline P goal-predicate traces from unchanged original TRAIN/VAL demos.

Restore saved XML/states without executing actions or reading RGB. These are
native benchmark requirement diagnostics, not W labels or visibility evidence.
They do not certify all intermediate behavioral requirements or recovery data.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import json

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.data.collect_libero_recovery import sha256
from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets
from tools.data.prepare_original_physical_pilot import source_time_mapping
from tsbpp.causal_replay import CausalReplayContract
from tsbpp.hdf5_replay import episode_refs_from_manifests


def goal_atoms(goal):
    """Flatten conjunctions only; unsupported goal semantics remain explicit."""
    if not isinstance(goal, (list, tuple)) or not goal:
        raise ValueError('Require a nonempty native goal expression')
    if isinstance(goal[0], str):
        if goal[0] == 'and':
            atoms = [atom for child in goal[1:] for atom in goal_atoms(child)]
        elif goal[0] in {'or', 'not'} or not all(isinstance(value, str) for value in goal):
            raise ValueError('This P producer requires positive conjunctive goal atoms')
        else:
            atoms = [tuple(goal)]
    else:
        atoms = [atom for child in goal for atom in goal_atoms(child)]
    if len(set(atoms)) != len(atoms):
        raise ValueError('Repeated native goal atoms need an explicit semantic review')
    return atoms


def stable_predicates(values, frames=10):
    if values.dtype != np.bool_ or values.ndim != 2 or type(frames) is not int or frames < 1:
        raise ValueError('Require boolean native predicate rows and an explicit stable frame count')
    known = np.zeros_like(values)
    for index in range(frames - 1, len(values)):
        window = values[index - frames + 1:index + 1]
        known[index] = (window == values[index]).all(axis=0)
    return known


def prepare_task(selection, task_index, output, bpp_root, reconstruction_seed, asset_markers):
    receipt = selection['manifest_receipts'][task_index]
    manifest_path = Path(selection['manifest_paths'][task_index])
    if sha256(manifest_path) != receipt['manifest_sha256']:
        raise ValueError('Selected source manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if (manifest['task_uid'] != receipt['task_uid']
            or manifest['task_uid'] != selection['task_uids'][task_index]):
        raise ValueError('Selected task ordering differs from the source receipt')
    source = Path(manifest['canonical_path'])
    if sha256(source) != receipt['canonical_sha256_recorded']:
        raise ValueError('Selected canonical source changed')
    chosen = set(selection['train_episode_uids'] + selection['validation_episode_uids'])
    refs = [ref for ref in episode_refs_from_manifests([manifest]) if ref.episode_uid in chosen]
    if len(refs) != selection['expected_train_demos'] + selection['expected_val_demos']:
        raise ValueError('Require the complete selected native TRAIN/VAL pool')
    for role, field, count in (('train', 'train_episode_uids', selection['expected_train_demos']),
                              ('val', 'validation_episode_uids', selection['expected_val_demos'])):
        actual = {ref.episode_uid for ref in refs if ref.role == role}
        expected = {uid for uid in selection[field] if uid.startswith(manifest['task_uid'] + '::')}
        if len(actual) != count or actual != expected:
            raise ValueError('Selected episode identities disagree with their source roles')
    contract = CausalReplayContract(selection['causal_sidecar_manifest'],
                                    expected_sha256=selection['causal_sidecar_sha256'])
    from behavior_prompting.train_network.utils.libero_util import hdf5_to_bddl
    bddl = Path(hdf5_to_bddl(source))
    bddl_digest = sha256(bddl)
    wrapper, process_xml = load_environment_dependencies(bpp_root)
    task_dir = output / f'task_{task_index:04d}'
    task_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with h5py.File(source, 'r') as handle:
        for ref in refs:
            contract.validate_episode(ref)
            demo = handle[f'data/{ref.demo_key}']
            states, joints = np.asarray(demo['states']), np.asarray(demo['obs/joint_states'])
            query_indices, state_indices, error = source_time_mapping(states, joints)
            xml = demo.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode('utf8')
            xml, remaps = relocate_libero_assets(process_xml(xml, {}),
                bpp_root / 'deps/LIBERO/libero/libero/assets', markers=asset_markers)
            env = wrapper(bddl_file_name=str(bddl), use_camera_obs=False,
                has_renderer=False, has_offscreen_renderer=False, control_delta=True,
                control_freq=20, ignore_done=True, initialization_noise=None)
            try:
                # This seed initializes the restorer, not the original demonstrator.
                # Saved XML and physical states replace the initialized environment.
                env.seed(reconstruction_seed)
                env.env.reset()
                env.reset_from_xml_string(xml)
                env.sim.reset()
                if len(env.sim.get_state().flatten()) != states.shape[1]:
                    raise ValueError('Saved XML and physical state widths disagree')
                atoms = goal_atoms(env.env.parsed_problem['goal_state'])
                values = np.zeros((len(query_indices), len(atoms)), dtype=bool)
                for index, state_index in enumerate(state_indices):
                    raw = env.regenerate_obs_from_state(states[state_index])
                    if not np.allclose(raw['robot0_joint_pos'], joints[index], atol=1e-8, rtol=0):
                        raise ValueError('Restored native joints disagree with source observation')
                    values[index] = [bool(env.env._eval_predicate(list(atom))) for atom in atoms]
                    if bool(values[index].all()) != bool(env.env._check_success()):
                        raise ValueError('Atomic goal conjunction differs from actual native task success')
            finally:
                env.close()
            times = states[state_indices, 0]
            known = stable_predicates(values)
            path = task_dir / f'{ref.demo_key}.npz'
            np.savez_compressed(path, observation_index=query_indices, observation_time=times,
                predicate_values=values, predicate_known=known)
            row = dict(episode_uid=ref.episode_uid, role=ref.role, task_uid=ref.task_uid,
                source_path=str(source), source_sha256=receipt['canonical_sha256_recorded'],
                source_manifest_sha256=receipt['manifest_sha256'], bddl_path=str(bddl), bddl_sha256=sha256(bddl),
                atoms=atoms, arrays_path=str(path.relative_to(output)), arrays_sha256=sha256(path),
                joint_mapping_max_abs_error=error, rows=len(values), stable_positive=int((known & values).sum()),
                stable_negative=int((known & ~values).sum()),
                terminal_all_goals_stable=bool((known[-1] & values[-1]).all()), asset_remaps=remaps,
                reconstruction_seed=reconstruction_seed, source_seed_required=False)
            rows.append(row)
            with (output / 'episodes.jsonl').open('a', encoding='ascii', newline='\n') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print(json.dumps(dict(episode_uid=ref.episode_uid, stable_positive=row['stable_positive'],
                stable_negative=row['stable_negative']), allow_nan=False), flush=True)
            if len(rows) == 1:
                fig, axes = plt.subplots(len(atoms), 1, figsize=(10, 2 * len(atoms)), sharex=True, squeeze=False)
                for column, atom in enumerate(atoms):
                    axis = axes[column, 0]
                    axis.step(times, np.where(known[:, column], values[:, column], np.nan), where='post')
                    axis.set(ylabel=' '.join(atom), ylim=(-.1, 1.1), yticks=(0, 1))
                    axis.grid(alpha=.2)
                axes[-1, 0].set_xlabel('Actual saved-state physical clock (s)')
                fig.suptitle('Offline P native goal predicates; no policy performance claim')
                fig.tight_layout()
                fig.savefig(task_dir / 'predicate_support.png', dpi=140)
                plt.close(fig)
    if (sha256(source) != receipt['canonical_sha256_recorded']
            or sha256(manifest_path) != receipt['manifest_sha256'] or sha256(bddl) != bddl_digest):
        raise ValueError('Physical supervision source changed during extraction')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True, type=Path)
    parser.add_argument('--bpp-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--task-indices', required=True)
    parser.add_argument('--reconstruction-seed', required=True, type=int)
    parser.add_argument('--asset-marker', required=True, action='append')
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    if selection['time_protocol'] != 'r1_post_action':
        raise ValueError('Require the explicitly reviewed original R1 selection')
    indices = [int(value) for value in args.task_indices.split(',')]
    if not indices or len(set(indices)) != len(indices) or any(not 0 <= index < len(selection['task_uids']) for index in indices):
        raise ValueError('Require unique actual selected task indices')
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(schema='tsbpp-native-goal-predicate-P-1', status='running',
        approval_id='A03-user-20261002-P-diagnostic', label_source='privileged_offline',
        selection_path=str(args.selection), selection_sha256=sha256(args.selection),
        time_contract_sha256=selection['causal_sidecar_sha256'], stable_frames=10,
        semantics='Stable native conjunctive task-goal atoms only; no intermediate grasp/contact requirement claim',
        physical_mapping='source observation[t] -> saved state[t+1]; final observation unavailable',
        per_uid_pixel_time_verified=False, visual_observability_validated=False,
        new_executed_actions=0, rgb_payloads_read=False, test_sources_read=False,
        goal_predicates_are_policy_inputs=False, training_registered=False, task_indices=indices,
        producer_sha256=sha256(Path(__file__)), created_utc=datetime.now(timezone.utc).isoformat())
    protocol['reconstruction_seed'] = args.reconstruction_seed
    protocol['asset_markers'] = args.asset_marker
    protocol['reconstruction_seed_semantics'] = 'Restorer initialization only; saved XML/states define every labeled observation'
    (args.output / 'manifest.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='ascii')
    rows = [row for index in indices for row in prepare_task(selection, index, args.output, args.bpp_root,
        args.reconstruction_seed, args.asset_marker)]
    protocol.update(status='complete', episodes=len(rows), episodes_sha256=sha256(args.output / 'episodes.jsonl'))
    (args.output / 'manifest.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
