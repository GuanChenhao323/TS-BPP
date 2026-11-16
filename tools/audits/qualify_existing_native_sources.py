"""Bounded read-only native-goal source qualification; no training sidecars.

Restores existing original TRAIN/VAL states without executing actions or reading
RGB. Summaries qualify source facts, not visual availability or model admission.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import json

import h5py
import numpy as np

from tools.data.collect_libero_recovery import sha256
from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets
from tools.data.prepare_native_predicate_supervision import goal_atoms, stable_predicates
from tools.data.prepare_original_physical_pilot import source_time_mapping
from tsbpp.instantaneous_condition_events import compile_instantaneous_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    inventory = json.loads(args.inventory.read_text())
    if (inventory['selection_sha256'] != sha256(args.selection)
            or inventory['metadata_only'] is not True or selection['suite'] != 'chain'):
        raise ValueError('Require unchanged actual Chain source inventory')
    if args.output.exists():
        raise ValueError('Preserve existing qualification reports')
    wrapper, process_xml = load_environment_dependencies(args.bpp_root)
    from behavior_prompting.train_network.utils.libero_util import hdf5_to_bddl
    report = dict(schema='tsbpp-existing-native-source-qualification-1',
        status='running', producer_sha256=sha256(Path(__file__)),
        selection_sha256=sha256(args.selection), inventory_sha256=sha256(args.inventory),
        executed_actions=0, optimizer_steps=0, training_labels_registered=False,
        reconstruction_seed=7, reconstruction_seed_semantics='Restorer initialization only; saved XML/states define native facts',
        RGB_read=False, visual_observability='unverified', model_admission='untested',
        scope='Fixed tasks167,200,310; first actual selected TRAIN and VAL each',
        episodes=[])
    for task_index in (167, 200, 310):
        info = inventory['rows'][task_index]
        if info['task_index'] != task_index:
            raise ValueError('Inventory task ordering changed')
        task_uid = selection['task_uids'][task_index]
        receipt = selection['manifest_receipts'][task_index]
        if info['task_uid'] != task_uid or receipt['task_uid'] != task_uid:
            raise ValueError('Inventory or source receipt belongs to another selected task')
        manifest_path = Path(selection['manifest_paths'][task_index])
        if sha256(manifest_path) != receipt['manifest_sha256']:
            raise ValueError('Selected canonical manifest changed')
        manifest = json.loads(manifest_path.read_text())
        source = Path(manifest['canonical_path'])
        bddl = Path(info['bddl_path'])
        if bddl != Path(hdf5_to_bddl(source)):
            raise ValueError('Inventory BDDL differs from the selected source native task')
        if (manifest['task_uid'] != task_uid or sha256(source) != receipt['canonical_sha256_recorded']
                or sha256(bddl) != info['bddl_sha256']):
            raise ValueError('Saved source or native task differs from pinned inventory')
        chosen = []
        for role, field in (('train', 'train_episode_uids'), ('val', 'validation_episode_uids')):
            uids = [uid for uid in selection[field] if uid.startswith(task_uid + '::')]
            if not uids:
                raise ValueError('Missing actual selected source role')
            chosen.append((role, uids[0]))
        with h5py.File(source, 'r') as handle:
            for role, uid in chosen:
                demo = handle['data/' + uid.rsplit('::', 1)[-1]]
                states = np.asarray(demo['states'])
                joints = np.asarray(demo['obs/joint_states'])
                query_indices, state_indices, error = source_time_mapping(states, joints)
                xml = demo.attrs['model_file']
                if isinstance(xml, bytes):
                    xml = xml.decode('utf8')
                xml, remaps = relocate_libero_assets(process_xml(xml, {}),
                    args.bpp_root / 'deps/LIBERO/libero/libero/assets',
                    markers=['/chiliocosm/assets/', '/libero/libero/assets/'])
                env = wrapper(bddl_file_name=str(bddl), use_camera_obs=False,
                    has_renderer=False, has_offscreen_renderer=False, control_delta=True,
                    control_freq=20, ignore_done=True, initialization_noise=None)
                try:
                    env.seed(7)
                    env.env.reset()
                    env.reset_from_xml_string(xml)
                    env.sim.reset()
                    if len(env.sim.get_state().flatten()) != states.shape[1]:
                        raise ValueError('Physical state width differs from restored XML')
                    atoms = goal_atoms(env.env.parsed_problem['goal_state'])
                    if [list(atom) for atom in atoms] != info['goal']:
                        raise ValueError('Restored native requirement differs from inventory')
                    values = np.zeros((len(query_indices), len(atoms)), dtype=bool)
                    for index, state_index in enumerate(state_indices):
                        raw = env.regenerate_obs_from_state(states[state_index])
                        if not np.allclose(raw['robot0_joint_pos'], joints[index], atol=1e-8, rtol=0):
                            raise ValueError('Restored native joints disagree with actual observation')
                        values[index] = [bool(env.env._eval_predicate(list(atom))) for atom in atoms]
                        if bool(values[index].all()) != bool(env.env._check_success()):
                            raise ValueError('Atomic native facts differ from actual conjunction success')
                finally:
                    env.close()
                times = states[state_indices, 0]
                annotation = compile_instantaneous_events(times, values, stable_predicates(values))
                native = []
                for column, atom in enumerate(atoms):
                    change = np.flatnonzero(values[1:, column] != values[:-1, column]) + 1
                    flips = [dict(bracket=[float(times[k - 1]), float(times[k])],
                        before=bool(values[k - 1, column]), after=bool(values[k, column]),
                        physical_end_fraction=float(times[k] / times[-1]),
                        seconds_before_physical_end=float(times[-1] - times[k])) for k in change]
                    native.append(dict(atom=list(atom), initially_true=bool(values[0, column]),
                        final_physical_true=bool(values[-1, column]),
                        true_rows=int(values[:, column].sum()), changes=flips))
                row = dict(task_index=task_index, episode_uid=uid, role=role,
                    source_path=str(source), source_sha256=receipt['canonical_sha256_recorded'],
                    bddl_path=str(bddl), bddl_sha256=info['bddl_sha256'],
                    physical_rows=len(values), source_observations=len(joints),
                    final_observation_physical_truth='missing_not_inferred',
                    joint_mapping_max_abs_error=error, asset_remap_count=len(remaps),
                    native_goal_conditions=native, unchanged_P_I_compiler_status=annotation['status'])
                if annotation['status'] == 'supported':
                    row['event_count'] = len(annotation['anchors'])
                    row['raw_event_brackets'] = annotation['intervals'].tolist()
                    row['observed_condition_patterns'] = annotation['patterns'].tolist()
                report['episodes'].append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
        if (sha256(source) != receipt['canonical_sha256_recorded']
                or sha256(manifest_path) != receipt['manifest_sha256']
                or sha256(bddl) != info['bddl_sha256']):
            raise ValueError('Bound source changed during read-only restoration')
    if (sha256(args.selection) != inventory['selection_sha256']
            or sha256(args.inventory) != report['inventory_sha256']):
        raise ValueError('Selection or metadata inventory changed during qualification')
    report['status'] = 'complete'
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
