"""Relocation-aug data plumbing shared by the launchers (EXEC-FIX aug plumbing, Fable 2026-10-20 b; runbook addition
b): tools/ksp11/train_ksp11.py (with labels) and tools/ksp9/train_ksp9.py (baselines BPP R1@256 / M0_tempo, no labels).
Moved here unchanged from train_ksp11.py, which re-exports every name. Loaded BY PATH (implementation/ksp shadows
tools/ksp as the package `ksp`): see load_aug_data() in the launchers. Prepare-time only; numpy / h5py / omegaconf
imported lazily.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LABELS_FILE = Path(__file__).resolve().parents[1] / 'ksp11' / 'labels.py'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def _labels_module():
    """tools/ksp11/labels.py by path under sys.modules['ksp11_labels'] (as train_ksp11._labels_module); only needed
    with --aug-labels-root."""
    import importlib.util
    name = 'ksp11_labels'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, LABELS_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ relocation-aug data
# EXEC-FIX aug plumbing (Fable 2026-10-20 b; runbook addition b). --aug-root ROOT mirrors the canonical layout:
# <ROOT>/<path of a selected task's canonical HDF5 relative to the canonical root>(.manifest.json) are the aug episodes
# of that TRAIN task (tools/ksp11/gen_aug_demos.py write_task). Without --aug-root nothing below runs and the resolved
# config is the unchanged one (tests: implementation/ksp11/tests/test_aug_plumbing.py).
AUG_DEFAULT_QUERY_FRAC = AUG_DEFAULT_PROMPT_FRAC = 0.5
AUG_CANONICAL_ROOT = '/data/guanchenhao/ts_bpp/data/canonical'   # used only when the yaml has no image_root_map
AUG_HELDOUT_VIEW = 'libero_goal_chain_selected_view'             # the held-out Chain tasks (gen_aug_demos refuses them)
AUG_KIND = 'k11_relocation_aug'
AUG_LABELS_ROOT_KEY9 = 'ksp11_aug_labels_root'   # = ksp11.data.AUG_LABELS_ROOT_KEY9
AUG_IMAGE_MAP_KEY9 = 'aug_image_root_map'        # read by ksp9.imagesrc.image_root_maps
AUG_TIME_EVIDENCE_TYPE = 'k11_relocation_aug_time_v1'   # = tsbpp.aug_time_contract (imports numpy only, kept by value)
AUG_TIME_SCHEMA = 'tsbpp-aug-time-indices-1'


def aug_time_convention(h5_path, demo_keys, lengths) -> str:
    """'obs_after_action' / 'obs_before_action' of the demos of one aug HDF5 (all must agree), by the rule of
    tools/data256/render_core.post_action_mapping (= tools/ksp11/gen_k11_labels.py): joint_states[:-1] == states[1:, 1:8]
    <=> obs[t] was stored AFTER action t. gen_aug_demos.rollout stores obs BEFORE env.step -> expected obs_before_action.
    Also checks every demo's action count against the manifest length."""
    import h5py
    import numpy as np
    found = set()
    with h5py.File(h5_path, 'r') as f:
        for key, length in zip(demo_keys, lengths):
            g = f[f'data/{key}']
            states = np.asarray(g['states'])
            joints = np.asarray(g['obs/joint_states']) if 'obs/joint_states' in g else None
            if len(g['actions']) != int(length):
                raise ValueError(f'{h5_path} {key}: {len(g["actions"])} actions, manifest length {length}')
            post = bool(joints is not None and len(states) == len(joints) and len(states) > 2
                        and np.max(np.abs(joints[:-1] - states[1:, 1:8])) < 1e-6)
            found.add('obs_after_action' if post else 'obs_before_action')
    if len(found) != 1:
        raise ValueError(f'{h5_path}: demos with different time layouts {sorted(found)}')
    return found.pop()


def _aug_frac(value, default, flag):
    v = default if value is None else float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f'{flag} must be in [0, 1], got {v}')
    return v


def aug_plumbing(args, run: dict, selected: dict, labels: dict, detect=aug_time_convention) -> dict:
    """--aug-root and friends -> the aug plan (no file written; {} without --aug-root). Per selected TRAIN task whose
    <aug-root>/<rel>.manifest.json exists: its episodes (role train, task_uid::demo_key, numeric demo keys outside the
    natural UIDs, aug_of = a SELECTED natural train demo of the task), the aug HDF5 (+ its 256 twin under --aug-256-root
    when the yaml maps images to 256), the time layout of its demos (detect), and - with labels on - a label file for
    every aug episode under --aug-labels-root (each uid in exactly one of the two label roots). Any aug manifest under
    --aug-root of a task outside the selection that is a held-out / test task is an error (the generator refuses them;
    this re-checks it); other unselected ones (another suite) are listed as ignored."""
    root = getattr(args, 'aug_root', None)
    extra = {k: getattr(args, k, None) for k in ('aug_256_root', 'aug_labels_root', 'aug_query_frac', 'aug_prompt_frac',
                                                   'aug_epoch_rows', 'aug_normalizer', 'aug_task_weight')}
    if root is None:
        given = sorted(k for k, v in extra.items() if v is not None)
        if given:
            raise ValueError(f'{["--" + k.replace("_", "-") for k in given]} need --aug-root')
        return {}
    root = Path(str(root)).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'--aug-root {root} is not a directory')
    qf = _aug_frac(extra['aug_query_frac'], AUG_DEFAULT_QUERY_FRAC, '--aug-query-frac')
    pf = _aug_frac(extra['aug_prompt_frac'], AUG_DEFAULT_PROMPT_FRAC, '--aug-prompt-frac')
    data = run.get('data') or {}
    base_map = data.get('image_root_map')
    canon_root = Path(str(base_map['from'] if base_map else AUG_CANONICAL_ROOT)).resolve()
    root256 = extra['aug_256_root']
    if base_map:
        if root256 is None:          # default: the sibling '<basename of image_root_map.to>_aug' (canonical_256_aug)
            root256 = root.parent / (Path(str(base_map['to'])).name + '_aug')
        root256 = Path(str(root256)).expanduser().resolve()
        if not root256.is_dir():
            raise FileNotFoundError(f'aug 256 root {root256} is not a directory (pass --aug-256-root)')
    elif root256 is not None:
        raise ValueError('--aug-256-root given but the yaml has no image_root_map (128 px images)')
    labels_root = extra['aug_labels_root']
    if labels and labels_root is None:
        raise ValueError('labels are on (--labels-root): the aug episodes need --aug-labels-root')
    if not labels and labels_root is not None:
        raise ValueError('--aug-labels-root needs the labels of the originals (--labels-root)')
    if labels_root is not None:
        labels_root = Path(str(labels_root)).expanduser().resolve()
        if not labels_root.is_dir():
            raise FileNotFoundError(f'--aug-labels-root {labels_root} is not a directory')
    selected_train = set(selected['train_episode_uids'])
    files, counts, without, used = [], {}, [], set()
    for task_uid, mpath in zip(selected['task_uids'], selected['manifest_paths']):
        rec = json.loads(Path(mpath).read_text())
        canonical = Path(rec.get('canonical_path') or rec['canonical']['path']).resolve()
        try:
            rel = canonical.relative_to(canon_root)
        except ValueError:
            raise ValueError(f'{canonical} is not under the canonical root {canon_root}') from None
        natural = {e['demo_key']: e for e in rec['episodes']}
        sources = {e['demo_key'] for e in rec['episodes'] if e['role'] == 'train' and e['episode_uid'] in selected_train}
        n_orig = sum(e['episode_uid'] in selected_train for e in rec['episodes'])
        aug_manifest = root / (str(rel) + '.manifest.json')
        if not aug_manifest.is_file():
            without.append(task_uid)
            counts[task_uid] = dict(orig=n_orig, aug=0)
            continue
        used.add(aug_manifest.resolve())
        m = json.loads(aug_manifest.read_text())
        h5 = Path(m.get('canonical_path') or m['canonical']['path']).resolve()
        if (m.get('task_uid') != task_uid or not isinstance(m.get('aug'), dict)
                or Path(m['aug']['source_canonical']).resolve() != canonical or h5 != (root / rel).resolve()
                or not h5.is_file() or AUG_HELDOUT_VIEW + '/' in str(h5) or m.get('split', 'train') != 'train'
                or m.get('status') != 'success' or m.get('verified') is not True
                or m.get('canonical_published') is not True or m.get('language') != rec.get('language')):
            raise ValueError(f'{aug_manifest}: not a relocation-aug manifest of train task {task_uid!r} '
                             f'(task / aug record / source / HDF5 path / split / status / language)')
        uids, keys, lengths = [], [], []
        for e in m['episodes']:
            uid, key = e['episode_uid'], e['demo_key']
            if (e['role'] != 'train' or uid != f'{task_uid}::{key}' or key in natural
                    or e.get('aug_of') not in sources or int(e['length']) < 2):
                raise ValueError(f'{aug_manifest}: episode {uid!r} must be a new train-role {task_uid}::<demo key> '
                                 f'(length >= 2) whose aug_of is a selected train demo of the task (got '
                                 f'aug_of={e.get("aug_of")!r})')
            uids.append(uid)
            keys.append(key)
            lengths.append(int(e['length']))
        if not uids or len(set(uids)) != len(uids):
            raise ValueError(f'{aug_manifest}: no or duplicate aug episodes')
        if root256 is not None and not (root256 / rel).is_file():
            raise FileNotFoundError(f'no 256 render of {h5} at {root256 / rel} (tools/data256/render256.py --files)')
        st = h5.stat()
        files.append(dict(task_uid=task_uid, rel=rel.as_posix(), aug_manifest=str(aug_manifest.resolve()),
                          aug_manifest_sha256=sha(aug_manifest), canonical_path=str(h5),
                          source_stat=dict(size_bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns)),
                          time_convention=detect(str(h5), keys, lengths), episode_uids=uids,
                          aug_of=sorted({e['aug_of'] for e in m['episodes']})))
        counts[task_uid] = dict(orig=n_orig, aug=len(uids))
    if not files:
        raise FileNotFoundError(f'--aug-root {root}: no aug manifest for any selected train task')
    tasks = set(selected['task_uids'])
    ignored = []
    for mf in sorted(root.rglob('*.manifest.json')):
        if mf.resolve() in used:
            continue
        m = json.loads(mf.read_text())
        if m.get('task_uid') in tasks or AUG_HELDOUT_VIEW + '/' in str(mf) or m.get('split', 'train') != 'train':
            raise ValueError(f'{mf}: aug manifest of a held-out / test task or at an unexpected path for a selected '
                             'task - held-out tasks must never get aug episodes')
        ignored.append(str(mf))
    all_uids = [u for f in files for u in f['episode_uids']]
    if len(set(all_uids)) != len(all_uids) or set(all_uids) & selected_train:
        raise ValueError('aug episode UIDs collide with each other or with the natural training episodes')
    if labels_root is not None:
        store = _labels_module().MultiRootLabelStore([labels['path'], labels_root])
        missing = store.missing(all_uids + [str(u) for u in selected['train_episode_uids']])
        if missing:
            raise FileNotFoundError(f'labels: {len(missing)} training episodes have no label file in exactly one of '
                                    f'{labels["path"]} / {labels_root} (e.g. {missing[:5]})')
    return dict(aug_root=str(root), aug_256_root=None if root256 is None else str(root256),
                aug_labels_root=None if labels_root is None else str(labels_root), aug_query_frac=qf,
                aug_prompt_frac=pf, aug_epoch_rows=extra['aug_epoch_rows'] or 'natural',
                aug_task_weight=extra['aug_task_weight'],
                normalizer_episodes=extra['aug_normalizer'] or 'natural', canonical_root=str(canon_root),
                files=files, counts=counts, tasks_without_aug=without, ignored_manifests=ignored,
                n_aug_episodes=len(all_uids),
                pairing=('an aug episode may be paired with its own source demo (different episode UID: the '
                         'relocated layout is exactly the "image unreliable, R reliable" case); only the same UID is '
                         'excluded, as for originals'),
                sidecar=('aug episodes are outside the reviewed natural causal sidecar (it still covers every '
                         'original); their R1 time indices come from the run-local k11_relocation_aug_time_v1 bundle '
                         '(tsbpp.aug_time_contract, layout detected per file), united with it via '
                         'extra_causal_sidecars; expected_train_demos counts originals only'))


def write_aug_files(aug: dict, out: Path) -> dict:
    """After the run directory exists: per aug file a derived manifest (the aug manifest + ksp_generated / split train /
    ksp_data_kind, so CanonicalLiberoDataset loads it as generated train data; the original's path + sha256 recorded)
    and one aug time bundle -> the dataset keys {generated_manifest_paths, generated_train_episode_uids,
    extra_causal_sidecars} (path + sha256 pinned) and their receipts."""
    d = out / 'aug'
    d.mkdir()
    pinned, receipts, bundle_files = [], [], []
    for i, f in enumerate(aug['files']):
        raw = Path(f['aug_manifest']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != f['aug_manifest_sha256']:
            raise ValueError(f"{f['aug_manifest']} changed during preparation")
        m = json.loads(raw)
        m.update(ksp_generated=True, split='train', canonical_path=f['canonical_path'],
                 aug_source_manifest=dict(path=f['aug_manifest'], sha256=f['aug_manifest_sha256']))
        if isinstance(m.get('canonical'), dict):
            m['canonical'] = dict(m['canonical'], path=f['canonical_path'], sha256=None)
        m['episodes'] = [dict(e, ksp_data_kind=AUG_KIND) for e in m['episodes']]
        p = d / f"{i:02d}_{f['rel'].replace('/', '__')}.manifest.json"
        body = (json.dumps(m, indent=1) + '\n').encode()
        p.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        pinned.append(dict(path=str(p), sha256=digest))
        bundle_files.append(dict(manifest_path=str(p), manifest_sha256=digest, canonical_path=f['canonical_path'],
                                 source_stat=f['source_stat'], time_convention=f['time_convention']))
        receipts.append(dict(task_uid=f['task_uid'], aug_manifest=f['aug_manifest'],
                             aug_manifest_sha256=f['aug_manifest_sha256'], derived_manifest=str(p),
                             derived_manifest_sha256=digest, canonical_path=f['canonical_path'],
                             time_convention=f['time_convention'], n_episodes=len(f['episode_uids'])))
    bundle = dict(schema_version=AUG_TIME_SCHEMA, status='complete', evidence_type=AUG_TIME_EVIDENCE_TYPE,
                  semantic_labels_generated=False, created_utc=utc(), files=bundle_files,
                  episode_count=sum(len(f['episode_uids']) for f in aug['files']),
                  protocol_assumption=('time layout per aug file detected at preparation (joint_states[:-1] == '
                                       'states[1:, 1:8] <=> obs after action); obs_before_action pairs obs t with '
                                       'action t (L steps), obs_after_action = the natural post-action indices'))
    bp = d / 'aug_time_bundle.json'
    body = (json.dumps(bundle, indent=1) + '\n').encode()
    bp.write_bytes(body)
    bsha = hashlib.sha256(body).hexdigest()
    keys = dict(generated_manifest_paths=pinned,
                generated_train_episode_uids=[u for f in aug['files'] for u in f['episode_uids']],
                extra_causal_sidecars=[dict(manifest=str(bp), sha256=bsha)])
    return dict(keys=keys, manifests=receipts, time_bundle=dict(path=str(bp), sha256=bsha))


def aug_protocol(aug: dict, written: dict) -> dict:
    """The aug record of training_state.protocol / preparation.json (knobs, roots, manifests + sha256, counts)."""
    out = {k: aug[k] for k in ('aug_root', 'aug_256_root', 'aug_labels_root', 'aug_query_frac', 'aug_prompt_frac',
                               'aug_epoch_rows', 'aug_task_weight', 'normalizer_episodes', 'canonical_root', 'counts',
                               'tasks_without_aug', 'ignored_manifests', 'n_aug_episodes', 'pairing', 'sidecar')}
    out.update(manifests=written['manifests'], time_bundle=written['time_bundle'])
    return out


def apply_aug(cfg, aug: dict, written: dict) -> None:
    """The aug keys of the resolved config (no-op for aug == {}): cfg.task.dataset generated_* / extra_causal_sidecars
    / aug_query_frac / aug_prompt_frac / aug_epoch_rows / normalizer_episodes, cfg.ksp9_data aug_image_root_map /
    ksp11_aug_labels_root, cfg.training_state.protocol.aug."""
    if not aug:
        return
    from omegaconf import open_dict
    with open_dict(cfg):
        data = cfg.task.dataset
        for key, value in written['keys'].items():
            if data.get(key) is not None:
                raise ValueError(f'task.dataset.{key} is already set: aug data cannot be combined with it')
            data[key] = value
        data.aug_query_frac = aug['aug_query_frac']
        data.aug_prompt_frac = aug['aug_prompt_frac']
        data.aug_epoch_rows = aug['aug_epoch_rows']
        if aug['aug_task_weight'] is not None:      # Screen D amendment (Fable 2026-10-20 08:01)
            data.aug_task_weight = aug['aug_task_weight']
        data.normalizer_episodes = aug['normalizer_episodes']
        if aug['aug_256_root'] is not None:
            cfg.ksp9_data[AUG_IMAGE_MAP_KEY9] = {'from': aug['aug_root'], 'to': aug['aug_256_root']}
        if aug['aug_labels_root'] is not None:
            cfg.ksp9_data[AUG_LABELS_ROOT_KEY9] = aug['aug_labels_root']
        cfg.training_state.protocol['aug'] = aug_protocol(aug, written)


AUG_ARGS = ('aug_root', 'aug_256_root', 'aug_labels_root', 'aug_query_frac', 'aug_prompt_frac', 'aug_epoch_rows',
            'aug_task_weight', 'aug_normalizer')


def add_aug_arguments(parser, labels: bool = True):
    """The --aug-* flags (all default None = absent); labels=False (train_ksp9: no simulator labels) omits
    --aug-labels-root."""
    # EXEC-FIX aug plumbing (Fable 2026-10-20 b): every aug flag defaults to None (= absent); without --aug-root the
    # others are errors and the run is the unchanged one
    parser.add_argument('--aug-root', type=Path, default=None,
                        help='relocation-aug data root mirroring the canonical layout (<root>/<rel>.hdf5 + '
                             '.manifest.json per TRAIN task, tools/ksp11/gen_aug_demos.py); adds those episodes')
    parser.add_argument('--aug-256-root', type=Path, default=None,
                        help="256 renders of the aug files (default: the sibling '<basename of image_root_map.to>_aug' "
                             'of --aug-root, i.e. canonical_256_aug)')
    if labels:
        parser.add_argument('--aug-labels-root', type=Path, default=None,
                            help='simulator labels of the aug episodes (required with --labels-root)')
    parser.add_argument('--aug-query-frac', type=float, default=None,
                        help=f'P(query row from the aug pool) per task with both pools (default {AUG_DEFAULT_QUERY_FRAC})')
    parser.add_argument('--aug-prompt-frac', type=float, default=None,
                        help=f'P(prompt from the aug pool) per task with both pools (default {AUG_DEFAULT_PROMPT_FRAC})')
    parser.add_argument('--aug-epoch-rows', choices=('natural', 'all'), default=None,
                        help='epoch length from the natural query rows (default natural: same steps as without aug) or '
                             'from all rows')
    parser.add_argument('--aug-task-weight', type=float, default=None,
                        help='tasks with an aug pool are drawn this many times as often (epoch length unchanged; '
                             'Fable 2026-10-20 Screen D amendment: 10)')
    parser.add_argument('--aug-normalizer', choices=('natural', 'all'), default=None,
                        help='fit the normalizer on the natural train episodes (default natural: the normalizer of the '
                             'run without aug) or on all of them')
    return parser
