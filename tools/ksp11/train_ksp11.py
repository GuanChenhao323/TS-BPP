"""Prepare and run one KSP v11 run on LIBERO-Gen from a config in implementation/ksp11/configs/ (adaptation of
tools/ksp10/train_ksp10.py to the ksp11 policy / dataset / config).

Same data, split (R1 low-data selection), shared-prompt batching (no self-pairing), official epochs / optimizer / batch /
EMA / bf16 / cosine warm-up and seed (0) as the BPP R1 baseline and the ksp10 runs. Differences are the model
(ksp11.policy: the L2 fast path + the v11 slow pathway) and the ksp11 workspace (ksp11.data.KSP11Dataset batches with the
ksp11_kf key-frame block; the Stage 0 -> v11 warm start); Stage 1 loss = L_diff only. In-training rollouts are disabled;
the EMA weights of every epoch are saved (checkpoints/epoch_XXXX_ema.ckpt) and the checkpoint is selected OFFLINE by
unseen_test_mean_score with tools/ksp/eval_run.py (BPP / PACE rule).
slow: on - the frozen spatial backbone's weights file (timm format) is pinned at preparation: --spatial-weights, else
the config's spatial_weights, else $KSP11_SPATIAL_WEIGHTS (a file, or a directory holding model.safetensors /
pytorch_model.bin) -> its absolute path in the resolved config, its sha256 in preparation.json and the training-state
protocol. A path naming the other DINO family than spatial_backbone is refused.
v11.2 readout_offset on (ksp11_chain_aux_v112): the CONSTANT agentview camera is pinned the same way - --corr-camera,
else the yaml's corr_camera against the working directory -> its absolute path in the resolved config, its sha256 in
preparation.json and the training-state protocol (tools/ksp11/labels.py camera --root LABELS --out FILE writes it).

Usage (preparation, CPU):
  python tools/ksp11/train_ksp11.py --config ksp11_chain --suite chain --out RUN_DIR \
      --bpp-root $BPP_ROOT --plan PLAN.json --sidecar SIDECAR.json --data-root $DATA256 [--world-size 6] \
      --init-checkpoint STAGE0.ckpt [--stop-after-epoch 2] [--spatial-weights WEIGHTS] \
      [--labels-root LABELS] [--corr-camera CAMERA.npz]
      [--aug-root CANONICAL_AUG [--aug-256-root CANONICAL_256_AUG] [--aug-labels-root LABELS_AUG]
       [--aug-query-frac 0.5] [--aug-prompt-frac 0.5]]       (relocation-aug episodes, runbook addition b)
  python tools/ksp11/train_ksp11.py --config ksp11_bpp_regression --suite chain --out RUN_DIR ... (no init)
Stage 0 is ksp9's (tools/ksp9/train_ksp9.py --config ksp9_stage0); v11 only starts from it.
Worker (one per rank, launched with accelerate like R1):
  python tools/ksp11/train_ksp11.py --worker --out RUN_DIR
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / 'implementation' / 'ksp11' / 'configs'


def _load_train_ksp():
    import importlib.util
    path = REPO / 'tools' / 'ksp' / 'train_ksp.py'
    spec = importlib.util.spec_from_file_location('ksp_train_launcher_k11', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tk = _load_train_ksp()
_paths_for_import, sha, utc, worker, write_json = _tk._paths_for_import, _tk.sha, _tk.utc, _tk.worker, _tk.write_json

KSP11_WORKSPACE = 'ksp11.workspace.KSP11TrainPolicyWorkspace'
KSP11_POLICY = 'ksp11.policy.KSP11Policy'
KSP11_ENCODER = 'ksp11.policy.KSP11ObsEncoder'
WEIGHTS_ENV = 'KSP11_SPATIAL_WEIGHTS'
# = ksp11.spatial.WEIGHT_FILES (that module imports torch; the launcher must not)
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'open_clip_pytorch_model.bin')
BACKBONE_FAMILY = dict(dinov3_b16='dinov3', dinov2_b14='dinov2')


def load_run_config(name_or_path) -> dict:
    import yaml
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f'{name_or_path}.yaml'
    cfg = yaml.safe_load(p.read_text())
    for key in ('name', 'stage', 'encoder', 'train', 'data'):
        if key not in cfg:
            raise ValueError(f'{p}: missing key {key}')
    cfg['_path'] = str(p)
    return cfg


def apply_checkpoint_policy(cfg):
    """As tools/ksp7/train_ksp7.py: rollouts/validation off -> monitor train_loss (no top-k manager, no
    UnboundLocalError), latest.ckpt + per-epoch EMA checkpoints are written."""
    cfg.checkpoint.topk.monitor_key = 'train_loss'
    cfg.checkpoint.topk.mode = 'min'
    cfg.checkpoint.topk.k = 1


def check_run_config(run: dict, args) -> None:
    """ksp10's launcher rules on the ksp10 view of the v11 config (BPP regression: R1 batch stream, no init; world
    branch: Stage 0 init, masks, world image, query masks) + the yaml's suite must be --suite."""
    _paths_for_import(REPO)
    from ksp10 import config as C10
    from ksp11 import config as C
    enc = C.resolve(run['encoder'])
    train = C.resolve_train(run['train'])
    if int(run['stage']) != int(train['stage']):
        raise ValueError('config stage and train.stage differ')
    suite = getattr(args, 'suite', None)
    if run.get('suite') and suite and run['suite'] != suite:
        # a Combination run of a Chain config would silently take the Chain epochs / init rule  # FABLE-REVIEW
        raise ValueError(f"{run['name']} is a {run['suite']} config but --suite {suite} was given (use the "
                         f"{suite} copy of the config)")
    data = run['data']
    view = C.ksp10_view(enc)
    if C10.is_bpp_equivalent(view):
        if C.slow_enabled(enc):
            raise ValueError('the BPP regression has no slow pathway (slow: off)')
        if data.get('partner') or data.get('masks') or float((data.get('aug') or {}).get('p_aug', 0.5)) > 0:
            raise ValueError('ksp11_bpp_regression must reproduce the R1 batch stream: no augmentation / partner / masks')
        if args.init_checkpoint:
            raise ValueError('the BPP regression trains from scratch (as bpp_r1_regression)')
        return
    if not C10.world_branch_needed(view):
        return
    if run.get('init') == 'stage0' and not args.init_checkpoint and not args.allow_no_init:
        raise ValueError(f"{run['name']} starts from a Stage 0 checkpoint: pass --init-checkpoint "
                         "(or --allow-no-init for a plumbing smoke)")
    if enc['world_mask'] == 'on' and not data.get('masks'):
        raise ValueError('the world branch needs data.masks (world images / robot masks from ksp9.data)')
    if data.get('world_image', 'invisible') != enc['world_image']:
        raise ValueError('data.world_image and encoder.world_image differ')
    if C10.query_localisation_needed(view) and not data.get('query_masks'):
        raise ValueError('p_t / w_t of the query rows need data.query_masks (current world images)')


def spatial_weights_file(path) -> Optional[Path]:
    """A file -> itself; a directory -> its first WEIGHT_FILES entry (as ksp11.spatial.resolve_weights); else None."""
    q = Path(str(path)).expanduser()
    if q.is_dir():
        for name in WEIGHT_FILES:
            if (q / name).is_file():
                return (q / name).resolve()
        return None
    return q.resolve() if q.is_file() else None


def pin_spatial_weights(encoder: dict, cli=None, env: Optional[str] = None) -> dict:
    """The frozen backbone's weights of a slow: on run -> dict(path, sha256, bytes, source, backbone); {} for slow: off.
    The first non-empty source decides: --spatial-weights, encoder.spatial_weights, $KSP11_SPATIAL_WEIGHTS (a source
    that names no file is an error, it never falls through to the next one). A path naming the other DINO family
    (dinov2 for dinov3_b16 or vice versa) is refused: $KSP11_SPATIAL_WEIGHTS holds the DINOv3 file, ksp11_dinov2 needs
    --spatial-weights <the DINOv2 file>.                                                             # FABLE-REVIEW"""
    _paths_for_import(REPO)
    from ksp11 import config as C
    enc = C.resolve(encoder)
    if not C.slow_enabled(enc):
        return {}
    env = os.environ.get(WEIGHTS_ENV, '') if env is None else env
    for source, value in (('--spatial-weights', cli), ('encoder.spatial_weights', enc.get('spatial_weights')),
                          (f'${WEIGHTS_ENV}', env)):
        if value is None or not str(value).strip():
            continue
        f = spatial_weights_file(str(value).strip())
        if f is None:
            raise FileNotFoundError(f'{source} = {str(value)!r}: no weights file there (a file, or a directory with '
                                    f'one of {WEIGHT_FILES})')
        family = BACKBONE_FAMILY[enc['spatial_backbone']]
        other = [v for v in BACKBONE_FAMILY.values() if v != family]
        low = str(f).lower()
        if any(o in low for o in other) and family not in low:
            raise ValueError(f"{source} = {f} looks like {other[0]} weights but spatial_backbone is "
                             f"{enc['spatial_backbone']}: pass --spatial-weights <the {family} file>")
        return dict(path=str(f), sha256=sha(f), bytes=int(f.stat().st_size), source=source,
                    backbone=enc['spatial_backbone'])
    raise ValueError('slow: on needs the frozen spatial backbone weights: --spatial-weights, encoder.spatial_weights '
                     f'or ${WEIGHTS_ENV} (timm vit_base_patch16_dinov3.lvd1689m / vit_base_patch14_dinov2.lvd142m)')


LABELS_ROOT_KEY9 = 'ksp11_labels_root'      # = ksp11.data.LABELS_ROOT_KEY9 (cfg.ksp9_data key; that module imports torch)


def _labels_module():
    """tools/ksp11/labels.py by path (implementation/ksp11 shadows tools/ksp11 as the package name `ksp11`)."""
    import importlib.util
    name = 'ksp11_labels'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / 'labels.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def labels_plumbing(cli, run: dict, train_episode_uids) -> dict:
    """v11.1 --labels-root (agent D): the simulator label root of the auxiliary correspondence loss -> dict(path
    (absolute), source, n_episodes) for cfg.ksp9_data.ksp11_labels_root, {} without labels. The root is the flag, else
    the yaml's data.ksp11_labels_root (both and different: error). Every training episode must resolve to a label file
    (tools/ksp11/labels.py rules; a FileNotFoundError names the missing uids) - a missing file would otherwise stop the
    run at its first batch of that task. encoder corr: learned_aux (spec §2.9) without labels is an error.
                                                                                                    # FABLE-REVIEW"""
    yaml_root = (run.get('data') or {}).get(LABELS_ROOT_KEY9)
    if cli is not None and yaml_root is not None and Path(str(yaml_root)).resolve() != Path(str(cli)).resolve():
        raise ValueError(f'--labels-root {cli} and data.{LABELS_ROOT_KEY9} {yaml_root} differ')
    root = cli if cli is not None else yaml_root
    if root is None:
        if (run.get('encoder') or {}).get('corr') == 'learned_aux':
            raise ValueError(f"{run.get('name')}: corr: learned_aux needs the simulator labels (--labels-root ROOT; "
                             'tools/ksp11/labels.py check --root ROOT)')
        return {}
    root = Path(str(root)).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'--labels-root {root} is not a directory')
    uids = [str(u) for u in train_episode_uids]
    missing = _labels_module().LabelStore(root).missing(uids)
    if missing:
        raise FileNotFoundError(f'--labels-root {root}: {len(missing)} of {len(uids)} training episodes have no label '
                                f'file (e.g. {missing[:5]}); tools/ksp11/labels.py check --root {root}')
    return dict(path=str(root), source='--labels-root' if cli is not None else f'data.{LABELS_ROOT_KEY9}',
                n_episodes=len(uids))


def pin_corr_camera(encoder: dict, cli=None) -> dict:
    """v11.2 readout_offset on: the CONSTANT agentview camera file (tools/ksp11/labels.py camera) -> dict(path (absolute),
    sha256, bytes, source, image_size) for cfg.model.obs_encoder.ksp11.corr_camera; {} when readout_offset is off (after
    resolve: corr: learned forces it off). The source is --corr-camera, else the yaml's encoder.corr_camera (a relative
    path is taken against the working directory: ksp11_chain_aux_v112 ships the placeholder labels/cam_agentview.npz).
    The file must be a corr_camera npz (labels.read_camera: a finite cam_agentview (4, 4)); --corr-camera with
    readout_offset off is an error (a camera that nothing would read).                              # FABLE-REVIEW"""
    _paths_for_import(REPO)
    from ksp11 import config as C
    user = dict(encoder)
    if cli is not None:
        user['corr_camera'] = str(cli)
    enc = C.resolve(user)                             # readout_offset on without any camera: ValueError here
    if not C.offset_enabled(enc):
        if cli is not None:
            raise ValueError('--corr-camera needs encoder readout_offset: on (corr: learned forces it off)')
        return {}
    source = '--corr-camera' if cli is not None else 'encoder.corr_camera'
    p = Path(str(enc['corr_camera'])).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"{source} = {str(enc['corr_camera'])!r}: no such file ({p.resolve()}); write it with "
                                'tools/ksp11/labels.py camera --root LABELS --out FILE and pass --corr-camera FILE')
    _, size = _labels_module().read_camera(p)        # ValueError: not a corr_camera file
    f = p.resolve()
    return dict(path=str(f), sha256=sha(f), bytes=int(f.stat().st_size), source=source, image_size=int(size))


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


def prepare(args):
    _paths_for_import(REPO)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from train_bpp_formal import selection_from_snapshot

    run = load_run_config(args.config)
    check_run_config(run, args)
    if args.out.exists():
        raise ValueError('Require a new run directory')
    encoder = dict(run['encoder'])
    weights = pin_spatial_weights(encoder, args.spatial_weights)
    if weights:
        encoder['spatial_weights'] = weights['path']
    camera = pin_corr_camera(encoder, getattr(args, 'corr_camera', None))         # v11.2 readout_offset
    if camera:
        encoder['corr_camera'] = camera['path']
    selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    labels = labels_plumbing(getattr(args, 'labels_root', None), run, selected['train_episode_uids'])
    aug = aug_plumbing(args, run, selected, labels)     # EXEC-FIX aug plumbing (Fable 2026-10-20 b): {} = no-op
    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    tr = dict(run.get('training') or {})
    with open_dict(cfg):
        cfg._target_ = KSP11_WORKSPACE
        cfg.exp_name = args.out.name
        cfg.logging.mode = 'disabled'
        cfg.logging.name = args.out.name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.training.val_every = -1
        if tr.get('num_epochs'):
            cfg.training.num_epochs = int(tr['num_epochs'])
        if tr.get('max_train_steps'):
            cfg.training.max_train_steps = int(tr['max_train_steps'])
        if args.epochs:
            cfg.training.num_epochs = args.epochs
        if args.smoke_steps:
            cfg.training.max_train_steps = args.smoke_steps
        cfg.training.seed = args.seed
        if run.get('dataloader', {}).get('batch_size'):
            cfg.dataloader.batch_size = int(run['dataloader']['batch_size'])
        apply_checkpoint_policy(cfg)
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = True
        cfg.checkpoint.save_last_snapshot = False
        data = cfg.task.dataset
        data._target_ = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = selected[key]
        data.role = 'train'
        data.use_cache = False
        data.val_ratio = 0.0
        data.cache_dir = str(args.out / 'forbidden_replay_cache')
        cfg.model._target_ = KSP11_POLICY
        cfg.model.obs_encoder._target_ = KSP11_ENCODER
        cfg.model.obs_encoder.ksp11 = encoder
        train = dict(run['train'])
        train.setdefault('log_every', 10 if (args.smoke_steps or args.stop_after_epoch) else 50)
        if args.smoke_steps:
            train['total_train_steps'] = int(args.smoke_steps) * int(cfg.training.num_epochs)
        cfg.model.ksp11_train = train
        # workspace keys shared with ksp9 (ksp11.workspace subclasses the ksp9 workspace: same data / init / EMA rules;
        # the ksp11_kf sub-config of the dataset is derived from cfg.model.obs_encoder.ksp11 there)
        data9 = dict(run['data'])
        if labels:                              # v11.1: KSP11Dataset reads cfg9['ksp11_labels_root'] (ksp11.data)
            data9[LABELS_ROOT_KEY9] = labels['path']
        cfg.ksp9_data = data9
        cfg.ksp9_init = dict(checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None)
        cfg.ksp9_save_epoch_ema = True
        cfg.training_state = dict(from_state=None, stop_after_epoch=args.stop_after_epoch, save_every=1,
            save_final=True, keep_last=1, storage_budget=dict(root=str(args.out.parent),   # runs dir only (datasets on the NAS exceed 400 GB)
                total_bytes=400_000_000_000, reserve_bytes=16_000_000_000),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True, default=str).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          official_config_tree_sha256=official.provenance['config_tree_sha256'],
                          ksp_variant=run['name']))

    frozen = REPO / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'tests')
    for sub in ('tsbpp', 'ksp', 'ksp7', 'ksp9', 'ksp10', 'ksp11'):
        shutil.copytree(REPO / 'implementation' / sub, frozen / 'implementation' / sub, ignore=ignore)
    (frozen / 'tools').mkdir()
    shutil.copy2(REPO / 'tools/train_bpp_formal.py', frozen / 'tools/train_bpp_formal.py')
    for sub in ('ksp', 'ksp9', 'ksp10', 'ksp11'):
        shutil.copytree(REPO / 'tools' / sub, frozen / 'tools' / sub, ignore=ignore)
    receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')
        if args.init_checkpoint:
            cfg.training_state.protocol['init_checkpoint_sha256'] = sha(args.init_checkpoint)
        if weights:
            cfg.training_state.protocol['spatial_weights_sha256'] = weights['sha256']
        if camera:
            cfg.training_state.protocol['corr_camera_sha256'] = camera['sha256']

    args.out.mkdir(parents=True, exist_ok=False)
    aug_written = write_aug_files(aug, args.out) if aug else {}   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
    apply_aug(cfg, aug, aug_written)
    OmegaConf.save(cfg, args.out / 'resolved_config.yaml')
    write_json(args.out / 'selection.json', selected)
    import yaml
    libero = args.bpp_root / 'deps/LIBERO/libero/libero'
    native_env = args.bpp_root / 'behavior_prompting/train_network/env/libero'
    (args.out / 'libero_config').mkdir()
    (args.out / 'libero_config/config.yaml').write_text(yaml.safe_dump(dict(
        benchmark_root=str(libero), assets=str(libero / 'assets'), bddl_files=str(native_env / 'bddl_files'),
        init_states=str(native_env / 'init_files'), datasets=str(args.data_root))))
    write_json(args.out / 'preparation.json', dict(
        status='prepared_not_started', created_utc=utc(), variant=run['name'], config=run['_path'], suite=args.suite,
        family='ksp11', world_size=args.world_size, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv, epochs=int(cfg.training.num_epochs),
        lr=float(cfg.optimizer.lr), seed=args.seed, encoder=encoder, train=train, data=run['data'],
        init_checkpoint=str(args.init_checkpoint) if args.init_checkpoint else None,
        spatial_weights=weights or None, labels=labels or None, corr_camera=camera or None,
        task_count=len(selected['task_uids']),
        notes=['From the Stage 0 run (ksp11_bpp_regression: from scratch); R1 low-data protocol, official '
               'epochs/optimizer/seed', 'Checkpoint selection: per-epoch EMA, offline by unseen_test_mean_score',
               'Frozen spatial backbone weights pinned (path + sha256) when slow: on'],
        **({'aug': aug_protocol(aug, aug_written)} if aug else {})))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                          config=run['name'], epochs=int(cfg.training.num_epochs),
                          spatial_weights=(weights or {}).get('path'),
                          **({'aug': dict(counts=aug['counts'], n_aug_episodes=aug['n_aug_episodes'],
                                          aug_query_frac=aug['aug_query_frac'],
                                          aug_prompt_frac=aug['aug_prompt_frac'])} if aug else {})), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--config', default='ksp11_chain', help='name in implementation/ksp11/configs or a yaml path')
    parser.add_argument('--suite', choices=('combination', 'chain'))
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/data/guanchenhao/ts_bpp/data/canonical_256'))
    parser.add_argument('--world-size', type=int, default=6)
    parser.add_argument('--epochs', type=int, help='override the official epochs (smoke only)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init-checkpoint', type=Path, help='Stage 1: the Stage 0 checkpoint (latest.ckpt)')
    parser.add_argument('--allow-no-init', action='store_true', help='plumbing smoke: Stage 1 without Stage 0')
    parser.add_argument('--smoke-steps', type=int, help='cap optimizer steps per epoch (COMPRESSED schedule; plumbing only)')
    parser.add_argument('--stop-after-epoch', type=int, help='REAL schedule, stop (and save) after this epoch (G-b smoke: 2)')
    parser.add_argument('--spatial-weights', type=Path,
                        help=f'slow: on - frozen backbone weights file / directory (default: the config, else ${WEIGHTS_ENV})')
    parser.add_argument('--labels-root', type=Path, default=None,
                        help='v11.1 corr: learned_aux - simulator label root (tools/ksp11/labels.py layout; every training '
                             f'episode must have a file) -> cfg.ksp9_data.{LABELS_ROOT_KEY9} (ksp11_kf obj_* fields + '
                             'batch ksp11_corr_px / ksp11_corr_vis)')
    parser.add_argument('--corr-camera', type=Path, default=None,
                        help='v11.2 readout_offset on - the constant agentview camera npz (tools/ksp11/labels.py camera '
                             '--root LABELS --out FILE) -> encoder corr_camera (absolute path + sha256 pinned); default: '
                             "the yaml's corr_camera against the working directory")
    # EXEC-FIX aug plumbing (Fable 2026-10-20 b): every aug flag defaults to None (= absent); without --aug-root the
    # others are errors and the run is the unchanged one
    parser.add_argument('--aug-root', type=Path, default=None,
                        help='relocation-aug data root mirroring the canonical layout (<root>/<rel>.hdf5 + '
                             '.manifest.json per TRAIN task, tools/ksp11/gen_aug_demos.py); adds those episodes')
    parser.add_argument('--aug-256-root', type=Path, default=None,
                        help="256 renders of the aug files (default: the sibling '<basename of image_root_map.to>_aug' "
                             'of --aug-root, i.e. canonical_256_aug)')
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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        worker(args)
    else:
        if not all((args.bpp_root, args.plan, args.sidecar, args.suite)):
            parser.error('Preparation requires --bpp-root --plan --sidecar --suite')
        prepare(args)


if __name__ == '__main__':
    main()
