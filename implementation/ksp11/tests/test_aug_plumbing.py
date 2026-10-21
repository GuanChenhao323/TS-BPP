"""Relocation-aug data plumbing (EXEC-FIX aug plumbing, Fable 2026-10-20 b; runbook addition b): the 0.5 / 0.5 query and
prompt pool sampling (tsbpp.aug_pool), the natural epoch length, the aug time indices / contract
(tsbpp.aug_time_contract), the two-root image map (ksp9.imagesrc) and label store (tools/ksp11/labels.py), and the
launcher (tools/ksp11/train_ksp11.py --aug-root ...: discovery / validation / written files, and the no-op without it).
Numpy only except test_choose_queries_torch_rng (torch + behavior_prompting, skipped elsewhere) and the omegaconf no-op
check (skipped without omegaconf).
Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp11/tests/test_aug_plumbing.py"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ksp9 import imagesrc as IS
from tsbpp import aug_pool as AP
from tsbpp import aug_time_contract as AT

REPO = Path(__file__).resolve().parents[3]


def _launcher():
    spec = importlib.util.spec_from_file_location('ksp11_launcher_aug_test', REPO / 'tools' / 'ksp11' / 'train_ksp11.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(str(exc))
    return mod


def _np_draws(seed):
    rng = np.random.default_rng(seed)
    return dict(rand=lambda n: rng.random(n), randperm=lambda n: rng.permutation(n))


# ------------------------------------------------------------------------------------------------ sampling (pure)
def test_query_rows_pool_probabilities_and_uniformity():
    eligible = np.arange(1000, 1400)                      # 400 rows: 300 aug (3x the originals), 100 originals
    is_aug = np.zeros(400, bool)
    is_aug[100:] = True
    draws, B, n_batches = _np_draws(0), 16, 3000
    hits = np.zeros(400, np.int64)
    aug_rows = 0
    for _ in range(n_batches):
        rows = AP.choose_query_rows(eligible, is_aug, 0.5, B, **draws)
        assert len(rows) == B and len(set(rows.tolist())) == B and set(rows.tolist()) <= set(eligible.tolist())
        aug_rows += int(is_aug[rows - 1000].sum())
        hits[rows - 1000] += 1
    share = aug_rows / (B * n_batches)
    assert abs(share - 0.5) < 0.01, share                 # 0.5 / 0.5 although aug outnumber the originals 3x
    orig, aug = hits[~is_aug], hits[is_aug]
    assert abs(orig.mean() - B * n_batches * 0.5 / 100) < 1e-9 + 0.02 * orig.mean()
    for pool in (orig, aug):                              # uniform within each pool (binomial spread, 6 sigma)
        assert np.all(np.abs(pool - pool.mean()) < 6 * np.sqrt(pool.mean()) + 1)
    for frac, want in ((0.0, 0), (1.0, B)):
        rows = AP.choose_query_rows(eligible, is_aug, frac, B, **draws)
        assert int(is_aug[rows - 1000].sum()) == want
    assert AP.choose_query_rows(eligible, np.zeros(400, bool), 0.5, B, **draws) is None     # one pool -> native draw
    assert AP.choose_query_rows(eligible, np.ones(400, bool), 0.5, B, **draws) is None
    few = AP.choose_query_rows(np.arange(5), np.array([1, 0, 0, 0, 0], bool), 1.0, 16, **draws)
    assert sorted(few.tolist()) == [0, 1, 2, 3, 4]       # batch > rows: every row once (clipped to the pool sizes)
    with pytest.raises(ValueError):
        AP.choose_query_rows(eligible, is_aug[:10], 0.5, B, **draws)


def test_prompt_weights_pool_probabilities():
    flags = np.array([0, 0, 1, 1, 1, 1, 1, 1], bool)      # 2 originals, 6 aug
    w = AP.aug_choice_weights(flags, 0.5)
    assert np.isclose(w.sum(), 1) and np.isclose(w[flags].sum(), 0.5) and np.isclose(w[~flags].sum(), 0.5)
    assert np.allclose(w[flags], w[flags][0]) and np.allclose(w[~flags], w[~flags][0])
    w = AP.aug_choice_weights(flags, 0.2)
    assert np.isclose(w[flags].sum(), 0.2)
    assert AP.aug_choice_weights(flags, None) is None
    assert AP.aug_choice_weights(np.zeros(4, bool), 0.5) is None and AP.aug_choice_weights(np.ones(4, bool), 0.5) is None
    rng = np.random.default_rng(1)
    picks = rng.choice(len(flags), size=20000, p=AP.aug_choice_weights(flags, 0.5))
    assert abs(flags[picks].mean() - 0.5) < 0.015
    for bad in (-0.1, 1.5, True, 'x'):
        with pytest.raises(ValueError):
            AP.validate_aug_frac(bad, 'aug_query_frac')
    assert AP.validate_aug_frac(None, 'x') is None and AP.validate_aug_frac(1, 'x') == 1.0


def test_epoch_task_order_is_the_native_plan():
    counts = dict(b=33, a=100, c=1)
    plan = AP.epoch_task_order(counts, 16, balanced=True)                      # native: n_tasks * ceil(max / B)
    assert len(plan) == 3 * 7 and [plan[i] for i in (0, 6, 7, 14, 20)] == ['a', 'a', 'b', 'c', 'c']
    plan = AP.epoch_task_order(counts, 16, balanced=False)
    assert len(plan) == 7 + 3 + 1 and plan[0] == 'a' and plan[10] == 'c'


# ------------------------------------------------------------------------------------------------ time indices
def test_aug_time_indices():
    pre = AT.aug_time_indices(5, 'obs_before_action')
    assert pre['obs_source_index'].tolist() == pre['act_source_index'].tolist() == [0, 1, 2, 3, 4]
    assert pre['action_has_stored_pre_obs'].all() and pre['terminal_obs_source_index'] == 4
    post = AT.aug_time_indices(5, 'obs_after_action')                          # = the natural post_action_indices
    assert post['obs_source_index'].tolist() == [0, 1, 2, 3] and post['act_source_index'].tolist() == [1, 2, 3, 4]
    assert post['action_has_stored_pre_obs'].tolist() == [False, True, True, True, True]
    for bad in ((1, 'obs_before_action'), (5, 'other'), (True, 'obs_before_action')):
        with pytest.raises(ValueError):
            AT.aug_time_indices(*bad)


# ------------------------------------------------------------------------------------------------ image roots / labels
def test_image_root_maps_route_per_file(tmp_path):
    canon, c256, aug, a256 = (tmp_path / n for n in ('canonical', 'canonical_256', 'canonical_aug',
                                                     'canonical_256_aug'))
    base = {'from': str(canon), 'to': str(c256)}
    assert IS.image_root_maps({'image_root_map': base}) is base                # no aug key: the unchanged dict
    assert IS.image_root_maps({}) is None
    maps = IS.image_root_maps({'image_root_map': base, 'aug_image_root_map': {'from': str(aug), 'to': str(a256)}})
    rel = Path('libero_gen_goal_chain_hdf5/x/t_demo.hdf5')
    assert Path(IS.map_path(str(canon / rel), maps)) == (c256 / rel).resolve()
    assert Path(IS.map_path(str(aug / rel), maps)) == (a256 / rel).resolve()  # canonical_aug is not under canonical
    assert Path(IS.map_path(str(a256 / rel), maps)) == (a256 / rel).resolve()  # already mapped: kept
    assert Path(IS.map_path(str(canon / rel), base)) == c256 / rel             # the single-dict path unchanged
    assert IS.root_map_for(str(aug / rel), maps) is maps[1]
    with pytest.raises(ValueError):
        IS.map_path(str(tmp_path / 'elsewhere' / rel), maps)
    with pytest.raises(ValueError):
        IS.image_root_maps({'aug_image_root_map': {'from': str(aug), 'to': str(a256)}})


def _labels_module():
    from ksp11 import eval as E
    return E.labels_module()


def _touch_label(root, uid):
    p = Path(root) / (uid.replace('::', '__') + '.npz')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b'x')
    return p


def test_multi_root_label_store(tmp_path):
    LB = _labels_module()
    a, b = tmp_path / 'orig', tmp_path / 'aug'
    _touch_label(a, 'task::demo_0')
    _touch_label(b, 'task::demo_100000')
    store = LB.MultiRootLabelStore([a, b])
    assert store.path('task::demo_0').parent == a and store.path('task::demo_100000').parent == b
    assert store.missing(['task::demo_0', 'task::demo_100000', 'task::demo_7']) == ['task::demo_7']
    _touch_label(b, 'task::demo_0')                                            # in both roots: never a guess
    assert not LB.MultiRootLabelStore([a, b]).has('task::demo_0')
    with pytest.raises(FileNotFoundError, match='several roots'):
        LB.MultiRootLabelStore([a, b]).path('task::demo_0')


# ------------------------------------------------------------------------------------------------ launcher
TASK = 'libero_gen::chain::task_a'
REL = 'libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view/task_a_demo.hdf5'


def _layout(tmp_path, *, aug_of='demo_0', n_aug=3, heldout=False):
    canon, c256 = tmp_path / 'canonical', tmp_path / 'canonical_256'
    aug, a256 = tmp_path / 'canonical_aug', tmp_path / 'canonical_256_aug'
    h5 = canon / REL
    h5.parent.mkdir(parents=True)
    h5.write_bytes(b'natural')
    eps = [dict(demo_key=f'demo_{k}', episode_uid=f'{TASK}::demo_{k}', role='train' if k < 3 else 'val', length=50)
           for k in range(4)]
    nat = dict(status='success', verified=True, canonical_published=True, split='train', task_uid=TASK,
               canonical_path=str(h5), canonical=dict(path=str(h5), sha256='0' * 64), language='do a', episodes=eps)
    nat_m = Path(str(h5) + '.manifest.json')
    nat_m.write_text(json.dumps(nat))
    ah5 = aug / REL
    ah5.parent.mkdir(parents=True)
    ah5.write_bytes(b'aug file')
    (a256 / REL).parent.mkdir(parents=True)
    (a256 / REL).write_bytes(b'aug 256')
    c256.mkdir()
    aug_eps = [dict(demo_key=f'demo_{100000 + k}', episode_uid=f'{TASK}::demo_{100000 + k}', role='train', length=60,
                    aug_name=f'demo_0_aug{k:02d}', aug_of=aug_of, aug_mode='independent', aug_distance=0.03)
               for k in range(n_aug)]
    am = dict(nat, canonical_path=str(ah5), canonical=dict(path=str(ah5), sha256='0' * 64), episodes=aug_eps,
              aug=dict(source_canonical=str(h5), generator='tools/ksp11/gen_aug_demos.py'))
    Path(str(ah5) + '.manifest.json').write_text(json.dumps(am, indent=1))
    if heldout:
        hv = aug / 'libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/held_demo.hdf5'
        hv.parent.mkdir(parents=True)
        Path(str(hv) + '.manifest.json').write_text(json.dumps(dict(am, task_uid='libero_gen::chain::held',
                                                                   split='test')))
    selected = dict(task_uids=[TASK], manifest_paths=[str(nat_m)],
                    train_episode_uids=[e['episode_uid'] for e in eps if e['role'] == 'train'])
    run = dict(name='ksp11_chain', encoder={}, data=dict(image_root_map={'from': str(canon), 'to': str(c256)}))
    return SimpleNamespace(canon=canon, c256=c256, aug=aug, a256=a256, h5=h5, ah5=ah5, selected=selected, run=run)


def _args(**kw):
    base = dict(aug_root=None, aug_256_root=None, aug_labels_root=None, aug_query_frac=None, aug_prompt_frac=None,
                aug_epoch_rows=None, aug_normalizer=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _detect(h5, keys, lengths):
    return 'obs_before_action'


def test_launcher_aug_plan_files_and_contract(tmp_path):
    L = _launcher()
    lay = _layout(tmp_path)
    aug = L.aug_plumbing(_args(aug_root=lay.aug), lay.run, lay.selected, {}, detect=_detect)
    assert aug['aug_query_frac'] == aug['aug_prompt_frac'] == 0.5
    assert aug['aug_256_root'] == str(lay.a256.resolve())                     # default: canonical_256 + '_aug'
    assert aug['counts'] == {TASK: dict(orig=3, aug=3)} and aug['tasks_without_aug'] == []
    assert aug['aug_epoch_rows'] == 'natural' and aug['normalizer_episodes'] == 'natural'
    assert aug['files'][0]['time_convention'] == 'obs_before_action'
    out = tmp_path / 'run'
    out.mkdir()
    written = L.write_aug_files(aug, out)
    keys = written['keys']
    assert keys['generated_train_episode_uids'] == [f'{TASK}::demo_{100000 + k}' for k in range(3)]
    derived = json.loads(Path(keys['generated_manifest_paths'][0]['path']).read_text())
    assert derived['ksp_generated'] is True and derived['split'] == 'train' and isinstance(derived['aug'], dict)
    assert derived['canonical_path'] == str(lay.ah5.resolve())
    assert {e['ksp_data_kind'] for e in derived['episodes']} == {L.AUG_KIND}
    for p in keys['generated_manifest_paths']:
        assert hashlib.sha256(Path(p['path']).read_bytes()).hexdigest() == p['sha256']
    bundle = keys['extra_causal_sidecars'][0]
    assert L.AUG_TIME_EVIDENCE_TYPE == AT.AUG_TIME_EVIDENCE_TYPE and L.AUG_TIME_SCHEMA == AT.AUG_TIME_SCHEMA
    contract = AT.AugTimeContract(bundle['manifest'], expected_sha256=bundle['sha256'])
    assert len(contract.episodes) == 3
    ref = SimpleNamespace(episode_uid=f'{TASK}::demo_100001', task_uid=TASK, demo_key='demo_100001', role='train',
                          length=60, path=str(lay.ah5))
    rec = contract.validate_episode(ref)
    assert rec.logical_length == 60 and rec.act_source_index.tolist() == list(range(60))
    with pytest.raises(ValueError):
        contract.validate_episode(SimpleNamespace(**dict(vars(ref), length=61)))
    st = os.stat(lay.ah5)
    os.utime(lay.ah5, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))         # the file changed after preparation
    with pytest.raises(ValueError, match='changed'):
        contract.validate_episode(ref)
    proto = L.aug_protocol(aug, written)
    assert proto['aug_query_frac'] == 0.5 and proto['manifests'][0]['aug_manifest_sha256'] == aug['files'][0][
        'aug_manifest_sha256'] and proto['time_bundle']['sha256'] == bundle['sha256']


def test_launcher_aug_validation(tmp_path):
    L = _launcher()
    lay = _layout(tmp_path / 'a', aug_of='demo_3')                             # demo_3 is a VAL demo
    with pytest.raises(ValueError, match='aug_of'):
        L.aug_plumbing(_args(aug_root=lay.aug), lay.run, lay.selected, {}, detect=_detect)
    lay = _layout(tmp_path / 'b', heldout=True)
    with pytest.raises(ValueError, match='held-out'):
        L.aug_plumbing(_args(aug_root=lay.aug), lay.run, lay.selected, {}, detect=_detect)
    lay = _layout(tmp_path / 'c')
    for bad in (dict(aug_query_frac=1.5), dict(aug_labels_root=tmp_path)):    # bad fraction / aug labels w/o labels
        with pytest.raises(ValueError):
            L.aug_plumbing(_args(aug_root=lay.aug, **bad), lay.run, lay.selected, {}, detect=_detect)
    with pytest.raises(ValueError, match='aug-labels-root'):                  # labels on -> aug labels required
        L.aug_plumbing(_args(aug_root=lay.aug), lay.run, lay.selected, dict(path=str(tmp_path)), detect=_detect)
    with pytest.raises(FileNotFoundError):
        L.aug_plumbing(_args(aug_root=lay.aug, aug_256_root=tmp_path / 'none'), lay.run, lay.selected, {},
                       detect=_detect)
    lab, alab = tmp_path / 'lab', tmp_path / 'alab'
    for u in lay.selected['train_episode_uids']:
        _touch_label(lab, u)
    for k in range(2):                                                         # demo_100002 has no label file
        _touch_label(alab, f'{TASK}::demo_{100000 + k}')
    with pytest.raises(FileNotFoundError, match='demo_100002'):
        L.aug_plumbing(_args(aug_root=lay.aug, aug_labels_root=alab), lay.run, lay.selected, dict(path=str(lab)),
                       detect=_detect)
    _touch_label(alab, f'{TASK}::demo_100002')
    got = L.aug_plumbing(_args(aug_root=lay.aug, aug_labels_root=alab, aug_query_frac=0.25), lay.run, lay.selected,
                         dict(path=str(lab)), detect=_detect)
    assert got['aug_labels_root'] == str(alab.resolve()) and got['aug_query_frac'] == 0.25


def test_launcher_without_aug_root_is_a_no_op(tmp_path):
    L = _launcher()
    lay = _layout(tmp_path)
    assert L.aug_plumbing(_args(), lay.run, lay.selected, {}) == {}
    for given in (dict(aug_query_frac=0.5), dict(aug_labels_root=tmp_path), dict(aug_epoch_rows='all')):
        with pytest.raises(ValueError, match='need --aug-root'):
            L.aug_plumbing(_args(**given), lay.run, lay.selected, {})
    args = L.build_parser().parse_args(['--out', str(tmp_path / 'run')])
    assert all(getattr(args, k) is None for k in ('aug_root', 'aug_256_root', 'aug_labels_root', 'aug_query_frac',
                                                   'aug_prompt_frac', 'aug_epoch_rows', 'aug_normalizer'))
    assert L.aug_plumbing(args, lay.run, lay.selected, {}) == {}
    src = (REPO / 'tools' / 'ksp11' / 'train_ksp11.py').read_text()          # prepare's wiring: every aug step gated
    assert "aug_written = write_aug_files(aug, args.out) if aug else {}" in src
    assert "**({'aug': aug_protocol(aug, aug_written)} if aug else {})" in src
    omegaconf = pytest.importorskip('omegaconf')
    cfg = omegaconf.OmegaConf.create(dict(task=dict(dataset=dict(manifest_paths=['m'], role='train')),
                                          ksp9_data=dict(image_root_map=dict(lay.run['data']['image_root_map'])),
                                          training_state=dict(protocol=dict(selection_sha256='x'))))
    before = omegaconf.OmegaConf.to_yaml(cfg)
    L.apply_aug(cfg, {}, {})                                                   # no --aug-root: resolved config unchanged
    assert omegaconf.OmegaConf.to_yaml(cfg) == before
    aug = L.aug_plumbing(_args(aug_root=lay.aug), lay.run, lay.selected, {}, detect=_detect)
    out = tmp_path / 'run'
    out.mkdir()
    L.apply_aug(cfg, aug, L.write_aug_files(aug, out))
    d = cfg.task.dataset
    assert d.aug_query_frac == d.aug_prompt_frac == 0.5 and d.aug_epoch_rows == 'natural'
    assert d.normalizer_episodes == 'natural' and len(d.generated_manifest_paths) == 1
    assert cfg.ksp9_data.aug_image_root_map['to'] == str(lay.a256.resolve())
    assert cfg.training_state.protocol.aug.counts[TASK].aug == 3


# ------------------------------------------------------------------------------------------------ server (torch)
def test_choose_queries_torch_rng():
    """CrossEpisodeBatchedByTaskDataset._choose_queries on a stub (no replay): unchanged rows / loader config for a task
    without both pools, the 0.5 / 0.5 rows and an unshuffled loader for a mixed task."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('behavior_prompting')
    from tsbpp.cross_episode_batching import CrossEpisodeBatchedByTaskDataset as X
    stub = object.__new__(X)
    q = np.arange(200, dtype=np.int64)
    flags = np.arange(200) >= 50                                               # 50 originals, 150 aug
    stub._plans = {'mixed': (q, None, None, None), 'natural': (q, None, None, None)}
    stub._query_aug = {'mixed': flags}
    stub._aug_query_frac = 0.5
    stub.dataloader_config = dict(batch_size=10, shuffle=True, num_workers=0)
    keep = np.ones(200, bool)
    keep[:5] = False                                                           # the prompt episode's rows
    rows, cfg = X._choose_queries(stub, 'natural', keep)
    assert cfg is stub.dataloader_config and np.array_equal(rows, q[keep])
    torch.manual_seed(0)
    aug_share = []
    for _ in range(2000):
        rows, cfg = X._choose_queries(stub, 'mixed', keep)
        assert cfg['shuffle'] is False and len(rows) == 10 and rows.min() >= 5
        aug_share.append(flags[rows].mean())
    assert abs(float(np.mean(aug_share)) - 0.5) < 0.02


# ------------------------------------------------------------------------------------------------ ksp9 launcher
def _launcher9():
    spec = importlib.util.spec_from_file_location('ksp9_launcher_aug_test', REPO / 'tools' / 'ksp9' / 'train_ksp9.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(str(exc))
    return mod


def test_ksp9_launcher_shares_the_aug_plumbing(tmp_path):
    """tools/ksp9/train_ksp9.py (BPP R1@256 / M0_tempo on the aug mix): the same tools/ksp/aug_data.py helpers as
    train_ksp11, the --aug-* flags without --aug-labels-root, the same plan / resolved-config keys / protocol record,
    and nothing without --aug-root."""
    L9, L11 = _launcher9(), _launcher()
    assert Path(L9._aug.__file__).resolve() == Path(L11._aug.__file__).resolve() == REPO / 'tools' / 'ksp' / 'aug_data.py'
    args = L9.build_parser().parse_args(['--out', str(tmp_path / 'run')])
    assert all(getattr(args, k) is None for k in L9._aug.AUG_ARGS if k != 'aug_labels_root')
    assert not hasattr(args, 'aug_labels_root')
    with pytest.raises(SystemExit):
        L9.build_parser().parse_args(['--out', 'x', '--aug-labels-root', 'y'])
    lay = _layout(tmp_path)
    assert L9.aug_plumbing(args, lay.run, lay.selected, {}) == {}
    with pytest.raises(ValueError, match='need --aug-root'):
        L9.aug_plumbing(L9.build_parser().parse_args(['--out', 'x', '--aug-task-weight', '10']), lay.run, lay.selected,
                        {})
    src = (REPO / 'tools' / 'ksp9' / 'train_ksp9.py').read_text()          # prepare's wiring: every aug step gated
    assert "aug = aug_plumbing(args, run, selected, {})" in src
    assert "aug_written = write_aug_files(aug, args.out) if aug else {}" in src
    assert "apply_aug(cfg, aug, aug_written)" in src
    assert "**({'aug': aug_protocol(aug, aug_written)} if aug else {})" in src
    a9 = L9.build_parser().parse_args(['--out', 'x', '--aug-root', str(lay.aug), '--aug-task-weight', '10'])
    plan9 = L9.aug_plumbing(a9, lay.run, lay.selected, {}, detect=_detect)
    plan11 = L11.aug_plumbing(_args(aug_root=lay.aug, aug_task_weight=10.0), lay.run, lay.selected, {}, detect=_detect)
    assert plan9 == plan11 and plan9['aug_task_weight'] == 10.0 and plan9['aug_labels_root'] is None
    omegaconf = pytest.importorskip('omegaconf')

    def cfg0():
        return omegaconf.OmegaConf.create(dict(task=dict(dataset=dict(manifest_paths=['m'], role='train')),
                                               ksp9_data=dict(image_root_map=dict(lay.run['data']['image_root_map'])),
                                               training_state=dict(protocol=dict(selection_sha256='x'))))
    c9, before = cfg0(), omegaconf.OmegaConf.to_yaml(cfg0())
    L9.apply_aug(c9, {}, {})                                                    # no --aug-root: byte-identical
    assert omegaconf.OmegaConf.to_yaml(c9) == before
    (tmp_path / 'r9').mkdir()
    (tmp_path / 'r11').mkdir()
    w9, w11 = L9.write_aug_files(plan9, tmp_path / 'r9'), L11.write_aug_files(plan11, tmp_path / 'r11')
    c11 = cfg0()
    L9.apply_aug(c9, plan9, w9)
    L11.apply_aug(c11, plan11, w11)
    y9 = omegaconf.OmegaConf.to_yaml(c9).replace(str(tmp_path / 'r9'), 'RUN')
    y11 = omegaconf.OmegaConf.to_yaml(c11).replace(str(tmp_path / 'r11'), 'RUN')
    strip = lambda y: [l for l in y.splitlines() if 'sha256' not in l]       # noqa: E731 (bundle created_utc differs)
    assert strip(y9) == strip(y11)
    d = c9.task.dataset
    assert d.aug_query_frac == d.aug_prompt_frac == 0.5 and d.aug_task_weight == 10.0 and d.aug_epoch_rows == 'natural'
    assert 'ksp11_aug_labels_root' not in c9.ksp9_data and c9.ksp9_data.aug_image_root_map['to'] == str(
        lay.a256.resolve())
