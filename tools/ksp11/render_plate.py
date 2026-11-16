"""Fable 90a2a23 item 5: prompt-side `agentview_plate_256` renders for held-out tasks.
Per demo: replay the stored states (gen_k11_labels.replay_labels' env set-up, + offscreen renderer), render agentview rgb +
the robot segmentation mask in the RAW render orientation (= the stored *_256 orientation), and update the background plate
with ksp9.plate.update_plate (dilate 7 px, the eval's online rule). Output: a mirror file per task under OUT_ROOT (same
relative path as under canonical_256) whose datasets are HDF5 external links to the canonical_256 file, plus the new
data/<demo>/obs/agentview_plate_256 (T, 256, 256, 3) uint8.
Usage: render_plate.py OUT_ROOT WORKERS MANIFEST...   (env: RP_TOOLS = <code>/tools, BPP_ROOT; RP_DRY=1 = list only)"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import json
import os
import time
from multiprocessing import Pool

import numpy as np

SRC_ROOT = '/data/guanchenhao/ts_bpp/data/canonical'
SRC256 = '/data/guanchenhao/ts_bpp/data/canonical_256'


def render_demo(spec):
    import h5py
    t0 = time.time()
    sys.path[:0] = [str(Path(spec['tools']).resolve().parent), spec['tools'], spec['tools'] + '/ksp7', spec['tools'] + '/ksp11']
    from gen_k8_world_sidecar import _libero_config  # noqa: F401
    from tools.audits.libero_alignment_probe import load_environment_dependencies, relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
    from ksp9.eval import robot_geom_ids, mask_from_segmentation
    from ksp9.plate import update_plate
    try:
        bpp_root = Path(spec['bpp_root'])
        wrapper, process_xml = load_environment_dependencies(bpp_root)
        with h5py.File(spec['hdf5'], 'r') as h:
            demo = h[f"data/{spec['demo_key']}"]
            states = np.asarray(demo['states'])
            joints = np.asarray(demo['obs/joint_states']) if 'obs/joint_states' in demo else None
            T = len(demo['actions'])
            xml = demo.attrs['model_file']
        with h5py.File(spec['hdf5_256'], 'r') as h:
            ref = h[f"data/{spec['demo_key']}/obs/agentview_rgb_256"]
            check_t = [0, T // 2, T - 1]
            refs = [np.asarray(ref[t]) for t in check_t]
        xml = xml.decode('utf8') if isinstance(xml, bytes) else xml
        post_action = bool(joints is not None and len(states) == len(joints) and len(states) > 2
                           and np.max(np.abs(joints[:-1] - states[1:, 1:8])) < 1e-6)
        sidx = np.minimum(np.arange(T) + (1 if post_action else 0), len(states) - 1)
        xml, _ = relocate_libero_assets(process_xml(xml, {}), bpp_root / 'deps/LIBERO/libero/libero/assets',
                                        [DEFAULT_LIBERO_ASSET_MARKER] + list(spec['markers']))
        env = wrapper(bddl_file_name=str(spec['bddl']), use_camera_obs=False, has_renderer=False,
                      has_offscreen_renderer=True, control_delta=True, control_freq=20, ignore_done=True,
                      initialization_noise=None)
        plates = np.zeros((T, 256, 256, 3), np.uint8)
        diffs = []
        try:
            env.seed(0)
            env.env.reset()
            env.reset_from_xml_string(xml)
            env.sim.reset()
            sim = env.env.sim
            model = sim.model
            ids = robot_geom_ids([model.body_id2name(int(model.geom_bodyid[g])) for g in range(int(model.ngeom))])
            plate = None
            for t, s in enumerate(sidx):
                env.regenerate_obs_from_state(states[s])
                rgb = np.asarray(sim.render(width=256, height=256, camera_name='agentview'), np.uint8)
                seg = sim.render(width=256, height=256, camera_name='agentview', segmentation=True)
                mask = mask_from_segmentation(seg, ids)
                plate = update_plate(plate, rgb, mask > 0, 7)
                plates[t] = plate
                if t in check_t:
                    r = refs[check_t.index(t)].astype(np.float32)
                    diffs.append(float(np.abs(rgb.astype(np.float32) - r).mean()))
        finally:
            env.close()
        out = Path(spec['tmp']) / f"{spec['task']}__{spec['demo_key']}.npy"
        np.save(out, plates)
        return dict(task=spec['task'], demo=spec['demo_key'], T=T, diff_vs_stored=diffs, seconds=round(time.time() - t0, 1))
    except Exception as exc:
        return dict(task=spec['task'], demo=spec['demo_key'], error=f'{type(exc).__name__}: {exc}', diff_vs_stored=[])


def assemble(out_root, task_rel, tmp):
    import h5py
    src = f'{SRC256}/{task_rel}'
    dst = Path(out_root) / task_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_plate = 0
    with h5py.File(src, 'r') as s, h5py.File(dst, 'w') as d:
        for k, v in s.attrs.items():
            d.attrs[k] = v
        for top in s.keys():
            if top != 'data':
                d[top] = h5py.ExternalLink(src, f'/{top}')
                continue
            g = d.create_group('data')
            for k, v in s['data'].attrs.items():
                g.attrs[k] = v
            for dk in s['data'].keys():
                sd = s[f'data/{dk}']
                dd = g.create_group(dk)
                for k, v in sd.attrs.items():
                    dd.attrs[k] = v
                for key in sd.keys():
                    if key != 'obs':
                        dd[key] = h5py.ExternalLink(src, f'/data/{dk}/{key}')
                        continue
                    og = dd.create_group('obs')
                    for k, v in sd['obs'].attrs.items():
                        og.attrs[k] = v
                    for ok in sd['obs'].keys():
                        og[ok] = h5py.ExternalLink(src, f'/data/{dk}/obs/{ok}')
                    f = Path(tmp) / (task_rel.replace('/', '__') + f'__{dk}.npy')
                    if f.is_file():
                        og.create_dataset('agentview_plate_256', data=np.load(f), compression='gzip', compression_opts=1)
                        n_plate += 1
    return str(dst), n_plate


def main():
    out_root, workers, mans = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tools = os.environ['RP_TOOLS']
    bpp_root = os.environ['BPP_ROOT']
    tmp = Path(out_root) / '_tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    specs, tasks = [], []
    for m in mans:
        man = json.load(open(m))
        h = Path(man.get('canonical_path') or man['canonical']['path'])        # = gen_k11_labels' rule
        rel = os.path.relpath(str(h), SRC_ROOT)
        bddl = str(Path(bpp_root) / 'behavior_prompting/train_network/env/libero/bddl_files' / h.parent.name
                   / h.name.replace('_demo.hdf5', '.bddl'))
        eps = man.get('episodes') or man.get('demos') or []
        keys = [e.get('demo_key') or e.get('key') if isinstance(e, dict) else str(e) for e in eps]
        tasks.append(rel)
        for k in keys:
            specs.append(dict(hdf5=f'{SRC_ROOT}/{rel}', hdf5_256=f'{SRC256}/{rel}', demo_key=k, bddl=bddl,
                              bpp_root=bpp_root, tools=tools, markers=['/chiliocosm/assets/'],
                              task=rel.replace('/', '__'), tmp=str(tmp)))
    print(f'{len(tasks)} tasks, {len(specs)} demos', flush=True)
    if os.environ.get('RP_DRY'):
        print(json.dumps(specs[0], indent=1))
        return
    res = []
    with Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(render_demo, specs, chunksize=1)):
            res.append(r)
            if i % 25 == 0 or 'error' in r:
                print(json.dumps(r), flush=True)
    json.dump(res, open(Path(out_root) / 'render_report.json', 'w'), indent=1)
    d = np.array([x for r in res for x in r['diff_vs_stored']] or [np.nan])
    print(f"rendered {sum('error' not in r for r in res)} / {len(res)}; |rgb - stored agentview_rgb_256| mean "
          f"{np.nanmean(d):.2f}, max {np.nanmax(d):.2f} (0-255)", flush=True)
    for rel in tasks:
        print('assembled', *assemble(out_root, rel, tmp), flush=True)
    print('RENDER_PLATE_DONE')


if __name__ == '__main__':
    main()
