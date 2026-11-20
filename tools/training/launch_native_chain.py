"""Launch the native BPP Chain recipe; --check-only never starts training."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def gpu_snapshot(indices):
    tree = ET.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True))
    devices = tree.findall('gpu')
    result = []
    for index in indices:
        gpu = devices[index]
        used = int(gpu.findtext('fb_memory_usage/used').split()[0])
        util = int(gpu.findtext('utilization/gpu_util').split()[0])
        pids = [int(p.findtext('pid')) for p in gpu.findall('processes/process_info')]
        if used >= 2048 or util or pids:
            raise RuntimeError(f'GPU {index} occupied: {used} MiB, {util}%, PIDs {pids}')
        result.append(dict(index=index, uuid=gpu.findtext('uuid'), memory_mib=used,
                           pci=gpu.findtext('pci/pci_bus_id')))
    return result


def egl_mapping(devices):
    """Match EGL devices to physical GPUs by PCI address, never ordinal equality."""
    egl = C.CDLL('libEGL.so.1')
    egl.eglGetProcAddress.restype = C.c_void_p
    egl.eglGetProcAddress.argtypes = [C.c_char_p]
    def proc(name, result, *args):
        return C.CFUNCTYPE(result, *args)(egl.eglGetProcAddress(name.encode()))
    query = proc('eglQueryDevicesEXT', C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))
    attr = proc('eglQueryDeviceAttribEXT', C.c_uint, C.c_void_p, C.c_int, C.POINTER(C.c_ssize_t))
    handles, count = (C.c_void_p * 64)(), C.c_int()
    if not query(64, handles, C.byref(count)):
        raise RuntimeError('Cannot enumerate EGL devices')
    cuda = C.CDLL('libcuda.so.1')
    if cuda.cuInit(0):
        raise RuntimeError('CUDA driver initialization failed')
    by_pci = {}
    for i in range(count.value):
        ordinal = C.c_ssize_t(-1)
        if attr(handles[i], 0x323A, C.byref(ordinal)):
            bus = C.create_string_buffer(32)
            if cuda.cuDeviceGetPCIBusId(bus, 32, ordinal.value) == 0:
                by_pci[bus.value.decode().lower()[-10:]] = i
    return {str(d['index']): by_pci[d['pci'].lower()[-10:]] for d in devices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.settings = args.settings.resolve()
    entry = Path(__file__).resolve()
    settings = json.loads(args.settings.read_text())
    root = Path(settings['bpp_root'])
    indices = [int(x) for x in args.gpus.split(',')]
    if len(indices) != 4 or len(set(indices)) != 4 or min(indices) < 0:
        parser.error('Specify four distinct physical GPU indices')
    if not settings.get('screening_waived_by_user'):
        raise ValueError('This formal-only recipe requires the recorded screening exception')
    os.environ.update(settings['environment'])
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['PYTHONPATH'] = os.pathsep.join([str(root), str(root/'deps/LIBERO')])
    os.environ['LIBERO_CONFIG_PATH'] = settings['libero_config']
    sys.path[:0] = [str(root), str(root/'deps/LIBERO')]
    os.chdir(root/'behavior_prompting/train_network')
    overrides = [
        '--config-name=libero_policy_dunetp', 'task=liberogen_goal_chain',
        '+modifiers=libero/liberogen_goal_chain', 'training.num_epochs=7',
        'training.seed=0', 'logging.mode=offline',
        'exp_name=author_chain_reproduction', 'group_tag=native_bpp_reproduction',
        f'task.dataset.cache_dir={settings["cache_root"]}/train',
        f'task.env_runner.cache_dir={settings["cache_root"]}/rollout',
    ]
    train = root/'behavior_prompting/train_network/train.py'
    if args.worker:
        run = Path(os.environ['BPP_RUN_DIR'])
        # robosuite's import-time check assumes CUDA and EGL ordinals coincide.
        # Set the verified EGL ordinal after import, before creating any renderer.
        os.environ.pop('MUJOCO_EGL_DEVICE_ID', None)
        from behavior_prompting.train_network import fix_robosuite_log_permission_issue
        fix_robosuite_log_permission_issue()
        import robosuite  # noqa: F401
        mapping = json.loads(os.environ['BPP_EGL_MAPPING'])
        physical = indices[int(os.environ['LOCAL_RANK'])]
        os.environ['MUJOCO_EGL_DEVICE_ID'] = str(mapping[str(physical)])
        print(f'Physical GPU {physical}, EGL {mapping[str(physical)]}', flush=True)
        sys.argv = [str(train), *overrides, f'hydra.run.dir={run}']
        runpy.run_path(str(train), run_name='__main__')
        return
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    expected = settings['code_sha256']
    for relative, digest in expected.items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Code/config lock changed: {relative}')
    for record in settings['input_files']:
        stat = Path(record['path']).stat()
        if stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
            raise RuntimeError(f'Dataset changed since preparation: {record["path"]}')
    command = [sys.executable, str(train), *overrides, '--cfg', 'job', '--resolve']
    resolved = subprocess.check_output(command, text=True)
    import yaml
    cfg = yaml.safe_load(resolved)
    assert cfg['training']['num_epochs'] == 7 and cfg['dataloader']['batch_size'] == 100
    assert cfg['optimizer']['lr'] == 5e-5 and cfg['training']['mixed_precision'] == 'bf16'
    assert cfg['task']['unseen_dataset_splits'] == ['libero_goal_chain_selected_view']
    if args.check_only:
        print(resolved)
        print('CONFIG CHECK PASSED; no training launched')
        return
    # Two actual idle checks; the command never takes cards with existing processes.
    first = gpu_snapshot(indices)
    print('First idle check passed; checking again in 60 seconds', flush=True)
    time.sleep(60)
    second = gpu_snapshot(indices)
    if [d['uuid'] for d in first] != [d['uuid'] for d in second]:
        raise RuntimeError('GPU identities changed during preflight')
    mapping = egl_mapping(second)
    run = Path(settings['output_root'])/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    run.mkdir(parents=True, exist_ok=False)
    (run/'resolved_config.yaml').write_text(resolved)
    (run/'settings.json').write_text(json.dumps(settings, indent=2))
    with socket.socket() as sock:
        sock.bind(('', 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, '-m', 'accelerate.commands.launch', '--multi_gpu',
           '--num_processes=4', '--num_machines=1', '--mixed_precision=bf16',
           f'--main_process_port={port}', f'--gpu_ids={args.gpus}',
           str(entry), '--settings', str(args.settings),
           '--gpus', args.gpus, '--worker']
    env = dict(os.environ, BPP_RUN_DIR=str(run), BPP_EGL_MAPPING=json.dumps(mapping))
    with (run/'train.log').open('w') as log:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    (run/'launch.json').write_text(json.dumps(dict(pid=process.pid, command=cmd,
        first_idle_check=first, second_idle_check=second, egl_mapping=mapping), indent=2))
    print(f'Launched PID {process.pid}; log: {run / "train.log"}', flush=True)


if __name__ == '__main__':
    main()
