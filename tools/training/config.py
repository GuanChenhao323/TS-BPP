"""Small, strict experiment schema. Protocol constraints live in YAML."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_REGISTRY = 'docs/design/unified_launcher_registration_20261116_tools.json'


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    path=Path(path)
    return json.loads(path.read_text()) if path.suffix=='.json' else yaml.load(path.read_text(),Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader))


def dump_yaml(value):
    return yaml.dump(value,Dumper=getattr(yaml,'CSafeDumper',yaml.SafeDumper),sort_keys=False)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fields(value, required, optional=(), where='config'):
    require(isinstance(value, dict), f'{where} must be a mapping')
    require(set(required) <= value.keys(), f'{where} missing {sorted(set(required)-value.keys())}')
    require(value.keys() <= set(required) | set(optional), f'{where} unknown fields {sorted(value.keys()-set(required)-set(optional))}')


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value), f'Invalid identifier: {value!r}')
    return value


def absolute(value, label):
    require(isinstance(value, str) and Path(value).is_absolute(), f'{label} must be an absolute path')
    return str(Path(value))


def validate_gpus(indices, label):
    require(isinstance(indices, list) and indices and all(type(i) is int and i >= 0 for i in indices)
            and len(set(indices)) == len(indices), f'{label} must contain distinct nonnegative GPU indices')


def read_experiment(path):
    cfg = load(path)
    fields(cfg, ('schema_version','name','protocol','stage','runtime','output','cache','model','data','training','evaluation'))
    require(type(cfg['schema_version']) is int and cfg['schema_version'] == 1, 'Unsupported experiment schema')
    identifier(cfg['name']); identifier(cfg['protocol'])
    require(cfg['stage'] in ('screen','formal'), 'stage must be screen or formal')
    fields(cfg['runtime'], ('python','gpus','background'), where='runtime')
    gpus = cfg['runtime']['gpus']
    validate_gpus(gpus, 'runtime.gpus')
    require(type(cfg['runtime']['background']) is bool, 'background must be boolean')
    absolute(cfg['runtime']['python'], 'runtime.python')
    fields(cfg['output'], ('root',), ('run_id',), 'output')
    absolute(cfg['output']['root'], 'output.root')
    if cfg['output'].get('run_id') is not None: identifier(cfg['output']['run_id'])
    fields(cfg['cache'], ('root',), where='cache'); absolute(cfg['cache']['root'], 'cache.root')
    fields(cfg['model'], ('preset',), where='model'); identifier(cfg['model']['preset'])
    fields(cfg['data'], ('dataset','normalizer','aug_query_frac','aug_prompt_frac','aug_task_weight','epoch_rows'), where='data')
    identifier(cfg['data']['dataset'])
    for key in ('aug_query_frac','aug_prompt_frac'):
        require(type(cfg['data'][key]) in (int,float) and 0 <= cfg['data'][key] <= 1, key + ' must be within [0,1]')
    require(type(cfg['data']['aug_task_weight']) in (int,float) and cfg['data']['aug_task_weight'] > 0, 'Invalid aug_task_weight')
    require(cfg['data']['epoch_rows'] in ('natural','all'), 'Invalid epoch_rows')
    fields(cfg['training'], ('seed','epochs','stop_after_epoch','batch_per_gpu','gradient_accumulation','base_lr','precision'), where='training')
    tr = cfg['training']
    for key in ('epochs','batch_per_gpu','gradient_accumulation'):
        require(type(tr[key]) is int and tr[key] > 0, key + ' must be a positive integer')
    require(tr['gradient_accumulation'] == 1, 'Native complete-state workspace currently requires accumulation=1')
    require(type(tr['seed']) is int and tr['seed'] >= 0, 'Invalid seed')
    require(type(tr['base_lr']) in (int,float) and 0 < tr['base_lr'] < 1, 'Invalid base_lr')
    require(tr['precision'] in ('bf16','fp16','no'), 'Invalid precision')
    require(tr['stop_after_epoch'] is None or (type(tr['stop_after_epoch']) is int and 0 < tr['stop_after_epoch'] <= tr['epochs']), 'Invalid stop_after_epoch')
    if cfg['stage'] == 'screen': require(tr['stop_after_epoch'] == 2 and tr['epochs'] > 2, 'Screen requires full schedule and stop_after_epoch=2')
    fields(cfg['evaluation'], ('enabled','conditions'), ('gpus',), where='evaluation')
    validate_gpus(cfg['evaluation'].get('gpus', gpus), 'evaluation.gpus')
    require(type(cfg['evaluation']['enabled']) is bool and isinstance(cfg['evaluation']['conditions'], list), 'Invalid evaluation settings')
    registered = json.loads((ROOT/LAUNCHER_REGISTRY).read_text())
    protocol_path = ROOT/'configs/protocols'/(cfg['protocol']+'.yaml')
    dataset_path = ROOT/'configs/datasets'/(cfg['data']['dataset']+'.yaml')
    for kind, name, profile in [('protocols',cfg['protocol'],protocol_path),('datasets',cfg['data']['dataset'],dataset_path)]:
        require(name in registered[kind] and hashlib.sha256(profile.read_bytes()).hexdigest()==registered[kind][name],
                'Unregistered or changed '+kind+' profile: '+name)
    protocol = load(protocol_path)
    dataset = load(dataset_path)
    require(protocol['id'] == cfg['protocol'] and dataset['id'] == cfg['data']['dataset'], 'Profile identity mismatch')
    require(protocol['backend'] == 'ksp11', 'Unsupported training backend')
    require(cfg['model']['preset'] in protocol['models'] and dataset['id'] in protocol['datasets'], 'Unregistered model/dataset for this protocol')
    require(len(gpus) == protocol['world_size'], f"Protocol requires {protocol['world_size']} GPUs")
    require(tr == protocol['training'], 'Training settings differ from registered protocol; register a new protocol explicitly')
    require({k: cfg['data'][k] for k in protocol['sampling']} == protocol['sampling'], 'Sampling settings differ from registered protocol')
    require(cfg['data']['normalizer'] == dataset['normalizer']['id'], 'Normalizer does not match the dataset profile')
    require(cfg['evaluation']['enabled'] and cfg['evaluation']['conditions'] == list(protocol['screen']['conditions']), 'Both registered screening conditions are required')
    if cfg['stage'] == 'formal':
        require(protocol.get('formal') is not None, 'No formal training budget is authorized for this protocol')
        raise ValueError('Use an explicitly approved formal protocol and verified parent screen; this protocol is screening-only')
    return copy.deepcopy(cfg), protocol, dataset


def summary(cfg):
    n = len(cfg['runtime']['gpus']); tr = cfg['training']
    return dict(name=cfg['name'], gpus=cfg['runtime']['gpus'], world_size=n,
                evaluation_gpus=cfg['evaluation'].get('gpus', cfg['runtime']['gpus']),
                dataset=cfg['data']['dataset'], model=cfg['model']['preset'], output_root=cfg['output']['root'],
                global_batch=n*tr['batch_per_gpu']*tr['gradient_accumulation'], base_lr=tr['base_lr'],
                native_peak_lr=tr['base_lr']*n, schedule_epochs=tr['epochs'], stop_after_epoch=tr['stop_after_epoch'])
