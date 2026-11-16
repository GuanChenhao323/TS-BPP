import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import pytest
import yaml

sys.path.insert(0,str(Path(__file__).parents[1]))
import tools.training.config as config
import tools.training.cache as cache
import tools.training.backend as backend
import tools.training.runner as runner
import tools.training.runtime as runtime


def example(tmp_path):
    cfg=config.load(config.ROOT/'configs/experiments/action_cross.yaml')
    cfg['runtime']['python']=sys.executable
    cfg['output']['root']=str(tmp_path/'results')
    cfg['cache']['root']=str(tmp_path/'cache')
    path=tmp_path/'experiment.yaml';path.write_text(yaml.safe_dump(cfg))
    return cfg,path


def test_yaml_controls_gpu_and_output_directory(tmp_path):
    cfg,path=example(tmp_path);cfg['runtime']['gpus']=[0,2,4,6];path.write_text(yaml.safe_dump(cfg))
    exp,_,_=config.read_experiment(path)
    result=config.summary(exp)
    assert result['gpus']==[0,2,4,6] and result['global_batch']==400
    assert result['output_root']==str(tmp_path/'results') and result['native_peak_lr']==.0002


@pytest.mark.parametrize('change',[('gpus',[1,1,2,3]),('gpus',[0,1]),('background','true')])
def test_invalid_runtime_fails_before_any_output(tmp_path,change):
    cfg,path=example(tmp_path);cfg['runtime'][change[0]]=change[1];path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):config.read_experiment(path)
    assert not (tmp_path/'results').exists()


def test_unknown_and_unregistered_settings_rejected(tmp_path):
    cfg,path=example(tmp_path);cfg['training']['epochs']=2;path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):config.read_experiment(path)
    cfg,path=example(tmp_path);cfg['training']['batch_per_gpu']=50;path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='registered protocol'):config.read_experiment(path)
    cfg,path=example(tmp_path);cfg['training']['learing_rate']=.1;path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='unknown fields'):config.read_experiment(path)
    cfg,path=example(tmp_path);cfg['stage']='formal';path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='No formal'):config.read_experiment(path)


def original_scan(tmp_path):
    run=tmp_path/'old';run.mkdir()
    data=tmp_path/'data';data.write_bytes(b'dataset')
    (run/'resolved_config.yaml').write_text('hello: world')
    cache.write(run/'current_data_fingerprints.json',dict(files=[dict(path=str(data),bytes=7,sha256=cache.sha(data))]))
    cache.write(run/'asset_preflight.json',dict(status='passed',config_sha256=cache.sha(run/'resolved_config.yaml'),
        checked_files=1,current_fingerprints_sha256=cache.sha(run/'current_data_fingerprints.json'),comparison_limit='historical unproven'))
    return run,data


def test_import_reuses_original_scan_and_detects_changes(tmp_path,monkeypatch):
    run,data=original_scan(tmp_path);c=cache.Cache(tmp_path/'cache')
    record=c.import_fingerprints(run,'data_v1');original_time=(run/'current_data_fingerprints.json').stat().st_mtime_ns
    assert record['original_scan_time_ns']==original_time
    def forbid(_):raise AssertionError('No data contents should be re-read')
    monkeypatch.setattr(cache,'sha',forbid)
    assert c.dataset('data_v1')['content_id']==record['content_id']
    data.write_bytes(b'changed')
    with pytest.raises(ValueError,match='metadata changed'):c.dataset('data_v1')


def test_copying_scan_receipt_does_not_legitimize_modified_data(tmp_path):
    run,data=original_scan(tmp_path);data.write_bytes(b'changed')
    with pytest.raises(ValueError,match='after the original scan'):
        cache.Cache(tmp_path/'cache').import_fingerprints(run,'x')


def test_asset_hash_cache_only_rehashes_modified_file(tmp_path):
    f=tmp_path/'weight';f.write_bytes(b'weights');c=cache.Cache(tmp_path/'cache');h=cache.sha(f)
    c.verify_file(f,h);c.verify_file(f,h)
    assert c.hashes==1 and c.hits==1
    f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='content differs'):c.verify_file(f,h)


def minimal_config():
    return dict(exp_name='one',logging={'name':'one'},multi_run={'run_dir':'a'},
        task={'dataset':{'cache_dir':'a','seed':0}},optimizer={'lr':.1},
        training_state={'from_state':None,'storage_budget':{'root':'a'},'protocol':{'implementation_files':{
            'implementation/ksp11/policy.py':'model','tools/experiments/action_cross_screen.py':'old-launcher'}}})


def test_semantic_cache_excludes_controller_and_paths_not_training():
    a=minimal_config();b=copy.deepcopy(a)
    b['exp_name']='two';b['logging']['name']='two';b['multi_run']['run_dir']='b';b['task']['dataset']['cache_dir']='b'
    b['training_state']['storage_budget']['root']='b'
    b['training_state']['protocol']['implementation_files']['tools/experiments/action_cross_screen.py']='new-launcher'
    b['training_state']['protocol']['implementation_files']['tools/training/runner.py']='new'
    key=lambda x,w=4,d='data':backend.semantic_key(x,w,{'torch':'2.8'},d)
    assert key(a)==key(b)
    b['optimizer']['lr']=.2;assert key(a)!=key(b)
    assert key(a)!=key(a,8) and key(a)!=key(a,d='other-data')
    b=copy.deepcopy(a);b['training_state']['protocol']['implementation_files']['implementation/ksp11/policy.py']='other'
    assert key(a)!=key(b)


def test_lock_rejects_parallel_owner(tmp_path):
    path=tmp_path/'lock'
    with cache.exclusive(path):
        with pytest.raises(RuntimeError,match='Already in use'):
            with cache.exclusive(path):pass


def test_real_torchrun_arguments_from_backend():
    from torch.distributed.run import parse_args
    command=backend.distributed_command('python',4,Path('/source'),Path('/source/probe.py'),'--run','/run','--mode','smoke')
    parsed=parse_args(command[3:])
    assert parsed.training_script=='/source/tools/experiments/nas_runtime.py'
    assert parsed.training_script_args==['/source/probe.py','--run','/run','--mode','smoke']


def test_process_failure_records_real_error(tmp_path):
    run=tmp_path/'run';run.mkdir()
    with pytest.raises(RuntimeError,match='ROOT_CAUSE'):
        with runtime.Manager(run) as m:
            m.command('probe',[sys.executable,'-c',"raise ValueError('ROOT_CAUSE')"],os.environ.copy())
    state=cache.read(run/'status.json')
    assert state['status']=='failed' and state['phase']=='probe' and state['exit_code']!=0
    assert any('ROOT_CAUSE' in line for line in state['error_tail'])
    assert Path(state['log']).is_file()


def test_old_passed_receipt_is_archived_before_new_worker(tmp_path):
    cache.write(tmp_path/'engineering.rank0.json',{'status':'passed'})
    with runtime.Manager(tmp_path) as m:
        m.command('engineering',[sys.executable,'-c','pass'],os.environ.copy(),fresh=['engineering.rank0.json'])
        assert not (tmp_path/'engineering.rank0.json').exists()
        assert (m.logs/'previous_engineering.rank0.json').is_file()


def test_stop_does_not_signal_recycled_pid(tmp_path,monkeypatch):
    cache.write(tmp_path/'status.json',{'controller':{'host':runtime.socket.gethostname(),'pid':123,'boot_id':'old','start_token':'x'}})
    def forbid(*args):raise AssertionError('must not signal stale identity')
    monkeypatch.setattr(runtime.os,'kill',forbid)
    assert runtime.stop(tmp_path)=='No matching process is running.'


def test_background_launch_uses_user_output_and_dedicated_session(tmp_path,monkeypatch):
    cfg,path=example(tmp_path)
    monkeypatch.setattr(cache.Cache,'dataset',lambda *a:{'content_id':'test'})
    run,exp=runner.prepare_run(path)
    assert run.parent==tmp_path/'results'
    captured={}
    def spawn(command,**kw):captured.update(command=command,**kw);return SimpleNamespace(pid=99)
    monkeypatch.setattr(runner.subprocess,'Popen',spawn)
    runner.dispatch(run,exp)
    assert captured['start_new_session'] and captured['stdin']==subprocess.DEVNULL
    assert captured['command'][-1]==str(run)
    frozen,_,_=runner.load_run(run);assert frozen==exp
    (run/'experiment.yaml').write_text('tampered: true')
    with pytest.raises(ValueError,match='Frozen'):runner.load_run(run)


def test_gpu_locks_reject_busy_process_and_release(tmp_path,monkeypatch):
    row=dict(index=4,uuid='uuid-4',name='A100',memory_mib=10,utilization=0,driver='550',has_process=False)
    monkeypatch.setattr(runtime,'gpu_snapshot',lambda _: [dict(row)])
    monkeypatch.setattr(runtime.time,'sleep',lambda _:None)
    c=cache.Cache(tmp_path/'cache');p=dict(gpu_model='A100',idle_seconds=60);events=[]
    with runtime.reserve_gpus([4],p,c,lambda *a,**kw:events.append(kw)):
        with pytest.raises(RuntimeError,match='Already in use'):
            with runtime.reserve_gpus([4],p,c,lambda *a,**kw:None):pass
    assert len(events)==3
    row['has_process']=True
    with pytest.raises(ValueError,match='busy'):
        with runtime.reserve_gpus([4],p,c,lambda *a,**kw:None):pass
    row['has_process']=False
    with runtime.reserve_gpus([4],p,c,lambda *a,**kw:None):pass


def test_command_timeout_stops_only_owned_group(tmp_path):
    with pytest.raises(TimeoutError):
        with runtime.Manager(tmp_path) as m:
            m.command('hung',[sys.executable,'-c','import time; time.sleep(30)'],os.environ.copy(),timeout=.2)
    assert cache.read(tmp_path/'status.json')['status']=='failed'


def test_evaluation_sample_count_comes_from_protocol(tmp_path):
    import tools.training.evaluation as evaluation
    for i in range(3):
        cache.write(tmp_path/'trials'/'task'/f'{i}.json',dict(task_uid='task',init_index=i,
            prompt_episode_uid='prompt',prompt_index=0,status='ok',trial_id=str(i),success=True,transform={},relocation=None))
    rows=evaluation.trials(tmp_path/'trials',3)
    assert evaluation.report(rows,rows,dict(trials=3,min_successes=3))['passed']
    with pytest.raises(ValueError,match='Expected 4'):evaluation.trials(tmp_path/'trials',4)


def test_validate_runs_engineering_without_starting_training(tmp_path,monkeypatch):
    from contextlib import contextmanager
    cfg,path=example(tmp_path);run=tmp_path/'run';run.mkdir()
    cache.write(run/'prepared.json',{})
    (run/'resolved_config.yaml').write_text('model: test')
    protocol={'screen':{'optimizer_steps':13062},'gradient_checks':[]}
    prep={'source_root':str(tmp_path/'source'),'world_size':4}
    monkeypatch.setattr(runner,'load_run',lambda _: (cfg,protocol,{'id':'test'}))
    monkeypatch.setattr(backend,'verify_lock',lambda *a: ({},prep))
    monkeypatch.setattr(backend,'environment',lambda *a,**k: {})
    monkeypatch.setattr(runner,'asset_record',lambda *a: {'content_id':'data'})
    monkeypatch.setattr(runner,'key_for',lambda *a:'key')
    class FakeCache:
        root=tmp_path/'cache'
        hashes=0;hits=1
        def get(self,kind,key):
            return {'receipt':{'status':'passed'}} if kind=='inputs' else None
        def put(self,*a):pass
    monkeypatch.setattr(runner,'Cache',lambda _:FakeCache())
    @contextmanager
    def gpu(*args):
        yield [dict(name='A100',driver='550')]*4
    monkeypatch.setattr(runner,'reserve_gpus',gpu)
    commands=[]
    def command(self,phase,args,env,**kw):
        commands.append(phase)
        assert phase=='engineering'
        for rank in range(4):
            cache.write(run/f'engineering.rank{rank}.json',dict(status='passed',world_size=4,batch_size=100,
                                                               config_sha256=cache.sha(run/'resolved_config.yaml')))
    monkeypatch.setattr(runtime.Manager,'command',command)
    runner.execute(run,validation_only=True)
    assert commands==['engineering']
    assert cache.read(run/'validation_result.json')['training_started'] is False
    assert cache.read(run/'status.json')['phase']=='validated'
