import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('experiment_lock',Path(__file__).parents[1]/'check_experiment_lock.py')
checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)

@pytest.mark.parametrize('registered,epoch,ok',[(None,2,True),(None,7,False),('epoch_0007_ema.ckpt',7,True),('epoch_0007_ema.ckpt',2,False),('../epoch_0007_ema.ckpt',7,False)])
def test_eval_epoch_is_explicitly_registered(tmp_path,monkeypatch,registered,epoch,ok):
    monkeypatch.setattr(checker,'ROOT',tmp_path)
    def put(name,data):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data));return p
    put('baseline.json',{'training_state':{'protocol':{'implementation_files':{}}}})
    put('reference_eval.json',{})
    put('trials/task/0.json',{'task_uid':'task','init_index':0,'prompt_episode_uid':'demo','prompt_index':0})
    count,unique,digest=checker.pairing(tmp_path/'trials')
    variant={'config_overrides':[],'source_sha256_overrides':{},'eval_overrides':[]}
    if registered is not None:variant['eval_checkpoint_name']=registered
    lock=put('lock.json',{'approved_variants':{'candidate':variant},'reference_artifacts_sha256':{},
                        'reference_config':'baseline.json','reference_eval_run':'reference_eval.json',
                        'eval_locked_paths':[],'evaluation_pairing':{'count':count,'unique_count':unique,'sha256':digest}})
    run=put('eval.json',{'checkpoint':f'/run/epoch_{epoch:04d}_ema.ckpt','checkpoint_sha256':'hash','status':'success'})
    args=SimpleNamespace(lock=lock,variant='candidate',config=None,preparation=None,source_root=None,
                         verify_assets=False,normalizer=None,selection=None,check_environment=False,
                         eval_run=run,eval_trials=tmp_path/'trials')
    errors,_=checker.check(args)
    assert (not errors)==ok,errors
