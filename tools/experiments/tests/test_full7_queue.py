import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pytest

spec=importlib.util.spec_from_file_location('queue_full7',Path(__file__).parents[1]/'queue_l2_history_r_full7.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)

@pytest.mark.parametrize('prior_failed,bad_record',[(False,False),(True,False),(False,True)])
def test_queue_waits_for_success_and_chains_epoch7_evaluations(tmp_path,monkeypatch,prior_failed,bad_record):
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    (old/'resolved_config.yaml').write_text('pinned predecessor')
    for rank in range(8):
        (old/f'progress.rank{rank}.json').write_text(json.dumps({'status':'failed' if prior_failed else 'stopped_after_epoch','completed_epochs':2}))
    setup="from pathlib import Path;import json;r=Path("+repr(str(new))+");"
    train=setup+"[(r/f'progress.rank{i}.json').write_text(json.dumps({'status':'complete','completed_epochs':7})) for i in range(8)];(r/'checkpoints').mkdir();(r/'checkpoints/epoch_0007_ema.ckpt').write_bytes(b'checkpoint')"
    evaluations=[]
    for name in ['clean','reloc05']:
        out=new/name
        script="from pathlib import Path;import json;p=Path("+repr(str(out))+");p.mkdir();(p/'run.json').write_text(json.dumps({'checkpoint_sha256':'{checkpoint_sha256}'}))"
        if bad_record and name=='clean':script=script.replace('{checkpoint_sha256}','wrong-hash')
        evaluations.append({'name':name,'out':str(out),'command':[sys.executable,'-c',script],'verify_command':[sys.executable,'-c','pass']})
    plan={'run':str(new),'predecessor':str(old),'predecessor_config_sha256':q.sha(old/'resolved_config.yaml'),'source':str(new),
          'environment':{},'pinned_helpers':{},'storage_root':str(tmp_path),'storage_headroom_bytes':1,
          'preflight_command':[sys.executable,'-c','pass'],'input_check_command':[sys.executable,'-c',setup+"(r/'input_equivalence.json').write_text(json.dumps({'status':'passed'}))"],
          'train_command':[sys.executable,'-c',train],'evaluations':evaluations}
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    monkeypatch.setattr(sys,'argv',['queue','--plan',str(path)])
    monkeypatch.setattr(q,'run_processes',lambda _:[])
    monkeypatch.setattr(q,'gpu_snapshot',lambda ids:[{'used_mib':0,'utilization':0,'pids':[]} for _ in ids])
    monkeypatch.setattr(q,'storage',lambda *args:{'checked':True})
    monkeypatch.setattr(q.time,'sleep',lambda _:None)
    if prior_failed:
        with pytest.raises(RuntimeError,match='Predecessor failed'):q.main()
        assert not (new/'train.log').exists()
        assert q.read(new/'queue_status.json')['phase']=='failed'
    elif bad_record:
        with pytest.raises(RuntimeError,match='clean verification'):q.main()
        outcome=q.read(new/'queue_status.json')
        assert outcome['evaluation_exit_codes']=={'clean':0,'reloc05':0}
        assert (new/'reloc05_verification.log').exists()
        assert outcome['phase']=='failed'
    else:
        q.main()
        assert q.read(new/'queue_status.json')['phase']=='completed'
        for name in ['clean','reloc05']:
            assert q.read(new/name/'run.json')['checkpoint_sha256']==hashlib.sha256(b'checkpoint').hexdigest()
