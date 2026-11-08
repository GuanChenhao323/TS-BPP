"""R-only configuration and event readout contracts (no native BPP dependency)."""
import pytest
from ksp11 import config as C


def r_only_config(**kw):
    return C.resolve(dict(r_only='on', r_selection='short_history', explicit_max=4, kf_random=0,
                          z_source='off', cand_gate='off', **kw))


def test_r_only_configuration_rejects_leftover_mechanisms():
    cfg = r_only_config()
    assert C.n_slow_tokens(cfg) == 8
    for key, value in dict(kf_random=2, z_source='current', cand_gate='on', explicit_max=5,
                           r_selection='hard', readout_gate_input='on', gate_init='zero', corr='learned').items():
        with pytest.raises(ValueError):
            C.resolve(dict(cfg, **{key: value}))
    assert C.n_slow_tokens(C.resolve()) == 14


def test_r_only_recipes_share_everything_except_history_length():
    import yaml
    from pathlib import Path
    root=Path(__file__).parents[1]/'configs'
    a=yaml.safe_load((root/'ksp12_chain_l2_current_r.yaml').read_text())
    b=yaml.safe_load((root/'ksp12_chain_l2_history_r.yaml').read_text())
    assert a['encoder']['r_history_frames']==1 and b['encoder']['r_history_frames']==4
    a['encoder']['r_history_frames']=4
    a['name']=b['name']
    assert a==b
    assert a['training']['num_epochs']==7 and a['train']['obs_dropout']==0


def test_event_only_reader_has_four_slots_rejects_random_and_handles_empty():
    torch=pytest.importorskip('torch')
    from ksp11.history_r_reader import ShortHistoryRReader
    from ksp11 import keyframes as KF
    reader=ShortHistoryRReader(r_only_config(r_reader_dim=16, r_history_layers=1),24,12)
    state=reader.encode_history(torch.randn(2,4,5,24),torch.tensor([[-1.,-.7,-.35,0.]]).expand(2,-1),
                                torch.ones(2,4,dtype=torch.bool))
    kinds=torch.tensor([KF.type_index('grasp'),KF.type_index('release')])
    args=(torch.randn(2,24),torch.randn(2,12),kinds,torch.arange(2),torch.arange(2),0)
    mem=reader.compile_memory(*args)
    values=torch.randn(2,2,24,requires_grad=True)
    slots,tr=reader.read_view(state,mem,values,torch.ones(2,2),kinds,0)
    assert slots.shape==(2,4,24) and tr['r_weights'].shape==(2,4,3)
    slots.square().sum().backward()
    assert values.grad.abs().sum()>0 and reader.q_proj.weight.grad.abs().sum()>0
    assert all(p.grad is not None for p in reader.parameters())
    with pytest.raises(ValueError):
        reader.compile_memory(args[0],args[1],torch.tensor([0,KF.type_index('random')]),*args[3:])
    empty=reader.compile_memory(args[0][:0],args[1][:0],kinds[:0],args[3][:0],args[4][:0],0)
    slots,tr=reader.read_view(state.detach(),empty,values[:,:0],torch.ones(2,0),kinds[:0],0)
    assert slots.shape==(2,4,24) and not slots.any() and (tr['r_weights']==1).all()


def test_empty_view_attention_is_float32_even_with_bfloat16_reference():
    torch=pytest.importorskip('torch')
    pytest.importorskip('timm')
    from ksp11.matcher import ROnlyPathway
    pathway=ROnlyPathway(r_only_config(r_reader_dim=16,r_history_layers=1),32,24)
    ref=torch.zeros(2,24,dtype=torch.bfloat16)
    result=pathway({'corr':{'views':[None,None]}},{},torch.zeros(2,16),reference=ref)
    assert result['R'].shape==(2,8,24) and not result['R'].any()
    for v in result['views']:
        assert v['r_weights'].dtype==torch.float32
        assert v['r_weights'].detach().cpu().numpy().shape==(2,4,1)
