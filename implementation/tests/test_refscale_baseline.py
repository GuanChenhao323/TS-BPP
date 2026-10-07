"""Independent original-source parity tests for unchanged execution behavior."""
import copy,hashlib,importlib.util,os,subprocess,sys
from pathlib import Path
import unittest
import torch
from tsbpp.history_features import NativeHistoryFeatures
from tsbpp.evidence import PromptEffectVerifier
from tsbpp.refscale_protocol import model_for_arm
from test_refscale_contract import TinyNativeObservation,history_fixture

BASE='ac98053f79cc81c6652fe67214c30e4e66a5745a'
SHAS={'history_features.py':'411b2ae46180c5ed0b286421c7fba0b990503a26',
      'evidence.py':'87f1450f37d1a3c678fc6cb85d58c33a6e9f9b71'}

def original_module(filename):
    override=os.environ.get('TSBPP_REFSCALE_BASELINE_DIR')
    if override:
        raw=(Path(override)/filename).read_bytes()
    else:
        root=Path(__file__).resolve().parents[2]
        raw=subprocess.run(['git','show',f'{BASE}:implementation/tsbpp/{filename}'],cwd=root,
                           check=True,capture_output=True).stdout
    observed=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if observed!=SHAS[filename]:raise ValueError('Independent original source hash mismatch')
    import types
    name='tsbpp._refscale_original_'+filename[:-3]
    mod=types.ModuleType(name);mod.__file__=f'{BASE}:{filename}';sys.modules[name]=mod
    exec(compile(raw,mod.__file__,'exec'),mod.__dict__)
    return mod

class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_history=original_module('history_features.py')
        cls.old_evidence=original_module('evidence.py');torch.set_num_threads(2)

    def test_original_history_output_gradients_update_and_rng(self):
        torch.manual_seed(401)
        e=TinyNativeObservation();old=self.old_history.NativeHistoryFeatures(4,8,2,hidden_dim=7)
        new=NativeHistoryFeatures(4,8,2,hidden_dim=7);new.load_state_dict(old.state_dict(),strict=True)
        enew=copy.deepcopy(e);obs,kw=history_fixture()
        oldopt=torch.optim.AdamW(list(old.parameters())+list(e.parameters()),lr=.002)
        newopt=torch.optim.AdamW(list(new.parameters())+list(enew.parameters()),lr=.002)
        rng=torch.get_rng_state().clone();a=old(e,obs,**kw);end=torch.get_rng_state().clone()
        torch.set_rng_state(rng);b=new.encode_views(enew,obs,**kw).execution_view()
        self.assertTrue(torch.equal(end,torch.get_rng_state()))
        for left,right in zip(a,b):torch.testing.assert_close(left,right,rtol=0,atol=0)
        a[0].square().mean().backward();b[0].square().mean().backward()
        for left,right in zip(list(old.parameters())+list(e.parameters()),list(new.parameters())+list(enew.parameters())):
            if left.grad is None:self.assertIsNone(right.grad)
            else:torch.testing.assert_close(left.grad,right.grad,rtol=0,atol=0)
        oldopt.step();newopt.step()
        for left,right in zip(list(old.parameters())+list(e.parameters()),list(new.parameters())+list(enew.parameters())):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        self.assertEqual(e.calls,enew.calls)

    def test_none_mode_matches_original_verifier_full_backward(self):
        torch.manual_seed(9);old=self.old_evidence.PromptEffectVerifier(8,2,2,7)
        new=PromptEffectVerifier(8,2,2,7,interface_normalization='none');new.load_state_dict(old.state_dict(),strict=True)
        g=torch.randn(2,3,2,8,requires_grad=True);e=torch.randn(2,4,8,requires_grad=True)
        gn=g.detach().clone().requires_grad_();en=e.detach().clone().requires_grad_()
        tv=torch.tensor([[True,True,False],[True,False,False]]);ev=torch.tensor([[True,True,False,False],[True,False,True,False]])
        a=old(g,e,tv,ev);b=new(gn,en,tv,ev)
        torch.testing.assert_close(a['logits'],b['logits'],rtol=0,atol=0)
        self.assertTrue(torch.equal(a['valid'],b['valid']))
        a['logits'].square().sum().backward();b['logits'].square().sum().backward()
        torch.testing.assert_close(g.grad,gn.grad,rtol=0,atol=0);torch.testing.assert_close(e.grad,en.grad,rtol=0,atol=0)
        for x,y in zip(old.parameters(),new.parameters()):torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)

    def test_matrix_changes_only_explicit_model_fields(self):
        model=dict(_target_='tsbpp.structured_factory.build_joint_policy',supervision_mode='weak_progress',unroll_steps=1,
            approved_sidecars={},loss_supervision_provider=None,loss_weights={'match':.1},
            encoder_config={'locator_source':'native_current','verifier_config':{'layers':2}},
            native_model_config={'note':'untouched'},runtime_config={'threshold':.7})
        original=copy.deepcopy(model)
        for arm in 'ABCD':
            c=model_for_arm(model,arm)
            self.assertEqual(c['loss_weights'],model['loss_weights']);self.assertEqual(c['runtime_config'],model['runtime_config'])
            self.assertEqual(c['native_model_config'],model['native_model_config'])
            self.assertEqual(c['encoder_config']['verifier_config']['layers'],2)
        self.assertEqual(model,original)
        self.assertTrue(model_for_arm(model,'A')['allow_legacy_reference_diagnostic'])
        self.assertFalse(model_for_arm(model,'D')['allow_legacy_reference_diagnostic'])

    def test_matrix_does_not_convert_privileged_or_old_static_run(self):
        with self.assertRaises(ValueError):model_for_arm({'supervision_mode':'privileged_diagnostic'},'D')
        with self.assertRaises(ValueError):model_for_arm({},'E')

if __name__=='__main__':unittest.main()
