"""Source-level PERF15 regressions. Toy vision fixtures, not LIBERO success.

The independent references are exact Git blobs from 9676e942. No model weights,
server dataset, GPU timing or full BPP integration is implied by CPU success.
"""
import copy
from contextlib import nullcontext
import hashlib
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torchvision.transforms import RandomCrop, Resize, ColorJitter, Normalize

from tsbpp import temporal_visual, crpa_execution
from tsbpp.visual_feature_store import VisualFeatureRows, register_feature_table
from tsbpp.crpa_index_cache import (lattice_plan, endpoint_plan,
    clear_alignment_index_cache, alignment_index_cache_info)

ROOT = Path(__file__).resolve().parents[2]


def git_reference(name, sha):
    raw = subprocess.run(['git', 'cat-file', 'blob', sha], cwd=ROOT,
                         check=True, capture_output=True).stdout
    actual = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if actual != sha:
        raise AssertionError('Reference blob SHA mismatch')
    module = types.ModuleType(name)
    module.__file__ = 'git-blob:' + sha
    sys.modules[name] = module
    exec(compile(raw, module.__file__, 'exec'), module.__dict__)
    return module


OLD_VISUAL = git_reference('perf15_old_visual', '4acfba81268c2b5578eca4b8cd1bd4477de87847')
OLD_CRPA = git_reference('perf15_old_crpa', 'bc2e3c92103cb1cde1557e8fb64fc13c5db3b1b4')


class Normalizer:
    def __init__(self, prompt=False):
        self.prompt = prompt
    def normalize(self, images):
        return {key: value * (.9 if self.prompt else .8) + .01 for key, value in images.items()}
    def get_prompt_normalizer(self):
        return Normalizer(True)


class TinyVision(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(3, width)
        self.calls = 0
        self.grad_checkpointing = False
    def forward(self, x):
        self.calls += 1
        return torch.sin(self.linear(x.mean((-1, -2)))).unsqueeze(1).expand(-1, 5, -1)


class VisualPolicy(nn.Module):
    """Only interfaces consumed by the REAL StepVisualBatch are represented."""
    cameras = ('agentview_rgb', 'eye_in_hand_rgb')
    def __init__(self, width=8):
        super().__init__()
        self.models = nn.ModuleDict({camera: TinyVision(width) for camera in self.cameras})
        self.projections = nn.ModuleDict({camera: nn.Linear(width, width) for camera in self.cameras})
        transform = lambda: nn.Sequential(RandomCrop(7), Resize(8, antialias=True), ColorJitter(.3,.4,.5,.08))
        encoder = types.SimpleNamespace(training=True, ordered_rgb_keys=self.cameras,
            key_model_map=self.models, key_projection_map=self.projections,
            key_non_prompt_train_image_transform_map={c: nn.Identity() for c in self.cameras},
            key_train_transform_map={c: transform() for c in self.cameras},
            key_eval_transform_map={c: nn.Identity() for c in self.cameras},
            model_normalization_transform=Normalize((.4,.5,.6),(.2,.3,.4)),
            use_vision_norm=True, n_emb=width, aggregate_feature=lambda value:value[:,:1])
        def prompt_encode(camera, images):
            return self.projections[camera](self.models[camera](encoder.model_normalization_transform(images)))
        tokenizer = types.SimpleNamespace(rgb_keys=self.cameras, encode_transformed_camera=prompt_encode)
        self.obs_encoder = types.SimpleNamespace(current_encoder=encoder, tokenizer=tokenizer,
                                                 current_rgb_keys=self.cameras)
        self.normalizer = Normalizer()


def fixture(device='cpu'):
    g = torch.Generator().manual_seed(916)
    sources = ('q0','q1','q0','q1','q0','q1')
    indices = (0,0,1,1,0,2)  # duplicate q0/frame0, nontrivial group reordering
    batch = dict(query_uids=('q0','q1'), prompt_uid='a', paired_prompt_uid='b', third_prompt_uid='c')
    images = {c:torch.rand(6,3,8,8,generator=g).to(device) for c in VisualPolicy.cameras}
    for camera in images:
        images[camera][4] = images[camera][0]
    batch['frame_pool'] = dict(source_uids=sources, source_indices=indices, images=images)
    batch['steps'] = [dict(frame_pool_indices=torch.tensor([[0,2],[1,5]], device=device),
        history=dict(frame_pool_indices=torch.tensor([[0,2,-1],[1,3,5]], device=device)))]
    batch['comparison_reference'] = dict(history=dict(frame_pool_indices=torch.tensor([[0],[-1]], device=device)))
    batch['adapter_diagnostics'] = dict(prompt_raw_obs_indices=[0,2], prompt_terminal_raw_obs_index=4)
    for prefix in ('', 'paired_', 'third_'):
        batch[prefix+'prompt'] = dict(chunk_valid=torch.ones(2,dtype=torch.bool,device=device),
            chunk_obs={c:torch.rand(2,3,8,8,generator=g).to(device) for c in VisualPolicy.cameras},
            terminal_obs={c:torch.rand(3,8,8,generator=g).to(device) for c in VisualPolicy.cameras})
        if prefix:
            batch['adapter_diagnostics'][prefix+'prompt_visual_sources'] = dict(
                prompt_raw_obs_indices=[0,2], prompt_terminal_raw_obs_index=4)
    return batch


def visual_outputs(batch):
    values=[]
    for step in batch['steps']:
        values.extend(step['rgb_features'].values())
        values.extend(step['history']['rgb_features'].values())
    values.extend(batch['comparison_reference']['history']['rgb_features'].values())
    for prefix in ('', 'paired_', 'third_'):
        values.extend(batch[prefix+'prompt']['visual_tokens'].values())
    return values


def graph_node_counts(value):
    from collections import Counter
    todo, seen, counts = [value.grad_fn], set(), Counter()
    while todo:
        node=todo.pop()
        if node is None or node in seen:
            continue
        seen.add(node); counts[type(node).__name__]+=1
        todo.extend(item[0] for item in node.next_functions)
    return counts


class Perf15ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads(); torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
    def setUp(self):
        torch.manual_seed(509); clear_alignment_index_cache()

    def test_exact_source_visual_pipeline_with_triplet_and_missing_reference(self):
        policies=[VisualPolicy(), VisualPolicy()]
        policies[1].load_state_dict(policies[0].state_dict())
        raw=fixture(); outputs=[]; gradients=[]; records=[]
        for module, policy in zip((OLD_VISUAL,temporal_visual),policies):
            before=torch.get_rng_state().clone()
            view=module.StepVisualBatch(policy,raw,global_seed=23,optimizer_step=7,
                                       deduplicate=True,checkpoint_frames=3)
            result,report=view.encode()
            values=visual_outputs(result)
            loss=sum((i+1)*x.square().mean() for i,x in enumerate(values))
            calls=sum(m.calls for m in policy.models.values())
            loss.backward()
            self.assertEqual(calls,sum(m.calls for m in policy.models.values()))
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            outputs.append(values);records.append(report)
            gradients.append({n:p.grad.clone() for n,p in policy.named_parameters()})
        for a,b in zip(*outputs): torch.testing.assert_close(a,b,atol=0,rtol=0)
        for name in gradients[0]:
            torch.testing.assert_close(gradients[0][name],gradients[1][name],atol=2e-6,rtol=2e-6)
        for key in ('groups','branches','backbone_batches','unique_augmented_frames','deduplication_ratio'):
            self.assertEqual(records[0][key],records[1][key])
        self.assertFalse(records[1]['visual_activation_checkpointing'])
        self.assertEqual(records[1]['feature_routing'],'batched-index-v1')
        optimizers=[torch.optim.AdamW(p.parameters(),lr=1e-4) for p in policies]
        for opt in optimizers: opt.step()
        for p,q in zip(policies[0].parameters(),policies[1].parameters()):
            torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-6)

    def test_repeated_and_deduplicated_modes_keep_legacy_read_only_debug_view(self):
        policy=VisualPolicy();raw=fixture(); encoded=[]
        for deduplicate in (False,True):
            view=temporal_visual.StepVisualBatch(policy,raw,global_seed=3,optimizer_step=2,
                deduplicate=deduplicate,checkpoint_frames=3)
            prepared,report=view.encode();encoded.append(view)
            self.assertTrue(all(isinstance(v,VisualFeatureRows) for v in view.features.values()))
        for branch, rows in encoded[0].features.items():
            for position, value in rows.items():
                torch.testing.assert_close(value,encoded[1].features[branch][position],rtol=1e-6,atol=1e-7)

    def test_corrupt_duplicate_pixels_are_still_rejected(self):
        raw=fixture();raw['frame_pool']['images']['agentview_rgb'][4,0,0,0]+=.2
        with self.assertRaisesRegex(ValueError,'inconsistent source pixels'):
            temporal_visual.StepVisualBatch(VisualPolicy(),raw,global_seed=3,optimizer_step=2,
                deduplicate=True,checkpoint_frames=3).encode()

    def test_hidden_backbone_checkpoint_flag_is_rejected(self):
        p=VisualPolicy();p.models['agentview_rgb'].grad_checkpointing=True
        with self.assertRaisesRegex(ValueError,'recomputation must be disabled'):
            temporal_visual.StepVisualBatch(p,fixture(),global_seed=3,optimizer_step=2,
                deduplicate=True,checkpoint_frames=3)

    def test_visual_forward_and_backward_never_call_checkpoint_wrapper(self):
        with patch('torch.utils.checkpoint.checkpoint',side_effect=AssertionError('checkpoint called')):
            p=VisualPolicy();view=temporal_visual.StepVisualBatch(p,fixture(),global_seed=3,optimizer_step=2,
                deduplicate=True,checkpoint_frames=3)
            out,_=view.encode();sum(v.sum() for v in visual_outputs(out)).backward()

    def test_sparse_feature_rows_and_duplicate_gradients_double_precision(self):
        table=torch.randn(5,2,3,dtype=torch.double,requires_grad=True)
        mapping={7:1,0:3,4:1};rows=VisualFeatureRows(table,mapping)
        actual=rows.gather((2,4),(0,4,7))
        ref=table.new_zeros(8,2,3)
        ref[torch.tensor([0,4,7])]=torch.stack([table[mapping[p]] for p in (0,4,7)])
        torch.testing.assert_close(actual,ref.reshape(2,4,2,3),rtol=0,atol=0)
        grad=torch.randn_like(actual)
        ga,=torch.autograd.grad(actual,table,grad,retain_graph=True)
        gb,=torch.autograd.grad(ref.reshape_as(actual),table,grad)
        torch.testing.assert_close(ga,gb,rtol=0,atol=0)
        self.assertTrue(torch.autograd.gradcheck(lambda x:VisualFeatureRows(x,mapping).gather((2,4),(0,4,7)),(table,)))

    def test_empty_routes_have_zero_output_and_no_fake_observations(self):
        table=torch.randn(4,3,requires_grad=True)
        out=VisualFeatureRows(table,{}).gather((2,3),())
        self.assertFalse(out.requires_grad);self.assertEqual(out.shape,(2,3,3));self.assertFalse(out.any())

    def test_invalid_routing_and_shape_are_rejected(self):
        with self.assertRaises(ValueError):VisualFeatureRows(torch.randn(2,3),{0:2})
        rows=VisualFeatureRows(torch.randn(2,3),{0:0,3:1})
        for shape,indices in (((2,),[0,3]),((4,),[0,0]),((4,),[0])):
            with self.assertRaises(ValueError):rows.gather(shape,indices)

    def test_feature_graph_has_one_gather_instead_of_per_frame_selects(self):
        x=torch.randn(150,8,requires_grad=True)
        rows=VisualFeatureRows(x,{i:i%100 for i in range(120)})
        new=rows.gather((120,),range(120))
        old=torch.stack([x[i%100] for i in range(120)])
        nc,oc=graph_node_counts(new),graph_node_counts(old)
        self.assertEqual(nc['SelectBackward0'],0)
        self.assertEqual(nc['IndexSelectBackward0'],1)
        self.assertEqual(oc['SelectBackward0'],120)

    def test_no_trainable_visual_features_are_reused_across_updates(self):
        p=VisualPolicy();raw=fixture();first=None
        for step in range(2):
            v=temporal_visual.StepVisualBatch(p,raw,global_seed=3,optimizer_step=step,
                deduplicate=True,checkpoint_frames=3)
            out,_=v.encode();table=next(iter(v.features.values())).table
            if first is not None:self.assertIsNot(table,first)
            first=table
            sum(x.square().mean() for x in visual_outputs(out)).backward()
            for parameter in p.parameters():parameter.grad=None

    def test_exact_crpa_outputs_and_gradients_across_shapes(self):
        for shape in ((1,1),(1,7),(6,1),(2,3),(3,2),(5,6),(13,9)):
            for dtype in (torch.float32,torch.float64):
                with self.subTest(shape=shape,dtype=dtype):
                    s=torch.randn(*shape,dtype=dtype,requires_grad=True);d=torch.tensor(-1.,dtype=dtype,requires_grad=True)
                    a=OLD_CRPA.exact_alignment_posteriors(s,d);b=crpa_execution.exact_alignment_posteriors(s,d)
                    for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
                    weights=[torch.randn_like(x) for x in a]
                    ga=torch.autograd.grad(sum((x*w).sum() for x,w in zip(a,weights)),(s,d))
                    gb=torch.autograd.grad(sum((x*w).sum() for x,w in zip(b,weights)),(s,d))
                    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_crpa_gradcheck(self):
        s=torch.randn(2,3,dtype=torch.double,requires_grad=True);d=torch.tensor(-1.,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(crpa_execution.exact_alignment_posteriors,(s,d)))

    def test_crpa_cache_built_in_eval_is_safe_for_later_training(self):
        with torch.inference_mode():
            crpa_execution.exact_alignment_posteriors(torch.randn(3,4),torch.tensor(-1.))
        s=torch.randn(3,4,requires_grad=True);d=torch.tensor(-1.,requires_grad=True)
        out=crpa_execution.exact_alignment_posteriors(s,d)
        sum(x.sum() for x in out).backward()
        self.assertTrue(torch.isfinite(s.grad).all());self.assertGreater(alignment_index_cache_info()['hits'],0)

    def test_cache_only_contains_nongrad_integer_boolean_tensors(self):
        p=lattice_plan(3,4,'cpu');u,g=endpoint_plan(4,'cpu')
        for t in [p.reassemble,u,g,*[x for band in p.bands for x in band]]:
            self.assertIn(t.dtype,(torch.long,torch.bool));self.assertFalse(t.requires_grad)
            self.assertIsNone(t.grad_fn);self.assertFalse(t.is_inference())

    def test_cache_bound_and_eviction_are_real(self):
        for m in range(1,40):lattice_plan(1,m,'cpu')
        info=alignment_index_cache_info();self.assertLessEqual(info['entries'],32)
        self.assertLessEqual(info['bytes'],info['max_bytes'])
        clear_alignment_index_cache();self.assertEqual(alignment_index_cache_info()['bytes'],0)

    def test_warm_cache_reuses_topology_but_not_posteriors(self):
        s=torch.randn(4,5,requires_grad=True);d=torch.tensor(-1.,requires_grad=True)
        first=crpa_execution.exact_alignment_posteriors(s,d)
        p=lattice_plan(4,5,'cpu')
        second=crpa_execution.exact_alignment_posteriors(s+1,d)
        self.assertIs(p,lattice_plan(4,5,'cpu'))
        self.assertIsNot(first[0],second[0]);self.assertFalse(torch.equal(first[0],second[0]))

    def test_warm_cache_has_no_arange_or_clamp_dispatch(self):
        s=torch.randn(4,5);d=torch.tensor(-1.)
        crpa_execution.exact_alignment_posteriors(s,d)
        with patch('torch.arange',side_effect=AssertionError('warm topology regenerated')):
            crpa_execution.exact_alignment_posteriors(s,d)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable in this environment')
    def test_cuda_bf16_real_visual_source_and_crpa(self):
        policies=[VisualPolicy().cuda(),VisualPolicy().cuda()]
        policies[1].load_state_dict(policies[0].state_dict());raw=fixture('cuda');values=[]
        for module,policy in zip((OLD_VISUAL,temporal_visual),policies):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out,_=module.StepVisualBatch(policy,raw,global_seed=5,optimizer_step=3,
                    deduplicate=True,checkpoint_frames=3).encode()
                xs=visual_outputs(out);loss=sum(x.float().square().mean() for x in xs)
            values.append(xs);loss.backward()
        for x,y in zip(*values):torch.testing.assert_close(x,y,rtol=0,atol=0)
        for p,q in zip(policies[0].parameters(),policies[1].parameters()):
            torch.testing.assert_close(p.grad,q.grad,rtol=.03,atol=.0005)
        s=torch.randn(6,7,device='cuda',requires_grad=True);d=torch.tensor(-1.,device='cuda',requires_grad=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=OLD_CRPA.exact_alignment_posteriors(s,d);b=crpa_execution.exact_alignment_posteriors(s,d)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
        sum(x.sum() for x in b).backward();self.assertTrue(torch.isfinite(s.grad).all())


if __name__=='__main__':unittest.main()
