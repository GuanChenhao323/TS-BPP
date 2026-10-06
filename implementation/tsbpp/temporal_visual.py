"""Explicit episode/camera/view augmentation and step-local visual sharing.

Scientific protocol: parameters depend on seed, optimizer step, source episode,
camera and prompt/query view. Implementation: repeated encoding and deduplicated
encoding consume the same explicit parameters. Visual activations are retained
until backward. No trainable feature is cached across optimizer steps.
"""
from dataclasses import dataclass
import hashlib
import json

import torch
from torch import nn
from torchvision.transforms import RandomCrop, Resize, ColorJitter, CenterCrop
from torchvision.transforms import functional as functional

from .visual_feature_store import register_feature_table


@dataclass(frozen=True)
class AugmentationParameters:
    seed: int
    operations: tuple

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps((self.seed, self.operations),
            separators=(',', ':')).encode('ascii')).hexdigest()


def sample_parameters(transform, *, global_seed, optimizer_step, source_uid, camera, view, shape):
    if (type(global_seed) is not int or type(optimizer_step) is not int or optimizer_step < 0
            or not source_uid or not camera or view not in ('query', 'prompt')):
        raise ValueError('Require an explicit seed, nonnegative step and episode/camera/view identity')
    identity = json.dumps((global_seed, optimizer_step, source_uid, camera, view), separators=(',', ':'))
    seed = int.from_bytes(hashlib.sha256(identity.encode('utf-8')).digest()[:8], 'big') % (2**63)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    modules = list(transform.children()) if isinstance(transform, nn.Sequential) else [transform]
    height, width = shape[-2:]
    operations = []
    for module in modules:
        if isinstance(module, nn.Identity):
            continue
        if isinstance(module, RandomCrop):
            if module.padding is not None or module.pad_if_needed:
                raise ValueError('Temporal protocol requires the reviewed unpadded native crop')
            h, w = module.size
            if height < h or width < w:
                raise ValueError('Crop exceeds actual source image')
            top = int(torch.randint(height - h + 1, (1,), generator=generator))
            left = int(torch.randint(width - w + 1, (1,), generator=generator))
            operations.append(('crop', top, left, h, w))
            height, width = h, w
        elif isinstance(module, CenterCrop):
            operations.append(('center_crop', tuple(module.size)))
            height, width = module.size
        elif isinstance(module, Resize):
            size = tuple(module.size) if isinstance(module.size, (tuple, list)) else module.size
            operations.append(('resize', size, module.interpolation.value, module.max_size, module.antialias))
            if isinstance(size, tuple):
                height, width = size
            elif height <= width:
                height, width = size, int(size * width / height)
            else:
                height, width = int(size * height / width), size
        elif isinstance(module, ColorJitter):
            order = tuple(torch.randperm(4, generator=generator).tolist())
            bounds = (module.brightness, module.contrast, module.saturation, module.hue)
            factors = tuple(None if bound is None else float(torch.empty(1).uniform_(
                bound[0], bound[1], generator=generator)) for bound in bounds)
            operations.append(('color', order, factors))
        else:
            raise ValueError('Unreviewed temporal augmentation: ' + type(module).__name__)
    return AugmentationParameters(seed, tuple(operations))


def apply_parameters(images, parameters):
    from torchvision.transforms.functional import InterpolationMode
    for operation in parameters.operations:
        if operation[0] == 'crop':
            images = functional.crop(images, *operation[1:])
        elif operation[0] == 'center_crop':
            images = functional.center_crop(images, operation[1])
        elif operation[0] == 'resize':
            images = functional.resize(images, operation[1], InterpolationMode(operation[2]),
                                       operation[3], operation[4])
        elif operation[0] == 'color':
            for index in operation[1]:
                factor = operation[2][index]
                if factor is not None:
                    images = (functional.adjust_brightness, functional.adjust_contrast,
                              functional.adjust_saturation, functional.adjust_hue)[index](images, factor)
        else:
            raise ValueError('Unknown explicit augmentation operation')
    return images


def assemble_native_cls(encoder, obs, rgb_features, *, rgb_keys, low_dim_keys):
    """Native modality ordering/projections with already projected RGB CLS nodes."""
    if encoder.feature_aggregation != 'cls' or encoder.concat_time_dimension or encoder.using_language:
        raise ValueError('Temporal visual sharing requires the reviewed native CLS/modalities contract')
    rgb_keys, low_dim_keys = encoder.get_present_ordered_keys(rgb_keys, low_dim_keys)
    batch, time = next(iter(obs.values())).shape[:2]
    embeddings = []
    if set(rgb_features) != set(rgb_keys):
        raise ValueError('Require every declared camera and no undeclared feature')
    for key in rgb_keys:
        feature = rgb_features[key]
        if feature.shape != (batch, time, encoder.n_emb):
            raise ValueError('Projected RGB CLS shape differs from native horizon')
        embeddings.append(feature)
    for key in low_dim_keys:
        data = obs[key]
        if data.shape[:2] != (batch, time) or tuple(data.shape[2:]) != encoder.key_shape_map[key]:
            raise ValueError('Low-dimensional shape differs from native encoder')
        embeddings.append(encoder.key_projection_map[key](data.reshape(batch, time, -1)))
    return torch.stack(embeddings, dim=2)


class StepVisualBatch:
    """One explicit temporal view graph, with a repeated-encoding audit mode."""

    def __init__(self, policy, batch, *, global_seed, optimizer_step, deduplicate, checkpoint_frames,
                 evaluation=False):
        if type(deduplicate) is not bool or type(checkpoint_frames) is not int or checkpoint_frames < 1:
            raise ValueError('Require an explicit sharing mode and positive frame chunk size')
        self.policy, self.batch = policy, batch
        self.global_seed, self.optimizer_step = global_seed, optimizer_step
        self.deduplicate, self.chunk_size = deduplicate, checkpoint_frames
        self.evaluation = evaluation
        self.groups, self.registrations, self.features, self.parameters = {}, {}, {}, {}
        self.encoder = policy.obs_encoder.current_encoder
        if self.encoder.training == evaluation:
            raise ValueError('Visual protocol mode must match the encoder training mode')
        for key in self.encoder.ordered_rgb_keys:
            if not isinstance(self.encoder.key_non_prompt_train_image_transform_map[key], nn.Identity):
                raise ValueError('Additional native query augmentation needs an explicit temporal protocol')
        for model in self.encoder.key_model_map.values():
            # The historical checkpoint_frames argument now controls batching
            # only. Never silently re-enable recomputation, including inside a
            # timm backbone, when a retained-activation run is requested.
            if any(getattr(module, 'grad_checkpointing', False)
                   or getattr(module, 'gradient_checkpointing', False)
                   for module in model.modules()):
                raise ValueError('Visual activation recomputation must be disabled in the backbone')
            if any((isinstance(module, nn.Dropout) and module.p > 0)
                   or (hasattr(module, 'drop_prob') and module.drop_prob > 0)
                   or isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()):
                raise ValueError('Shared visual reference requires a deterministic per-image backbone')
        self._collect()

    def _register(self, branch, camera, values, indices, valid, uids, view):
        if indices.shape != valid.shape or indices.dtype != torch.long or valid.dtype != torch.bool:
            raise ValueError('Visual sharing requires physical integer frame indices and bool masks')
        if values.shape[:indices.ndim] != indices.shape or len(uids) != indices.shape[0]:
            raise ValueError('Physical source identities must cover each image row')
        flat = values.reshape(-1, *values.shape[indices.ndim:])
        ids, mask = indices.detach().cpu().reshape(len(uids), -1).tolist(), valid.detach().cpu().reshape(len(uids), -1).tolist()
        positions = []
        for row, uid in enumerate(uids):
            for column, (index, present) in enumerate(zip(ids[row], mask[row])):
                position = row * len(ids[row]) + column
                if present:
                    if index < 0:
                        raise ValueError('A real visual input cannot use a sentinel frame index')
                    group = (uid, camera, view)
                    self.groups.setdefault(group, []).append((branch, position, index, flat[position]))
                    positions.append(position)
        self.registrations[branch] = (indices.shape, positions, values)

    def _history(self, branch, raw, uids):
        indices = raw['history_obs_source_index'][..., -1]
        valid = raw['history_pair_valid'][..., -1]
        if 'history_rgb_valid' in raw:
            valid = valid & raw['history_rgb_valid']
        for camera in self.policy.obs_encoder.current_rgb_keys:
            self._register((branch, camera), camera, raw['history_obs'][camera][..., -1, :, :, :],
                           indices, valid, uids, 'query')

    def _collect(self):
        uids = tuple(self.batch['query_uids'])
        if 'frame_pool' in self.batch:
            pool = self.batch['frame_pool']
            identities = tuple(pool['source_uids'])
            indices = torch.tensor(pool['source_indices'], dtype=torch.long)
            for camera, values in pool['images'].items():
                self._register(('pool', camera), camera, values, indices,
                    torch.ones_like(indices, dtype=torch.bool), identities, 'query')
        for step, raw in enumerate(() if 'frame_pool' in self.batch else self.batch['steps']):
            meta = raw['meta']
            if tuple(meta['source_uids']) != uids:
                raise ValueError('Visual step source identity differs from query identity')
            indices = meta['current_obs_source_index']
            valid = meta['query_valid'][:, None].expand_as(indices)
            for camera in self.policy.obs_encoder.current_rgb_keys:
                self._register((('current', step), camera), camera, raw['obs'][camera],
                               indices, valid, uids, 'query')
            self._history(('history', step), raw['history'], uids)
        if 'comparison_reference' in self.batch and 'frame_pool' not in self.batch:
            reference = self.batch['comparison_reference']
            if tuple(reference['source_uids']) != uids:
                raise ValueError('Reference visual source identity differs from query identity')
            self._history('reference', reference['history'], uids)
        diagnostics = self.batch['adapter_diagnostics']
        self._prompt('', self.batch['prompt_uid'], self.batch['prompt'], diagnostics)
        if 'paired_prompt' in self.batch:
            self._prompt('paired_', self.batch['paired_prompt_uid'], self.batch['paired_prompt'],
                         diagnostics['paired_prompt_visual_sources'])
        if 'third_prompt' in self.batch:
            self._prompt('third_', self.batch['third_prompt_uid'], self.batch['third_prompt'],
                         diagnostics['third_prompt_visual_sources'])

    def _prompt(self, prefix, uid, prompt, diagnostics):
        selected = prompt['chunk_valid'].nonzero().flatten()
        indices = torch.as_tensor(diagnostics['prompt_raw_obs_indices'], dtype=torch.long,
                                  device=selected.device)[selected]
        terminal = indices.new_tensor([diagnostics['prompt_terminal_raw_obs_index']])
        indices = torch.cat((indices, terminal)).unsqueeze(0)
        for camera in self.policy.obs_encoder.tokenizer.rgb_keys:
            values = torch.cat((prompt['chunk_obs'][camera][selected], prompt['terminal_obs'][camera][None]))
            self._register((prefix + 'prompt', camera), camera, values[None], indices,
                           torch.ones_like(indices, dtype=torch.bool), (uid,), 'prompt')

    def encode(self):
        report = dict(protocol='episode-camera-view-temporally-consistent-v1',
            optimizer_step=self.optimizer_step, deduplicated=self.deduplicate,
            visual_activation_storage='retained',
            visual_activation_checkpointing=False,
            feature_routing='batched-index-v1',
            forward_frame_references=0, unique_augmented_frames=0, groups=[], branches={})
        per_unroll, per_row_unroll, per_row_query, query_keys = {}, {}, {}, set()
        camera_batches = {}
        for (uid, camera, view), members in self.groups.items():
            unique, duplicate_pairs = {}, []
            for branch, position, index, value in members:
                if index in unique:
                    duplicate_pairs.append((value, unique[index][3]))
                else:
                    unique[index] = (branch, position, index, value)
            for start in range(0, len(duplicate_pairs), self.chunk_size):
                pairs = duplicate_pairs[start:start + self.chunk_size]
                if not torch.equal(torch.stack([pair[0] for pair in pairs]),
                                   torch.stack([pair[1] for pair in pairs])):
                    raise ValueError('One physical frame identity has inconsistent source pixels')
            transform = (self.encoder.key_eval_transform_map[camera] if self.evaluation else
                         self.encoder.key_train_transform_map[camera])
            parameters = sample_parameters(transform,
                global_seed=self.global_seed, optimizer_step=self.optimizer_step,
                source_uid=uid, camera=camera, view=view, shape=members[0][3].shape)
            self.parameters[(uid, camera, view)] = parameters
            chosen = list(unique.values()) if self.deduplicate else members
            transformed = []
            normalizer = (self.policy.normalizer.get_prompt_normalizer() if view == 'prompt'
                          else self.policy.normalizer)
            for start in range(0, len(chosen), self.chunk_size):
                images = torch.stack([member[3] for member in chosen[start:start + self.chunk_size]])
                images = apply_parameters(normalizer.normalize({camera: images})[camera], parameters)
                if view == 'query' and self.encoder.use_vision_norm:
                    images = self.encoder.model_normalization_transform(images)
                transformed.append(images)
            camera_batches.setdefault((camera, view), []).append(
                (torch.cat(transformed), chosen, members))
            positions = {member[2]: index for index, member in enumerate(chosen)} if self.deduplicate else None
            for occurrence, (branch, position, index, _) in enumerate(members):
                name = branch[0][0] if isinstance(branch[0], tuple) else branch[0]
                report['branches'].setdefault(name, dict(references=0, keys=set()))
                report['branches'][name]['references'] += 1
                key = (uid, camera, view, index)
                report['branches'][name]['keys'].add(key)
                if view == 'query':
                    shape = self.registrations[branch][0]
                    width = 1
                    for dimension in shape[1:]:
                        width *= dimension
                    row = position // width
                    per_row_query.setdefault(row, set()).add(key)
                    query_keys.add(key)
                    if isinstance(branch[0], tuple):
                        step = branch[0][1]
                        per_unroll.setdefault((row, step), set()).add(key)
                        per_row_unroll.setdefault(row, set()).add(key)
            report['forward_frame_references'] += len(members)
            report['unique_augmented_frames'] += len(unique)
            report['groups'].append(dict(source_uid=uid, camera=camera, view=view,
                parameter_sha256=parameters.sha256, references=len(members), unique_frames=len(unique)))
        report['backbone_batches'] = []
        for (camera, view), groups in camera_batches.items():
            # Each episode keeps its own sampled augmentation. Only the
            # deterministic per-image backbone is batched across episodes.
            images = torch.cat([group[0] for group in groups])
            if view == 'prompt':
                tokenizer = self.policy.obs_encoder.tokenizer
                function = lambda inputs, key=camera, tokenizer=tokenizer: tokenizer.encode_transformed_camera(key, inputs)
            else:
                model, projection = self.encoder.key_model_map[camera], self.encoder.key_projection_map[camera]
                encoder = self.encoder
                function = lambda inputs, model=model, projection=projection, encoder=encoder: projection(
                    encoder.aggregate_feature(model(inputs)))[:, 0]
            encoded = torch.cat([function(images[start:start + self.chunk_size])
                for start in range(0, len(images), self.chunk_size)])
            report['backbone_batches'].append(dict(camera=camera, view=view, images=len(images),
                forward_calls=(len(images) + self.chunk_size - 1) // self.chunk_size))
            # Integer routing, not one differentiable Select per frame.
            register_feature_table(self.features, encoded, groups,
                                   deduplicate=self.deduplicate)
        for value in report['branches'].values():
            value['unique_frames'] = len(value.pop('keys'))
        report['deduplication_ratio'] = report['forward_frame_references'] / report['unique_augmented_frames']
        before_unroll = sum(len(keys) for keys in per_unroll.values())
        after_unroll = sum(len(keys) for keys in per_row_unroll.values())
        before_rows = sum(len(keys) for keys in per_row_query.values())
        report['cross_unroll'] = dict(scope='current_and_history; union cameras by physical key',
            unique_per_row_step=before_unroll, unique_per_row=after_unroll,
            ratio=before_unroll / after_unroll if after_unroll else None)
        report['cross_query_rows'] = dict(scope='all_query_views_including_comparison_reference',
            unique_per_row=before_rows, unique_across_rows=len(query_keys),
            ratio=before_rows / len(query_keys) if query_keys else None)
        return self._prepared(), report

    def _gather(self, branch):
        shape, positions, values = self.registrations[branch]
        entries = self.features.get(branch, {})
        if entries:
            return entries.gather(tuple(shape), positions)
        return values.new_zeros((*shape, self.encoder.n_emb))

    def _prepared(self):
        batch = dict(self.batch)
        batch['steps'] = []
        pool = ({key:self._gather(('pool', key)) for key in self.policy.obs_encoder.current_rgb_keys}
                if 'frame_pool' in self.batch else None)
        def gather_pool(indices):
            return {key:features[indices.clamp_min(0)].masked_fill((indices < 0)[..., None], 0)
                    for key, features in pool.items()}
        for step, raw in enumerate(self.batch['steps']):
            history = dict(raw['history'], rgb_features=(gather_pool(raw['history']['frame_pool_indices'])
                if pool is not None else {key:self._gather((('history', step), key))
                for key in self.policy.obs_encoder.current_rgb_keys}))
            batch['steps'].append(dict(raw, history=history,
                rgb_features=(gather_pool(raw['frame_pool_indices']) if pool is not None else
                    {key:self._gather((('current', step), key)) for key in self.policy.obs_encoder.current_rgb_keys})))
        if 'comparison_reference' in batch:
            reference = batch['comparison_reference']
            batch['comparison_reference'] = dict(reference, history=dict(reference['history'],
                rgb_features=(gather_pool(reference['history']['frame_pool_indices']) if pool is not None else
                    {key:self._gather(('reference', key)) for key in self.policy.obs_encoder.current_rgb_keys})))
        for prefix in ('', 'paired_', 'third_'):
            name = prefix + 'prompt'
            if name in batch:
                batch[name] = dict(batch[name], visual_tokens={key:self._gather((name, key))[0]
                    for key in self.policy.obs_encoder.tokenizer.rgb_keys})
        return batch
