# Copyright (c) OpenMMLab. All rights reserved.
"""Model-owned description of checkpoint inputs, independent of the transfer
protocol."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType

import torch

from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader


@dataclass(frozen=True)
class CheckpointSchema:
    """An input usually fills its own slot; an alias can fill several
    instead."""

    shapes: Mapping
    coverage: Mapping
    optional: frozenset
    nonlocal_experts: frozenset

    @classmethod
    def build(cls, shapes, *, coverage=(), optional=(), nonlocal_experts=()):
        return cls(MappingProxyType(dict(shapes)), MappingProxyType(dict(coverage)),
                   frozenset(optional), frozenset(nonlocal_experts))

    def with_draft(self, draft):
        if self.shapes.keys() & draft.shapes.keys():
            raise ValueError('Overlapping target and draft checkpoint inputs')
        return self.build(self.shapes | draft.shapes, coverage=self.coverage | draft.coverage,
                          optional=self.optional | draft.optional,
                          nonlocal_experts=self.nonlocal_experts | draft.nonlocal_experts)


def packed_expert_parts(name):
    prefix, sep, projection = name.rpartition('.experts.')
    parts = {'gate_up_proj': ('gate_proj', 'up_proj'), 'down_proj': ('down_proj',)}.get(projection)
    return (prefix, parts) if sep and parts else None


def split_shapes(name, dims):
    packed = packed_expert_parts(name)
    if not packed:
        yield name, dims
        return
    prefix, parts = packed
    count, rows, cols = dims
    for i in range(count):
        for part in parts:
            yield f'{prefix}.experts.{i}.{part}.weight', (rows // len(parts), cols)


def checkpoint_quantization(hf):
    # A runtime hf_override may change either policy but cannot change the source tensors.
    if hasattr(hf, '_refit_source_quant'):
        return hf._refit_source_quant
    quant = (getattr(hf, 'quantization_config', None)
             or getattr(getattr(hf, 'text_config', None), 'quantization_config', None) or {})
    return {} if quant.get('lmdeploy_patched') else quant


class HFCheckpoint:
    """Describe a native HF source on meta; quantization here is source-side
    only."""

    split_experts = False
    text_only = False

    def __init__(self, config):
        self.hf = deepcopy(config.hf_config)
        self.text = getattr(self.hf, 'text_config', self.hf)
        self.dtype = getattr(self.text, 'dtype', None) or config.dtype
        self.quant = checkpoint_quantization(self.hf)
        for cfg in (self.hf, self.text):
            if hasattr(cfg, 'quantization_config'):
                delattr(cfg, 'quantization_config')
        if self.quant and (self.quant.get('quant_method') != 'fp8' or self.quant.get('fmt', 'e4m3') != 'e4m3'
                           or not self.quant.get('weight_block_size')):
            raise ValueError('Unsupported prequantized empty-init wire format')

    def names(self, key):
        return (key,)

    def source_dtype(self, name, dtype):
        return dtype

    def quantizable(self, key):
        return True

    def extra_weights(self):
        return ()

    def shapes(self):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        hf = self.text if self.text_only else self.hf
        auto = AutoModelForImageTextToText if hasattr(hf, 'vision_config') else AutoModelForCausalLM
        with torch.device('meta'):
            model = auto.from_config(hf, dtype=self.dtype)
        linear = {n + '.weight' for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
        excluded = set(self.quant.get('modules_to_not_convert', ()))
        shapes = {}

        def record(name, dims, dtype, is_linear):
            if self.quant and is_linear and name.removesuffix('.weight') not in excluded:
                bm, bn = self.quant['weight_block_size']
                m, n = dims
                shapes[name.removesuffix('.weight') + '.weight_scale_inv'] = (
                    ((m + bm - 1) // bm, (n + bn - 1) // bn), (torch.float32, torch.bfloat16, torch.float16))
                dtype = torch.float8_e4m3fn
            shapes[name] = (tuple(dims), dtype)

        for key, tensor in model.state_dict().items():
            for name in self.names(key):
                parts = split_shapes(name, tensor.shape) if self.split_experts else ((name, tensor.shape),)
                for slot, dims in parts:
                    record(slot, dims, self.source_dtype(slot, tensor.dtype),
                           self.quantizable(key) and (key in linear or slot != name))
        for name, dims, is_linear in self.extra_weights():
            record(name, dims, self.dtype, is_linear)
        return shapes


def nonlocal_expert_names(model, shapes, rename):
    def canonical(name):
        return name.removeprefix('mtp.').removeprefix('model.').removeprefix('language_model.').replace(
            '.mtp_block.', '.')

    owners = {canonical(n): set(mod.expert_list) for n, mod in model.named_modules()
              if n.endswith('.experts') and getattr(mod, 'expert_list', None) is not None}
    optional = set()
    if owners:
        for name in shapes:
            layer, sep, suffix = canonical(rename(name)).partition('.experts.')
            index = suffix.partition('.')[0]
            ids = owners.get(layer + '.experts')
            if sep and ids is not None and index.isdecimal() and int(index) not in ids:
                optional.add(name)
    return optional


def model_schema(model, shapes, *, predictor_prefixes=(), coverage=(), rename=None):
    rename = rename or getattr(model, 'rename_weight', lambda name: name)
    dummy = ModelWeightLoader.dummy_prefixes(model)
    optional = {n for n in shapes if n.startswith(predictor_prefixes) or (dummy and rename(n).startswith(dummy))}
    if 'lm_head.weight' in shapes and getattr(getattr(model, 'config', None), 'tie_word_embeddings', False):
        optional.add('lm_head.weight')
    return CheckpointSchema.build(shapes, coverage=coverage, optional=optional,
                                  nonlocal_experts=nonlocal_expert_names(model, shapes, rename))


def get_checkpoint_weight_schema(self, model_config, *, observed=None, include_predictor=False):
    """Use original metadata recorded by the disk loader, or describe the
    configured HF source."""
    return model_schema(self, HFCheckpoint(model_config).shapes() if observed is None else observed)
