# Copyright (c) OpenMMLab. All rights reserved.
"""Qwen checkpoint inputs used by both model loading and live refit."""
from .checkpoint_schema import HFCheckpoint, model_schema, packed_expert_parts, split_shapes

MTP_PREFIX = 'mtp.'


def skipped_timeseries_input(name):
    return name.startswith(('model.time_series.', 'time_series_forecaster.'))


def normalize_predictor_input(name, sci):
    if sci:
        return name.replace('mtp.sci.', 'mtp.', 1) if name.startswith('mtp.sci.') else None
    if name.startswith('mtp.sci.'):
        return None
    return name.replace('mtp.normal.', 'mtp.', 1) if name.startswith('mtp.normal.') else name


def predictor_prefixes(config):
    return (MTP_PREFIX,)


class QwenCheckpoint(HFCheckpoint):
    split_experts = True

    def __init__(self, config):
        super().__init__(config)
        self.is_interns2 = self.hf.model_type == 'intern_s2_preview'
        if self.is_interns2:
            from transformers import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig
            # The loader shares Qwen3.5-MoE's text/vision layout, not its
            # config class. Never run a second remote AutoModel resolution.
            text = self.text.to_dict()
            text.pop('model_type', None)
            self.text = Qwen3_5MoeTextConfig(**text)
            self.hf = Qwen3_5MoeConfig(text_config=self.text, vision_config=self.hf.vision_config.to_dict(),
                                      tie_word_embeddings=self.hf.tie_word_embeddings)

    def source_dtype(self, name, dtype):
        import torch
        if self.is_interns2:
            if name == 'lm_head.weight' or name.endswith(('.linear_attn.A_log', '.linear_attn.norm.weight')):
                return (torch.bfloat16, torch.float32)
        return torch.float32 if name.endswith(('.linear_attn.A_log', '.linear_attn.norm.weight')) else dtype


class QwenPredictor(QwenCheckpoint):
    text_only = True

    def __init__(self, config):
        super().__init__(config)
        self.text.num_hidden_layers, self.text.layer_types = 1, ['full_attention']

    def names(self, key):
        if key.startswith('model.layers.0.'):
            return (f'{MTP_PREFIX}layers.{i}.' + key.removeprefix('model.layers.0.')
                    for i in range(self.text.mtp_num_hidden_layers))
        return ()

    def extra_weights(self):
        h = self.text.hidden_size
        yield 'mtp.fc.weight', (h, 2 * h), True
        for name in ('norm', 'pre_fc_norm_embedding', 'pre_fc_norm_hidden'):
            yield f'mtp.{name}.weight', (h,), False


def split_expert_key(name):
    """Return the module path, expert index, projection and its parameter
    suffix."""
    prefix, sep, tail = name.rpartition('.experts.')
    index, _, leaf = tail.partition('.')
    proj, dot, suffix = leaf.partition('.')
    if sep and index.isdecimal() and proj in ('gate_proj', 'up_proj', 'down_proj'):
        return prefix, int(index), proj, dot + suffix
    return None


def qwen_schema(model, shapes, *, predictor_prefixes=()):
    """Packed and split representations satisfy exactly the same expert
    slots."""
    slots = {}
    groups = {}
    for name, (dims, dtype) in shapes.items():
        for slot, shape in split_shapes(name, dims):
            slots[slot] = (tuple(shape), dtype)
            expert = split_expert_key(slot)
            if expert and expert[3] == '.weight':
                prefix, index, part, _ = expert
                group = 'down_proj' if part == 'down_proj' else 'gate_up_proj'
                groups.setdefault(prefix + '.experts.' + group, set()).add(index)
    aliases = {}
    for name, ids in groups.items():
        prefix, parts = packed_expert_parts(name)
        count = max(ids) + 1
        if len(ids) != count:
            continue
        keys = tuple(f'{prefix}.experts.{i}.{p}.weight' for i in range(count) for p in parts)
        first = slots.get(keys[0])
        if first and all(slots.get(k) == first for k in keys):
            (rows, cols), dtype = first
            slots[name] = ((count, rows * len(parts), cols), dtype)
            aliases[name] = keys
    return model_schema(model, slots, coverage=aliases, predictor_prefixes=predictor_prefixes)


def target_schema(self, model_config, *, observed=None, include_predictor=False):
    shapes = QwenCheckpoint(model_config).shapes() if observed is None else observed
    if include_predictor and observed is None:
        text = getattr(model_config.hf_config, 'text_config', model_config.hf_config)
        if getattr(text, 'mtp_num_hidden_layers', 0):
            shapes.update(QwenPredictor(model_config).shapes())
    shapes = {name: spec for name, spec in shapes.items() if not skipped_timeseries_input(name)}
    return qwen_schema(self, shapes, predictor_prefixes=(MTP_PREFIX,))


def draft_schema(self, model_config, *, observed=None, include_predictor=False):
    sci = getattr(model_config.hf_config, 'enable_sci_mtp', False)
    shapes = QwenPredictor(model_config).shapes() if observed is None else {
        key: spec for name, spec in observed.items() if (key := normalize_predictor_input(name, sci)) is not None
    }
    return qwen_schema(self, shapes)
