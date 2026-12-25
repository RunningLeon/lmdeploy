# Copyright (c) OpenMMLab. All rights reserved.
"""HF wire weights for GLM target and physical next-token predictors."""
import torch

from .deepseek_checkpoint import predictor_layers, predictor_prefixes


def glm_export_schema(hf, dtype, *, draft):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.core_model_loading import revert_weight_conversion

    text = getattr(hf, 'text_config', hf)
    wrapped = text is not hf
    prefix = 'model.language_model.layers.' if wrapped else 'model.layers.'
    layers = predictor_layers(text)
    start, count = layers.start, len(layers)
    # The caller owns this config copy. Describe physical predictors, not
    # logical speculation steps. They have sparse attention, MoE and no mHC.
    if draft:
        text.num_hidden_layers = count
        text.layer_types = ['deepseek_sparse_attention'] * count
        text.mlp_layer_types = ['sparse'] * count
        text.indexer_types = ['full'] + ['shared'] * (count - 1)
    auto = AutoModelForImageTextToText if wrapped else AutoModelForCausalLM
    with torch.device('meta'):
        model = auto.from_config(hf, dtype=dtype)
        weights = model.state_dict()
        if draft:
            weights = {k: v for k, v in weights.items()
                       if k.startswith(prefix) and '.attn_hc.' not in k and '.ffn_hc.' not in k}
        # Use the same inverse mapping as HF save_pretrained: split experts
        # and KDA convolutions and restore the native mHC/forget-gate names.
        weights = revert_weight_conversion(model, weights)

    shapes = {}
    for name, tensor in weights.items():
        if draft:
            layer, _, tail = name.removeprefix(prefix).partition('.')
            name = f'{prefix}{start + int(layer)}.{tail}'
        dt = dtype
        if name.endswith(('.e_score_correction_bias', '.hc_attn_base', '.hc_attn_scale',
                          '.hc_ffn_base', '.hc_ffn_scale', '.self_attn.A_log', '.self_attn.dt_bias')):
            dt = torch.float32
        shapes[name] = (tuple(tensor.shape), dt)
    if draft:
        h = text.hidden_size
        for i in layers:
            for name in ('enorm', 'hnorm', 'shared_head.norm'):
                shapes[f'{prefix}{i}.{name}.weight'] = ((h,), dtype)
            shapes[f'{prefix}{i}.eh_proj.weight'] = ((h, 2 * h), dtype)
    return shapes


def glm_local_name(name):
    """Map a GLM-5.3 checkpoint tower to its LMDeploy module."""
    return name.removeprefix('model.') if name.startswith('model.visual.') else name.replace(
        'model.language_model.', 'model.', 1)


def _shapes(config, draft):
    from copy import deepcopy

    from .checkpoint_schema import HFCheckpoint, checkpoint_quantization
    if checkpoint_quantization(config.hf_config):
        if draft:
            raise ValueError('Unsupported prequantized GLM draft wire format')
        return HFCheckpoint(config).shapes()
    hf = deepcopy(config.hf_config)
    text = getattr(hf, 'text_config', hf)
    for cfg in (text, hf):
        if hasattr(cfg, 'quantization_config'):
            delattr(cfg, 'quantization_config')
    return glm_export_schema(hf, getattr(text, 'dtype', None) or config.dtype, draft=draft)


def target_schema(self, model_config, *, observed=None, include_predictor=False):
    from .checkpoint_schema import model_schema

    hf = model_config.hf_config
    text = getattr(hf, 'text_config', hf)
    shapes = _shapes(model_config, False) if observed is None else observed
    if observed is None and include_predictor and getattr(text, 'num_nextn_predict_layers', 0):
        shapes.update(_shapes(model_config, True))
    if text.model_type == 'glm5_next_text':
        from lmdeploy.pytorch.configurations.glm5_next import is_glm5_kda_layer
        # Only declared KDA convolutions can arrive as BF16 disk weights or FP32 trainer masters.
        prefix = 'model.language_model.layers.' if text is not hf else 'model.layers.'
        overrides = {}
        for i in range(text.num_hidden_layers):
            if not is_glm5_kda_layer(text, i):
                continue
            for proj in ('q', 'k', 'v'):
                name = f'{prefix}{i}.self_attn.{proj}_conv1d.weight'
                if name in shapes and shapes[name][1] in (torch.bfloat16, torch.float32):
                    overrides[name] = (shapes[name][0], (torch.bfloat16, torch.float32))
        shapes = shapes | overrides
    return model_schema(self, shapes, predictor_prefixes=predictor_prefixes(text), rename=glm_local_name)


def draft_schema(self, model_config, *, observed=None, include_predictor=False):
    from .checkpoint_schema import model_schema
    return model_schema(self, _shapes(model_config, True) if observed is None else observed, rename=glm_local_name)
