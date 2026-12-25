# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig

from lmdeploy.pytorch.models.glm_schema import draft_schema, target_schema
from lmdeploy.pytorch.weight_sync.receipt import WeightUpdateReceipt


@pytest.mark.parametrize('wrapped', [False, True])
def test_glm_target_and_physical_predictor(wrapped):
    sparse = 'deepseek_sparse_attention'
    text = dict(num_hidden_layers=2, n_routed_experts=2, num_experts_per_tok=1,
                layer_types=['linear_attention' if wrapped else sparse, sparse],
                mlp_layer_types=['dense', 'sparse'], indexer_types=['full', 'shared'],
                first_k_dense_replace=1, num_nextn_predict_layers=1, dtype=torch.bfloat16)
    hf = AutoConfig.for_model('glm5_next', text_config=text) if wrapped else AutoConfig.for_model('glm_moe_dsa', **text)
    cfg = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.config = getattr(hf, 'text_config', hf)
    if wrapped:
        model.visual = torch.nn.Module()
        model.visual._is_dummy_mod = True
    draft_model = torch.nn.Module()
    target = target_schema(model, cfg)
    predictor = draft_schema(draft_model, cfg)
    main, draft = target.shapes, predictor.shapes
    prefix = 'model.language_model.layers.' if wrapped else 'model.layers.'
    expert = 'mlp.experts.1.gate_proj.weight'
    assert prefix + '1.' + expert in main
    mtp = prefix + '2.'
    assert all(k.startswith(mtp) for k in draft) and main.keys().isdisjoint(draft)
    assert mtp + expert in draft and mtp + 'self_attn.indexer.wk.weight' in draft
    assert mtp + 'shared_head.norm.weight' in draft and mtp + 'shared_head.head.weight' not in draft
    assert draft[mtp + 'mlp.gate.e_score_correction_bias'][1] == torch.float32
    if wrapped:
        assert prefix + '0.hc_attn_base' in main
        assert mtp + 'hc_attn_base' not in draft
        conv = prefix + '0.self_attn.q_conv1d.weight'
        assert main[conv][1] == (torch.bfloat16, torch.float32)

    def receipt():
        return WeightUpdateReceipt(target.with_draft(predictor), None)

    items = [(key, torch.empty(shape, device='meta', dtype=dt[-1] if isinstance(dt, tuple) else dt))
             for key, (shape, dt) in (main | draft).items() if not key.startswith('model.visual.')]
    ok = receipt()
    ok.consume(items)
    ok.finish(model)
    missing = mtp + expert
    bad = receipt()
    bad.consume((k, v) for k, v in items if k != missing)
    with pytest.raises(ValueError, match=missing):
        bad.finish(model)

    # A training model can still export its predictor to a non-speculative rollout.
    off_schema = target_schema(model, cfg, include_predictor=True)
    for send_predictor in (True, False):
        tx = WeightUpdateReceipt(off_schema, None)
        tx.consume((k, v) for k, v in items if send_predictor or k not in draft)
        tx.finish(model)
    tx = WeightUpdateReceipt(off_schema, None)
    with pytest.raises(ValueError, match='Unexpected'):
        tx.consume([(mtp + 'unexpected', torch.empty(0))])

    if wrapped:
        model.visual._is_dummy_mod = False
        off_schema = target_schema(model, cfg, include_predictor=True)
        tx = WeightUpdateReceipt(off_schema, None)
        tx.consume(items)
        with pytest.raises(ValueError, match='model.visual.'):
            tx.finish(model)


@pytest.mark.parametrize('normalized', [False, True])
@pytest.mark.parametrize('source_dtype', [torch.bfloat16, torch.float32])
def test_glm_disk_kda_source_dtype(source_dtype, normalized):
    cfg = AutoConfig.for_model('glm5_next', text_config=dict(num_hidden_layers=2,
                              layer_types=['linear_attention', 'deepseek_sparse_attention']))
    model = torch.nn.Module()
    if normalized:  # Ray workers can have only the resolved layer ids.
        cfg.text_config.linear_layer_ids = [0]
        cfg.text_config.layer_types = None
    kda = 'model.language_model.layers.0.self_attn.'
    conv = [kda + proj + '_conv1d.weight' for proj in ('q', 'k', 'v')]
    # The disk controls names and shapes, even for a similarly named key outside a KDA layer.
    strict = [kda + 'out_proj.weight', 'model.language_model.layers.1.self_attn.q_conv1d.weight']
    dims = (8, 1, 4)
    observed = dict.fromkeys(conv + strict, (dims, torch.bfloat16))
    schema = target_schema(model, SimpleNamespace(hf_config=cfg), observed=observed)
    assert schema.shapes.keys() == observed.keys()
    assert all(observed[n] == (dims, torch.bfloat16) for n in conv)
    tx = WeightUpdateReceipt(schema, None)
    tx.consume((n, torch.empty(dims, device='meta', dtype=source_dtype if n in conv else torch.bfloat16))
               for n in observed)
    tx.finish(model)
    for key, shape, dt in [(conv[0], (8, 4), source_dtype), (conv[1], dims, torch.float16),
                           (conv[2], dims, torch.int32), *((n, dims, torch.float32) for n in strict)]:
        with pytest.raises(ValueError, match='Invalid shape or dtype'):
            WeightUpdateReceipt(schema, None).consume([(key, torch.empty(shape, device='meta', dtype=dt))])
