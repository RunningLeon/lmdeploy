# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.models.checkpoint_schema import CheckpointSchema
from lmdeploy.pytorch.weight_sync.receipt import WeightUpdateReceipt, storage_signature


@pytest.fixture
def case():
    model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    model.register_buffer('rope', torch.ones(1))
    weights = {'q.weight': model.weight[:2].detach().clone(), 'k.weight': model.weight[2:].detach().clone()}
    manifest = {name: ((2, 4), torch.bfloat16) for name in ('q.weight', 'k.weight')}
    return model, list(weights.items()), WeightUpdateReceipt(CheckpointSchema.build(manifest), storage_signature(model))


def test_complete_update(case):
    model, items, tx = case
    for item in items:
        tx.consume([item])
    model.weight = torch.nn.Parameter(model.weight.detach())
    tx.finish(model)
    assert tx.finished
    with pytest.raises(RuntimeError, match='closed'):
        tx.finish(model)


@pytest.mark.parametrize('fault',
                         ['missing_slice', 'duplicate', 'dtype', 'shape', 'closed_bucket', 'new_storage', 'buffer'])
def test_incomplete_or_moved_weights_do_not_commit(case, fault):
    model, items, tx = case
    with pytest.raises((ValueError, RuntimeError)):
        if fault == 'missing_slice':
            items.pop()
        if fault == 'duplicate':
            items.append(items[0])
        if fault in ('dtype', 'shape'):
            name, t = items[0]
            items[0] = (name, t.float() if fault == 'dtype' else t.T)

        tx.consume(items)
        if fault == 'closed_bucket':
            tx.finish(model)
            tx.consume(items)
        if fault == 'new_storage':
            model.weight = torch.nn.Parameter(model.weight.clone())
        if fault == 'buffer':
            model.rope = model.rope.clone()
        tx.finish(model)
    with pytest.raises(RuntimeError, match='closed'):
        tx.finish(model)

def test_draft_expert_manifest_uses_physical_module_ownership():
    from lmdeploy.pytorch.models.checkpoint_schema import model_schema

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mtp_block = torch.nn.Module()
    model.model.layers[0].mtp_block.experts = torch.nn.Module()
    model.model.layers[0].mtp_block.experts.expert_list = [2]
    names = ['mtp.layers.0.experts.2.weight', 'mtp.layers.0.experts.1.weight', 'mtp.fc.weight']
    assert model_schema(model, dict.fromkeys(names)).nonlocal_experts == {names[1]}


def test_qwen_config_export_preserves_logical_packed_inputs():
    from types import SimpleNamespace

    from transformers import Qwen3Config, Qwen3MoeConfig

    from lmdeploy.pytorch.models.qwen_checkpoint import QwenCheckpoint

    values = dict(hidden_size=16, head_dim=4, num_hidden_layers=1, num_attention_heads=4,
                  num_key_value_heads=2, intermediate_size=32, vocab_size=64, dtype=torch.bfloat16)
    for hf in (Qwen3Config(**values), Qwen3MoeConfig(**values, num_experts=2, moe_intermediate_size=8)):
        cfg = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
        schema = QwenCheckpoint(cfg).shapes()
        assert schema['model.layers.0.self_attn.q_proj.weight'] == ((16, 16), torch.bfloat16)
        assert schema['model.layers.0.self_attn.k_proj.weight'] == ((8, 16), torch.bfloat16)
        if hf.model_type == 'qwen3_moe':
            assert schema['model.layers.0.mlp.experts.1.gate_proj.weight'] == ((8, 16), torch.bfloat16)
            assert schema['model.layers.0.mlp.experts.0.down_proj.weight'] == ((16, 8), torch.bfloat16)


def test_tied_draft_cannot_exempt_target_head():
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.checkpoint_schema import model_schema

    main, draft = torch.nn.Module(), torch.nn.Module()
    draft.config = SimpleNamespace(tie_word_embeddings=True)
    shape = ((1,), torch.float32)
    shapes = ({'lm_head.weight': shape}, {'mtp.fc.weight': shape})
    receipt = WeightUpdateReceipt(model_schema(main, shapes[0]).with_draft(model_schema(draft, shapes[1])), None)
    receipt.consume([('mtp.fc.weight', torch.ones(1))])
    with pytest.raises(ValueError, match='Missing 1 checkpoint weights, e.g. lm_head.weight'):
        receipt.finish(main, draft)


@pytest.mark.parametrize('prequant', [False, True])
def test_original_moe_mtp_wire_contract(prequant):
    from types import SimpleNamespace

    from transformers import Qwen3_5MoeTextConfig

    from lmdeploy.pytorch.models.qwen_checkpoint import draft_schema

    hf = Qwen3_5MoeTextConfig(hidden_size=32, head_dim=8, num_hidden_layers=1, num_attention_heads=4,
                              num_key_value_heads=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
                              layer_types=['full_attention'], num_experts=2, mtp_num_hidden_layers=1,
                              vocab_size=32, dtype=torch.bfloat16)
    # The receiver can be FP8 in both cases; only the source config describes the wire format.
    hf.quantization_config = dict(quant_method='fp8', weight_block_size=[8, 8], fp8_quant_scope='moe_only')
    if not prequant:
        hf.quantization_config['lmdeploy_patched'] = True
    cfg = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
    schema = draft_schema(torch.nn.Module(), cfg)
    shapes = {k: v for k, v in schema.shapes.items() if k not in schema.coverage}
    part = 'mtp.layers.0.mlp.experts.1.gate_proj.weight'
    scale = part + '_scale_inv'
    assert part in shapes and ('mtp.fc.weight' in shapes) and (scale in shapes) == prequant
    assert shapes[part] == ((16, 32), torch.float8_e4m3fn if prequant else torch.bfloat16)
    if prequant:
        spec = {scale: shapes[scale]}
        def check(shape, dtype):
            receipt = WeightUpdateReceipt(CheckpointSchema.build(spec), None)
            receipt.consume([(scale, torch.empty(shape, dtype=dtype))])
            receipt.finish(None)
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            check((2, 4), dt)
        for dims, dt in [((2, 3), torch.float32), ((2, 4), torch.int32), ((2, 4), torch.float64),
                         ((2, 4), torch.float8_e4m3fn)]:
            with pytest.raises(ValueError, match='shape or dtype'):
                check(dims, dt)
        receipt = WeightUpdateReceipt(schema, None)
        with pytest.raises(ValueError, match='shape or dtype'):
            receipt.consume([(part, torch.empty((16, 32), dtype=torch.float32))])
    else:
        assert not any(key.endswith('weight_scale_inv') for key in shapes)
    names = (scale,) if prequant else (part, 'mtp.fc.weight')
    for missing in names:
        receipt = WeightUpdateReceipt(schema, None)
        receipt.consume((k, torch.empty(dims, device='meta', dtype=dt[0] if isinstance(dt, tuple) else dt))
                        for k, (dims, dt) in shapes.items() if k != missing)
        with pytest.raises(ValueError, match=missing):
            receipt.finish(None)


def test_qwen_target_only_accepts_but_does_not_require_physical_predictor():
    from types import SimpleNamespace

    from transformers import Qwen3_5MoeTextConfig

    from lmdeploy.pytorch.models.qwen_checkpoint import target_schema

    hf = Qwen3_5MoeTextConfig(hidden_size=32, head_dim=8, num_hidden_layers=1, num_attention_heads=4,
                              num_key_value_heads=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
                              layer_types=['full_attention'], num_experts=2, mtp_num_hidden_layers=1,
                              vocab_size=32, dtype=torch.bfloat16)
    cfg = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.config = hf
    schema = target_schema(model, cfg, include_predictor=True)
    assert 'mtp.fc.weight' in schema.shapes
    for send_predictor in (False, True):
        tx = WeightUpdateReceipt(schema, None)
        tx.consume((k, torch.empty(dims, device='meta', dtype=dt)) for k, (dims, dt) in schema.shapes.items()
                   if k not in schema.coverage and (send_predictor or not k.startswith('mtp.')))
        tx.finish(model)
    tx = WeightUpdateReceipt(schema, None)
    with pytest.raises(ValueError, match='Unexpected'):
        tx.consume([('mtp.unrecognized', torch.empty(0))])


def test_packed_experts_cannot_hide_partial_or_duplicate_slots():
    prefix = 'model.layers.0.mlp.experts.'
    shapes = {f'{prefix}{i}.{part}.weight': ((4, 8), torch.bfloat16)
              for i in range(2) for part in ('gate_proj', 'up_proj')}
    from lmdeploy.pytorch.models.qwen_checkpoint import qwen_schema
    schema = qwen_schema(torch.nn.Module(), shapes)
    packed = prefix + 'gate_up_proj'
    def tensor(n):
        return torch.empty(n, 8, 8, device='meta', dtype=torch.bfloat16)
    receipt = WeightUpdateReceipt(schema, None)
    with pytest.raises(ValueError, match='Invalid shape or dtype'):
        receipt.consume([(packed, tensor(1))])
    receipt = WeightUpdateReceipt(schema, None)
    receipt.consume([(packed, tensor(2))])
    with pytest.raises(ValueError, match='duplicate'):
        receipt.consume([(prefix + '0.gate_proj.weight', tensor(1)[0, :4])])


@pytest.mark.parametrize('family', ['llama', 'mistral'])
def test_generic_empty_init_without_cold_route_still_checks_full_export(family):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from transformers import AutoConfig, LlamaForCausalLM, MistralForCausalLM

    from lmdeploy.pytorch.weight_sync.weight_update import WeightUpdater

    hf = AutoConfig.for_model(family, hidden_size=16, head_dim=4, num_hidden_layers=1,
                              num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, vocab_size=64)
    cfg = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)
    spec = Mock()
    spec.split_updated_weights.side_effect = lambda entries: (list(entries), [])
    spec.refits_draft.return_value = False
    spec.get_model.return_value = None
    target = SimpleNamespace(model=torch.nn.Linear(1, 1), model_config=cfg, spec=spec,
                             dist_config=SimpleNamespace(ep=1))
    updater = WeightUpdater()
    updater.reset_model(empty_init=True)
    updater.bind_empty_model(target.model, None)
    assert not updater.discardable(cold=True) and updater.schema is None
    with torch.device('meta'):
        export = (LlamaForCausalLM if family == 'llama' else MistralForCausalLM)(hf).to(torch.bfloat16).state_dict()
    tx = updater.receipt(target, 'direct')
    tx.consume(export.items())
    tx.finish(target.model)
    tx = updater.receipt(target, 'direct')
    del export['model.layers.0.self_attn.q_proj.weight']
    tx.consume(export.items())
    with pytest.raises(ValueError, match='Missing 1 checkpoint weights'):
        tx.finish(target.model)


def test_observed_schema_lives_with_model_not_receipt():
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.qwen_checkpoint import target_schema
    from lmdeploy.pytorch.weight_sync.weight_update import WeightUpdater

    class Model(torch.nn.Module):
        builds = 0

        def get_checkpoint_weight_schema(self, config, *, observed=None, include_predictor=False):
            self.builds += 1
            # No config and no checkpoint reader: use the actual observed packed input.
            return target_schema(self, config, observed=observed, include_predictor=include_predictor)

    packed = 'model.layers.0.mlp.experts.gate_up_proj'
    split = 'model.layers.0.mlp.experts.0.gate_proj.weight'
    weights = torch.ones(2, 8, 4)
    spec = SimpleNamespace(get_model=lambda: None, refits_draft=lambda: False,
                           split_updated_weights=lambda entries: (entries, []))
    target = SimpleNamespace(model=Model(), model_config=None, spec=spec, dist_config=SimpleNamespace(ep=1))
    updater = WeightUpdater()
    for _ in range(2):
        updater.reset_model(empty_init=False)
        updater.loaded[0][packed] = (tuple(weights.shape), weights.dtype)
        first = updater.receipt(target, 'direct')
        first.consume([(packed, weights)])
        first.finish(target.model)
        second = updater.receipt(target, 'ce')
        second.consume([(split, weights[0, :4])])
        with pytest.raises(ValueError, match='Missing 3 checkpoint weights'):
            second.finish(target.model)
        duplicate = updater.receipt(target, 'distributed')
        duplicate.consume([(packed, weights)])
        with pytest.raises(ValueError, match='duplicate'):
            duplicate.consume([(split, weights[0, :4])])
        with pytest.raises(TypeError):
            updater.schema.shapes[packed] = None
        assert target.model.builds == 1
        target.model = Model()


@pytest.mark.parametrize('part,fused,shard', [('gate_proj', 'gate_up', 'gate'), ('up_proj', 'gate_up', 'up'),
                                            ('down_proj', 'down', 'down')])
@pytest.mark.parametrize('leaf', ['weight', 'weight_scale_inv'])
def test_qwen_expert_loader_and_schema_agree_on_split_keys(monkeypatch, part, fused, shard, leaf):
    from lmdeploy.pytorch.models import qwen3_5_moe
    from lmdeploy.pytorch.models.qwen_checkpoint import split_expert_key

    name = f'model.layers.5.mlp.experts.13.{part}.{leaf}'
    assert split_expert_key(name) == ('model.layers.5.mlp', 13, part, '.' + leaf)
    param, value, calls = object(), torch.ones(1), []
    monkeypatch.setattr(qwen3_5_moe, 'load_weight', lambda dst, src, **kw: calls.append((dst, src, kw)))
    qwen3_5_moe.Qwen3_5MoeForConditionalGeneration._load_weight_experts(
        None, name, value, {f'model.layers.5.mlp.experts.{fused}.{leaf}': param})
    assert calls == [(param, value, dict(expert_id=13, shard_id=shard))]


def test_only_direct_can_omit_foreign_experts():
    from lmdeploy.pytorch.models.checkpoint_schema import model_schema

    owner = torch.nn.Module()
    owner.layer = torch.nn.Module()
    owner.layer.experts = torch.nn.Module()
    owner.layer.experts.expert_list = [1]
    keys = ['layer.experts.0.gate_proj.weight', 'layer.experts.1.gate_proj.weight']
    schema = model_schema(owner, dict.fromkeys(keys, ((1,), torch.float32)))
    for direct, sent, missing in [(True, 1, None), (True, 0, keys[1]), (False, 1, keys[0])]:
        tx = WeightUpdateReceipt(schema, None, local_experts=direct)
        tx.consume([(keys[sent], torch.ones(1))])
        if missing:
            with pytest.raises(ValueError, match=missing):
                tx.finish(owner)
        else:
            tx.finish(owner)


@pytest.mark.parametrize(('sci', 'wanted', 'ignored'), [
    (False, 'mtp.normal.fc.weight', 'mtp.sci.fc.weight'),
    (True, 'mtp.sci.fc.weight', 'mtp.normal.fc.weight'),
])
def test_mtp_receipt_accounts_only_for_head_actually_loaded(sci, wanted, ignored):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.qwen3_5_mtp import Qwen3_5MTPModel
    from lmdeploy.pytorch.weight_sync.weight_update import apply_weight_bucket

    draft = Qwen3_5MTPModel.__new__(Qwen3_5MTPModel)
    torch.nn.Module.__init__(draft)
    draft.model = torch.nn.Module()
    draft.model.fc = torch.nn.Linear(2, 1, bias=False)
    draft.enable_sci_mtp, draft.num_experts = sci, None
    from contextlib import nullcontext

    spec = SimpleNamespace(split_updated_weights=lambda weights: ([], weights),
                           get_model=lambda: draft, draft_context=nullcontext)
    model = torch.nn.Module()
    schema = CheckpointSchema.build({'mtp.fc.weight': ((1, 2), torch.float32)})

    def update(weights):
        receipt = WeightUpdateReceipt(schema, None)
        apply_weight_bucket(weights, model, spec, receipt=receipt, prefixes={}, written=None, op_name='test')
        receipt.finish(model)

    draft.model.fc.weight.data.zero_()
    with pytest.raises(ValueError, match='Missing.*mtp.fc.weight'):
        update([(ignored, torch.full((1, 2), 9.))])
    assert torch.count_nonzero(draft.model.fc.weight) == 0
    update([(ignored, torch.full((1, 2), 9.)), (wanted, torch.full((1, 2), 3.))])
    torch.testing.assert_close(draft.model.fc.weight, torch.full((1, 2), 3.))
