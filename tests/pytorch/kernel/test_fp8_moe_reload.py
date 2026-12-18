# Copyright (c) OpenMMLab. All rights reserved.
"""FP8 MoE loader ownership survives backend parameter finalization/rebinding."""
import pytest
import torch

from lmdeploy.pytorch.nn.moe.blocked_fp8 import LinearWeightsBlockedF8
from lmdeploy.pytorch.nn.quant_utils import quant_blocked_fp8


@pytest.mark.parametrize('topology', ['tp1', 'tp2', 'ep'])
@pytest.mark.parametrize('shard', ['gate', 'up', 'down'])
@pytest.mark.parametrize('prequantized', [False, True])
def test_reload_after_parameter_replacement(monkeypatch, topology, shard, prequantized):
    world, rank = (2, 1) if topology == 'tp2' else (1, 0)
    monkeypatch.setattr('lmdeploy.pytorch.nn.moe.blocked_fp8.get_tp_world_rank', lambda *a: (world, rank))
    module = LinearWeightsBlockedF8(
        2, 256, 256 if shard == 'down' else 512, 'down' if shard == 'down' else 'gate_up',
        128, torch.float8_e4m3fn, torch.device('cuda'), expert_list=[3, 7] if topology == 'ep' else None)
    expert_id = 7 if topology == 'ep' else 1
    for version in range(3):
        if version:
            # Backend update_weights replaces Parameter objects, even if storage
            # is retained. Loader policy belongs to the module, not old Parameters.
            module.update_weight(module.weight.clone(), module.weight_scale_inv.clone())
        shape = (256, 256 * world) if shard == 'down' else (256 * world, 256)
        source = torch.randn(shape, device='cuda', dtype=torch.bfloat16) + version
        quant, scale = quant_blocked_fp8(source, torch.float8_e4m3fn, 128)
        if prequantized:
            module.weight.weight_loader(module.weight, quant, expert_id, shard)
            module.weight_scale_inv.weight_loader(module.weight_scale_inv, scale, expert_id, shard)
        else:
            module.weight.weight_loader(module.weight, source, expert_id, shard)
        axis = 1 if shard == 'down' else 0
        expected = quant.chunk(world, axis)[rank]
        expected_scale = scale.chunk(world, axis)[rank]
        got = module.weight[1]
        got_scale = module.weight_scale_inv[1]
        if shard != 'down':
            part = 0 if shard == 'gate' else 1
            got = got.chunk(2, 0)[part]
            got_scale = got_scale.chunk(2, 0)[part]
        assert torch.equal(got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
        assert torch.equal(got_scale, expected_scale)
