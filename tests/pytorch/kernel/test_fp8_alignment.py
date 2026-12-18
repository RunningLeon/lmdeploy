# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.kernels.cuda.fp8_alignment import fp8_linear, quantize_fp8_rows


@pytest.mark.parametrize('rows', [1, 17, 65, 129, 512])
def test_native_quant_contract(rows):
    from xtuner.v1.float8.triton_kernels import per_tile_quant
    torch.manual_seed(671)
    x = torch.randn(rows, 4096, device='cuda', dtype=torch.bfloat16)
    x[0, :128] = 0
    x[0, 128:256] *= 1e-10
    actual, scale = quantize_fp8_rows(x)
    expected, reference_scale = per_tile_quant(x)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scale.view(torch.uint8), reference_scale.view(torch.uint8))
    order = torch.randperm(rows, device='cuda')
    reordered, reordered_scale = quantize_fp8_rows(x[order])
    assert torch.equal(reordered.view(torch.uint8), actual[order].view(torch.uint8))
    assert torch.equal(reordered_scale, scale[order])


@pytest.mark.parametrize('shape', [(128, 128), (2048, 4096), (4096, 2048)])
def test_native_forward_and_quantized_math(shape):
    from adaptive_gemm import gemm_fp8_fp8_bf16_nt
    from xtuner.v1.float8.float8_linear_tile_wise import weight_to_per_block_float8_dynamic
    from xtuner.v1.float8.triton_kernels import per_tile_quant
    torch.manual_seed(456)
    n, k = shape
    master = torch.randn(n, k, device='cuda', dtype=torch.float32) * .03
    w = weight_to_per_block_float8_dynamic.apply(master, torch.float8_e4m3fn, 128)
    x = torch.randn(65, k, device='cuda', dtype=torch.bfloat16)
    q, qs = per_tile_quant(x)
    native = x.new_empty((65, n))
    gemm_fp8_fp8_bf16_nt((q, qs), (w._data, w._scale), native)
    actual = fp8_linear(x, w._data, w._scale)
    assert torch.equal(actual.view(torch.uint8), native.view(torch.uint8))
    assert torch.equal(fp8_linear(x[:1], w._data, w._scale), actual[:1])
    # Independent FP64 contraction of quantized operands (not a zero-diff oracle).
    xd = q.double() * qs.double().repeat_interleave(128, 1)
    wd = w._data.double() * w._scale.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    reference = xd @ wd.T
    rel = (actual.double() - reference).norm() / reference.norm()
    assert rel.item() < .004, rel.item()


def test_native_backward_quantized_oracle_and_two_updates():
    from xtuner.v1.float8.float8_linear_tile_wise import (
        fp8_matmul_weight_per_block_act_per_tile, weight_to_per_block_float8_dynamic)
    from xtuner.v1.float8.triton_kernels import per_tile_quant, trans_per_block_quant_gemm, trans_per_tile_quant_gemm
    from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch
    torch.manual_seed(272)
    master = torch.nn.Parameter(torch.randn(256, 512, device='cuda', dtype=torch.float32) * .03)
    x = torch.randn(1, 65, 512, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    optimizer = torch.optim.AdamW([master], lr=.001)
    last_weight = None
    for version in range(3):
        w = weight_to_per_block_float8_dynamic.apply(master, torch.float8_e4m3fn, 128)
        y = fp8_matmul_weight_per_block_act_per_tile.apply(x, w)
        assert torch.equal(y[0], fp8_linear(x[0], w._data, w._scale))
        # Native HF export conversion must emit the actual training payload/scales.
        eq, es = per_block_quant_torch(master.detach(), block_size=128, float8_dtype=torch.float8_e4m3fn)
        assert torch.equal(eq.view(torch.uint8), w._data.view(torch.uint8))
        assert torch.equal(es.view(torch.uint8), w._scale.view(torch.uint8))
        if last_weight is not None:
            assert not torch.equal(last_weight, master.detach())
        if version == 2:
            break
        dy = torch.randn_like(y)
        y.backward(dy)
        assert torch.isfinite(master.grad).all() and torch.isfinite(x.grad).all()
        # Native backward is an explicit quantized-gradient/STE contract, not
        # the mathematical derivative of discontinuous rounding.
        gq, gs = per_tile_quant(dy[0])
        gd = gq.double() * gs.double().repeat_interleave(128, 1)
        wd = w._data.double() * w._scale.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
        dx_ref = gd @ wd
        assert ((x.grad[0].double() - dx_ref).norm() / dx_ref.norm()).item() < .004
        gtq, gts = trans_per_tile_quant_gemm(torch.nn.functional.pad(dy[0], (0, 0, 0, 63)))
        xtq, xts = trans_per_block_quant_gemm(torch.nn.functional.pad(x[0], (0, 0, 0, 63)))
        gtd = gtq.double() * gts.double().repeat_interleave(128, 1)
        xtd = xtq.double() * xts.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
        dw_ref = gtd @ xtd.T
        assert ((master.grad.double() - dw_ref).norm() / dw_ref.norm()).item() < .004
        last_weight = master.detach().clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        x.grad = None


@pytest.mark.parametrize('shape', [(256, 512), (4096, 2048), (4096, 4096)])
def test_native_grouped_backward_zero_expert_and_updates(shape):
    from xtuner.v1.float8.float8_gmm_tile_wise import (
        fp8_gmm_weight_per_block_act_per_tile, weight_to_per_block_float8_dynamic)
    from xtuner.v1.float8.triton_kernels import per_tile_quant, trans_per_block_quant_gemm, trans_per_tile_quant_gemm
    from lmdeploy.pytorch.kernels.cuda.fp8_alignment import fp8_grouped_linear
    torch.manual_seed(188)
    n, k = shape
    master = torch.nn.Parameter(torch.randn(4, n, k, device='cuda', dtype=torch.float32) * .03)
    x = torch.randn(65, k, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    counts = torch.tensor([1, 0, 64, 0], device='cuda', dtype=torch.long)
    optimizer = torch.optim.AdamW([master], lr=.001, weight_decay=0.0)
    for version in range(3):
        w = weight_to_per_block_float8_dynamic.apply(master, torch.float8_e4m3fn, 128)
        y = fp8_gmm_weight_per_block_act_per_tile.apply(x, w, counts)
        assert torch.equal(y, fp8_grouped_linear(x, w._data, w._scale, counts))
        if version == 2:
            break
        dy = torch.randn_like(y)
        y.backward(dy)
        assert torch.isfinite(master.grad).all() and torch.isfinite(x.grad).all()
        offset = 0
        for expert, rows in enumerate([1, 0, 64, 0]):
            if rows == 0:
                assert torch.count_nonzero(master.grad[expert]) == 0
                continue
            g = dy[offset:offset+rows]
            gq, gs = per_tile_quant(g)
            gd = gq.double() * gs.double().repeat_interleave(128, 1)
            wd = w._data[expert].double() * w._scale[expert].double().repeat_interleave(128, 0).repeat_interleave(128, 1)
            dx_ref = gd @ wd
            assert ((x.grad[offset:offset+rows].double() - dx_ref).norm() / dx_ref.norm()).item() < .004
            pad = (-rows) % 128
            gtq, gts = trans_per_tile_quant_gemm(torch.nn.functional.pad(g, (0, 0, 0, pad)))
            xtq, xts = trans_per_block_quant_gemm(torch.nn.functional.pad(x[offset:offset+rows], (0, 0, 0, pad)))
            gtd = gtq.double() * gts.double().repeat_interleave(128, 1)
            xtd = xtq.double() * xts.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
            dw_ref = gtd @ xtd.T
            assert ((master.grad[expert].double() - dw_ref).norm() / dw_ref.norm()).item() < .004
            offset += rows
        before = master.detach().clone()
        optimizer.step()
        assert not torch.equal(before[0], master[0]) and not torch.equal(before[2], master[2])
        assert torch.equal(before[1], master[1]) and torch.equal(before[3], master[3])
        optimizer.zero_grad(set_to_none=True)
        x.grad = None


@pytest.mark.parametrize('counts_list', [[1, 0, 64, 0], [0, 17, 0, 112]])
def test_grouped_fp32_continuation_and_changed_graph_data(counts_list):
    from xtuner.v1.float8.float8_gmm_tile_wise import weight_to_per_block_float8_dynamic
    from lmdeploy.pytorch.kernels.cuda.fp8_alignment import (
        count_expert_routes, fp8_grouped_linear, fp8_grouped_linear_accumulate)
    torch.manual_seed(466)
    counts = torch.tensor(counts_list, device='cuda', dtype=torch.long)
    m, e, n, k = sum(counts_list), 4, 512, 1024
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    w = weight_to_per_block_float8_dynamic.apply(
        torch.randn(e, n, k, device='cuda') * .03, torch.float8_e4m3fn, 128)
    zero = torch.zeros(m, n, device='cuda')
    native = fp8_grouped_linear(x, w._data, w._scale, counts)
    for parts in (1, 2, 4):
        acc = zero
        for owner in range(parts):
            width = k // parts
            sl = slice(owner * width, (owner + 1) * width)
            ss = slice(owner * width // 128, (owner + 1) * width // 128)
            acc = fp8_grouped_linear_accumulate(
                x[:, sl], w._data[:, :, sl].contiguous(), w._scale[:, :, ss].contiguous(), counts, acc)
        assert torch.equal(acc.bfloat16().view(torch.uint8), native.view(torch.uint8))
    ids = torch.zeros(m, device='cuda', dtype=torch.long)
    def forward():
        return fp8_grouped_linear_accumulate(x, w._data, w._scale, count_expert_routes(ids, e), zero)
    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    for expert in (0, 3, 1):
        ids.fill_(expert)
        x.normal_()
        zero.normal_(0, .01)
        expected = forward()
        graph.replay()
        assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))
