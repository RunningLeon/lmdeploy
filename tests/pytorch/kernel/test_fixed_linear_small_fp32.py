# Copyright (c) OpenMMLab. All rights reserved.
"""The small-output tiling must preserve the original IEEE K64 stream."""
import pytest
import torch
import triton
from lmdeploy.pytorch.kernels.cuda.fixed_linear import _linear, fixed_linear


def reference(x, w):
    m, k = x.shape
    n = w.size(0)
    y = x.new_empty((m, n))
    _linear[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
        x, w, y, m, n, k, 16, 32, 64, num_warps=4)
    return y


def exact(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('n,k', [(24, 16384), (288, 4096), (16, 4096), (31, 65), (512, 128)])
@pytest.mark.parametrize('m', [1, 4, 5, 17, 32, 33, 129, 256, 257, 1024, 1025])
def test_small_fp32_bytes(n, k, m):
    torch.manual_seed(910 + m)
    x = torch.randn((m, k), device='cuda')
    w = torch.randn((n, k), device='cuda')
    x[0, :4] = torch.tensor([0., -0., 1e-38, -1e-38], device='cuda')
    exact(fixed_linear(x, w), reference(x, w))
    exact(fixed_linear(x[:1], w), reference(x, w)[:1])
    order = torch.arange(m - 1, -1, -1, device='cuda')
    exact(fixed_linear(x[order], w), reference(x, w)[order])


@pytest.mark.parametrize('m,n,k', [(4,24,16384),(17,288,4096),(129,24,16384),(1024,24,16384)])
def test_graph_changed_input_and_weight(m, n, k):
    x = torch.randn((m,k), device='cuda')
    w = torch.randn((n,k), device='cuda')
    for _ in range(3):
        fixed_linear(x,w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fixed_linear(x,w)
    for _ in range(3):
        x.normal_(); w.normal_()
        graph.replay()
        exact(result, reference(x,w))


def test_ordinary_linear_vjp_unchanged():
    x = torch.randn((17,128), device='cuda', requires_grad=True)
    w = torch.randn((24,128), device='cuda', requires_grad=True)
    dy = torch.randn((17,24), device='cuda')
    fixed_linear(x,w).backward(dy)
    exact(x.grad, dy @ w.detach())
    exact(w.grad, dy.T @ x.detach())
