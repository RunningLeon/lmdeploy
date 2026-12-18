# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_moe_combine_permutation_native_contract_and_vjp():
    from lmdeploy.pytorch.kernels.cuda.moe_combine import moe_combine
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import moe_reduce
    torch.manual_seed(971)
    x = torch.randn(129, 8, 4096, device='cuda', dtype=torch.bfloat16)
    weights = torch.rand(129, 8, device='cuda').requires_grad_()
    order = torch.randperm(129 * 8, device='cuda')
    sorted_x = x.flatten(0, 1)[order].detach().requires_grad_()
    y = moe_combine(sorted_x, order, weights)
    expected = moe_reduce(x, weights, fp32_acc=True)
    assert torch.equal(y, expected)
    alternate = torch.randperm(129 * 8, device='cuda')
    assert torch.equal(y, moe_combine(x.flatten(0, 1)[alternate], alternate, weights))
    compiled = torch.compile(moe_combine, fullgraph=True)(sorted_x, order, weights)
    assert torch.equal(compiled, y)
    sx, sw = sorted_x.detach().double().requires_grad_(), weights.detach().double().requires_grad_()
    inv = order.argsort()
    ref = (sx[inv].reshape(129, 8, 4096) * sw[:, :, None]).sum(1)
    up = torch.randn_like(y)
    grads = torch.autograd.grad(y, (sorted_x, weights), up)
    cgrads = torch.autograd.grad(compiled, (sorted_x, weights), up)
    refs = torch.autograd.grad(ref, (sx, sw), up.double())
    for g, cg, r in zip(grads, cgrads, refs):
        assert torch.isfinite(g).all() and g.abs().max() > 0
        limit = .004 if g.dtype == torch.bfloat16 else 2e-6
        assert (g.double() - r).norm() / r.norm() < limit
        assert (cg.double() - r).norm() / r.norm() < limit


@pytest.mark.parametrize('n,k,h', [(0, 8, 513), (17, 1, 513), (129, 8, 4096)])
def test_moe_permute_fixed_slot_backward_and_graph(n, k, h):
    from lmdeploy.pytorch.kernels.cuda.moe_combine import moe_permute
    torch.manual_seed(831)
    x = torch.randn(n, h, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    indices = torch.randint(288, (n, k), device='cuda', dtype=torch.int32)
    y, order = moe_permute(x, indices)
    expected_order = indices.flatten().argsort(stable=True)
    assert torch.equal(order, expected_order)
    assert torch.equal(y, x[order // k])
    # Preserve noncontiguous upstream-gradient storage in the actual backward.
    storage = torch.randn(n * k, h * 2, device='cuda', dtype=x.dtype)
    up = storage[:, ::2]
    inverse = order.argsort()

    def backward():
        return torch.autograd.grad(y, x, up, retain_graph=True)[0]

    expected = up[inverse].reshape(n, k, h).double().sum(1).to(x.dtype)
    first = backward()
    assert torch.equal(first, expected)
    for _ in range(4):
        assert torch.equal(backward(), first)
    if n:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # Capture the actual backward primitive, not an eager-created autograd
        # leaf whose stream ownership requires a legacy-stream dependency.
        from types import SimpleNamespace
        from lmdeploy.pytorch.kernels.cuda.moe_combine import _permute_backward
        ctx = SimpleNamespace(topk=k, saved_tensors=(order,))
        with torch.cuda.graph(graph):
            result = _permute_backward(ctx, up, None)[0]
        for _ in range(3):
            storage.normal_()
            graph.replay()
            expected = up[inverse].reshape(n, k, h).double().sum(1).to(x.dtype)
            assert torch.equal(result, expected)
