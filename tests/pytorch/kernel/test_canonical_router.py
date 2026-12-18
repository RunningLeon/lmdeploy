# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_canonical_router_ties_rows_replay_and_vjp():
    from lmdeploy.pytorch.kernels.cuda.router import canonical_router
    torch.manual_seed(799)
    logits = torch.randn(129, 288, device='cuda', requires_grad=True)
    bias = torch.randn(288, device='cuda') * .1
    weights, ids = canonical_router(logits, bias, 8, 2.5)
    refids = (logits.detach().sigmoid() + bias).argsort(dim=-1, descending=True, stable=True)[:, :8]
    assert torch.equal(ids, refids)
    ties = canonical_router(torch.zeros_like(logits), torch.zeros_like(bias), 8, 2.5)
    assert torch.equal(ties[1], torch.arange(8, device='cuda').expand(129, 8))
    for n in (1, 2, 17, 128):
        w, i = canonical_router(logits[:n], bias, 8, 2.5)
        assert torch.equal(w, weights[:n]) and torch.equal(i, ids[:n])
    replay = canonical_router(logits, bias, 8, 2.5, ids)
    assert torch.equal(weights, replay[0])
    compiled = torch.compile(canonical_router, fullgraph=True)(logits, bias, 8, 2.5)
    assert torch.equal(weights, compiled[0]) and torch.equal(ids, compiled[1])
    refx = logits.detach().double().requires_grad_()
    selected = refx.sigmoid().gather(1, ids)
    ref = selected / selected.sum(-1, keepdim=True) * 2.5
    assert (weights.double() - ref).abs().max() < 3e-7
    up = torch.randn_like(weights)
    actual = torch.autograd.grad(weights, logits, up)[0]
    expected = torch.autograd.grad(ref, refx, up.double())[0]
    assert (actual.double() - expected).norm() / expected.norm() < 2e-6
    cgrad = torch.autograd.grad(compiled[0], logits, up)[0]
    assert (cgrad.double() - expected).norm() / expected.norm() < 2e-6
