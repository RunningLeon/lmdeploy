# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def byte_equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.numel()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fixed_linear_rows_and_vjp(dtype):
    from lmdeploy.pytorch.kernels.cuda.fixed_linear import fixed_linear
    torch.manual_seed(189)
    x = torch.randn(129, 16384, dtype=dtype, device='cuda').requires_grad_()
    w = (torch.randn(24, 16384, dtype=dtype, device='cuda') * 0.01).requires_grad_()
    y = fixed_linear(x, w)
    for length in (1, 2, 17, 128):
        byte_equal(y[:length], fixed_linear(x[:length], w))
    byte_equal(y.flip(0), fixed_linear(x.flip(0), w))
    ref = x.double().matmul(w.double().T)
    relative = (y.double() - ref).norm() / ref.norm()
    assert relative < (0.003 if dtype == torch.bfloat16 else 3e-6)
    upstream = torch.randn_like(y)
    grads = torch.autograd.grad(y, (x, w), upstream)
    refs = torch.autograd.grad(ref, (x, w), upstream.double())
    for g, r in zip(grads, refs):
        assert (g.float() - r.float()).norm() / r.float().norm() < (0.004 if dtype == torch.bfloat16 else 3e-6)


def _reference(x, w, scale, base, hc=4, iters=20, eps=1e-6, norm_eps=1e-5):
    flat = x.flatten(-2)
    normed = flat * (flat.square().mean(-1, keepdim=True) + norm_eps).rsqrt()
    mix = normed @ w.T
    pre = (mix[..., :hc] * scale[0] + base[:hc]).sigmoid() + eps
    post = 2 * (mix[..., hc:2 * hc] * scale[1] + base[hc:2 * hc]).sigmoid()
    c = (mix[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    c = c.softmax(-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return (pre.unsqueeze(-1) * x).sum(-2), post, c


def test_mhc_pre_batch_and_autograd_contract():
    from lmdeploy.pytorch.kernels.cuda.mhc import mhc_pre
    torch.manual_seed(190)
    x = (torch.randn(1, 129, 4, 4096, device='cuda', dtype=torch.bfloat16) * 0.05).requires_grad_()
    w = (torch.randn(24, 16384, device='cuda') * 0.01).requires_grad_()
    scale = torch.tensor([.1, .2, .3], device='cuda', requires_grad=True)
    base = torch.randn(24, device='cuda', requires_grad=True)
    inputs = (x, w, scale, base)
    out = mhc_pre(*inputs, 4, 20, 1e-6, 1e-5)
    with torch.no_grad():
        inference = mhc_pre(*inputs, 4, 20, 1e-6, 1e-5)
        for actual, expected in zip(inference, out):
            byte_equal(actual, expected)
        for length in (1, 2, 17, 128):
            partial = mhc_pre(x[:, :length], w, scale, base, 4, 20, 1e-6, 1e-5)
            for actual, expected in zip(partial, out):
                byte_equal(actual, expected[:, :length])
        perm = torch.randperm(129, device='cuda')
        permuted = mhc_pre(x[:, perm], w, scale, base, 4, 20, 1e-6, 1e-5)
        for actual, expected in zip(permuted, out):
            byte_equal(actual, expected[:, perm])
    reference_inputs = tuple(v.detach().double().requires_grad_() for v in inputs)
    refs = _reference(*reference_inputs)
    upstream = tuple(torch.randn_like(v) for v in out)
    grads = torch.autograd.grad(out, inputs, upstream)
    ref_grads = torch.autograd.grad(refs, reference_inputs, tuple(v.double() for v in upstream))
    for name, g, r in zip(('x', 'weight', 'scale', 'base'), grads, ref_grads):
        relative = (g.double() - r).norm() / r.norm()
        assert relative < 0.006, (name, relative.item())


def test_mhc_post_rows_compiled_and_vjp():
    from lmdeploy.pytorch.kernels.cuda.mhc_post import hc_post_fused
    torch.manual_seed(193)
    x = torch.randn(1, 129, 4096, device='cuda', dtype=torch.bfloat16).requires_grad_()
    res = torch.randn(1, 129, 4, 4096, device='cuda', dtype=torch.bfloat16).requires_grad_()
    post = torch.rand(1, 129, 4, device='cuda').requires_grad_()
    comb = torch.randn(1, 129, 4, 4, device='cuda').softmax(-1).requires_grad_()
    args = x, res, post, comb
    result = hc_post_fused(*args)
    compiled = torch.compile(hc_post_fused, fullgraph=True)(*args)
    byte_equal(compiled, result)
    for length in (1, 2, 17, 128):
        byte_equal(hc_post_fused(*(v[:, :length] for v in args)), result[:, :length])
    refs = [v.detach().double().requires_grad_() for v in args]
    rx, rr, rp, rc = refs
    ref = rp.unsqueeze(-1) * rx.unsqueeze(-2) + rc.transpose(-1, -2) @ rr
    up = torch.randn_like(result)
    grads = torch.autograd.grad(result, args, up, retain_graph=True)
    compiled_grads = torch.autograd.grad(compiled, args, up)
    ref_grads = torch.autograd.grad(ref, refs, up.double())
    for g, cg, rg in zip(grads, compiled_grads, ref_grads):
        byte_equal(g, cg)
        assert (g.double() - rg).norm() / rg.norm() < 0.005


@pytest.mark.parametrize('width', [512, 1536, 4096])
def test_canonical_norm_rows_compilation_and_vjp(width):
    from lmdeploy.pytorch.kernels.cuda.fixed_linear import canonical_rms_norm
    torch.manual_seed(419)
    x = torch.randn(1, 129, width, device='cuda', dtype=torch.bfloat16).requires_grad_()
    w = torch.randn(width, device='cuda', dtype=torch.bfloat16).requires_grad_()
    y = canonical_rms_norm(x, w, 1e-5)
    cy = torch.compile(canonical_rms_norm, fullgraph=True)(x, w, 1e-5)
    byte_equal(y, cy)
    for length in (1, 2, 17, 128):
        byte_equal(y[:, :length], canonical_rms_norm(x[:, :length], w, 1e-5))
    byte_equal(y.flip(1), canonical_rms_norm(x.flip(1), w, 1e-5))
    rx, rw = (v.detach().double().requires_grad_() for v in (x, w))
    ref = rx * (rx.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * rw
    upstream = torch.randn_like(y)
    actual_grad = torch.autograd.grad(y, (x, w), upstream)
    compiled_grad = torch.autograd.grad(cy, (x, w), upstream)
    reference_grad = torch.autograd.grad(ref, (rx, rw), upstream.double())
    for g, cg, rg in zip(actual_grad, compiled_grad, reference_grad):
        assert torch.isfinite(g).all() and g.abs().max() > 0
        assert (g.double() - rg).norm() / rg.norm() < .006
        assert (cg.double() - rg).norm() / rg.norm() < .006
