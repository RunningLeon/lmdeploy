# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.numel()
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('dim', [128, 512])
def test_gated_rms_norm_invariance_and_vjp(dim):
    from lmdeploy.pytorch.kernels.cuda.gated_rms_norm import gated_rms_norm
    torch.manual_seed(978)
    x = torch.randn(67, dim, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(dim, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    out = gated_rms_norm(x, gate, weight, 1e-6)
    equal(out[:1], gated_rms_norm(x[:1], gate[:1], weight, 1e-6))
    equal(out[:65], gated_rms_norm(x[:65], gate[:65], weight, 1e-6))
    equal(out.flip(0), gated_rms_norm(x.flip(0), gate.flip(0), weight, 1e-6))
    equal(out, torch.compile(gated_rms_norm, fullgraph=True)(x, gate, weight, 1e-6))
    rx, rg, rw = [t.detach().double().requires_grad_() for t in (x, gate, weight)]
    ref = ((rx * torch.rsqrt(rx.square().mean(-1, keepdim=True) + 1e-6)) * rw) * rg.sigmoid()
    assert (out.double() - ref).norm() / ref.norm() < .004
    upstream = torch.randn_like(out)
    actual = torch.autograd.grad(out, (x, gate, weight), upstream)
    expected = torch.autograd.grad(ref, (rx, rg, rw), upstream.double())
    for g, r in zip(actual, expected):
        assert torch.isfinite(g).all() and g.abs().max() > 0
        assert (g.double() - r).norm() / r.norm() < .006


def test_ieee_head_tilings_keep_accumulation_bytes():
    import triton
    from lmdeploy.pytorch.kernels.cuda.fixed_linear import fixed_linear, _linear
    torch.manual_seed(911)
    x = torch.randn(129, 256, device='cuda')
    w = torch.randn(4103, 256, device='cuda')
    reference = torch.empty((129, 4103), device='cuda')
    _linear[(triton.cdiv(129, 16), triton.cdiv(4103, 32))](
        x, w, reference, 129, 4103, 256, 16, 32, 64, num_warps=4)
    for length in (1, 16, 17, 32, 33, 64, 65, 129):
        equal(fixed_linear(x[:length], w), reference[:length])
    equal(fixed_linear(x.flip(0), w), reference.flip(0))
