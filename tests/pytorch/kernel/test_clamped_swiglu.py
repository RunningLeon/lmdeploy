# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_clamped_swiglu_native_byte_parity_rows_and_vjp():
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
    from lmdeploy.pytorch.kernels.cuda.clamped_swiglu import fused_clamped_swiglu
    torch.manual_seed(194)
    x = (torch.randn(129, 256, device='cuda', dtype=torch.bfloat16) * 8).requires_grad_()
    with torch.no_grad():
        x.flatten()[:6] = torch.tensor([-10., 10., -11., 11., 0., 1.], device='cuda')
    out = fused_clamped_swiglu(x)
    expected = silu_and_mul(x, swiglu_limit=10., precise_mul=True)
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
    for length in (1, 2, 17, 128):
        partial = fused_clamped_swiglu(x[:length])
        assert torch.equal(partial.view(torch.uint8), out[:length].view(torch.uint8))
    compiled = torch.compile(fused_clamped_swiglu, fullgraph=True)(x)
    assert torch.equal(out.view(torch.uint8), compiled.view(torch.uint8))
    rx = x.detach().double().requires_grad_()
    rg, ru = rx.chunk(2, -1)
    reference = torch.nn.functional.silu(rg.clamp(max=10.)) * ru.clamp(-10., 10.)
    upstream = torch.randn_like(out)
    grad = torch.autograd.grad(out, x, upstream)[0]
    cgrad = torch.autograd.grad(compiled, x, upstream)[0]
    refgrad = torch.autograd.grad(reference, rx, upstream.double())[0]
    assert torch.equal(grad.view(torch.uint8), cgrad.view(torch.uint8))
    assert (grad.double() - refgrad).norm() / refgrad.norm() < 0.004
