# Copyright (c) OpenMMLab. All rights reserved.
"""Fixed row-wise RMS, affine, sigmoid gating; one final activation cast."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, G, W, Y, D: tl.constexpr, EPS: tl.constexpr, BD: tl.constexpr, SILU: tl.constexpr = False):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    x = tl.load(X + row * D + d, d < D, other=0).to(tl.float32)
    g = tl.load(G + row * D + d, d < D, other=0).to(tl.float32)
    w = tl.load(W + d, d < D, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    scale = 1. / (1. + tl.exp(-g))
    if SILU:
        scale = g * scale
    y = ((x * inv) * w) * scale
    tl.store(Y + row * D + d, y, d < D)


@torch.library.custom_op('lmdeploy_align::gated_rms_norm', mutates_args=())
def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if x.shape != gate.shape or weight.ndim != 1 or x.size(-1) != weight.numel():
        raise ValueError('Expected matching activations and a shared per-channel affine weight')
    x, gate, weight = x.contiguous(), gate.contiguous(), weight.contiguous()
    out = torch.empty_like(x)
    d = x.size(-1)
    _forward[(x.numel() // d,)](x, gate, weight, out, d, eps, triton.next_power_of_2(d), num_warps=4)
    return out


@gated_rms_norm.register_fake
def _fake(x, gate, weight, eps):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    x, gate, weight, ctx.eps = inputs
    ctx.save_for_backward(x, gate, weight)


def _backward(ctx, grad):
    x, gate, weight = ctx.saved_tensors
    xf, gf, wf, dy = x.float(), gate.float(), weight.float(), grad.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
    normalized = xf * inv
    sigmoid = gf.sigmoid()
    silu = getattr(ctx, "silu", False)
    scale = gf * sigmoid if silu else sigmoid
    dz = dy * wf * scale
    dx = (dz - normalized * (dz * normalized).mean(-1, keepdim=True)) * inv
    derivative = sigmoid * (1 + gf * (1 - sigmoid)) if silu else sigmoid * (1 - sigmoid)
    dg = dy * normalized * wf * derivative
    dw = (dy * normalized * scale).reshape(-1, weight.numel()).sum(0)
    return dx.to(x.dtype), dg.to(gate.dtype), dw.to(weight.dtype), None


gated_rms_norm.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op('lmdeploy_align::silu_gated_rms_norm', mutates_args=())
def silu_gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen GDN: FP32 RMS and SiLU, round once to the activation dtype."""
    if x.shape != gate.shape or weight.ndim != 1 or x.size(-1) != weight.numel():
        raise ValueError('Mismatched SiLU gated RMS axes')
    x, gate, weight = x.contiguous(), gate.contiguous(), weight.contiguous()
    out = torch.empty_like(x)
    d = x.size(-1)
    if x.numel():
        _forward[(x.numel() // d,)](x, gate, weight, out, d, eps, triton.next_power_of_2(d), True, num_warps=4)
    return out


def _setup_silu(ctx, inputs, output):
    _setup(ctx, inputs, output)
    ctx.silu = True


silu_gated_rms_norm.register_fake(_fake)
silu_gated_rms_norm.register_autograd(_backward, setup_context=_setup_silu)
