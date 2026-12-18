# Copyright (c) OpenMMLab. All rights reserved.
"""GLM clamped SiLU product: FP32 activation/product, one output cast.

Supports separate projections and strided halves of a merged projection. The
backward uses the same clamp domain and includes its boundary derivatives.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _forward(G, U, O, SIZE, N: tl.constexpr, GS: tl.constexpr, US: tl.constexpr,
             LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // N, idx % N
    gate = tl.load(G + row * GS + col, idx < SIZE, other=0).to(tl.float32)
    up = tl.load(U + row * US + col, idx < SIZE, other=0).to(tl.float32)
    gate = tl.minimum(gate, LIMIT)
    up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
    silu = gate / (1.0 + libdevice.exp(-gate))
    tl.store(O + idx, silu * up, idx < SIZE)


@triton.jit
def _backward_kernel(G, U, DO, DG, DU, SIZE, N: tl.constexpr, GS: tl.constexpr, US: tl.constexpr,
                     LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // N, idx % N
    raw_g = tl.load(G + row * GS + col, idx < SIZE, other=0).to(tl.float32)
    raw_u = tl.load(U + row * US + col, idx < SIZE, other=0).to(tl.float32)
    dy = tl.load(DO + idx, idx < SIZE, other=0).to(tl.float32)
    g = tl.minimum(raw_g, LIMIT)
    u = tl.maximum(tl.minimum(raw_u, LIMIT), -LIMIT)
    sigmoid = 1.0 / (1.0 + libdevice.exp(-g))
    dg = dy * u * sigmoid * (1.0 + g * (1.0 - sigmoid))
    du = dy * g * sigmoid
    tl.store(DG + idx, tl.where(raw_g <= LIMIT, dg, 0.0), idx < SIZE)
    tl.store(DU + idx, tl.where((raw_u >= -LIMIT) & (raw_u <= LIMIT), du, 0.0), idx < SIZE)


@torch.library.custom_op('lmdeploy_align::clamped_swiglu', mutates_args=())
def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    if gate.shape != up.shape or gate.dtype != up.dtype or gate.stride(-1) != 1 or up.stride(-1) != 1:
        raise ValueError('Clamped SwiGLU requires matching shapes/dtypes and contiguous features')
    n = gate.size(-1)
    g, u = gate.reshape(-1, n), up.reshape(-1, n)
    out = torch.empty_like(gate, memory_format=torch.contiguous_format)
    if out.numel():
        _forward[(triton.cdiv(out.numel(), 1024),)](
            g, u, out, out.numel(), n, g.stride(0), u.stride(0), limit, 1024)
    return out


@clamped_swiglu.register_fake
def _fake(gate, up, limit=10.0):
    return torch.empty_like(gate, memory_format=torch.contiguous_format)


@torch.library.custom_op('lmdeploy_align::clamped_swiglu_bwd', mutates_args=())
def _bwd(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor, limit: float) -> tuple[torch.Tensor, torch.Tensor]:
    n = gate.size(-1)
    g, u, dy = gate.reshape(-1, n), up.reshape(-1, n), dy.contiguous()
    dg, du = [torch.empty_like(gate, memory_format=torch.contiguous_format) for _ in range(2)]
    if dg.numel():
        _backward_kernel[(triton.cdiv(dg.numel(), 1024),)](
            g, u, dy, dg, du, dg.numel(), n, g.stride(0), u.stride(0), limit, 1024)
    return dg, du


@_bwd.register_fake
def _bwd_fake(gate, up, dy, limit):
    return (torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format))


def _setup(ctx, inputs, output):
    gate, up, ctx.limit = inputs
    ctx.save_for_backward(gate, up)


def _backward(ctx, dy):
    return *_bwd(*ctx.saved_tensors, dy, ctx.limit), None


clamped_swiglu.register_autograd(_backward, setup_context=_setup)


def fused_clamped_swiglu(fused: torch.Tensor, split_dim: int = -1, limit: float = 10.0) -> torch.Tensor:
    if split_dim not in (-1, fused.ndim - 1):
        raise ValueError('Canonical SwiGLU splits only the last feature dimension')
    return clamped_swiglu(*fused.chunk(2, dim=-1), limit)
