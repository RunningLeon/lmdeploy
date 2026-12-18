# Copyright (c) OpenMMLab. All rights reserved.
"""Shared mHC pre arithmetic; normalization precedes the FP32 projection.

Each contraction has token-independent geometry. The small Sinkhorn reduction
uses fixed hc axes in both inference and autograd. No tensors/weight versions
are cached between calls. GLM adapters own effective parameter precision.
"""
import torch
from .fixed_linear import fixed_linear, row_rms


def _sinkhorn_math(mixes, scale, base, hc, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


@torch.library.custom_op('lmdeploy_align::mhc_sinkhorn', mutates_args=())
def _sinkhorn(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
              hc: int, iters: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The opaque boundary prevents AOT's saved-intermediate choices from
    # changing forward fusion/rounding between grad-enabled and inference calls.
    from .dsv4.hc_split_sinkhorn import hc_split_sinkhorn
    return hc_split_sinkhorn(mixes, scale, base, hc, iters, eps)


@_sinkhorn.register_fake
def _fake(mixes, scale, base, hc, iters, eps):
    shape = mixes.shape[:-1]
    return mixes.new_empty((*shape, hc)), mixes.new_empty((*shape, hc)), mixes.new_empty((*shape, hc, hc))


@torch.compile(fullgraph=True, dynamic=True)
def _sinkhorn_vjp(mixes, scale, base, dp, dq, dc, hc, iters, eps):
    _, vjp = torch.func.vjp(lambda m, s, b: _sinkhorn_math(m, s, b, hc, iters, eps), mixes, scale, base)
    return vjp((dp, dq, dc))


@torch.library.custom_op('lmdeploy_align::mhc_sinkhorn_bwd', mutates_args=())
def _sinkhorn_bwd(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
                  dp: torch.Tensor, dq: torch.Tensor, dc: torch.Tensor,
                  hc: int, iters: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Recompute only the 4x4 Sinkhorn iteration from the saved version's scores,
    # never projections or a model forward. Independent VJP tests bound rounding.
    return _sinkhorn_vjp(mixes, scale, base, dp, dq, dc, hc, iters, eps)


@_sinkhorn_bwd.register_fake
def _bwd_fake(mixes, scale, base, dp, dq, dc, hc, iters, eps):
    return torch.empty_like(mixes), torch.empty_like(scale), torch.empty_like(base)


def _setup(ctx, inputs, output):
    mixes, scale, base, ctx.hc, ctx.iters, ctx.eps = inputs
    ctx.save_for_backward(mixes, scale, base)


def _backward(ctx, dp, dq, dc):
    grads = _sinkhorn_bwd(*ctx.saved_tensors, dp, dq, dc, ctx.hc, ctx.iters, ctx.eps)
    return *grads, None, None, None


_sinkhorn.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op('lmdeploy_align::mhc_reduce', mutates_args=())
def _reduce(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    from .dsv4.hc_prepost import hc_pre_reduce
    return hc_pre_reduce(x, pre, x.size(-2))


@_reduce.register_fake
def _reduce_fake(x, pre):
    return x.new_empty((*x.shape[:-2], x.size(-1)))


def _reduce_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _reduce_backward(ctx, dy):
    x, pre = ctx.saved_tensors
    dx = (dy.float().unsqueeze(-2) * pre.unsqueeze(-1)).to(x.dtype)
    dp = (dy.float().unsqueeze(-2) * x.float()).sum(-1)
    return dx, dp


_reduce.register_autograd(_reduce_backward, setup_context=_reduce_setup)


def mhc_pre(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
            hc: int, iters: int, eps: float, norm_eps: float):
    flat = x.flatten(-2).float()
    normalized, _ = row_rms(flat, norm_eps)
    mixes = fixed_linear(normalized, weight.float())
    pre, post, comb = _sinkhorn(mixes, scale, base, hc, iters, eps)
    reduced = _reduce(x, pre)
    return reduced, post, comb


def mhc_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Weighted row RMSNorm with the same reduction in both framework adapters."""
    normalized, _ = row_rms(x, eps)
    return (normalized * weight.float()).to(x.dtype)
