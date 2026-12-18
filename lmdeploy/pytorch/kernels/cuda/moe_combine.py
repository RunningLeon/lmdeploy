# Copyright (c) OpenMMLab. All rights reserved.
"""Selected-expert FP32 product/tree reduction with a single BF16 output cast.

The row map is a permutation: sorted expert row -> original flattened token/topk
slot. This first implementation materializes the inverse gather (bounded by the
current dispatched batch, not retained model history). Distributed transport and
padding are adapter responsibilities.
"""
import torch
import triton
import triton.language as tl


@torch.library.custom_op('lmdeploy_align::moe_combine', mutates_args=())
def moe_combine(x: torch.Tensor, row_map: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    from .moe.fused_moe import moe_reduce
    if row_map.numel() != weights.numel() or x.size(0) != row_map.numel():
        raise ValueError('Canonical combine requires a complete route permutation')
    inverse = torch.empty_like(row_map)
    inverse.scatter_(0, row_map.long(), torch.arange(row_map.numel(), device=row_map.device, dtype=row_map.dtype))
    gathered = x[inverse.long()].reshape(*weights.shape, x.size(-1))
    return moe_reduce(gathered, weights, fp32_acc=True, output_scale=1.0)


@moe_combine.register_fake
def _fake(x, row_map, weights):
    return x.new_empty((weights.size(0), x.size(-1)))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    x, row_map, weights = ctx.saved_tensors
    flat_weights = weights.flatten()
    token = row_map.long() // weights.size(1)
    route_grad = grad[token].float()
    dx = (route_grad * flat_weights[row_map.long(), None]).to(x.dtype)
    route_dw = (x.float() * route_grad).sum(-1)
    dw = torch.empty_like(flat_weights)
    dw.scatter_(0, row_map.long(), route_dw.to(dw.dtype))
    return dx, None, dw.reshape_as(weights)


moe_combine.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op('lmdeploy_align::moe_permute', mutates_args=())
def moe_permute(x: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable expert movement with a fixed logical top-k backward reduction."""
    topk = indices.size(1) if indices.ndim == 2 else 1
    order = torch.argsort(indices.flatten(), stable=True)
    return x.index_select(0, order // topk), order


@moe_permute.register_fake
def _permute_fake(x, indices):
    return x.new_empty((indices.numel(), x.size(-1))), indices.new_empty((indices.numel(),), dtype=torch.int64)


def _permute_setup(ctx, inputs, output):
    x, indices = inputs
    ctx.topk = indices.size(1) if indices.ndim == 2 else 1
    ctx.save_for_backward(output[1])


@triton.jit
def _permute_grad_kernel(G, I, DX, H: tl.constexpr, TOPK: tl.constexpr,
                         S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        row = tl.load(I + token * TOPK + slot)
        value = tl.load(G + row * S0 + h * S1, h < H, other=0).to(tl.float32)
        acc = acc + value
    tl.store(DX + token * H + h, acc, h < H)


def _permute_backward(ctx, grad, grad_order):
    order, = ctx.saved_tensors
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    n = order.numel() // ctx.topk
    dx = grad.new_empty((n, grad.size(-1)))
    if n:
        _permute_grad_kernel[(n, triton.cdiv(grad.size(-1), 256))](
            grad, inverse, dx, grad.size(-1), ctx.topk, *grad.stride(), 256)
    return dx, None


moe_permute.register_autograd(_permute_backward, setup_context=_permute_setup)
