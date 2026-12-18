# Copyright (c) OpenMMLab. All rights reserved.
"""Ungrouped sigmoid router with fixed row reduction and differentiable weights.

Ties select the lower global expert ID. Bias affects discrete selection only;
router replay can supply expert IDs without detaching selected weight gradients.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _route(L, B, I, W, IDS, E: tl.constexpr, TOP: tl.constexpr, SCALE: tl.constexpr,
           REPLAY: tl.constexpr, BE: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0)
    e = tl.arange(0, BE)
    logits = tl.load(L + row * E + e, e < E, other=0).to(tl.float32)
    bias = tl.load(B + e, e < E, other=0).to(tl.float32)
    scores = tl.sigmoid(logits)
    candidates = tl.where(e < E, scores + bias, -float('inf'))
    rank = tl.arange(0, BT)
    weights = tl.full((BT,), 0, tl.float32)
    indices = tl.full((BT,), 0, tl.int32)
    for k in range(TOP):
        if REPLAY:
            idx = tl.load(I + row * TOP + k).to(tl.int32)
        else:
            idx = tl.argmax(candidates, 0, tie_break_left=True)
        value = tl.sum(tl.where(e == idx, scores, 0), 0)
        weights += tl.where(rank == k, value, 0)
        indices += tl.where(rank == k, idx, 0)
        candidates = tl.where(e == idx, -float('inf'), candidates)
    weights = weights / (tl.sum(weights, 0) + 1e-20) * SCALE
    tl.store(W + row * TOP + rank, weights, rank < TOP)
    tl.store(IDS + row * TOP + rank, indices, rank < TOP)


@torch.library.custom_op('lmdeploy_align::canonical_router', mutates_args=())
def canonical_router(logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float,
                     replay_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 2 or top_k < 1 or top_k > logits.size(1):
        raise ValueError('Invalid ungrouped router geometry')
    logits, bias = logits.float().contiguous(), bias.float().contiguous()
    rows, experts = logits.shape
    weights = logits.new_empty((rows, top_k))
    ids = torch.empty((rows, top_k), device=logits.device, dtype=torch.int64)
    replay = replay_ids is not None
    if replay:
        if replay_ids.shape != ids.shape:
            raise ValueError('Router replay shape differs from selected expert geometry')
        replay_ids = replay_ids.contiguous()
    _route[(rows,)](logits, bias, replay_ids if replay else ids, weights, ids, experts, top_k, scale,
                    replay, triton.next_power_of_2(experts), triton.next_power_of_2(top_k), num_warps=4)
    return weights, ids


@canonical_router.register_fake
def _fake(logits, bias, top_k, scale, replay_ids=None):
    shape = (logits.size(0), top_k)
    return logits.new_empty(shape, dtype=torch.float32), logits.new_empty(shape, dtype=torch.int64)


def _setup(ctx, inputs, output):
    logits, _, _, scale, _ = inputs
    ctx.save_for_backward(logits, output[1])
    ctx.scale = scale
    ctx.mark_non_differentiable(output[1])


def _backward(ctx, grad, unused):
    logits, ids = ctx.saved_tensors
    s = logits.float().gather(1, ids).sigmoid()
    denom = s.sum(-1, keepdim=True) + 1e-20
    ds = ctx.scale * (grad - (grad * s).sum(-1, keepdim=True) / denom) / denom
    selected = ds * s * (1 - s)
    dl = torch.zeros_like(logits).scatter_add(1, ids, selected.to(logits.dtype))
    return dl, None, None, None, None


canonical_router.register_autograd(_backward, setup_context=_setup)
