# Copyright (c) OpenMMLab. All rights reserved.
"""Route-local, unrounded expert-down K-owner continuation for BF16 TP.

Communication moves FP32 per-route accumulators; expert weighting and BF16
rounding occur only after the complete contraction. This is inference-only and
requires replicated routing/token order, no EP and no quantized transport.
"""
import torch
import torch.distributed as dist

from .fused_moe import _get_sorted_idx_blocks, fused_moe_compact_kernel_launcher, moe_reduce


def canonical_tp_moe(hidden, gate_up, down, weights, ids, act_func, group):
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    m, topk = ids.shape
    e, twice_intermediate, hidden_dim = gate_up.shape
    if (hidden.dtype != torch.bfloat16 or gate_up.dtype != hidden.dtype or down.dtype != hidden.dtype
            or down.size(-1) % 32 or down.size(1) % 128 or twice_intermediate % 2):
        raise ValueError('Canonical TP MoE requires aligned BF16 contractions')
    if m == 0:
        return hidden.new_empty((0, hidden_dim))
    sorted_idx, _, exp_end, block_end, block_experts, block_offsets = _get_sorted_idx_blocks(ids, e, e, 0, 16)
    metadata = dict(sorted_idx=sorted_idx, exp_end=exp_end, block_end=block_end,
                    block_expert_ids=block_experts, block_offsets=block_offsets,
                    block_m=16, block_n=128, block_k=32, num_warps=4, num_stages=3)
    projected = hidden.new_empty((m * topk, twice_intermediate))
    fused_moe_compact_kernel_launcher(hidden, gate_up, projected, top_k=topk,
                                     reindex_a=True, reindex_c=False, **metadata)
    activated = act_func(projected)
    accumulator = hidden.new_zeros((m * topk, down.size(1)), dtype=torch.float32)
    for owner in range(world):
        if owner == rank:
            updated = torch.empty_like(accumulator)
            fused_moe_compact_kernel_launcher(activated, down, updated, reindex_a=False, reindex_c=True,
                                             initial=accumulator, **metadata)
            accumulator = updated
        dist.broadcast(accumulator, src=dist.get_global_rank(group, owner), group=group)
    products = accumulator.to(hidden.dtype).reshape(m, topk, down.size(1))
    return moe_reduce(products, weights, fp32_acc=True, output_scale=1.0)


def canonical_tp_fp8_moe(hidden, gate_up, gate_scale, down, down_scale, weights, ids, act_func, group):
    """FP8 TP: native gate/up and device-grouped ordered FP32 WGMMA down.

    Expert boundaries stay on device. No rounded partial products or weighted
    routes enter a collective reduction.
    """
    from ..fp8_alignment import count_expert_routes, fp8_grouped_linear, fp8_grouped_linear_accumulate
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    m, topk = ids.shape
    if not m:
        return hidden.new_empty((0, down.size(1)))
    flat_ids = ids.flatten().long()
    order = flat_ids.argsort(stable=True)
    counts = count_expert_routes(flat_ids, gate_up.size(0))
    routes = hidden.repeat_interleave(topk, dim=0)[order]
    projected = fp8_grouped_linear(routes, gate_up, gate_scale, counts)
    activated = act_func(projected)
    accumulator = hidden.new_zeros((m * topk, down.size(1)), dtype=torch.float32)
    for owner in range(world):
        if rank == owner:
            accumulator = fp8_grouped_linear_accumulate(activated, down, down_scale, counts, accumulator)
        dist.broadcast(accumulator, src=dist.get_global_rank(group, owner), group=group)
    products = hidden.new_empty((m * topk, down.size(1)))
    products[order] = accumulator.to(hidden.dtype)
    return moe_reduce(products.reshape(m, topk, down.size(1)), weights, fp32_acc=True, output_scale=1.0)
