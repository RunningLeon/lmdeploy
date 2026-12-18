# Copyright (c) OpenMMLab. All rights reserved.
"""Unmerged BF16 route packets through EP; canonical weighting on token owner.

All-to-all is movement only. A packet identifies one (token, top-k slot), so
neither the expert owner nor the collective may merge different expert slots.
This eager reference transport has a host count synchronization and duplicates
input rows per selected expert. It is not a DeepEP normal/LL performance claim.
"""
import os
from collections.abc import Callable

import torch
import torch.distributed as dist

from .fused_moe import _get_sorted_idx_blocks, fused_moe_compact_kernel_launcher, moe_reduce


def canonical_ep_moe(hidden: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor,
                     weights: torch.Tensor, ids: torch.Tensor, act_func: Callable,
                     group: dist.ProcessGroup, gate_up_scale: torch.Tensor | None = None,
                     down_scale: torch.Tensor | None = None) -> torch.Tensor:
    world = dist.get_world_size(group)
    local_experts, intermediate2, hidden_dim = gate_up.shape
    tokens, topk = ids.shape
    quantized = gate_up_scale is not None
    weight_dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    if (hidden.dtype != torch.bfloat16 or gate_up.dtype != weight_dtype or down.dtype != weight_dtype
            or hidden_dim % 128 or down.size(-1) % (128 if quantized else 32) or intermediate2 % 128
            or quantized != (down_scale is not None)):
        raise ValueError('Canonical EP requires aligned BF16 or block-scaled E4M3 contractions')
    flat_ids = ids.flatten().long()
    owners = flat_ids // local_experts
    order = owners.argsort(stable=True)
    send_counts = torch.bincount(owners, minlength=world)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    # Dynamic packet sizes are the only host synchronization in this transport.
    send_sizes, recv_sizes = send_counts.tolist(), recv_counts.tolist()
    send_hidden = hidden.index_select(0, order // topk)
    send_ids = (flat_ids[order] % local_experts).contiguous()
    received = hidden.new_empty((sum(recv_sizes), hidden_dim))
    received_ids = ids.new_empty((sum(recv_sizes),), dtype=torch.int64)
    dist.all_to_all_single(received, send_hidden, recv_sizes, send_sizes, group=group)
    dist.all_to_all_single(received_ids, send_ids, recv_sizes, send_sizes, group=group)
    products = torch.empty_like(received)
    if quantized:
        from lmdeploy.pytorch.kernels.cuda.fp8_alignment import fp8_route_products
        products = fp8_route_products(received, received_ids, gate_up, gate_up_scale, down, down_scale, act_func)
    elif received.size(0):
        sorted_idx, _, exp_end, block_end, block_experts, block_offsets = _get_sorted_idx_blocks(
            received_ids[:, None], local_experts, local_experts, 0, 16)
        metadata = dict(sorted_idx=sorted_idx, exp_end=exp_end, block_end=block_end,
                        block_expert_ids=block_experts, block_offsets=block_offsets,
                        block_m=16, block_n=128, block_k=32, num_warps=4, num_stages=3)
        projected = hidden.new_empty((received.size(0), intermediate2))
        fused_moe_compact_kernel_launcher(received, gate_up, projected, top_k=1,
                                         reindex_a=True, reindex_c=False, **metadata)
        activated = act_func(projected)
        fused_moe_compact_kernel_launcher(activated, down, products,
                                         reindex_a=False, reindex_c=True, **metadata)
    returned = hidden.new_empty((tokens * topk, hidden_dim))
    dist.all_to_all_single(returned, products, send_sizes, recv_sizes, group=group)
    if tokens == 0:
        return hidden.new_empty((0, hidden_dim))
    route_products = torch.empty_like(returned)
    route_products[order] = returned
    return moe_reduce(route_products.reshape(tokens, topk, hidden_dim), weights, fp32_acc=True, output_scale=1.0)


def canonical_ep_decode(hidden, gate_up, down, weights, ids, act_func, group, capacity,
                        gate_up_scale=None, down_scale=None):
    """Static decode packets; no host read of the expert histogram.

    Gather source rows once. Each expert rank computes only its own products.
    Return original (token, slot) products and select the single writer before
    weighting: no collective performs a floating-point sum.
    """
    import torch.nn.functional as F
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local_experts, intermediate2, h = gate_up.shape
    n, k = ids.shape
    quantized = gate_up_scale is not None
    dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    if not (capacity >= n and capacity > 0 and hidden.dtype == torch.bfloat16 and gate_up.dtype == down.dtype == dtype
            and quantized == (down_scale is not None)):
        raise ValueError('Invalid canonical decode packet capacity or dtype')
    x = F.pad(hidden, (0, 0, 0, capacity - n)).contiguous()
    tags = F.pad(ids, (0, 0, 0, capacity - n)).contiguous()
    all_x = x.new_empty((world * capacity, h))
    all_tags = tags.new_empty((world * capacity, k))
    dist.all_gather_into_tensor(all_x, x, group=group)
    dist.all_gather_into_tensor(all_tags, tags, group=group)
    if (quantized and os.environ.get('LMDEPLOY_GLM53_EP4_OWNER_FP8') == '1'
            and world == 4 and (local_experts, intermediate2, h, k) == (72, 4096, 4096, 8)
            and hidden.is_cuda and torch.cuda.get_device_capability(hidden.device) == (9, 0)):
        from .owner_fp8_gluon import owner
        products = owner(all_x, all_tags, rank, gate_up, gate_up_scale, down, down_scale, act_func)
    elif quantized:
        from lmdeploy.pytorch.kernels.cuda.fp8_alignment import fp8_route_products
        # Fixed allocation/collectives on every rank. Nonowner slots are
        # discarded by index_select below; they never enter the weighted sum.
        rows = all_x.repeat_interleave(k, dim=0)
        products = fp8_route_products(rows, all_tags.reshape(-1).long().remainder(local_experts),
                                      gate_up, gate_up_scale, down, down_scale, act_func)
    else:
        offset = rank * local_experts
        sorted_idx, _, end, block_end, block_ids, block_offsets = _get_sorted_idx_blocks(
            all_tags, local_experts * world, local_experts, offset, 16)
        meta = dict(sorted_idx=sorted_idx, exp_end=end, block_end=block_end,
                    block_expert_ids=block_ids, block_offsets=block_offsets, expert_offset=offset,
                    block_m=16, block_n=128, block_k=32, num_warps=4, num_stages=3)
        slots = world * capacity * k
        proj = x.new_zeros((slots, intermediate2))
        fused_moe_compact_kernel_launcher(all_x, gate_up, proj, top_k=k, reindex_a=True, reindex_c=False, **meta)
        products = x.new_zeros((slots, h))
        fused_moe_compact_kernel_launcher(act_func(proj), down, products, reindex_a=False, reindex_c=True, **meta)
    received = torch.empty_like(products)
    dist.all_to_all_single(received, products, group=group)
    # Invalid padding slots do not enter the returned response domain.
    owner = (ids.long() // local_experts).clamp(0, world - 1)
    pos = torch.arange(n * k, device=ids.device).view(n, k)
    ordered = received.index_select(0, (owner * (capacity*k) + pos).flatten())
    return moe_reduce(ordered.reshape(n, k, h), weights, fp32_acc=True, output_scale=1.0)
