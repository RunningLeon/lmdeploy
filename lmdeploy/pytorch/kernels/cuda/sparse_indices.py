# Copyright (c) OpenMMLab. All rights reserved.
"""Canonical logical sparse-attention traversal, before physical cache mapping.

Preserves the selected multiset. Valid logical token IDs ascend, then -1 padding
fills a fixed 512-aligned row. Selection/tie-breaking remain indexer contracts;
this operator only removes layout-dependent gaps and traversal ordering.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _canonical_indices(X, Y, WIDTH: tl.constexpr, OUT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, other=-1)
    x = tl.where(x >= 0, x, 2147483647)
    x = tl.sort(x, descending=False)
    x = tl.where(x == 2147483647, -1, x)
    tl.store(Y + row * OUT + col, x, col < OUT)


@torch.library.custom_op('lmdeploy_align::canonical_sparse_indices', mutates_args=())
def canonical_sparse_indices(indices: torch.Tensor) -> torch.Tensor:
    if indices.dtype != torch.int32 or indices.ndim not in (2, 3) or (indices.ndim == 3 and indices.size(1) != 1):
        raise ValueError('Expected int32 [tokens, (1), selected_width] logical indices')
    indices = indices.contiguous()
    width = indices.size(-1)
    out_width = triton.cdiv(width, 512) * 512
    out = indices.new_empty((*indices.shape[:-1], out_width))
    _canonical_indices[(indices.size(0),)](indices, out, width, out_width,
                                          triton.next_power_of_2(out_width), num_warps=8)
    return out


@canonical_sparse_indices.register_fake
def _fake(indices):
    width = (indices.size(-1) + 511) // 512 * 512
    return indices.new_empty((*indices.shape[:-1], width))
