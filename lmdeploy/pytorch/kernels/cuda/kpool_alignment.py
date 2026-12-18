# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen-indexer contracts, distinct from BF16 backbone or FP8 trainable GEMMs.

The canonical KPool domain retains LMDeploy's native rotated E4M3 query/pool
cache with UE8M0 scales. Selection has no gradient; this does not quantize the
KDA/MLA backbone or change which parameters are trainable.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, W, B, Y, WIDTH: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, WIDTH)
    x = tl.load(X + row * WIDTH + d).to(tl.float32)
    mean = tl.sum(x, 0) / WIDTH
    centered = x - mean
    variance = tl.sum(centered * centered, 0) / WIDTH
    normalized = centered * tl.rsqrt(variance + EPS)
    result = normalized * tl.load(W + d).to(tl.float32) + tl.load(B + d).to(tl.float32)
    tl.store(Y + row * WIDTH + d, result)


def index_key_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """Fixed FP32 population mean/variance and affine, one activation cast."""
    width = x.size(-1)
    if width & (width - 1):
        raise ValueError('Index key width must be a power of two')
    x = x.contiguous()
    result = torch.empty_like(x)
    if x.numel():
        _norm[(x.numel() // width,)](x, weight.contiguous(), bias.contiguous(), result,
                                    width, eps, num_warps=4, enable_fp_fusion=False)
    return result
