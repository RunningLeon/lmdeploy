# Copyright (c) OpenMMLab. All rights reserved.
"""XTuner-compatible E4M3 row quantization and native AdaptiveGEMM forward.

Weight scales describe 128x128 blocks; activations use independent 1x128
blocks. Scale multiplication, division and saturation intentionally match
XTuner's per_tile_quant rather than LMDeploy's reciprocal-amax quantizer.
Backward remains owned by XTuner's native FP8 autograd operators.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_rows(X, Q, S, M, K: tl.constexpr, SXM, SXK: tl.constexpr,
                BM: tl.constexpr = 64, BK: tl.constexpr = 128):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    x = tl.load(X + rows[:, None].to(tl.int64) * SXM + cols[None, :] * SXK,
                (rows[:, None] < M) & (cols[None, :] < K), 0).to(tl.float32)
    scale = tl.clamp(tl.max(tl.abs(x), 1) * (1.0 / 448.0), 1e-12, 3e38)
    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(Q.dtype.element_ty)
    tl.store(Q + rows[:, None] * K + cols[None, :], q,
             (rows[:, None] < M) & (cols[None, :] < K))
    tl.store(S + rows * tl.cdiv(K, BK) + tl.program_id(1), scale, rows < M)


def quantize_fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each logical row independently, including zero/subnormal rows."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError('Canonical FP8 forward requires a BF16 row matrix')
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m, triton.cdiv(k, 128)), dtype=torch.float32, device=x.device)
    if m:
        _quant_rows[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
            x, q, scale, m, k, *x.stride(), num_warps=4, num_stages=2)
    return q, scale


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Native FP8 MMA with blockwise rescaling, no BF16 weight materialization."""
    from adaptive_gemm import gemm_fp8_fp8_bf16_nt
    q, qs = quantize_fp8_rows(x)
    out = x.new_empty((x.size(0), weight.size(0)))
    gemm_fp8_fp8_bf16_nt((q, qs), (weight.contiguous(), scale.contiguous()), out)
    return out


def fp8_grouped_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                       counts: torch.Tensor) -> torch.Tensor:
    """Same native grouped forward as XTuner; counts are logical expert rows."""
    from adaptive_gemm import m_grouped_varlen_gemm_fp8_fp8_bf16_nt_contiguous
    if not x.size(0):
        return x.new_empty((0, weight.size(1)))
    q, qs = quantize_fp8_rows(x)
    return m_grouped_varlen_gemm_fp8_fp8_bf16_nt_contiguous((q, qs), (weight, scale), counts)


def count_expert_routes(ids: torch.Tensor, experts: int) -> torch.Tensor:
    """Fixed-size device histogram; unlike bincount, never reads max ID to host."""
    counts = torch.zeros(experts, device=ids.device, dtype=torch.long)
    counts.scatter_add_(0, ids.long(), torch.ones_like(ids, dtype=torch.long))
    return counts


def fp8_route_products(hidden: torch.Tensor, ids: torch.Tensor, gate_up: torch.Tensor,
                       gate_up_scale: torch.Tensor, down: torch.Tensor, down_scale: torch.Tensor,
                       act_func) -> torch.Tensor:
    """Return unweighted expert products in the original route-packet order."""
    if not hidden.size(0):
        return torch.empty_like(hidden)
    order = ids.argsort(stable=True)
    counts = count_expert_routes(ids, gate_up.size(0))
    projected = fp8_grouped_linear(hidden[order], gate_up, gate_up_scale, counts)
    products = fp8_grouped_linear(act_func(projected), down, down_scale, counts)
    original_order = torch.empty_like(products)
    original_order[order] = products
    return original_order


def fp8_linear_accumulate(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                          initial: torch.Tensor | None = None) -> torch.Tensor:
    """Continue logical K128 WGMMA blocks in FP32, without rounded TP sums."""
    from adaptive_gemm import get_col_major_tma_aligned_tensor
    from .blocked_fp8_gemm_gluon import fp8_gemm_nt_accumulate
    if x.size(1) % 128 or weight.size(1) != x.size(1):
        raise ValueError('Canonical FP8 continuation requires complete K128 blocks')
    q, qs = quantize_fp8_rows(x)
    qs = get_col_major_tma_aligned_tensor(qs)
    out = torch.empty((x.size(0), weight.size(0)), device=x.device, dtype=torch.float32)
    if x.size(0):
        fp8_gemm_nt_accumulate((q, qs), (weight.contiguous(), scale.contiguous()), out, initial)
    return out


def fp8_grouped_linear_accumulate(x, weight, scale, counts, initial):
    """Grouped native WGMMA arithmetic, fixed logical K128 continuation."""
    from adaptive_gemm import get_col_major_tma_aligned_tensor
    from .blocked_fp8_gemm_gluon import fp8_grouped_gemm_nt_accumulate
    q, qs = quantize_fp8_rows(x)
    qs = get_col_major_tma_aligned_tensor(qs)
    return fp8_grouped_gemm_nt_accumulate((q, qs), (weight, scale), counts, initial)
