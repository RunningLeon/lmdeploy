# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version

from lmdeploy.pytorch.backends.default.hc_prepost import DefaultHCPrePostImpl
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce, hc_pre_reduce_norm

try:
    from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as shifted
except ImportError:
    shifted = None


@triton.jit
def _bi_hc_gemm_splitk_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    T,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_os,
    stride_om,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < T
    n_mask = offs_n < N
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_s * k_per_split
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_off in range(0, k_per_split, BLOCK_K):
        offs_k = k_start + k_off + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None], mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    out_ptrs = out_ptr + pid_s * stride_os + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _bi_hc_mixes_post_kernel(
    x_ptr,
    mm_ptr,
    inv_rms_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    stride_x,
    stride_s,
    stride_mm,
    K: tl.constexpr,
    HC: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    rms_eps,
    sink_eps,
    BLOCK_K: tl.constexpr,
    HAS_INV_RMS: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    row = tl.program_id(0)
    if HAS_INV_RMS:
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
    else:
        # 1. Fixed-order inv_rms over x[row, :K]
        acc = tl.zeros((BLOCK_K, ), dtype=tl.float32)
        x_base = x_ptr + row * stride_x
        for off in range(0, K, BLOCK_K):
            idx = off + tl.arange(0, BLOCK_K)
            v = tl.load(x_base + idx, mask=idx < K, other=0.0).to(tl.float32)
            acc += v * v
        inv_rms = tl.rsqrt(tl.sum(acc, axis=0) / K + rms_eps)

    # 2. Fixed-order split-K reduction + hi + lo sum, scaled by inv_rms
    MIX_HC: tl.constexpr = (2 + HC) * HC
    mm_base = mm_ptr + row * stride_mm
    s0 = tl.load(scale_ptr + 0).to(tl.float32)
    s1 = tl.load(scale_ptr + 1).to(tl.float32)
    s2 = tl.load(scale_ptr + 2).to(tl.float32)

    j_idx = tl.arange(0, HC)
    # pre
    if SPLIT_K == 1:
        m_pre_hi = tl.load(mm_base + j_idx)
        m_pre_lo = tl.load(mm_base + MIX_HC + j_idx)
    else:
        m_pre_hi = tl.zeros((HC, ), dtype=tl.float32)
        m_pre_lo = tl.zeros((HC, ), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            m_pre_hi += tl.load(mm_base + s * stride_s + j_idx)
            m_pre_lo += tl.load(mm_base + s * stride_s + MIX_HC + j_idx)
    m_pre = (m_pre_hi + m_pre_lo) * inv_rms
    b_pre = tl.load(base_ptr + j_idx).to(tl.float32)
    pre_val = tl.sigmoid(m_pre * s0 + b_pre) + sink_eps
    tl.store(pre_ptr + row * HC + j_idx, pre_val)

    # post
    if SPLIT_K == 1:
        m_post_hi = tl.load(mm_base + HC + j_idx)
        m_post_lo = tl.load(mm_base + MIX_HC + HC + j_idx)
    else:
        m_post_hi = tl.zeros((HC, ), dtype=tl.float32)
        m_post_lo = tl.zeros((HC, ), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            m_post_hi += tl.load(mm_base + s * stride_s + HC + j_idx)
            m_post_lo += tl.load(mm_base + s * stride_s + MIX_HC + HC + j_idx)
    m_post = (m_post_hi + m_post_lo) * inv_rms
    b_post = tl.load(base_ptr + HC + j_idx).to(tl.float32)
    post_val = 2.0 * tl.sigmoid(m_post * s1 + b_post)
    tl.store(post_ptr + row * HC + j_idx, post_val)

    # comb (HC x HC)
    r_idx = tl.arange(0, HC)[:, None]
    c_idx = tl.arange(0, HC)[None, :]
    flat_c = 2 * HC + r_idx * HC + c_idx
    if SPLIT_K == 1:
        m_comb_hi = tl.load(mm_base + flat_c)
        m_comb_lo = tl.load(mm_base + MIX_HC + flat_c)
    else:
        m_comb_hi = tl.zeros((HC, HC), dtype=tl.float32)
        m_comb_lo = tl.zeros((HC, HC), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            m_comb_hi += tl.load(mm_base + s * stride_s + flat_c)
            m_comb_lo += tl.load(mm_base + s * stride_s + MIX_HC + flat_c)
    m_comb = (m_comb_hi + m_comb_lo) * inv_rms
    b_comb = tl.load(base_ptr + flat_c).to(tl.float32)
    comb = m_comb * s2 + b_comb

    # softmax(-1) + sink_eps
    row_max = tl.max(comb, axis=1)[:, None]
    comb = tl.exp(comb - row_max)
    row_sum = tl.sum(comb, axis=1)[:, None]
    comb = comb / row_sum + sink_eps

    # col norm
    col_sum = tl.sum(comb, axis=0)[None, :]
    comb = comb / (col_sum + sink_eps)

    # sinkhorn_iters - 1 iterations
    for _ in range(SINKHORN_ITERS - 1):
        row_sum = tl.sum(comb, axis=1)[:, None]
        comb = comb / (row_sum + sink_eps)
        col_sum = tl.sum(comb, axis=0)[None, :]
        comb = comb / (col_sum + sink_eps)

    tl.store(comb_ptr + row * (HC * HC) + r_idx * HC + c_idx, comb)


@triton.jit
def _bi_row_inv_rms_kernel(x_ptr, out_ptr, stride_x, K: tl.constexpr, eps, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_K, ), dtype=tl.float32)
    base = x_ptr + row * stride_x
    for off in range(0, K, BLOCK_K):
        idx = off + tl.arange(0, BLOCK_K)
        v = tl.load(base + idx, mask=idx < K, other=0.0).to(tl.float32)
        acc += v * v
    mean_sq = tl.sum(acc, axis=0) / K
    tl.store(out_ptr + row, tl.rsqrt(mean_sq + eps))


def _bi_row_inv_rms(x_2d: torch.Tensor, eps: float) -> torch.Tensor:
    T, K = x_2d.shape
    out = torch.empty((T, 1), dtype=torch.float32, device=x_2d.device)
    if T > 0:
        _bi_row_inv_rms_kernel[(T, )](x_2d, out, x_2d.stride(0), K=K, eps=eps, BLOCK_K=2048, num_warps=8)
    return out


class TritonHCPrePostImpl(DefaultHCPrePostImpl):
    """CUDA pre- and post-mixing operators for hyper-connected residual
    streams."""

    shifted_mhc_max_tokens = getattr(shifted, 'SHIFTED_MHC_5120_MAX_TOKENS', 48)

    def __init__(self, hc_mult: int, sinkhorn_iters: int, eps: float, enable_deterministic: bool = False):
        super().__init__(hc_mult, sinkhorn_iters, eps)
        from .batch_invariant import is_batch_invariant_policy_enabled
        self.batch_invariant = is_batch_invariant_policy_enabled()
        self.enable_deterministic = enable_deterministic
        import triton
        try:
            self._gluon = Version('3.6.0') <= Version(triton.__version__) < Version('3.8.0')
        except InvalidVersion:
            self._gluon = False

    def supports_fused_decode(self, x: torch.Tensor, norm_weight: torch.Tensor) -> bool:
        if not (x.is_cuda and torch.version.cuda is not None and x.ndim == 4 and self.hc_mult == x.size(2) == 4):
            return False
        rows = x.size(0) * x.size(1)
        # GLM verifies six positions per request with five MTP drafts.
        supported = ((0 < rows <= 32 and x.size(3) in (4096, 7168))
                     or (32 < rows <= 96 and x.size(3) == 4096 and x.is_contiguous()))
        return (supported
                and norm_weight.shape == (x.size(3),) and x.dtype == norm_weight.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(x.device)[0] == 9)

    def fused_post_pre(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
                       fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor,
                       norm_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse the previous post-mix with the following normalized pre-mix."""
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_pre import hc_post_pre

        return hc_post_pre(x, residual, post, comb, fn, scale, base, norm_weight, self.sinkhorn_iters,
                           self.eps, norm_eps)

    def prepare_projection_weight(self, weight: torch.Tensor) -> torch.Tensor | None:
        """Transpose a supported FP32 projection weight once, outside the token
        loop."""
        if (self.hc_mult == 4 and weight.is_cuda
                and weight.shape == (24, 16384) and weight.dtype == torch.float32):
            return weight.t().contiguous()
        return None

    def try_project_mixes(self, x_fp32: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        # Do not switch the projection reduction tree at 33 rows in invariant mode.
        """Project mixing coefficients, or return None when the specialized
        layout does not apply."""
        input_dtype_supported = (x_fp32.dtype == torch.float32 or
                                 (self.batch_invariant and self._gluon and x_fp32.dtype == torch.bfloat16))
        if (self.hc_mult == 4 and x_fp32.is_cuda and x_fp32.ndim == 3
                and x_fp32.shape[0] == 1 and x_fp32.shape[1] > 0
                and (self.batch_invariant or x_fp32.shape[1] <= 32)
                and x_fp32.shape[2] == 16384 and weight.shape == (16384, 24)
                and input_dtype_supported and weight.dtype == torch.float32
                and x_fp32.is_contiguous() and weight.is_contiguous()
                and x_fp32.device == weight.device
                and not torch.backends.cuda.matmul.allow_tf32):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_project_mixes

            return hc_project_mixes(x_fp32, weight)
        return None

    def try_scale_mixes(self, mixes: torch.Tensor, x_fp32: torch.Tensor, eps: float) -> torch.Tensor | None:
        """Scale projected coefficients on supported shapes; return None for
        the reference path."""
        input_dtype_supported = (x_fp32.dtype == torch.float32 or
                                 (self.batch_invariant and x_fp32.dtype == torch.bfloat16))
        if (self._gluon and x_fp32.is_cuda and x_fp32.ndim == 3 and x_fp32.shape[0] == 1
                and x_fp32.shape[1] > 0 and (self.batch_invariant or x_fp32.shape[1] <= 64)
                and x_fp32.shape[2] == 16384
                and mixes.shape == (*x_fp32.shape[:-1], 24)
                and mixes.dtype == torch.float32 and input_dtype_supported
                and mixes.is_contiguous() and x_fp32.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_scale_mixes

            return hc_scale_mixes(mixes, x_fp32, eps)
        return None

    def pre(
        self,
        x: torch.Tensor,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        out_dtype: torch.dtype,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn projected mixing logits into pre, post and residual-combination
        coefficients."""
        if not x.is_cuda:
            return super().pre(x, mixes, hc_scale, hc_base, out_dtype, norm_weight, norm_eps)
        if (self.hc_mult == 4 and x.is_cuda and x.shape[-2:] == (4, 4096)
                and 0 < x.numel() // (4 * 4096) <= 512
                and x.dtype == out_dtype == torch.bfloat16 and x.is_contiguous()
                and mixes.dtype == torch.float32 and mixes.is_contiguous()
                and norm_weight is not None and norm_weight.dtype == torch.bfloat16
                and norm_weight.shape == (4096,) and norm_weight.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import hc_pre_fused

            return hc_pre_fused(x, mixes, hc_scale, hc_base, norm_weight,
                                self.sinkhorn_iters, self.eps, norm_eps)
        pre, post, comb = self.split_sinkhorn(mixes, hc_scale, hc_base)
        if norm_weight is None:
            y = self.pre_reduce(x, pre, out_dtype)
        else:
            y = hc_pre_reduce_norm(x, pre, self.hc_mult, norm_weight, norm_eps, out_dtype)
        return y, post, comb

    def pre_reduce(self, x: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Collapse residual streams using the pre-mix coefficients and
        requested output dtype."""
        if not x.is_cuda:
            return super().pre_reduce(x, pre, out_dtype)
        return hc_pre_reduce(x, pre, self.hc_mult, out_dtype=out_dtype)

    def post_expand(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                    comb: torch.Tensor) -> torch.Tensor:
        """Expand the layer output back into the residual streams."""
        if not x.is_cuda:
            return super().post_expand(x, residual, post, comb)
        return hc_post_expand(x, residual, post, comb, self.hc_mult)

    def post_expand_with_fp32(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                              comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expanded residuals together with the FP32 values needed by
        the next projection."""
        if not x.is_cuda:
            return super().post_expand_with_fp32(x, residual, post, comb)
        fp32 = torch.empty((*x.shape[:-1], self.hc_mult, x.size(-1)), device=x.device, dtype=torch.float32)
        out = hc_post_expand(x, residual, post, comb, self.hc_mult, out_fp32=fp32)
        return out, fp32

    def supports_shifted_mhc_5120(self, x: torch.Tensor, norm_weight: torch.Tensor) -> bool:
        """Return whether fused TileLang shifted mHC-5120 applies to ``x``."""
        if x.ndim < 3 or norm_weight.dtype != torch.bfloat16 or norm_weight.shape != (x.size(-1), ):
            return False
        hc_mult, dim = x.shape[-2:]
        if hc_mult != self.hc_mult:
            return False
        num_tokens = x.numel() // (hc_mult * dim)
        return self.can_use_shifted_mhc(num_tokens, hc_mult, dim, self.sinkhorn_iters, x.dtype, x.device)

    def split_sinkhorn(self, mixes, hc_scale, hc_base):
        if not mixes.is_cuda:
            return super().split_sinkhorn(mixes, hc_scale, hc_base)
        from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.sinkhorn_iters, self.eps)

    def supports_shifted_mhc_prefill_fusion(self) -> bool:
        return shifted is not None and not self.enable_deterministic

    def can_use_shifted_mhc(self, num_tokens, hc_mult, dim, sinkhorn_iters, dtype, device) -> bool:
        return self.supports_shifted_mhc_prefill_fusion() and shifted.can_use_shifted_mhc_5120(
            num_tokens, hc_mult, dim, sinkhorn_iters, dtype, device)

    def split_hc_fn_bf16x2(self, fn):
        if shifted is not None and (self.supports_shifted_mhc_prefill_fusion() or self.batch_invariant):
            return shifted.split_hc_fn_bf16x2(fn)

    def bi_hc_mixes_bf16x2(self, x: torch.Tensor, hilo: torch.Tensor, hc_scale: torch.Tensor,
                           hc_base: torch.Tensor, rms_norm_eps: float,
                           inv_rms: torch.Tensor | None = None):
        """Bitwise batch-invariant BF16x2 RouterGemm + fused (inv_rms +)
        split_sinkhorn."""
        rg = getattr(self, '_bi_router_gemm', None)
        if rg is None:
            from lmdeploy.pytorch.nn.moe.route import RouterGemm
            rg = RouterGemm(out_dtype=torch.float32)
            self._bi_router_gemm = rg
        bsz, seqlen = x.shape[:2]
        out_dim = hilo.size(0) // 2
        x_flat = x.reshape(-1, hilo.size(1))
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        t = x_flat.size(0)
        k_dim = x_flat.size(1)
        if self.hc_mult == 4 and out_dim == 24 and t > 0:
            has_inv = inv_rms is not None and inv_rms.is_cuda and inv_rms.numel() == t
            pre = x_flat.new_empty((bsz, seqlen, 4), dtype=torch.float32)
            post = x_flat.new_empty((bsz, seqlen, 4), dtype=torch.float32)
            comb = x_flat.new_empty((bsz, seqlen, 4, 4), dtype=torch.float32)
            if k_dim % (16 * 64) == 0 and hilo.is_contiguous():
                part = x_flat.new_empty((16, t, 48), dtype=torch.float32)
                grid = (triton.cdiv(t, 64), 1, 16)
                _bi_hc_gemm_splitk_kernel[grid](
                    x_flat, hilo, part, t,
                    N=48, K=k_dim,
                    stride_xm=x_flat.stride(0), stride_wn=hilo.stride(0),
                    stride_os=part.stride(0), stride_om=part.stride(1),
                    SPLIT_K=16, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64,
                    num_warps=4, num_stages=3,
                )
                inv_ptr = inv_rms.contiguous().view(-1) if has_inv else part
                _bi_hc_mixes_post_kernel[(t, )](
                    x_flat, part, inv_ptr, hc_scale, hc_base, pre, post, comb,
                    x_flat.stride(0), part.stride(0), part.stride(1),
                    K=k_dim, HC=4, SINKHORN_ITERS=self.sinkhorn_iters,
                    rms_eps=rms_norm_eps, sink_eps=self.eps,
                    BLOCK_K=2048, HAS_INV_RMS=has_inv, SPLIT_K=16,
                    num_warps=1 if has_inv else 4,
                )
                return pre, post, comb
            mm = rg(x_flat, hilo)
            inv_ptr = inv_rms.contiguous().view(-1) if has_inv else mm
            _bi_hc_mixes_post_kernel[(t, )](
                x_flat, mm, inv_ptr, hc_scale, hc_base, pre, post, comb,
                x_flat.stride(0), 0, mm.stride(0),
                K=k_dim, HC=4, SINKHORN_ITERS=self.sinkhorn_iters,
                rms_eps=rms_norm_eps, sink_eps=self.eps,
                BLOCK_K=2048, HAS_INV_RMS=has_inv, SPLIT_K=1,
                num_warps=1 if has_inv else 4,
            )
            return pre, post, comb
        mm = rg(x_flat, hilo)
        inv_r = inv_rms.view(-1, 1) if inv_rms is not None else _bi_row_inv_rms(x_flat, rms_norm_eps)
        mixes = (mm[:, :out_dim] + mm[:, out_dim:]) * inv_r
        return self.split_sinkhorn(mixes.view(bsz, seqlen, out_dim), hc_scale, hc_base)

    def presum_hc_fn(self, fn, hc_mult):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.presum_hc_fn(fn, hc_mult)

    def l0_hc_mixes(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.l0_hc_mixes(*args, **kwargs)

    def hc_mixes_prefill(self, *args, **kwargs):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.hc_mixes_prefill(*args, **kwargs)

    def hc_post_expand_rms_norm(self, *args, **kwargs):
        if shifted is not None and (self.supports_shifted_mhc_prefill_fusion() or self.batch_invariant):
            return shifted.hc_post_expand_rms_norm(*args, **kwargs)

    def hc_post_expand_aux_mean(self, *args, **kwargs):
        if shifted is not None and (self.supports_shifted_mhc_prefill_fusion() or self.batch_invariant):
            return shifted.hc_post_expand_aux_mean(*args, **kwargs)

    def shifted_post_proj_norm(self, out, residual, prev_pre, prev_post, prev_comb, next_hc_fn, next_hc_scale,
                               next_hc_base, norm_weight, rms_norm_eps, hc_eps=None):
        if self.supports_shifted_mhc_prefill_fusion():
            return shifted.shifted_mhc_post_proj_norm(
                out, residual, prev_pre, prev_post, prev_comb, next_hc_fn, next_hc_scale, next_hc_base,
                norm_weight, rms_norm_eps=rms_norm_eps, hc_eps=self.eps if hc_eps is None else hc_eps)

    def warmup_shifted_mhc_5120(self, device, rms_norm_eps=1e-20):
        if self.supports_shifted_mhc_prefill_fusion():
            shifted.warmup_shifted_mhc_5120(device, rms_norm_eps=rms_norm_eps, hc_eps=self.eps)

    def warmup_shifted_mhc(self, device, rms_norm_eps=1e-20, dim=5120):
        if dim == 5120 and self.supports_shifted_mhc_prefill_fusion():
            self.warmup_shifted_mhc_5120(device, rms_norm_eps)
            shifted.warmup_mhc_prefill(device)
