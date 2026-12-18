# Copyright (c) OpenMMLab. All rights reserved.
"""Row-independent dense products with a fixed K partition and no split-K.

Forward arithmetic does not depend on the number/order of unrelated token rows.
This is a local contraction contract, not a cross-TP reduction contract. Gradients
use the ordinary floating-point linear adjoint, not bitwise layout-invariant sums.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, W, Y, M, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            Initial=None, HAS_INITIAL: tl.constexpr = False):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    if HAS_INITIAL:
        acc = tl.load(Initial + rows[:, None] * N + cols[None, :],
                      (rows[:, None] < M) & (cols[None, :] < N), other=0)
    else:
        acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start * BK + ks
        x = tl.load(X + rows[:, None] * K + kk[None, :],
                    (rows[:, None] < M) & (kk[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + kk[:, None],
                    (cols[None, :] < N) & (kk[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


@torch.library.custom_op('lmdeploy_align::fixed_linear', mutates_args=())
def fixed_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if x.dtype != weight.dtype or x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('fixed_linear requires matching FP32 or BF16 operands')
    x, weight = x.contiguous(), weight.contiguous()
    n, k = weight.shape
    if x.size(-1) != k:
        raise ValueError('Input features and weight features differ')
    m = x.numel() // k
    out = x.new_empty((*x.shape[:-1], n))
    if m:
        # IEEE FP32 contraction retains the identical K=64 accumulator stream.
        # Only independent M/N output ownership changes; no TF32/split-K.
        bm, bn, warps = 16, 32, 4
        if x.dtype == torch.float32:
            if n <= 32 and m <= 1024:
                # Narrow mHC projections otherwise serialize a mostly masked
                # 16x32 IEEE tile on one CTA. Keep the same K64 FMA stream,
                # but distribute independent outputs using single-warp tiles.
                bm, bn = (1, 1) if m <= 32 else ((8, 4) if m <= 256 else (8, 8))
                warps = 1
            elif n <= 512 and m <= 32:
                # Small router batches need more independent output owners,
                # not padded rows or a different floating-point reduction.
                bm, bn = (1, 2) if m <= 4 else (8, 4)
                warps = 1
            elif n >= 4096:
                bm, bn = (16, 64) if m <= 16 else ((32, 128) if m <= 32 else (64, 128))
        _linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x, weight, out, m, n, k, bm, bn, 64, num_warps=warps)
    return out


@torch.library.custom_op('lmdeploy_align::fixed_linear_accumulate', mutates_args=())
def fixed_linear_accumulate(x: torch.Tensor, weight: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Continue the same global K=64 tile stream across a physical owner cut.

    No partial output rounding or independently summed local GEMMs. Owner cuts
    must align to the canonical K tile; arbitrary split-K trees are not valid.
    """
    if x.dtype != weight.dtype or x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('Matching BF16 or FP32 contraction operands required')
    if weight.size(1) % 64 or x.size(-1) != weight.size(1):
        raise ValueError('Canonical owner boundaries must align to K=64')
    if initial.dtype != torch.float32 or initial.shape != (*x.shape[:-1], weight.size(0)):
        raise ValueError('Accumulator must have the FP32 output shape')
    x, weight, initial = x.contiguous(), weight.contiguous(), initial.contiguous()
    n, k = weight.shape
    m = x.numel() // k
    out = torch.empty_like(initial)
    if m:
        _linear[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
            x, weight, out, m, n, k, 16, 32, 64, initial, True, num_warps=4)
    return out


@fixed_linear_accumulate.register_fake
def _accumulate_fake(x, weight, initial):
    return torch.empty_like(initial)


@fixed_linear.register_fake
def _fake(x, weight):
    return x.new_empty((*x.shape[:-1], weight.size(0)))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    x, weight = ctx.saved_tensors
    # Explicit ordinary linear VJP; native rounding/accumulation in backward
    # is validated against an independent FP64 oracle, not a forward byte test.
    dx = grad.matmul(weight) if ctx.needs_input_grad[0] else None
    dw = grad.flatten(0, -2).T.matmul(x.flatten(0, -2)) if ctx.needs_input_grad[1] else None
    return dx, dw


fixed_linear.register_autograd(_backward, setup_context=_setup)


@triton.jit
def _rms(X, Y, R, D: tl.constexpr, EPS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    x = tl.load(X + row * D + d, d < D, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(Y + row * D + d, x * inv, d < D)
    tl.store(R + row, inv)


@torch.library.custom_op('lmdeploy_align::row_rms', mutates_args=())
def row_rms(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    d = x.size(-1)
    y = torch.empty_like(x, dtype=torch.float32)
    r = x.new_empty(x.shape[:-1], dtype=torch.float32)
    _rms[(x.numel() // d,)](x, y, r, d, eps, triton.next_power_of_2(d), num_warps=8)
    return y, r


@row_rms.register_fake
def _rms_fake(x, eps):
    return torch.empty_like(x, dtype=torch.float32), x.new_empty(x.shape[:-1], dtype=torch.float32)


def _rms_setup(ctx, inputs, output):
    ctx.save_for_backward(*output)
    ctx.dtype = inputs[0].dtype
    ctx.mark_non_differentiable(output[1])


def _rms_backward(ctx, dy, unused):
    y, r = ctx.saved_tensors
    dy = dy.float()
    dx = (dy - y * (dy * y).mean(-1, keepdim=True)) * r.unsqueeze(-1)
    return dx.to(ctx.dtype), None


row_rms.register_autograd(_rms_backward, setup_context=_rms_setup)


def canonical_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Row-local RMS reduction, FP32 scale multiply, single output rounding."""
    normalized, _ = row_rms(x, epsilon)
    return (normalized * weight.float()).to(x.dtype)
