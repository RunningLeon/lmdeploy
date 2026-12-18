# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from FLA 0.5.2 fla/ops/kda/chunk_intra.py (MIT).
# Canonical causal KDA: use the first subchunk token as the gate anchor,
# never a future token selected by the available prefix length.
# For GLM53 log gates in [-5,0], the 16-token span is <=75, within FP32 exp range.
from importlib.metadata import version
from functools import lru_cache

import torch
import triton
import triton.language as tl
from fla.ops.kda.chunk_intra import chunk_kda_fwd_kernel_inter_solve_fused
from fla.ops.kda.chunk_intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from fla.ops.kda.wy_fast import recompute_w_u_fwd
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, gather
from fla.utils import IS_GATHER_SUPPORTED, autotune_cache_kwargs

@lru_cache(maxsize=1)
def _flat_state_grid():
    # Private FLA kernel ABI: 0.6 flattens sequence/head into program_id(0).
    v = version("fla-core").split("+", 1)[0]
    if v not in ("0.5.2", "0.6.0"):
        raise RuntimeError(f"Unqualified FLA causal KDA state kernel ABI: {v}")
    return v == "0.6.0"

@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=["BT", "BC", "HV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_intra_sub_chunk(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_c = i_ti + tl.arange(0, BC)
    m_c = o_c < T

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    g = g + (bos * HV + i_hv) * K
    beta = beta + bos * HV + i_hv
    Aqk = Aqk + (bos * HV + i_hv) * BT
    Akk = Akk + (bos * HV + i_hv) * BC

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_ck = m_c[:, None] & m_k[None, :]
    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    p_g = g + o_c[:, None] * (HV*K) + o_k[None, :]

    p_beta = beta + o_c * HV

    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)
    b_g = tl.load(p_g, mask=m_ck, other=0.0)
    b_beta = tl.load(p_beta, mask=m_c, other=0.0)

    if USE_GATHER:
        b_gn = gather(b_g, tl.full([1, BK], 0, dtype=tl.int16), axis=0)
    else:
        # caculate offset
        p_gn = g + (i_ti + 0) * HV*K + tl.arange(0, BK)
        b_gn = tl.load(p_gn, mask=tl.arange(0, BK) < K, other=0.0)
        b_gn = b_gn[None, :]

    # current block, keep numerical stability by subtracting the left boundary
    # less than 85 to avoid overflow in exp2
    b_gm = (b_g - b_gn).to(tl.float32)

    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.)

    b_kgt = tl.trans(b_k * b_gk)

    b_Aqk = tl.dot(b_q * b_gq, b_kgt) * scale
    b_Akk = tl.dot(b_k * b_gq, b_kgt) * b_beta[:, None]

    o_i = tl.arange(0, BC)
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    m_Aqk_st = m_c[:, None] & (o_i[None, :] < BT)
    m_Akk_st = m_c[:, None] & (o_i[None, :] < BC)
    p_Aqk = Aqk + o_c[:, None] * (HV*BT) + (i_i * BC + o_i)[None, :]
    p_Akk = Akk + o_c[:, None] * (HV*BC) + o_i[None, :]
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_Aqk_st)
    tl.store(p_Akk, b_Akk.to(Akk.dtype.element_ty), mask=m_Akk_st)

    tl.debug_barrier()

    ################################################################################
    # forward substitution
    ################################################################################

    b_Ai = -b_Akk
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akk + (i_ti + i) * HV*BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_Akk_st)


def _chunk_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    disable_recompute: bool = False,
):
    B, T, H, K, HV = *k.shape, gk.shape[2]
    BT = chunk_size
    if BT not in (32, 64):
        raise ValueError(f"KDA intra chunk kernel only supports chunk_size 32 or 64, got {BT}.")
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)

    Aqk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    # Akk must be zero-initialized - kernel only writes lower triangular
    Akk = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    # Separate fp32 buffer for diagonal 16x16 blocks (for precision in solve_tril)
    Akkd = torch.empty(B, T, HV, BC, device=k.device, dtype=torch.float32)

    # Step 1: Run token_parallel first to compute diagonal blocks into Akkd (fp32)
    # Step 1: compute diagonal blocks into Akk_diag (fp32)
    if safe_gate:
        grid = (NT, NC, B * HV)
        BK = triton.next_power_of_2(K)
        chunk_kda_fwd_kernel_intra_sub_chunk[grid](
            q=q,
            k=k,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akkd,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            USE_GATHER=IS_GATHER_SUPPORTED,
        )
    else:
        Aqk, Akkd = chunk_kda_fwd_intra_token_parallel(
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akkd,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            sub_chunk_size=BC,
        )

    # Step 2: Fused inter + solve_tril (works for both fixed-len and varlen)
    grid = (NT, B * HV)
    chunk_kda_fwd_kernel_inter_solve_fused[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akkd=Akkd,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        NC=NC,
        USE_SAFE_GATE=safe_gate,
    )
    w, u, qg, kg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=Akk,
        q=q if disable_recompute else None,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, qg, kg, Aqk, Akk



@triton.jit
def _chunk_cumsum_kernel(
    g: tl.tensor,
    output: tl.tensor,
    cu_seqlens: tl.tensor,
    chunk_indices: tl.tensor,
    T: int,
    H: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    VARLEN: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    feature_block, chunk, batch_head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = batch_head % H
    if VARLEN:
        document = tl.load(chunk_indices + 2 * chunk).to(tl.int32)
        chunk = tl.load(chunk_indices + 2 * chunk + 1).to(tl.int32)
        start = tl.load(cu_seqlens + document).to(tl.int32)
        stop = tl.load(cu_seqlens + document + 1).to(tl.int32)
    else:
        start = batch_head // H * T
        stop = start + T
    token = start + chunk * BT + tl.arange(0, BT)
    feature = feature_block * BK + tl.arange(0, BK)
    offsets = (token[:, None] * H + head) * K + feature[None, :]
    valid = (token[:, None] < stop) & (feature[None, :] < K)
    values = tl.load(g + offsets, mask=valid, other=0).to(tl.float32)
    # Scan before scaling, as in FLA. Changing this order changes rounding.
    prefix = tl.cumsum(values, axis=0) * SCALE
    tl.store(output + offsets, prefix, mask=valid)


def _chunk_cumsum(
    g: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Compute FP32 prefixes without selecting a new scan layout for each head
    count.

    Args:
        g (torch.Tensor): Contiguous log gates of shape ``[B, T, H, K]``.
        cu_seqlens (torch.Tensor | None): Packed document boundaries, with batch size one.
        chunk_indices (torch.Tensor | None): Document/chunk pairs prepared with chunk size 64.
        scale (float): Multiplier applied after the prefix sum.

    Returns:
        torch.Tensor: FP32 prefixes with the same shape as ``g``.
    """
    batch, length, heads, features = g.shape
    if (cu_seqlens is None) != (chunk_indices is None):
        raise ValueError("Packed KDA prefixes require both cu_seqlens and chunk_indices")
    if cu_seqlens is not None and batch != 1:
        raise ValueError("Packed KDA prefixes require batch size one")
    g = g.contiguous()
    chunks = triton.cdiv(length, 64) if chunk_indices is None else chunk_indices.shape[0]
    output = torch.empty_like(g, dtype=torch.float32)
    # FLA autotunes the scan using H in its key. Ulysses changes H, which can select
    # a different FP32 addition order and perturb all subsequent recurrent states.
    _chunk_cumsum_kernel[(triton.cdiv(features, 32), chunks, batch * heads)](
        g,
        output,
        cu_seqlens,
        chunk_indices,
        length,
        heads,
        features,
        scale,
        VARLEN=cu_seqlens is not None,
        BT=64,
        BK=32,
        num_warps=2,
    )
    return output


@triton.jit
def _fixed_l2_kernel(X, Y, R, rows, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.arange(0, BD)
    offsets = row[:, None] * D + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < D)
    x = tl.load(X + offsets, mask, other=0.).to(tl.float32)
    inv = 1. / tl.sqrt(tl.sum(x * x, 1) + 1e-6)
    tl.store(Y + offsets, x * inv[:, None], mask)
    tl.store(R + row, inv, row < rows)


def _fixed_l2(x):
    # The Q/K contraction must not depend on per-process FLA autotune (including
    # XTuner's first-config determinism policy). Preserve rstd for the VJP.
    x = x.contiguous()
    d = x.shape[-1]
    rows = x.numel() // d
    y = torch.empty_like(x)
    r = x.new_empty(x.shape[:-1], dtype=torch.float32)
    if rows:
        _fixed_l2_kernel[(triton.cdiv(rows, 8),)](
            x, y, r, rows, d, triton.next_power_of_2(d), 8, num_warps=1, num_stages=3)
    return y, r


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = True,
    return_chunk_states: bool = False,
) -> tuple:
    """Causal 64-token KDA arithmetic, with intermediates for a matching VJP.

    Gates are already computed FP32 log decays in [-5, 0]. Q/K/V keep their
    model dtype; beta is an already transformed probability. The fixed scan
    and first-token intra-block anchor do not depend on the available prefix
    length or unrelated heads. Every continuation begins at a logical 64-token
    boundary; an unfinished chunk must be replayed from its entry state, with
    at most 64 tokens of retained operands. Arbitrary recurrent continuation
    is NOT equivalent to this contract.

    Returns output, final_state, gate_prefix, Aqk, Akk, normalized_q, q_rstd,
    normalized_k and k_rstd; optional FP32 chunk-entry states follow. The caller owns policy-versioned state and must
    independently validate packing, gradients and execution backends.
    """
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
    from fla.ops.utils.constant import RCP_LN2

    q, q_rstd = _fixed_l2(q)
    k, k_rstd = _fixed_l2(k)
    v, beta = v.contiguous(), beta.contiguous()
    indices = prepare_chunk_indices(cu_seqlens, 64) if cu_seqlens is not None else None
    g = _chunk_cumsum(gate.contiguous(), cu_seqlens, indices, RCP_LN2)
    scale = q.size(-1) ** -0.5 if scale is None else scale
    w, u, _, kg, aqk, akk = _chunk_kda_fwd_intra(
        q=q, k=k, v=v, gk=g, beta=beta, scale=scale, cu_seqlens=cu_seqlens,
        chunk_indices=indices, chunk_size=64, safe_gate=True)
    if return_chunk_states:
        # FLA's normal saved h is BF16 and cannot resume a logical chunk.
        # Keep the same recurrence but store its FP32 entry states explicitly.
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
        from fla.ops.utils.index import prepare_chunk_offsets
        batch, length, heads, dim = k.shape
        value_dim = u.size(-1)
        sequences = batch if cu_seqlens is None else cu_seqlens.numel() - 1
        chunks = triton.cdiv(length, 64) if indices is None else indices.size(0)
        state_shape = (value_dim, dim) if state_v_first else (dim, value_dim)
        h = torch.empty((batch, chunks, heads, *state_shape), device=k.device, dtype=torch.float32)
        final = torch.empty((sequences, heads, *state_shape), device=k.device, dtype=torch.float32)
        v_new = torch.empty_like(u)
        offsets = None if cu_seqlens is None else prepare_chunk_offsets(cu_seqlens, 64)
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64[
            lambda meta: ((triton.cdiv(value_dim, meta['BV']) * sequences * heads,) if _flat_state_grid()
                          else (triton.cdiv(value_dim, meta['BV']), sequences * heads))](
                k=kg, v=u, w=w, v_new=v_new, g=None, gk=g, h=h,
                h0=initial_state, ht=final, cu_seqlens=cu_seqlens, chunk_offsets=offsets,
                T=length, H=heads, HV=heads, K=dim, V=value_dim, BT=64, STATE_V_FIRST=state_v_first)
    else:
        h, v_new, final = chunk_gated_delta_rule_fwd_h(
            k=kg, w=w, u=u, gk=g, initial_state=initial_state,
            output_final_state=output_final_state, state_v_first=state_v_first,
            cu_seqlens=cu_seqlens, chunk_indices=indices)
    output = chunk_gla_fwd_o_gk(
        q=q, v=v_new, g=g, A=aqk, h=h, scale=scale, chunk_size=64,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_indices=indices)
    result = output, final, g, aqk, akk, q, q_rstd, k, k_rstd
    return (*result, h) if return_chunk_states else result
