# Copyright (c) OpenMMLab. All rights reserved.
"""Bounded causal64 KDA state transition, with caller-owned cache tensors.

State is FP32 at the last complete logical64 boundary plus at most63 post-conv
Q/K/V, log-gate and beta operands. No request history or global state is retained.
The adapter must checkpoint/migrate all four banks together and invalidate them
on weight/policy changes. The CUDA KDA owner supplies history-addressed rings
for speculative acceptance; this primitive remains a single AR transition.
"""
from dataclasses import dataclass
import torch
import triton
import triton.language as tl
from .indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule
from .kda import chunk_kda_fwd


@dataclass(frozen=True)
class CausalKdaLayout:
    source_cu: torch.Tensor
    packed_cu: torch.Tensor
    entry_indices: torch.Tensor
    packed_tokens: int
    max_tokens: int
    max_source: int
    decoding: bool


def prepare_causal_kda_layout(cu: torch.Tensor, history: torch.Tensor, decoding: bool,
                              max_source: int) -> CausalKdaLayout:
    """Prepare once per model step, never once per layer.

    Prefill's FLA chunk-index ABI already requires a host shape read. Keep this
    explicit outside model kernels. AR uses fixed64 physical rows, without sync.
    """
    batch = history.numel()
    if decoding:
        packed_cu = torch.arange(batch + 1, device=cu.device, dtype=torch.int32) * 64
        return CausalKdaLayout(cu, packed_cu, torch.arange(batch, device=cu.device), batch * 64, 64, 1, True)
    lengths = cu.diff() + history.remainder(64)
    sizes = lengths.tolist()
    packed_cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    entries = triton.cdiv(lengths, 64).cumsum(0) - 1
    from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
    prepare_chunk_indices(packed_cu, 64)
    prepare_chunk_offsets(packed_cu, 64)
    return CausalKdaLayout(cu, packed_cu, entries, sum(sizes), max(sizes), max_source, False)


@triton.jit
def _pack(Q, K, V, G, B, CQKV, CG, CB, IDS, HIST, CU, PCU, OQ, OK, OV, OG, OB,
          H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
          QSTR: tl.constexpr, GSTR: tl.constexpr, BSTR: tl.constexpr):
    tile, head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    sid = tl.load(IDS + req)
    prefix = tl.load(HIST + req) % 64
    start, stop = tl.load(CU + req), tl.load(CU + req + 1)
    dest, end = tl.load(PCU + req), tl.load(PCU + req + 1)
    t = tile * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    old = (t < prefix) & (sid >= 0)
    new = (t >= prefix) & (t < prefix + stop - start) & (sid >= 0)
    src = start + t - prefix
    srcptr = (src[:, None] * H + head) * D + d[None, :]
    cache = sid * QSTR + (t[:, None] * 3 * H + head) * D + d[None, :]
    qc = tl.load(CQKV + cache, old[:, None] & (d[None, :] < D), other=0)
    kc = tl.load(CQKV + cache + H * D, old[:, None] & (d[None, :] < D), other=0)
    vc = tl.load(CQKV + cache + 2 * H * D, old[:, None] & (d[None, :] < D), other=0)
    q = tl.load(Q + srcptr, new[:, None] & (d[None, :] < D), other=0)
    k = tl.load(K + srcptr, new[:, None] & (d[None, :] < D), other=0)
    v = tl.load(V + srcptr, new[:, None] & (d[None, :] < D), other=0)
    gc = tl.load(CG + sid * GSTR + (t[:, None] * H + head) * D + d[None, :],
                 old[:, None] & (d[None, :] < D), other=0)
    g = tl.load(G + srcptr, new[:, None] & (d[None, :] < D), other=0)
    bc = tl.load(CB + sid * BSTR + t * H + head, old, other=0)
    b = tl.load(B + src * H + head, new, other=0)
    outptr = ((dest + t[:, None]) * H + head) * D + d[None, :]
    mask = (dest + t[:, None] < end) & (d[None, :] < D)
    tl.store(OQ + outptr, tl.where(old[:, None], qc, q), mask)
    tl.store(OK + outptr, tl.where(old[:, None], kc, k), mask)
    tl.store(OV + outptr, tl.where(old[:, None], vc, v), mask)
    tl.store(OG + outptr, tl.where(old[:, None], gc, g), mask)
    tl.store(OB + (dest + t) * H + head, tl.where(old, bc, b), dest + t < end)


@triton.jit
def _entry_gather(CACHE, OUT, IDS, HIST, WIDTH: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    req, block = tl.program_id(0), tl.program_id(1)
    sid = tl.load(IDS + req)
    valid = (sid >= 0) & (tl.load(HIST + req) > 0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(CACHE + sid * STRIDE + i, valid & (i < WIDTH), other=0)
    tl.store(OUT + req * WIDTH + i, val, i < WIDTH)


@triton.jit
def _entry_commit(CACHE, ENTRIES, FINAL, IDS, HIST, CU, EI, WIDTH: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    req, block = tl.program_id(0), tl.program_id(1)
    sid = tl.load(IDS + req)
    length = tl.load(HIST + req) % 64 + tl.load(CU + req + 1) - tl.load(CU + req)
    entry = tl.load(EI + req)
    i = block * BLOCK + tl.arange(0, BLOCK)
    partial = length % 64 != 0
    a = tl.load(ENTRIES + entry * WIDTH + i, partial & (i < WIDTH), other=0)
    b = tl.load(FINAL + req * WIDTH + i, ~partial & (i < WIDTH), other=0)
    tl.store(CACHE + sid * STRIDE + i, tl.where(partial, a, b), (sid >= 0) & (i < WIDTH))


@triton.jit
def _tail_commit(Q, K, V, G, B, CQKV, CG, CB, IDS, HIST, CU, PCU,
                 H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                 QSTR: tl.constexpr, GSTR: tl.constexpr, BSTR: tl.constexpr):
    token, head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    sid = tl.load(IDS + req)
    length = tl.load(HIST + req) % 64 + tl.load(CU + req + 1) - tl.load(CU + req)
    tail = length % 64
    start = tl.load(PCU + req) + length - tail
    d = tl.arange(0, BD)
    mask = (token < tail) & (sid >= 0) & (d < D)
    src = ((start + token) * H + head) * D + d
    dst = sid * QSTR + (token * 3 * H + head) * D + d
    q, k, v = tl.load(Q + src, mask, other=0), tl.load(K + src, mask, other=0), tl.load(V + src, mask, other=0)
    g = tl.load(G + src, mask, other=0)
    tl.store(CQKV + dst, q, mask)
    tl.store(CQKV + dst + H * D, k, mask)
    tl.store(CQKV + dst + 2 * H * D, v, mask)
    tl.store(CG + sid * GSTR + (token * H + head) * D + d, g, mask)
    b = tl.load(B + (start + token) * H + head, (token < tail) & (sid >= 0), other=0)
    tl.store(CB + sid * BSTR + token * H + head, b, (token < tail) & (sid >= 0))


@triton.jit
def _unpack(PACKED, OUT, CU, PCU, HIST, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    tile, head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start, end = tl.load(CU + req), tl.load(CU + req + 1)
    src = tl.load(PCU + req) + tl.load(HIST + req) % 64
    t, d = tile * BT + tl.arange(0, BT), tl.arange(0, BD)
    mask = (start + t[:, None] < end) & (d[None, :] < D)
    value = tl.load(PACKED + ((src + t[:, None]) * H + head) * D + d[None, :], mask, other=0)
    tl.store(OUT + ((start + t[:, None]) * H + head) * D + d[None, :], value, mask)


def causal_kda_step(q, k, v, gate, beta, entry_cache, qkv_cache, gate_cache, beta_cache,
                    state_ids, history, layout: CausalKdaLayout):
    """Execute and commit one non-speculative step; no retained Python state."""
    q, k, v, gate, beta = [x.contiguous() for x in (q, k, v, gate, beta)]
    batch, heads, dim = history.numel(), q.size(-2), q.size(-1)
    shape = (batch, 64, heads, dim) if layout.decoding else (1, layout.packed_tokens, heads, dim)
    pq, pk, pv = [q.new_empty(shape) for _ in range(3)]
    pg, pb = gate.new_empty(shape), beta.new_empty(shape[:-1])
    _pack[(triton.cdiv(layout.max_tokens, 16), heads, batch)](
        q, k, v, gate, beta, qkv_cache, gate_cache, beta_cache, state_ids, history,
        layout.source_cu, layout.packed_cu, pq, pk, pv, pg, pb, heads, dim, 16,
        triton.next_power_of_2(dim), qkv_cache.stride(0), gate_cache.stride(0), beta_cache.stride(0), num_warps=4)
    initial = entry_cache.new_empty((batch, heads, dim, dim))
    width = heads * dim * dim
    _entry_gather[(batch, triton.cdiv(width, 512))](entry_cache, initial, state_ids, history, width, 512, entry_cache.stride(0))
    result = chunk_kda_fwd(pq, pk, pv, pg, pb, initial_state=initial, output_final_state=True,
                           cu_seqlens=None if layout.decoding else layout.packed_cu, return_chunk_states=True)
    _entry_commit[(batch, triton.cdiv(width, 512))](
        entry_cache, result[-1], result[1], state_ids, history, layout.source_cu, layout.entry_indices, width, 512, entry_cache.stride(0))
    _tail_commit[(64, heads, batch)](
        pq, pk, pv, pg, pb, qkv_cache, gate_cache, beta_cache, state_ids, history,
        layout.source_cu, layout.packed_cu, heads, dim, triton.next_power_of_2(dim),
        qkv_cache.stride(0), gate_cache.stride(0), beta_cache.stride(0))
    output = torch.empty_like(v)
    _unpack[(triton.cdiv(layout.max_source, 16), heads, batch)](
        result[0], output, layout.source_cu, layout.packed_cu, history, heads, dim, 16,
        triton.next_power_of_2(dim), num_warps=4)
    return output


@triton.jit
def _spec_entry_commit(CACHE, ENTRIES, IDS, HIST,
                       WIDTH: tl.constexpr, CHUNKS: tl.constexpr, STEPS: tl.constexpr,
                       RING: tl.constexpr, STR0: tl.constexpr, STR1: tl.constexpr,
                       BLOCK: tl.constexpr):
    req_step, block = tl.program_id(0), tl.program_id(1)
    req, step = req_step // STEPS, req_step % STEPS + 1
    sid, history = tl.load(IDS + req), tl.load(HIST + req)
    chunk = (history % 64 + step) // 64
    slot = (history + step) % RING
    i = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ENTRIES + (req * CHUNKS + chunk) * WIDTH + i, i < WIDTH, other=0)
    tl.store(CACHE + sid * STR0 + slot * STR1 + i, value, (sid >= 0) & (i < WIDTH))


@triton.jit
def _spec_tail_commit(Q, K, V, G, B, CQKV, CG, CB, IDS, HIST,
                      H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                      LENGTH: tl.constexpr, STEPS: tl.constexpr, RING: tl.constexpr,
                      QS0: tl.constexpr, QS1: tl.constexpr,
                      GS0: tl.constexpr, GS1: tl.constexpr,
                      BS0: tl.constexpr, BS1: tl.constexpr):
    token, head, req_step = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req, step = req_step // STEPS, req_step % STEPS + 1
    sid, history = tl.load(IDS + req), tl.load(HIST + req)
    end = history % 64 + step
    tail = end % 64
    start = req * LENGTH + end - tail
    slot = (history + step) % RING
    d = tl.arange(0, BD)
    valid = (sid >= 0) & (token < tail)
    mask = valid & (d < D)
    src = ((start + token) * H + head) * D + d
    dst = sid * QS0 + slot * QS1 + (token * 3 * H + head) * D + d
    q, k, v = tl.load(Q + src, mask, other=0), tl.load(K + src, mask, other=0), tl.load(V + src, mask, other=0)
    g = tl.load(G + src, mask, other=0)
    tl.store(CQKV + dst, q, mask)
    tl.store(CQKV + dst + H * D, k, mask)
    tl.store(CQKV + dst + 2 * H * D, v, mask)
    tl.store(CG + sid * GS0 + slot * GS1 + (token * H + head) * D + d, g, mask)
    beta = tl.load(B + (start + token) * H + head, valid, other=0)
    tl.store(CB + sid * BS0 + slot * BS1 + token * H + head, beta, valid)


def causal_kda_verify(q, k, v, gate, beta, selected_states, state_rings, state_ids, history):
    """Verify a bounded proposal once, committing every legal accepted prefix.

    Retained partial operands precede the proposals. Fixed complete physical
    chunks preserve causal64 arithmetic and require no device-to-host shape
    read. The extra entry at an exact boundary is always materialized; padded
    suffix rows never enter output or valid partial-state comparisons.
    """
    q, k, v, gate, beta = [x.contiguous() for x in (q, k, v, gate, beta)]
    batch, steps, heads, dim = q.shape
    length = triton.cdiv(64 + steps, 64) * 64
    cu = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * steps
    pcu = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * length
    local_ids = torch.where(state_ids >= 0, torch.arange(batch, device=q.device), -1)
    entry, cqkv, cg, cb = selected_states
    shape = (batch, length, heads, dim)
    pq, pk, pv = [q.new_empty(shape) for _ in range(3)]
    pg, pb = gate.new_empty(shape), beta.new_empty(shape[:-1])
    _pack[(triton.cdiv(length, 16), heads, batch)](
        q, k, v, gate, beta, cqkv, cg, cb, local_ids, history,
        cu, pcu, pq, pk, pv, pg, pb, heads, dim, 16, triton.next_power_of_2(dim),
        cqkv.stride(0), cg.stride(0), cb.stride(0), num_warps=4)
    initial = torch.empty_like(entry)
    width = heads * dim * dim
    _entry_gather[(batch, triton.cdiv(width, 512))](
        entry, initial, local_ids, history, width, 512, entry.stride(0))
    result = chunk_kda_fwd(pq, pk, pv, pg, pb, initial_state=initial,
                           output_final_state=True, return_chunk_states=True)
    entry_ring, qkv_ring, gate_ring, beta_ring = state_rings
    ring = entry_ring.size(1)
    _spec_entry_commit[(batch * steps, triton.cdiv(width, 512))](
        entry_ring, result[-1], state_ids, history, width, length // 64, steps,
        ring, entry_ring.stride(0), entry_ring.stride(1), 512)
    _spec_tail_commit[(64, heads, batch * steps)](
        pq, pk, pv, pg, pb, qkv_ring, gate_ring, beta_ring, state_ids, history,
        heads, dim, triton.next_power_of_2(dim), length, steps, ring,
        qkv_ring.stride(0), qkv_ring.stride(1), gate_ring.stride(0), gate_ring.stride(1),
        beta_ring.stride(0), beta_ring.stride(1))
    output = torch.empty_like(v)
    _unpack[(triton.cdiv(steps, 16), heads, batch)](
        result[0], output, cu, pcu, history, heads, dim, 16,
        triton.next_power_of_2(dim), num_warps=4)
    return output


# Scalar log-gate GDN shares the causal64 layout and entry gather, not vector KDA arithmetic.


@triton.jit
def _pack_scalar(
    Q,
    K,
    V,
    G,
    B,
    CQ,
    CG,
    CB,
    IDS,
    HIST,
    CU,
    PCU,
    OQ,
    OK,
    OV,
    OG,
    OB,
    H: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
):
    tile, head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    sid = tl.load(IDS + req)
    p = tl.load(HIST + req) % 64
    a = tl.load(CU + req)
    b = tl.load(CU + req + 1)
    o = tl.load(PCU + req)
    end = tl.load(PCU + req + 1)
    t = tile * 16 + tl.arange(0, 16)
    d = tl.arange(0, D)
    old = (t < p) & (sid >= 0)
    new = (t >= p) & (t < p + b - a) & (sid >= 0)
    src = (a + t - p) * H + head
    dst = (o + t) * H + head
    ix = src[:, None] * D + d[None, :]
    cx = sid * QS + (t[:, None] * 3 * H + head) * D + d[None, :]
    dx = dst[:, None] * D + d[None, :]
    for j in tl.static_range(3):
        u = tl.load(CQ + cx + j * H * D, old[:, None], other=0)
        if j == 0:
            w = tl.load(Q + ix, new[:, None], other=0)
            tl.store(OQ + dx, tl.where(old[:, None], u, w), (o + t < end)[:, None])
        elif j == 1:
            w = tl.load(K + ix, new[:, None], other=0)
            tl.store(OK + dx, tl.where(old[:, None], u, w), (o + t < end)[:, None])
        else:
            w = tl.load(V + ix, new[:, None], other=0)
            tl.store(OV + dx, tl.where(old[:, None], u, w), (o + t < end)[:, None])
    g = tl.where(old, tl.load(CG + sid * GS + t * H + head, old, other=0), tl.load(G + src, new, other=0))
    be = tl.where(old, tl.load(CB + sid * BS + t * H + head, old, other=0), tl.load(B + src, new, other=0))
    tl.store(OG + dst, g, o + t < end)
    tl.store(OB + dst, be, o + t < end)


@triton.jit
def _commit_tail(
    Q,
    K,
    V,
    G,
    B,
    CQ,
    CG,
    CB,
    IDS,
    HIST,
    CU,
    PCU,
    H: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
):
    t, h, r = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    sid = tl.load(IDS + r)
    L = tl.load(HIST + r) % 64 + tl.load(CU + r + 1) - tl.load(CU + r)
    rem = L % 64
    keep = (t < rem) & (sid >= 0)
    src = (tl.load(PCU + r) + L - rem + t) * H + h
    d = tl.arange(0, D)
    ix = src * D + d
    cx = sid * QS + (t * 3 * H + h) * D + d
    tl.store(CQ + cx, tl.load(Q + ix, keep, other=0), keep)
    tl.store(CQ + cx + H * D, tl.load(K + ix, keep, other=0), keep)
    tl.store(CQ + cx + 2 * H * D, tl.load(V + ix, keep, other=0), keep)
    tl.store(CG + sid * GS + t * H + h, tl.load(G + src, keep, other=0), keep)
    tl.store(CB + sid * BS + t * H + h, tl.load(B + src, keep, other=0), keep)


@triton.jit
def _commit_entry(E, CP, IDS, OFF, HIST, WIDTH: tl.constexpr, STRIDE: tl.constexpr):
    r, b = tl.program_id(0), tl.program_id(1)
    sid = tl.load(IDS + r)
    n = tl.load(OFF + r)
    ix = b * 512 + tl.arange(0, 512)
    mask = (sid >= 0) & (ix < WIDTH)
    value = tl.load(CP + (r + 1) * WIDTH + ix, mask & (n > 0), other=0)
    tl.store(E + sid * STRIDE + ix, value, mask & ((n > 0) | (tl.load(HIST + r) < 64)))


@torch.no_grad()
def causal_gdn_step(q, k, v, g, b, caches, ids, hist, layout):
    from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets

    q, k, v, g, b = [t.contiguous() for t in (q, k, v, g, b)]
    entry, cq, cg, cb = caches
    batch = hist.numel()
    H, D = v.shape[-2:]
    assert entry.dtype == torch.float32 and cq.dtype == q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert cg.dtype == g.dtype and cb.dtype == b.dtype and D == 128 and k.shape == q.shape == v.shape
    cu, pcu = layout.source_cu, layout.packed_cu
    shape = (batch, 64, H, D) if layout.decoding else (1, layout.packed_tokens, H, D)
    pq, pk, pv = [q.new_empty(shape) for _ in range(3)]
    pg, pb = g.new_empty(shape[:-1]), b.new_empty(shape[:-1])
    _pack_scalar[(triton.cdiv(layout.max_tokens, 16), H, batch)](
        q,
        k,
        v,
        g,
        b,
        cq,
        cg,
        cb,
        ids,
        hist,
        cu,
        pcu,
        pq,
        pk,
        pv,
        pg,
        pb,
        H,
        D,
        cq.stride(0),
        cg.stride(0),
        cb.stride(0),
    )
    # Input, private final scratch, and separate aligned checkpoint have distinct IDs.
    pool = entry.new_empty((2 * batch + 1, H, D, D))
    cp = entry.new_empty((batch + 1, H, D, D))
    width = H * D * D
    _entry_gather[(batch, triton.cdiv(width, 512))](
        entry, pool[1 : 1 + batch], ids, hist // 64, width, 512, entry.stride(0)
    )
    inp = torch.arange(1, batch + 1, device=ids.device, dtype=torch.int32)
    final = inp + batch
    L = hist.remainder(64) + cu.diff()
    off = (L // 64 * 64).to(torch.int32)
    kw = (
        {}
        if layout.decoding
        else dict(
            cu_seqlens=pcu, chunk_indices=prepare_chunk_indices(pcu, 64), chunk_offsets=prepare_chunk_offsets(pcu, 64)
        )
    )
    y = indexed_chunk_gated_delta_rule(
        pq,
        pk,
        pv,
        pg,
        pb,
        pool,
        inp,
        final,
        state_v_first=True,
        checkpoint_ids=inp,
        checkpoint_offsets=off,
        checkpoint_pool=cp,
        **kw,
    )
    _commit_entry[(batch, triton.cdiv(width, 512))](entry, cp, ids, off, hist, width, entry.stride(0))
    _commit_tail[(64, H, batch)](
        pq, pk, pv, pg, pb, cq, cg, cb, ids, hist, cu, pcu, H, D, cq.stride(0), cg.stride(0), cb.stride(0)
    )
    out = torch.empty_like(v)
    _unpack[(triton.cdiv(layout.max_source, 16), H, batch)](y, out, cu, pcu, hist, H, D, 16, D)
    return out


@triton.jit
def _gdn_verify_tail(
    Q,
    K,
    V,
    G,
    B,
    CQ,
    CG,
    CB,
    IDS,
    HIST,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    L: tl.constexpr,
    QS: tl.constexpr,
    QI: tl.constexpr,
    GS: tl.constexpr,
    GI: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
):
    t, h, rs = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r, j = rs // S, rs % S + 1
    hist = tl.load(HIST + r)
    sid = tl.load(IDS + r)
    at = hist % 64 + j
    tail = at % 64
    slot = (hist + j) % R
    keep = (sid >= 0) & (t < tail)
    src = (r * L + at - tail + t) * H + h
    d = tl.arange(0, D)
    ix = src * D + d
    dst = sid * QS + slot * QI + (t * 3 * H + h) * D + d
    tl.store(CQ + dst, tl.load(Q + ix, keep, other=0), keep)
    tl.store(CQ + dst + H * D, tl.load(K + ix, keep, other=0), keep)
    tl.store(CQ + dst + 2 * H * D, tl.load(V + ix, keep, other=0), keep)
    tl.store(CG + sid * GS + slot * GI + t * H + h, tl.load(G + src, keep, other=0), keep)
    tl.store(CB + sid * BS + slot * BI + t * H + h, tl.load(B + src, keep, other=0), keep)


@triton.jit
def _gdn_verify_entry(
    IN, CP, E, IDS, HIST, W: tl.constexpr, S: tl.constexpr, R: tl.constexpr, E0: tl.constexpr, E1: tl.constexpr
):
    rs, b = tl.program_id(0), tl.program_id(1)
    r, j = rs // S, rs % S + 1
    sid = tl.load(IDS + r)
    hist = tl.load(HIST + r)
    slot = (hist + j) % R
    cross = (hist % 64 + j) >= 64
    i = b * 512 + tl.arange(0, 512)
    val = tl.where(cross, tl.load(CP + (r + 1) * W + i, i < W, other=0), tl.load(IN + r * W + i, i < W, other=0))
    tl.store(E + sid * E0 + slot * E1 + i, val, (sid >= 0) & (i < W))


def causal_gdn_ring_step(q, k, v, g, b, rings, ids, hist, layout=None):
    """Prefill uses AR state transition. Verify evaluates at most two 64-row chunks, all legal prefixes saved."""
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import _state_select, _state_scatter

    e, cq, cg, cb = rings
    R = e.size(1)
    B = ids.numel()
    H, D = v.shape[-2:]
    read_idx = torch.where(hist > 0, ids, -1)
    local = [_state_select(bank, read_idx, hist.remainder(R)) for bank in rings]
    lids = torch.where(ids >= 0, torch.arange(B, device=ids.device), -1)
    if layout is not None:
        out = causal_gdn_step(q, k, v, g, b, local, lids, hist, layout)
        pos = (hist + layout.source_cu.diff()).remainder(R)
        for bank, x in zip(rings, local):
            _state_scatter(bank, ids, pos, x)
        return out
    S = q.numel() // (B * H * D)
    if not 1 <= S <= R <= 64:
        raise ValueError("Proposal width exceeds bounded state ring")
    L = triton.cdiv(63 + S, 64) * 64
    cu = torch.arange(B + 1, device=ids.device, dtype=torch.int32) * S
    pcu = torch.arange(B + 1, device=ids.device, dtype=torch.int32) * L
    q, k, v, g, b = [t.contiguous() for t in (q, k, v, g, b)]
    pq, pk, pv = [q.new_empty(B, L, H, D) for _ in range(3)]
    pg = g.new_empty(B, L, H)
    pb = b.new_empty(B, L, H)
    e0, cq0, cg0, cb0 = local
    _pack_scalar[(L // 16, H, B)](
        q,
        k,
        v,
        g,
        b,
        cq0,
        cg0,
        cb0,
        lids,
        hist,
        cu,
        pcu,
        pq,
        pk,
        pv,
        pg,
        pb,
        H,
        D,
        cq0.stride(0),
        cg0.stride(0),
        cb0.stride(0),
    )
    pool = e.new_empty(2 * B + 1, H, D, D)
    cp = e.new_empty(B + 1, H, D, D)
    width = H * D * D
    ent = pool[1 : 1 + B]
    _entry_gather[(B, triton.cdiv(width, 512))](e0, ent, lids, hist // 64, width, 512, e0.stride(0))
    inp = torch.arange(1, B + 1, device=ids.device, dtype=torch.int32)
    y = indexed_chunk_gated_delta_rule(
        pq,
        pk,
        pv,
        pg,
        pb,
        pool,
        inp,
        inp + B,
        state_v_first=True,
        checkpoint_ids=inp,
        checkpoint_offsets=torch.full_like(inp, 64),
        checkpoint_pool=cp,
    )
    _gdn_verify_entry[(B * S, triton.cdiv(width, 512))](ent, cp, e, ids, hist, width, S, R, e.stride(0), e.stride(1))
    _gdn_verify_tail[(64, H, B * S)](
        pq,
        pk,
        pv,
        pg,
        pb,
        cq,
        cg,
        cb,
        ids,
        hist,
        H,
        D,
        S,
        R,
        L,
        cq.stride(0),
        cq.stride(1),
        cg.stride(0),
        cg.stride(1),
        cb.stride(0),
        cb.stride(1),
    )
    out = torch.empty_like(v)
    _unpack[(triton.cdiv(S, 16), H, B)](y, out, cu, pcu, hist, H, D, 16, D)
    return out
