"""Qwen TP1 GDN decode: apply the packed training convolution to a fixed K-1 input history."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_commit(X, CACHE, IDS, HISTORY, OUT, C: tl.constexpr, S: tl.constexpr, L: tl.constexpr,
                 RING: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr,
                 XS: tl.constexpr, XC: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(IDS + b)
    mask = (slot >= 0) & (c < C)
    cache = CACHE + slot * CS0 + c * CS1
    out = OUT + b * (3 + S) * C + c
    h = tl.load(HISTORY + b) if RING else 0
    for j in tl.static_range(3):
        idx = (h + L - 3 + j) % L if RING else 1 + j
        data = tl.load(cache + idx * CS2, mask, other=0)
        tl.store(out + j * C, data, c < C)
    # For AR these are per-channel loads/stores within the same lane.
    if not RING:
        for j in tl.static_range(3):
            old = tl.load(cache + (j + 1) * CS2, mask, other=0)
            tl.store(cache + j * CS2, old, mask)
    for j in tl.static_range(S):
        val = tl.load(X + (b * S + j) * XS + c * XC, mask, other=0)
        tl.store(out + (3 + j) * C, val, c < C)
        idx = (h + j) % L if RING else 3
        tl.store(cache + idx * CS2, val, mask)


def packed_decode_conv(x, weight, bias, state, meta):
    """No full-history replay, changes no weights. Padded negative slots never access cache."""
    from causal_conv1d import causal_conv1d_fn

    ids = meta.conv_state_indices
    bs, c = ids.numel(), x.size(-1)
    s = x.size(1) // bs
    ring = meta.cache_seqlens is not None
    if (x.shape != (1, bs * s, c) or weight.shape != (c, 1, 4) or x.dtype != torch.bfloat16
            or s not in (1, 4) or (not ring and s != 1) or state.shape[1:] != (c, 7 if ring else 4)):
        raise ValueError('Packed Qwen convolution requires BF16 width 4 AR or MTP3 state.')
    buf = x.new_empty((bs, 3 + s, c))
    _pack_commit[(bs, triton.cdiv(c, 128))](x, state, ids, meta.cache_seqlens if ring else ids, buf, c, s,
                                             state.size(-1), ring, *state.stride(), *x.stride()[1:], 128)
    # Channel-last (+ seq_idx) dispatch matches the XTuner packed training op, including signed zeros.
    # Rows are separate sequences along the batch dimension, not concatenated histories.
    seq_idx = torch.zeros((bs, 3 + s), device=x.device, dtype=torch.int32)
    y = causal_conv1d_fn(buf.transpose(1, 2), weight[:, 0], bias, seq_idx=seq_idx, activation='silu')
    return y.transpose(1, 2)[:, 3:].reshape(1, bs * s, c)
