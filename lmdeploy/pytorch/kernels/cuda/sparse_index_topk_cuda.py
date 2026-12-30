# Copyright (c) OpenMMLab. All rights reserved.
"""Fast deterministic CUDA radix top-k for sparse-index MLA/NSA indexers.

Uses a 3-pass (11+11+10 bit) vectorized float4 radix threshold search, a single zero-sync atomic emit pass (with exact
ordered BlockScan fallback when cutoff ties exceed the remaining rank), and CUB BlockRadixSort to emit selected indices
in ascending logical-index order. Matches the TileLang deterministic reference bit-for-bit while running at or faster
than non-deterministic top-k.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import torch

_LOCK = threading.Lock()
_EXT = None
_LOAD_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor sparse_index_topk_det_v3(
    torch::Tensor scores,
    torch::Tensor kv_seqlens,
    int64_t top_k,
    int64_t fill);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace {

__device__ __forceinline__ uint32_t ordered_fp32_key(float score) {
    if (score == 0.0f) score = 0.0f;
    uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

template <int TOP_K, int THREADS>
__global__ void sparse_index_topk_det_v3_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ seqlens,
    int32_t* __restrict__ out,
    int64_t score_stride,
    int32_t score_width,
    int32_t fill
) {
    constexpr int ITEMS_PER_THREAD = TOP_K / THREADS;
    static_assert(TOP_K % THREADS == 0, "TOP_K must be divisible by THREADS");
    constexpr int BINS_11 = 2048;
    constexpr int BINS_10 = 1024;
    constexpr int IPT_11 = BINS_11 / THREADS;
    constexpr int IPT_10 = BINS_10 / THREADS;
    using BlockRadixSort = cub::BlockRadixSort<int32_t, THREADS, ITEMS_PER_THREAD>;
    using BlockScan = cub::BlockScan<int32_t, THREADS>;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int seqlen = min(seqlens[row], score_width);
    int32_t* out_row = out + (int64_t)row * TOP_K;

    if (seqlen <= TOP_K) {
        #pragma unroll
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            int idx = tid + i * THREADS;
            out_row[idx] = (idx < seqlen) ? idx : fill;
        }
        return;
    }

    const float* row_scores = scores + (int64_t)row * score_stride;

    __shared__ int32_t smem_out[TOP_K];
    __shared__ int32_t smem_state[4];

    __shared__ union {
        struct {
            int32_t hist[BINS_11];
            typename BlockScan::TempStorage scan_storage;
        } radix;
        typename BlockRadixSort::TempStorage sort_storage;
    } temp;

    uint32_t prefix_key = 0u;
    uint32_t prefix_mask = 0u;
    int32_t rank = TOP_K;

    constexpr int SHIFTS[3] = {21, 10, 0};
    constexpr uint32_t MASKS[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr int NBINS[3] = {BINS_11, BINS_11, BINS_10};

    const bool aligned4 = (((uintptr_t)row_scores) & 15) == 0;
    const int vec_end = aligned4 ? (seqlen & ~3) : 0;

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = SHIFTS[pass];
        const uint32_t bmask = MASKS[pass];
        const int nbins = NBINS[pass];

        for (int b = tid; b < nbins; b += THREADS) {
            temp.radix.hist[b] = 0;
        }
        __syncthreads();

        if (pass == 0) {
            if (aligned4) {
                const float4* row_f4 = reinterpret_cast<const float4*>(row_scores);
                const int nvec = vec_end >> 2;
                for (int v = tid; v < nvec; v += THREADS) {
                    float4 val = __ldg(row_f4 + v);
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(val.x) >> 21], 1);
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(val.y) >> 21], 1);
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(val.z) >> 21], 1);
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(val.w) >> 21], 1);
                }
                for (int p = vec_end + tid; p < seqlen; p += THREADS) {
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(__ldg(row_scores + p)) >> 21], 1);
                }
            } else {
                for (int p = tid; p < seqlen; p += THREADS) {
                    atomicAdd(&temp.radix.hist[ordered_fp32_key(__ldg(row_scores + p)) >> 21], 1);
                }
            }
        } else {
            if (aligned4) {
                const float4* row_f4 = reinterpret_cast<const float4*>(row_scores);
                const int nvec = vec_end >> 2;
                for (int v = tid; v < nvec; v += THREADS) {
                    float4 val = __ldg(row_f4 + v);
                    uint32_t k0 = ordered_fp32_key(val.x);
                    uint32_t k1 = ordered_fp32_key(val.y);
                    uint32_t k2 = ordered_fp32_key(val.z);
                    uint32_t k3 = ordered_fp32_key(val.w);
                    if ((k0 & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k0 >> shift) & bmask], 1);
                    if ((k1 & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k1 >> shift) & bmask], 1);
                    if ((k2 & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k2 >> shift) & bmask], 1);
                    if ((k3 & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k3 >> shift) & bmask], 1);
                }
                for (int p = vec_end + tid; p < seqlen; p += THREADS) {
                    uint32_t k = ordered_fp32_key(__ldg(row_scores + p));
                    if ((k & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k >> shift) & bmask], 1);
                }
            } else {
                for (int p = tid; p < seqlen; p += THREADS) {
                    uint32_t k = ordered_fp32_key(__ldg(row_scores + p));
                    if ((k & prefix_mask) == prefix_key) atomicAdd(&temp.radix.hist[(k >> shift) & bmask], 1);
                }
            }
        }
        __syncthreads();

        if (pass < 2) {
            int32_t vals[IPT_11];
            int32_t orig[IPT_11];
            #pragma unroll
            for (int j = 0; j < IPT_11; ++j) {
                orig[j] = temp.radix.hist[tid * IPT_11 + j];
                vals[j] = orig[j];
            }
            int32_t total = 0;
            BlockScan(temp.radix.scan_storage).InclusiveSum(vals, vals, total);
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < IPT_11; ++j) {
                int bin = tid * IPT_11 + j;
                int32_t cur = vals[j];
                int32_t prev = cur - orig[j];
                int32_t above = total - cur;
                int32_t at_or_above = total - prev;
                if (above < rank && at_or_above >= rank) {
                    smem_state[0] = bin;
                    smem_state[1] = above;
                }
            }
        } else {
            int32_t vals[IPT_10];
            int32_t orig[IPT_10];
            #pragma unroll
            for (int j = 0; j < IPT_10; ++j) {
                orig[j] = temp.radix.hist[tid * IPT_10 + j];
                vals[j] = orig[j];
            }
            int32_t total = 0;
            BlockScan(temp.radix.scan_storage).InclusiveSum(vals, vals, total);
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < IPT_10; ++j) {
                int bin = tid * IPT_10 + j;
                int32_t cur = vals[j];
                int32_t prev = cur - orig[j];
                int32_t above = total - cur;
                int32_t at_or_above = total - prev;
                if (above < rank && at_or_above >= rank) {
                    smem_state[0] = bin;
                    smem_state[1] = above;
                }
            }
        }
        __syncthreads();

        uint32_t sel_bin = (uint32_t)smem_state[0];
        prefix_key |= (sel_bin << shift);
        prefix_mask |= (bmask << shift);
        rank -= smem_state[1];
    }

    const uint32_t threshold_key = prefix_key;

    if (tid == 0) {
        smem_state[2] = 0;
        smem_state[3] = 0;
    }
    __syncthreads();

    if (aligned4) {
        const float4* row_f4 = reinterpret_cast<const float4*>(row_scores);
        const int nvec = vec_end >> 2;
        for (int v = tid; v < nvec; v += THREADS) {
            float4 val = __ldg(row_f4 + v);
            int base = v << 2;
            uint32_t ks[4] = {
                ordered_fp32_key(val.x), ordered_fp32_key(val.y),
                ordered_fp32_key(val.z), ordered_fp32_key(val.w)
            };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ks[c] > threshold_key) {
                    int idx = atomicAdd(&smem_state[2], 1);
                    if (idx < TOP_K) smem_out[idx] = base + c;
                } else if (ks[c] == threshold_key) {
                    int eq_i = atomicAdd(&smem_state[3], 1);
                    if (eq_i < rank) {
                        smem_out[TOP_K - 1 - eq_i] = base + c;
                    }
                }
            }
        }
        for (int p = vec_end + tid; p < seqlen; p += THREADS) {
            uint32_t k = ordered_fp32_key(__ldg(row_scores + p));
            if (k > threshold_key) {
                int idx = atomicAdd(&smem_state[2], 1);
                if (idx < TOP_K) smem_out[idx] = p;
            } else if (k == threshold_key) {
                int eq_i = atomicAdd(&smem_state[3], 1);
                if (eq_i < rank) {
                    smem_out[TOP_K - 1 - eq_i] = p;
                }
            }
        }
    } else {
        for (int p = tid; p < seqlen; p += THREADS) {
            uint32_t k = ordered_fp32_key(__ldg(row_scores + p));
            if (k > threshold_key) {
                int idx = atomicAdd(&smem_state[2], 1);
                if (idx < TOP_K) smem_out[idx] = p;
            } else if (k == threshold_key) {
                int eq_i = atomicAdd(&smem_state[3], 1);
                if (eq_i < rank) {
                    smem_out[TOP_K - 1 - eq_i] = p;
                }
            }
        }
    }
    __syncthreads();

    const int32_t gt_cnt = smem_state[2];
    const int32_t eq_cnt = smem_state[3];
    if (eq_cnt > rank) {
        int32_t eq_seen = 0;
        const int ntiles = (seqlen + THREADS - 1) / THREADS;
        for (int t = 0; t < ntiles && eq_seen < rank; ++t) {
            int p = t * THREADS + tid;
            int32_t is_eq = (p < seqlen && ordered_fp32_key(__ldg(row_scores + p)) == threshold_key) ? 1 : 0;
            int32_t eq_excl = 0, eq_tot = 0;
            BlockScan(temp.radix.scan_storage).ExclusiveSum(is_eq, eq_excl, eq_tot);
            __syncthreads();
            if (is_eq && (eq_seen + eq_excl) < rank) {
                smem_out[gt_cnt + eq_seen + eq_excl] = p;
            }
            eq_seen += eq_tot;
        }
        __syncthreads();
    }

    int32_t thread_keys[ITEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        thread_keys[i] = smem_out[tid * ITEMS_PER_THREAD + i];
    }
    __syncthreads();

    int end_bit = 32 - __clz((uint32_t)seqlen);
    if (end_bit < 1) end_bit = 1;
    if (end_bit > 31) end_bit = 31;
    BlockRadixSort(temp.sort_storage).Sort(thread_keys, 0, end_bit);

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        out_row[tid * ITEMS_PER_THREAD + i] = thread_keys[i];
    }
}

}  // namespace

torch::Tensor sparse_index_topk_det_v3(
    torch::Tensor scores,
    torch::Tensor kv_seqlens,
    int64_t top_k,
    int64_t fill
) {
    const c10::cuda::CUDAGuard device_guard(scores.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int num_tokens = static_cast<int>(scores.size(0));
    const int score_width = static_cast<int>(scores.size(1));
    const int64_t score_stride = scores.stride(0);
    auto out = torch::empty({num_tokens, top_k}, scores.options().dtype(torch::kInt32));
    if (num_tokens == 0) return out;
    if (top_k == 2048) {
        if (num_tokens <= 256) {
            sparse_index_topk_det_v3_kernel<2048, 1024><<<num_tokens, 1024, 0, stream>>>(
                scores.data_ptr<float>(),
                kv_seqlens.data_ptr<int32_t>(),
                out.data_ptr<int32_t>(),
                score_stride,
                score_width,
                static_cast<int32_t>(fill));
        } else {
            sparse_index_topk_det_v3_kernel<2048, 512><<<num_tokens, 512, 0, stream>>>(
                scores.data_ptr<float>(),
                kv_seqlens.data_ptr<int32_t>(),
                out.data_ptr<int32_t>(),
                score_stride,
                score_width,
                static_cast<int32_t>(fill));
        }
    } else if (top_k == 512) {
        sparse_index_topk_det_v3_kernel<512, 512><<<num_tokens, 512, 0, stream>>>(
            scores.data_ptr<float>(),
            kv_seqlens.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(),
            score_stride,
            score_width,
            static_cast<int32_t>(fill));
    } else {
        TORCH_CHECK(false, "Unsupported top_k for sparse_index_topk_det_v3: ", top_k);
    }
    return out;
}
"""


def _get_ext():
    global _EXT, _LOAD_FAILED
    if _EXT is not None:
        return _EXT
    if _LOAD_FAILED:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        if _EXT is not None:
            return _EXT
        if _LOAD_FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load_inline
            src_hash = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode()).hexdigest()[:12]
            mod_name = f'lmdeploy_sparse_index_topk_det_{src_hash}'
            cache_root = os.environ.get('TORCH_EXTENSIONS_DIR') or str(
                Path.home() / '.cache' / 'torch_extensions' / 'lmdeploy_sparse_topk')
            build_dir = str(Path(cache_root) / mod_name)
            os.makedirs(build_dir, exist_ok=True)
            _EXT = load_inline(
                name=mod_name,
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=['sparse_index_topk_det_v3'],
                extra_cuda_cflags=['-O3', '--use_fast_math'],
                build_directory=build_dir,
                verbose=False,
            )
            return _EXT
        except Exception:
            _LOAD_FAILED = True
            return None


def try_sparse_index_topk_det_cuda(
    scores: torch.Tensor,
    kv_seqlens: torch.Tensor,
    k: int,
    fill: int = -1,
) -> torch.Tensor | None:
    """Run the fast deterministic CUDA radix top-k if available."""
    if k not in (512, 2048):
        return None
    ext = _get_ext()
    if ext is None:
        return None
    return ext.sparse_index_topk_det_v3(scores, kv_seqlens, k, fill)
