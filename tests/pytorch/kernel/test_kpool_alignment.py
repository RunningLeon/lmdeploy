# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_index_norm_row_invariance_and_independent_reference():
    from lmdeploy.pytorch.kernels.cuda.kpool_alignment import index_key_norm
    torch.manual_seed(712)
    x = torch.randn(2057, 128, device='cuda', dtype=torch.bfloat16)
    weight, bias = torch.randn(2, 128, device='cuda')
    y = index_key_norm(x, weight, bias, 1e-6)
    ref = torch.nn.functional.layer_norm(x.double(), (128,), weight.double(), bias.double(), 1e-6)
    assert (y.double() - ref).norm() / ref.norm() < .003
    for n in (1, 17, 129, 2051, 2052):
        assert torch.equal(y[:n], index_key_norm(x[:n], weight, bias, 1e-6))
    order = torch.randperm(x.size(0), device='cuda')
    assert torch.equal(y[order], index_key_norm(x[order], weight, bias, 1e-6))


def test_canonical_indexer_packed_reorder_and_selection_boundary():
    from types import SimpleNamespace
    from xtuner.v1.data_proto import SequenceContext
    from xtuner.v1.ops.sparse_mla.canonical_kpool import canonical_kpool_indices
    torch.manual_seed(519)
    def linear(a, b):
        return torch.nn.Linear(a, b, bias=False, dtype=torch.bfloat16, device='cuda').requires_grad_(False)
    indexer = SimpleNamespace(wq_b=linear(64,4096), wk=linear(256,128), weights_proj=linear(256,32),
        k_norm=torch.nn.LayerNorm(128, eps=1e-6, device='cuda').requires_grad_(False),
        index_n_heads=32, index_head_dim=128, index_kpool=4, index_topk=2048,
        topk_query_chunk_size=1024, always_select_tail=True, alignment=512)
    gate = torch.randn(128,256,device='cuda',dtype=torch.bfloat16)*.05
    ape = torch.randn(4,128,device='cuda')
    hs = [torch.randn(1,n,256,device='cuda',dtype=torch.bfloat16) for n in (2057,2053,7)]
    qs = [torch.randn(1,n,64,device='cuda',dtype=torch.bfloat16) for n in (2057,2053,7)]
    def run(parts, queries):
        ids = tuple(torch.zeros(1,p.size(1), device='cuda', dtype=torch.long) for p in parts)
        seq = SequenceContext.from_input_ids(ids, device='cuda')
        return canonical_kpool_indices(indexer, torch.cat(parts,1), torch.cat(queries,1), seq, gate, ape).squeeze(1)
    individual = [run([h],[q]) for h,q in zip(hs,qs)]
    for order in ((0,1,2),(2,1,0)):
        packed = run([hs[i] for i in order], [qs[i] for i in order])
        start = 0
        for i in order:
            actual = packed[start:start+hs[i].size(1)]
            actual = torch.where(actual >= 0, actual - start, -1)
            assert torch.equal(actual, individual[i])
            start += hs[i].size(1)
    for n in (1,17,2051,2052,2056):
        assert torch.equal(run([hs[0][:,:n]],[qs[0][:,:n]]), individual[0][:n])


def test_common_index_scorer_fragmented_pages_ragged_decode_capacity():
    from lmdeploy.pytorch.backends.cuda.kpool import (
        kpool_score_contiguous_cuda, kpool_select_groups_cuda, kpool_select_prefill_cuda)
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views
    torch.manual_seed(882)
    lengths = torch.tensor([513, 777, 1024, 0], device='cuda', dtype=torch.int32)
    kv_lengths = lengths * 4 + 1
    blocks = torch.randperm(4 * 65, device='cuda', dtype=torch.int64).reshape(4, 65).int()
    cache = torch.zeros(4 * 65, 16, 1, 132, dtype=torch.uint8, device='cuda')
    keys, scales = kpool_packed_cache_views(cache, 128)
    keys.copy_(torch.randn(keys.shape, device='cuda').to(torch.float8_e4m3fn))
    scales.copy_(torch.exp2(torch.randint(-6, 3, scales.shape, device='cuda').float()))
    q = torch.randn(4, 32, 128, device='cuda').to(torch.float8_e4m3fn)
    w = torch.randn(4, 32, device='cuda')
    expected = []
    for i, n in enumerate((513, 777, 1024, 0)):
        k = keys.view(torch.uint8)[blocks[i].long()].view(torch.float8_e4m3fn).flatten(0, 1)[:n].contiguous()
        s = scales[blocks[i].long()].flatten()[:n].contiguous()
        logits = kpool_score_contiguous_cuda(q[i:i+1], w[i:i+1], k, s, lengths[i:i+1])
        expected.append(kpool_select_groups_cuda(logits, lengths[i:i+1], group_topk=512))
    expected = torch.cat(expected).sort(-1).values
    for order in (torch.arange(4,device='cuda'), torch.tensor([3,1,0,2],device='cuda')):
        for capacity in (9260, 4 * 4100):
            actual = kpool_select_prefill_cuda(q[order], w[order], cache,
                torch.ones(4,device='cuda',dtype=torch.int32), kv_lengths[order], blocks[order],
                capacity, 4, 2048, return_groups=True)
            assert torch.equal(actual.sort(-1).values, expected[order])


@pytest.mark.parametrize('lengths', [(1,), (0, 17, 129, 0), (65, 0, 128, 7), (0, 0, 0, 0)])
def test_prefill_metadata_ragged_runtime_rows(lengths):
    from lmdeploy.pytorch.kernels.cuda.kpool import kpool_prefill_metadata
    q = torch.tensor(lengths, device='cuda', dtype=torch.int32)
    history = torch.arange(len(lengths), device='cuda', dtype=torch.int32) * 64
    kv = q + history
    counts, starts, seq, groups, qstarts, qends = kpool_prefill_metadata(q, kv, sum(lengths), 4)
    expected_counts = kv // 4
    expected_starts = expected_counts.cumsum(0) - expected_counts
    expected_seq = torch.cat([torch.arange(1, n + 1, device='cuda') + h * 64
                              for h, n in enumerate(lengths)])
    expected_qstarts = torch.repeat_interleave(expected_starts, q.long())
    assert torch.equal(counts, expected_counts)
    assert torch.equal(starts, expected_starts)
    assert torch.equal(seq, expected_seq)
    assert torch.equal(groups, expected_seq // 4)
    assert torch.equal(qstarts, expected_qstarts)
    assert torch.equal(qends, expected_qstarts + expected_seq // 4)


@pytest.mark.parametrize('pages,batch', [(1, 1), (2, 3), (3, 4), (7, 3)])
def test_draft_tail_runtime_pages_and_strides(pages, batch):
    from lmdeploy.pytorch.kernels.cuda.kpool import gather_kpool_token_tail, write_kpool_token_cache
    torch.manual_seed(82)
    page_size, width, pool = 64, 128, 4
    table = torch.randperm(batch * pages, device='cuda').reshape(batch, pages)
    # Use a non-contiguous block table with a genuinely different row stride.
    backing = torch.empty(batch, pages * 2, device='cuda', dtype=torch.int64)
    backing[:, ::2] = table
    table = backing[:, ::2]
    cache = torch.randn(batch * pages, page_size, 2, width, device='cuda', dtype=torch.bfloat16)
    original = cache.clone()
    q = torch.arange(1, batch + 1, device='cuda', dtype=torch.int32)
    if batch > 1:
        q[1] = 0
    history = torch.full_like(q, (pages - 1) * 64 + 3)
    kv = history + q
    starts = q.cumsum(0) - q
    keys = torch.randn(int(q.sum()), width, device='cuda', dtype=cache.dtype)
    scores = torch.randn_like(keys)
    tail_keys, tail_scores, state_ids = gather_kpool_token_tail(cache, table, q, kv, pool)
    assert torch.equal(state_ids, torch.arange(batch, device='cuda'))
    for request in range(batch):
        h = int(history[request])
        for slot in range(pool):
            pos = h - h % pool + slot
            expected = (original[table[request, pos // page_size], pos % page_size]
                        if slot < h % pool else torch.zeros(2, width, device='cuda', dtype=cache.dtype))
            assert torch.equal(tail_keys[request, slot], expected[0])
            assert torch.equal(tail_scores[request, slot], expected[1])
    write_kpool_token_cache(cache, keys, scores, table, q, kv, starts)
    expected_cache = original.clone()
    for request in range(batch):
        for i in range(int(q[request])):
            pos = int(history[request]) + i
            row = int(starts[request]) + i
            expected_cache[table[request, pos // page_size], pos % page_size, 0] = keys[row]
            expected_cache[table[request, pos // page_size], pos % page_size, 1] = scores[row]
    assert torch.equal(cache, expected_cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_kpool_token_cache(cache, keys, scores, table, q, kv, starts)
    keys.add_(1)
    graph.replay()
    for request in range(batch):
        for i in range(int(q[request])):
            pos = int(history[request]) + i
            row = int(starts[request]) + i
            assert torch.equal(cache[table[request, pos // page_size], pos % page_size, 0], keys[row])
