# Copyright (c) OpenMMLab. All rights reserved.
"""Batched causal64 verification preserves every accepted-history checkpoint."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def equal(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.numel() > 0
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize('spec,heads,invalid', [(1, 4, False), (3, 4, False), (7, 4, False),
                                               (1, 4, True), (3, 4, True), (7, 4, True), (3, 64, False)])
def test_verify_strided_rings_reorder_padding_and_all_accept_prefixes(spec, heads, invalid):
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import _state_select
    from lmdeploy.pytorch.kernels.cuda.kda_state import (
        causal_kda_step, causal_kda_verify, prepare_causal_kda_layout,
    )
    torch.manual_seed(1033)
    batch, dim, steps = 2, 128, spec + 1
    history = torch.tensor([63, 128], device='cuda')
    ids = torch.tensor([1, -1 if invalid else 0], device='cuda')
    shapes = [(heads, dim, dim), (64, 3, heads, dim), (64, heads, dim), (64, heads)]
    dtypes = [torch.float32, torch.bfloat16, torch.float32, torch.float32]
    # Layer-interleaved backing has non-contiguous state-ID rows.
    banks = [torch.zeros(batch, 2, steps, *shape, device='cuda', dtype=dtype)[:, 0]
             for shape, dtype in zip(shapes, dtypes)]
    for bank in banks:
        bank.normal_(std=.1)
    banks[2].neg_().abs_().neg_()  # valid log gates
    banks[3].sigmoid_()
    selected = [_state_select(bank, ids, history.remainder(steps)) for bank in banks]
    local_ids = torch.tensor([0, -1 if invalid else 1], device='cuda')
    cu = torch.arange(batch + 1, device='cuda', dtype=torch.int32)
    layout = prepare_causal_kda_layout(cu, history, True, 1)
    proposal = [torch.randn(batch, steps, heads, dim, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    proposal += [-5 * torch.rand(batch, steps, heads, dim, device='cuda'),
                 torch.rand(batch, steps, heads, device='cuda')]
    actual = causal_kda_verify(*proposal, selected, banks, ids, history)
    reference = [state.clone() for state in selected]
    expected = []
    for j in range(steps):
        output = causal_kda_step(*(x[:, j:j + 1].contiguous().reshape(1, batch, *x.shape[2:])
                                   for x in proposal), *reference, local_ids, history + j, layout)
        expected.append(output.reshape(batch, 1, heads, dim))
        for req in range(batch):
            if invalid and req == 1:
                continue
            physical = 1 - req
            end = int(history[req]) + j + 1
            for field, (bank, ref) in enumerate(zip(banks, reference)):
                got = bank[physical, end % steps]
                want = ref[req]
                if field:
                    got, want = got[:end % 64], want[:end % 64]
                    if not got.numel():
                        continue
                equal(got, want)
    equal(actual, torch.cat(expected, dim=1))
