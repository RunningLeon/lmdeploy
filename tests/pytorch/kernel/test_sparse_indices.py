# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_canonical_sparse_indices_multiset_and_rows():
    from lmdeploy.pytorch.kernels.cuda.sparse_indices import canonical_sparse_indices
    torch.manual_seed(511)
    x = torch.randint(-100, 8192, (129, 1, 2051), device='cuda', dtype=torch.int32)
    # Include duplicate IDs, all-invalid and sparse tail rows; do not deduplicate.
    x[0] = -1
    x[1] = -1
    x[1, 0, -3:] = torch.tensor([7, 2, 7], device='cuda')
    y = canonical_sparse_indices(x)
    ref = torch.where(x < 0, 2147483647, x).sort(-1).values
    ref = torch.where(ref == 2147483647, -1, ref)
    ref = torch.nn.functional.pad(ref, (0, 509), value=-1)
    assert torch.equal(y, ref)
    assert torch.equal(y[:, 0], canonical_sparse_indices(x[:, 0]))
    assert torch.equal(y[:1], canonical_sparse_indices(x[:1]))
    assert torch.equal(y[:17], canonical_sparse_indices(x[:17]))
    assert torch.equal(y.flip(0), canonical_sparse_indices(x.flip(0)))
    assert torch.equal(y, torch.compile(canonical_sparse_indices, fullgraph=True)(x))
