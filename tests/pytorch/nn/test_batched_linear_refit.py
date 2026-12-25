# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.nn.linear.default import BaseLinear, BatchedLinear


@pytest.mark.skipif(not torch.cuda.is_available(), reason='BF16 CUDA batched projection')
@torch.inference_mode()
def test_batched_linear_refit_preserves_captured_weight():
    projections = [BaseLinear(8, 4, bias=False, dtype=torch.bfloat16, device='cuda') for _ in range(2)]
    layer = BatchedLinear(projections)
    for proj in projections:
        proj.weight.zero_()
    layer.process_weights_after_loading()
    captured = layer._weight
    assert captured is not None
    for i, proj in enumerate(projections, 1):
        proj.weight.fill_(i)
    layer.process_weights_after_loading()
    assert captured.data_ptr() == layer._weight.data_ptr()
    for i, proj in enumerate(projections):
        torch.testing.assert_close(captured[i], proj.weight)
    projections[0].all_reduce = True
    layer.process_weights_after_loading()
    assert layer._weight is None
