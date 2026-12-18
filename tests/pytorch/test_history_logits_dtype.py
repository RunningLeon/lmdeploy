import pytest
import torch

from lmdeploy.pytorch.messages import HistoryLogits


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_chunked_logits_preserve_original_shape_and_bytes(dtype):
    value = torch.randn(137, 37, dtype=dtype)
    value[0, 0] = -0.0
    value[0, 1] = float('nan')
    history = HistoryLogits()
    history.set_torch_dtype(dtype)
    for chunk in value.split(17):
        history.append(chunk.view(torch.int16).numpy())
    for actual in (history.get_logits(), history.clone().get_logits()):
        assert actual.shape == value.shape
        assert actual.dtype == value.dtype
        assert torch.equal(actual.view(torch.uint8), value.view(torch.uint8))
    history.resize(65)
    assert torch.equal(history.get_logits().view(torch.uint8), value[:65].view(torch.uint8))
