# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight, process_weights_after_loading


def make_layer(device):
    layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.make_params(1, torch.device(device))
    layer.A_log_exp = None
    return layer


def refit(layer, value):
    load_weight(layer.A_log, torch.full_like(layer.A_log, value))
    process_weights_after_loading(layer)


@torch.inference_mode()
def test_gdn_refit_refreshes_only_materialized_decay():
    layer = make_layer('cpu')
    refit(layer, 0.)
    assert layer.A_log_exp is None
    bound = layer.get_A_log_exp()
    assert bound.item() == -1.
    refit(layer, 1.)
    assert layer.get_A_log_exp().data_ptr() == bound.data_ptr()
    torch.testing.assert_close(bound, -layer.A_log.float().exp(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graph replay')
@torch.inference_mode()
def test_replayed_gdn_decode_matches_cold_refit():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule

    hot, cold = make_layer('cuda'), make_layer('cuda')
    refit(hot, 0.)
    refit(cold, 1.)
    q = torch.ones(1, 1, 1, 128, dtype=torch.bfloat16, device='cuda')
    k = torch.zeros_like(q)
    logits = torch.zeros_like(q[..., 0]).contiguous()
    bias = torch.zeros_like(hot.dt_bias)
    state = torch.ones(1, 1, 128, 128, device='cuda', dtype=q.dtype)

    def decode(layer):
        q_in, k_in, beta, gate = gated_delta_preprocess(q, k, logits, logits, bias, layer.get_A_log_exp(), 1,
                                                        apply_qk_l2norm=False)
        out, _ = fused_recurrent_gated_delta_rule(q_in, k_in, k, gate, beta, initial_state=state.clone(),
                                                  output_final_state=True)
        return out

    old = decode(hot)
    expected = decode(cold)
    assert not torch.equal(old, expected)
    ptr = hot.get_A_log_exp().data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = decode(hot)
    graph.replay()
    torch.testing.assert_close(out, old, rtol=0, atol=0)
    refit(hot, 1.)
    assert hot.get_A_log_exp().data_ptr() == ptr
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
