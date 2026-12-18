# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('return_logits', [False, True])
@pytest.mark.parametrize('retain_prefill', [False, True])
def test_prefill_retention_follows_request_lifetime(monkeypatch, return_logits, retain_prefill):
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    merged = []
    agent = agent_module.BaseModelAgent.__new__(agent_module.BaseModelAgent)
    agent.rank = 0
    agent.ssm_state_cursor = None
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.kv_connector = None
    agent.cache_engine = None
    agent.memdecode_agent = None
    agent.need_output = False
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: False)
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid)
    agent.step_inputs = SimpleNamespace(merge_prefill=lambda *args: merged.append(args))
    agent.agent_strategy = SimpleNamespace(
        slice_outputs=lambda value, length: value,
        slice_extra_inputs=lambda extra, inputs, output: extra,
    )
    agent._prepare_inputs_prefill = lambda value, delta: value
    agent._is_prefill_input_logprobs = lambda inputs: False
    async def forward(inputs, return_logits, cache_inputs):
        return {'logits': torch.zeros(1, 1, 4)}
    async def postprocess(inputs, *args):
        return inputs, torch.zeros(1, dtype=torch.long), None, None
    agent._async_model_forward = forward
    agent._step_postprocess_without_output = postprocess
    agent._push_output = lambda output: pytest.fail('unexpected output')
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(
        current_context=lambda: SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))))
    inputs = SimpleNamespace(is_dummy=False, is_decoding=False, input_ids=torch.tensor([[1]]),
                             seq_length=torch.tensor([1]), is_chunk=False, is_first_chunk=True,
                             is_last_chunk=True, dp_meta=None, ssm_state_meta=None)
    asyncio.run(agent._async_step(inputs=inputs, return_logits=return_logits, retain_prefill=retain_prefill,
                                  sampling_inputs=SimpleNamespace(get_delta=lambda: None)))
    assert len(merged) == int(retain_prefill)


@pytest.mark.parametrize('return_logits', [False, True])
def test_sampling_does_not_mutate_returned_scoring_logits(return_logits):
    from contextlib import nullcontext
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.ssm_state_cursor = None
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.dist_ctx = None
    async def sample(values, inputs, extra, sampling):
        values.div_(.8)
        token = values.argmax(-1)
        return token, None, token, extra
    async def spec(inputs, extra, sampling):
        return extra
    agent.async_sampling_logits = sample
    agent._broadcast_next_token = lambda *args, **kwargs: nullcontext()
    agent.spec_agent = SimpleNamespace(async_model_forward=spec, is_enabled=lambda: False,
                                       post_broadcast=lambda *args: nullcontext())
    agent.agent_strategy = SimpleNamespace(make_extra_outputs=lambda extra: None)
    logits = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    original = logits.clone()
    stopping = SimpleNamespace(step=lambda *args, **kwargs: (torch.ones(1, dtype=torch.bool),
                                                            torch.zeros(1, dtype=torch.long), None))
    result = asyncio.run(agent._step_postprocess_with_output(
        logits[-1:], logits, SimpleNamespace(is_dummy=False, is_decoding=False),
        SimpleNamespace(stop_words=None), stopping, None, False, return_logits=return_logits))
    if return_logits:
        assert torch.equal(logits, original)
        assert torch.equal(result[-1].logits, original)
    else:
        assert not torch.equal(logits, original)
        assert result[-1].logits is None
