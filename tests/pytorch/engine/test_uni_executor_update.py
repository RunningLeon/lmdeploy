# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor


def test_update_params_forwards_empty_finalize():
    agent = Mock()
    executor = SimpleNamespace(model_agent=agent)
    request = SimpleNamespace(serialized_named_tensors="empty", finished=True)
    result = UniExecutor.update_params(executor, request)
    agent.update_params.assert_called_once_with(request)
    assert result is agent.update_params.return_value
