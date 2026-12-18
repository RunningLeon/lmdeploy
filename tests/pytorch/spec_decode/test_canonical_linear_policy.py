# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import nn

from lmdeploy.pytorch.backends.default.canonical_linear import CanonicalLinearImpl, enable_canonical_linears
from lmdeploy.pytorch.backends.cuda.blockedf8_modules import CanonicalLinearBlockedF8Impl
from lmdeploy.pytorch.nn.linear.default import BaseLinear
from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear


def test_linear_policy_preserves_weights_and_covers_predictor_projection():
    owner = nn.Module()
    owner.eh_proj = object.__new__(BaseLinear)
    nn.Module.__init__(owner.eh_proj)
    owner.eh_proj.register_parameter('weight', nn.Parameter(torch.zeros(4, 8)))
    owner.eh_proj.register_parameter('bias', None)
    owner.eh_proj.impl = object()
    owner.eh_proj.tp_reduce_dtype = torch.bfloat16
    owner.fp8 = object.__new__(BlockedF8Linear)
    nn.Module.__init__(owner.fp8)
    owner.fp8.scale_fmt = None
    owner.fp8.in_features = 128
    owner.fp8.out_features = 128
    owner.fp8.impl = object()
    owner.fp8.tp_reduce_dtype = torch.bfloat16
    owner.norm = nn.LayerNorm(4)
    weight = owner.eh_proj.weight
    norm = owner.norm
    enable_canonical_linears(owner, torch.bfloat16)
    assert owner.eh_proj.weight is weight and owner.norm is norm
    assert isinstance(owner.eh_proj.impl, CanonicalLinearImpl)
    assert isinstance(owner.fp8.impl, CanonicalLinearBlockedF8Impl)
    assert owner.eh_proj.tp_reduce_dtype is None and owner.fp8.tp_reduce_dtype is None
