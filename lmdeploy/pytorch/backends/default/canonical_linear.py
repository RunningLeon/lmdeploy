# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in row-independent GEMM with ordered unrounded TP K-owner continuation.

Quantized linears and expert contractions have separate contracts. This adapter
is inference-only; it does not establish distributed gradient identity.
"""
import torch
import torch.distributed as dist

from ..linear import LinearImpl


class CanonicalLinearImpl(LinearImpl):
    supports_batched = False

    def __init__(self, has_bias: bool = False):
        self.has_bias = has_bias

    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                all_reduce: bool = False, group=None, rank: int = 0, scatter_size=None):
        from lmdeploy.pytorch.kernels.cuda.fixed_linear import fixed_linear, fixed_linear_accumulate
        if not all_reduce:
            out = fixed_linear(x, weight)
            return out if bias is None else out + bias
        # Carry the unrounded accumulator through consecutive global K owners.
        # Broadcast is movement only: no backend reduction tree can reorder K.
        group = dist.group.WORLD if group is None else group
        world = dist.get_world_size(group)
        local_rank = dist.get_rank(group)
        acc = x.new_zeros((*x.shape[:-1], weight.size(0)), dtype=torch.float32)
        for owner in range(world):
            if local_rank == owner:
                acc = fixed_linear_accumulate(x, weight, acc)
            dist.broadcast(acc, src=dist.get_global_rank(group, owner), group=group)
        out = acc.to(x.dtype)
        if self.has_bias:
            shared_bias = out.new_zeros(weight.size(0))
            if local_rank == 0:
                assert bias is not None
                shared_bias.copy_(bias)
            dist.broadcast(shared_bias, src=dist.get_global_rank(group, 0), group=group)
            out = out + shared_bias
        if scatter_size is not None:
            if out.ndim != 2:
                raise ValueError('DP/TP row scatter requires a flat token matrix')
            out = out.narrow(0, sum(scatter_size[:rank]), scatter_size[rank]).contiguous()
        return out


def enable_canonical_linears(model: torch.nn.Module, dtype: torch.dtype):
    """Apply the same opt-in linear contract to target and predictor owners."""
    from lmdeploy.pytorch.nn.linear.default import BaseLinear
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import CanonicalLinearBlockedF8Impl
    for module in model.modules():
        if isinstance(module, BaseLinear):
            module.impl = CanonicalLinearImpl(has_bias=module.bias is not None)
            module.tp_reduce_dtype = None
        elif isinstance(module, BlockedF8Linear):
            if module.scale_fmt is not None:
                raise NotImplementedError('Canonical FP8 linear requires FP32 scales')
            module.impl = CanonicalLinearBlockedF8Impl(
                module.in_features, module.out_features, 128, out_dtype=dtype)
            module.tp_reduce_dtype = None
