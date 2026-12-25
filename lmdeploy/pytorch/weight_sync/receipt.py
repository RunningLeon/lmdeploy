# Copyright (c) OpenMMLab. All rights reserved.
"""Rank-local validation for full checkpoint replacement."""
import torch


def storage_signature(model: torch.nn.Module):
    """Check terminal binding, not Parameter identity; include tied names."""
    def layout(t):
        return (t.device, t.dtype, t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape),
                t.stride())

    return ({k: layout(t) for k, t in model.named_parameters(remove_duplicate=False)},
            {k: layout(t) for k, t in model.named_buffers(remove_duplicate=False)})


class WeightUpdateReceipt:
    """Validate a full weight update on one rank without loading any tensors.

    A failed transaction is spent.
    """

    def __init__(self, schema, original_bindings, *, local_experts=False, draft_bindings=None):
        if not schema.shapes:
            raise ValueError('Full weight update requires a nonempty checkpoint')
        self._schema = schema
        self._remaining = schema.shapes.keys() - schema.coverage.keys()
        self._optional = schema.optional | schema.nonlocal_experts if local_experts else schema.optional
        self._draft_bindings = draft_bindings
        self._bindings = original_bindings
        self._open = True
        self.finished = False

    def consume(self, weights):
        if not self._open:
            raise RuntimeError('Weight transaction is closed')
        self._open = False
        for name, tensor in weights:
            spec = self._schema.shapes.get(name)
            if spec is None:
                raise ValueError(f'Unexpected or duplicate checkpoint weight: {name}')
            shape, dtype = spec
            dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
            if tuple(tensor.shape) != shape or tensor.dtype not in dtypes:
                raise ValueError(f'Invalid shape or dtype for checkpoint weight: {name}')
            for slot in self._schema.coverage.get(name, (name,)):
                if slot not in self._remaining:
                    raise ValueError(f'Unexpected or duplicate checkpoint weight: {name}')
                self._remaining.remove(slot)
        self._open = True

    def finish(self, model, draft=None):
        """Call *after* model-specific finalizers and device
        synchronization."""
        if not self._open:
            raise RuntimeError('Weight transaction is closed')
        self._open = False
        missing = self._remaining - self._optional
        if missing:
            raise ValueError(f'Missing {len(missing)} checkpoint weights, e.g. {min(missing)}')
        if self._draft_bindings is not None and storage_signature(draft) != self._draft_bindings:
            raise ValueError('Draft graph bindings changed during weight update')
        if self._bindings is not None and storage_signature(model) != self._bindings:
            raise ValueError('Graph bindings changed during weight update')
        self.finished = True
