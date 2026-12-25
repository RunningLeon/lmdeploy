# Copyright (c) OpenMMLab. All rights reserved.
"""XTuner direct CUDA IPC buckets."""
from multiprocessing.reduction import ForkingPickler

import pybase64
import torch

from lmdeploy.utils import FlattenedTensorBucket


class DirectIpcBuffer:
    """XTuner reuses a CUDA buffer and event across non-final direct IPC
    buckets."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.tensor = self.event = self.version = None

    def bind_version(self, version):
        if version is not None:
            if self.version is not None and version != self.version:
                raise ValueError('Conflicting weight_version within one direct IPC update')
            self.version = version
        return self.version

    def load(self, request, *, dist_ctx, load):
        payload = request.serialized_named_tensors
        if isinstance(payload, list):
            payload = payload[dist_ctx.tp_group.rank]
        weights = self._deserialize(payload, request.load_format)
        load(weights)
        # Release a shared bucket only after *both* target and draft writes were enqueued.
        if weights and self.event is not None:
            self.event.record()

    @staticmethod
    def _construct(item, require_clone: bool = True):
        func, args = item
        args = list(args)
        args[6] = torch.cuda.current_device()  # device id.
        ipc_tensor = func(*args)
        return ipc_tensor.clone() if require_clone else ipc_tensor

    def _deserialize(self, serialized_data, load_format):
        weights = ForkingPickler.loads(pybase64.b64decode(serialized_data))
        if load_format == 'flattened_bucket':
            metadata = weights['metadata']
            if not metadata:
                return []
            if 'event_ipc_handle' in weights and hasattr(torch.cuda.Event, 'from_ipc_handle'):
                self.event = torch.cuda.Event.from_ipc_handle(
                    device=torch.cuda.current_device(),
                    handle=weights['event_ipc_handle'],
                )
            if self.event is not None:
                self.event.wait()
            if 'flattened_tensor' in weights:
                # Determine if clone is required
                require_clone = weights.get('require_clone', True)
                if 'event_ipc_handle' in weights and not hasattr(torch.cuda.Event, 'from_ipc_handle'):
                    # Force clone when IPC event is provided but cannot be used
                    require_clone = True
                self.tensor = self._construct(weights['flattened_tensor'], require_clone=require_clone)
            elif self.tensor is None:
                raise ValueError(
                    'flattened_tensor is not provided in weights and no cached ipc tensor is available. '
                    'Please provide flattened_tensor on the first update_params call.')
            bucket = FlattenedTensorBucket(flattened_tensor=self.tensor, metadata=metadata)
            return list(bucket.reconstruct_tensors())
        return [(k, self._construct(v)) for k, v in weights]
