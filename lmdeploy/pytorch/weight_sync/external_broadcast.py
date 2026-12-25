# Copyright (c) OpenMMLab. All rights reserved.
"""Named trainer groups for broadcast weight updates."""
from math import prod

import torch
import torch.distributed as dist

from lmdeploy.utils import get_logger, init_custom_process_group

logger = get_logger('lmdeploy')


class ExternalBroadcastReceiver:
    """Receive broadcast weights from an external trainer over named process
    groups."""

    def __init__(self):
        self.groups = {}
        self.pending = None

    def open(self, request, local_rank):
        group_name = request.group_name
        if not group_name:
            return False, 'group_name cannot be empty'
        if group_name in self.groups:
            return False, f'group {group_name!r} already initialized'

        rank = request.rank_offset + local_rank
        init_method = f'tcp://{request.master_address}:{request.master_port}'
        logger.info(f'init weights update group: master={request.master_address}:{request.master_port}, '
                    f'rank_offset={request.rank_offset}, rank={rank}, world_size={request.world_size}, '
                    f'group_name={group_name}, backend={request.backend}')
        try:
            pg = init_custom_process_group(
                backend=request.backend,
                init_method=init_method,
                world_size=request.world_size,
                rank=rank,
                group_name=group_name,
            )
            self.groups[group_name] = pg
            return True, 'Succeeded to initialize weights update group.'
        except Exception as e:
            msg = f'Failed to initialize weights update group: {e}'
            logger.exception(msg)
            return False, msg

    def receive(self, request):
        pg = self.groups[request.group_name]
        device = torch.cuda.current_device()
        if not request.names:
            return []

        dtypes = [getattr(torch, dt) if isinstance(dt, str) else dt for dt in request.dtypes]
        items = list(zip(request.names, request.shapes, dtypes, strict=True))
        if request.load_format == 'flattened_bucket':
            if any(dt != dtypes[0] for dt in dtypes):
                raise ValueError('A flattened weight bucket must have a single dtype')
            # The sender already flattened the tensors. Allocate the wire buffer
            # once; per-tensor allocations followed by cat double the peak here.
            if any(dim < 0 for _, shape, _ in items for dim in shape):
                raise ValueError('Negative dimension in flattened weight bucket')
            sizes = [prod(shape) for _, shape, _ in items]
            flat = torch.empty(sum(sizes), dtype=dtypes[0], device=device)
            dist.broadcast(flat, src=0, group=pg)
            return [(name, part.view(shape)) for (name, shape, _), part in zip(items, flat.split(sizes))]

        weights = [(name, torch.empty(shape, dtype=dt, device=device)) for name, shape, dt in items]
        handles = [dist.broadcast(tensor, src=0, group=pg, async_op=True) for _, tensor in weights]
        for handle in handles:
            handle.wait()
        return weights

    def close(self, request):
        """Destroy a previously initialized weights-update process group."""
        group_name = request.group_name
        pg = self.groups.get(group_name)
        if pg is None:
            return False, f'group {group_name!r} not initialized'
        try:
            dist.destroy_process_group(pg)
            self.groups.pop(group_name)
            if self.pending == group_name:
                self.pending = None
            return True, f'Succeeded to destroy group {group_name!r}.'
        except Exception as e:
            msg = f'Failed to destroy weights update group {group_name!r}: {e}'
            logger.exception(msg)
            return False, msg
