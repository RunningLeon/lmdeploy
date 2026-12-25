# Copyright (c) OpenMMLab. All rights reserved.
"""Device-local weight and KV virtual memory pools."""
import os
import threading
from contextlib import contextmanager
from uuid import uuid4

import torch


class _TaggedPool:
    """Own one TMS torch-mode allocator and one tagged, device-local
    MemPool."""

    def __init__(self, name):
        from torch_memory_saver import TorchMemorySaver

        self.name = name
        self.saver = TorchMemorySaver()
        self.saver.hook_mode = 'torch'
        # Materialize even an empty pool without allocating a tensor.
        with self.region():
            pass
        # TMS has public allocation/pause/resume APIs, but no public pool
        # inspection/close API. Keep that implementation detail confined here.
        self._impl = self.saver._impl
        if not hasattr(self._impl, '_mem_pools') or not callable(getattr(self._impl, '_with_region_config', None)):
            raise RuntimeError('TMS lacks tagged MemPool inspection/teardown; expected torch-memory-saver 0.0.10')

    def region(self):
        return self.saver.region(self.name)

    def _pool(self):
        pool, = self._impl._mem_pools.values()  # this saver only ever sees one tag on one device
        return pool

    def live_blocks(self):
        """Address and requested size of live allocations in this pool only."""
        blocks = {}
        for segment in self._pool().snapshot(include_traces=False):
            for block in segment['blocks']:
                if block['state'] == 'active_allocated':
                    blocks[block['address']] = block['requested_size']
        return blocks

    def mapped_bytes(self):
        return sum(s['total_size'] for s in self._pool().snapshot(include_traces=False))

    def is_idle(self):
        pool = self._pool()
        return pool.use_count() == 1 and not any(s['active_size'] for s in pool.snapshot(include_traces=False))

    def pause(self):
        self.saver.pause(self.name)

    def resume(self):
        self.saver.resume(self.name)

    def close(self):
        # tms_torch_free requires an active region flag. Do not enter region():
        # that would hold an extra MemPool reference during destruction.
        with self._impl._with_region_config(tag=self.name, enable_cpu_backup=False, cpu_backup_backend=None):
            self._impl._mem_pools.clear()


class CudaVmmPools:
    """Unmap physical pages without releasing the graph's virtual addresses.

    Worker thread owns both allocation and close. Caller must drain work and retire graphs/tensor aliases before close.
    Communication and graph capture allocations must *not* go through these pools. resume() restores no data.
    """

    @staticmethod
    def allocator_supported():
        alloc_conf = (os.getenv(key, '').replace(' ', '') for key in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'))
        return ('torch_memory_saver' not in os.getenv('LD_PRELOAD', '')
                and torch.cuda.get_allocator_backend() == 'native'
                and not any('expandable_segments:True' in conf for conf in alloc_conf))

    def __init__(self):
        if not self.allocator_supported():
            raise RuntimeError('TMS torch hook needs native, non-expandable pools without a preload hook')
        self._device = torch.cuda.current_device()
        self._thread = threading.get_ident()
        prefix = f'lmdeploy/{uuid4().hex}/'
        self._pools = {tag: _TaggedPool(prefix + tag) for tag in ('weights', 'kv_cache')}
        self._asleep = set()
        self._segment_bytes = {}
        self._allocating = False
        self._failed = False

    def _check(self, tag):
        if self._thread != threading.get_ident() or self._device != torch.cuda.current_device():
            raise RuntimeError('VMM owner thread/device mismatch')
        if self._allocating or self._failed:
            raise RuntimeError('VMM owner busy or failed')
        if tag not in self._pools:
            raise ValueError(f'Unknown or closed VMM pool: {tag}')

    @contextmanager
    def region(self, tag):
        self._check(tag)
        if tag in self._asleep:
            raise RuntimeError(f'Cannot allocate while {tag} is asleep')
        self._segment_bytes.pop(tag, None)
        self._allocating = True
        try:
            with self._pools[tag].region():
                yield
        finally:
            self._allocating = False

    def _byte_view(self, address, size):
        # Non-owning view. Only used synchronously while the pool is mapped,
        # immediately after validating the live allocation in its snapshot.
        device = torch.device('cuda', self._device)
        storage = torch._C._construct_storage_from_data_pointer(address, device, size)
        return torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (size,), (1,))

    def save_model_state(self, discard):
        """Preserve buffers and unregistered persistent model state, including
        aliases.

        Level 1 passes no discardable storages. Never snapshot allocator padding. Model objects remain alive and
        quiescent until the weight remap.
        """
        self._check('weights')
        torch.cuda.synchronize(self._device)
        live = self._pools['weights'].live_blocks()
        return {ptr: self._byte_view(ptr, size).cpu() for ptr, size in live.items()
                if (ptr, size) not in discard}

    def restore_model_state(self, backup):
        self._check('weights')
        live = self._pools['weights'].live_blocks()
        for ptr, data in backup.items():
            if live.get(ptr) != data.numel():
                raise RuntimeError('Model allocation changed while asleep')
            self._byte_view(ptr, data.numel()).copy_(data)
        torch.cuda.synchronize(self._device)

    def pause(self, tag):
        self._check(tag)
        if tag not in self._asleep:
            torch.cuda.synchronize(self._device)
            if tag not in self._segment_bytes:
                # TMS remaps whole allocator segments, including unused space.
                self._segment_bytes[tag] = self._pools[tag].mapped_bytes()
            self._failed = True
            self._pools[tag].pause()
            self._asleep.add(tag)
            self._failed = False

    def require_capacity(self, *tags):
        """Read-only precheck.

        Cannot exclude an external allocation race after this snapshot.
        """
        for tag in tags:
            self._check(tag)
            if tag not in self._asleep:
                raise RuntimeError(f'{tag} is not unmapped')
        needed = sum(self._segment_bytes[tag] for tag in tags)
        free = torch.cuda.mem_get_info(self._device)[0]
        if free < needed:
            raise RuntimeError(f'Insufficient free HBM for {tags}: need {needed}, have {free}; keep group sleeping')

    def resume(self, tag):
        self._check(tag)
        if tag in self._asleep:
            self.require_capacity(tag)
            self._failed = True
            self._pools[tag].resume()
            self._asleep.remove(tag)
            self._failed = False

    def close(self):
        """Reject live allocations; do not force GC or suppress CUDA errors."""
        for tag, impl in self._pools.items():
            self._check(tag)
            torch.cuda.synchronize(self._device)
            if not impl.is_idle():
                raise RuntimeError(f'Retire graphs and tensors before closing {tag}')
        for impl in self._pools.values():
            impl.close()
        self._pools.clear()


def backup_and_unmap(pools, discard, *, has_kv):
    backup = pools.save_model_state(discard)
    if has_kv:
        pools.pause('kv_cache')
    pools.pause('weights')
    if has_kv:
        torch.cuda.empty_cache()
    return backup


def restore_weights(pools, backup):
    pools.resume('weights')
    pools.restore_model_state(backup)
    backup.clear()


def restore_kv(pools, *caches, state=None):
    pools.resume('kv_cache')
    for cache in caches:
        if cache is not None:
            for pool in cache.gpu_allocation.pools:
                pool.tensor.zero_()
    if state is not None:
        for pool in state.allocation.pools:
            pool.tensor.zero_()
    torch.cuda.synchronize()
