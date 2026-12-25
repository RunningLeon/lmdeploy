# Copyright (c) OpenMMLab. All rights reserved.
"""Host-side agreement between workers during sleep and wakeup."""
import asyncio
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, auto

import torch.distributed as dist

from . import cuda_vmm


@dataclass
class SleepWakeupState:
    to_sleep: asyncio.Event = field(default_factory=asyncio.Event)
    to_wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    is_sleeping: bool = False

    async def request_park(self, dp):
        self.is_sleeping = True
        if dp > 1:
            await self.to_sleep.wait()

    async def park_at_rendezvous(self):
        self.to_sleep.set()
        await self.to_wakeup.wait()
        self.to_wakeup.clear()

    def offload_done(self):
        self.to_sleep.clear()

    def resume_execution(self, dp):
        self.is_sleeping = False
        if dp > 1:
            self.to_wakeup.set()


class WakeConflict(RuntimeError):
    """A rejected wake precondition; no mappings have been changed."""


class WakeResult(Enum):
    WEIGHTS_ONLY = auto()
    RECAPTURED = auto()
    REPLAYED = auto()


class SleepWakePhase(Enum):
    ACTIVE = auto()
    OFFLOADED = auto()
    WEIGHTS_MAPPED = auto()
    UPDATING_WEIGHTS = auto()
    WEIGHTS_READY = auto()
    FAILED = auto()


def validate_sleep_transition(level: int, sleeping_tags: set[str], initial_offload_pending: bool) -> None:
    """Readiness tags also block inference before the first physical
    offload."""
    if level not in (1, 2):
        raise ValueError('Sleep level must be 1 or 2.')
    if sleeping_tags and not (initial_offload_pending and sleeping_tags == {'weights', 'kv_cache'}):
        raise ValueError(f'Cannot sleep with an active wake/update cycle; pending tags: {sorted(sleeping_tags)}.')


def _exchange(cpu_group, operation, epoch, value):
    # Both kinds of vote use the same collective. Validate the operation and
    # epoch after the exchange so a mismatched rank cannot strand its peers.
    vote = (operation, epoch, value)
    if cpu_group is None:
        if dist.is_initialized() and dist.get_world_size() > 1:
            raise ValueError('A participating control group is required for distributed resume')
        votes = [vote]
    else:
        if dist.get_backend(cpu_group) != 'gloo':
            raise ValueError('Distributed VMM resume requires a Gloo control group')
        votes = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(votes, vote, group=cpu_group)
    if not isinstance(epoch, str) or not epoch or not all((op, key) == (operation, epoch) for op, key, _ in votes):
        raise RuntimeError('Workers disagree on the sleep/wakeup operation or epoch')
    return [result for _, _, result in votes]


def require_stage_success(cpu_group, epoch: str, error: str | None = None) -> None:
    """Return only when every rank succeeded; otherwise raise the same failure
    on all ranks."""
    for rank, reason in enumerate(_exchange(cpu_group, 'stage', epoch, error)):
        if reason is not None:
            raise RuntimeError(f'{epoch}: rank {rank}: {reason}')


def all_ranks_can_reuse_graph(cpu_group, epoch: str, *, graph_valid: bool) -> bool:
    """Replay only if every rank can reuse its graph.

    A stale binding is not a stage failure.
    """
    valid = _exchange(cpu_group, 'graph', epoch, graph_valid)
    return all(valid)


def run_stage(cpu_group, epoch, operation):
    try:
        result = operation()
    except Exception as exc:
        if cpu_group is not None:
            require_stage_success(cpu_group, epoch, f'{type(exc).__name__}: {exc}')
        raise
    require_stage_success(cpu_group, epoch)
    return result


def sleep_phase_error(phase, level, *, cold, epoch):
    expected = SleepWakePhase.WEIGHTS_MAPPED if cold else SleepWakePhase.ACTIVE
    if phase is not expected or level not in (1, 2) or (cold and epoch != 0):
        return f'Cannot sleep in phase {phase.name} at epoch {epoch}'


def validate_wake_phase(phase, level, tags, *, cold, remap_weights):
    if not tags or set(tags) - {'kv_cache', 'weights'}:
        raise ValueError(f'Invalid wake tags: {tags}')
    weights, kv = 'weights' in tags, 'kv_cache' in tags
    if remap_weights:
        if phase is not SleepWakePhase.OFFLOADED or (kv and level != 1):
            raise WakeConflict('Cannot map weights in this phase; level 2 requires a separate full update')
    elif weights and phase not in (SleepWakePhase.WEIGHTS_MAPPED, SleepWakePhase.WEIGHTS_READY):
        raise WakeConflict('Empty-init weight allocation is not ready')
    if kv and not (weights and not cold and level == 1) and phase is not SleepWakePhase.WEIGHTS_READY:
        raise WakeConflict('Incomplete weight update: keep the entire group asleep')


class SleepWakeCycle:
    """One worker's mapping and refit state; all admission decisions use this
    instance."""

    def __init__(self, *, empty_init=False):
        self.phase = SleepWakePhase.WEIGHTS_MAPPED if empty_init else SleepWakePhase.ACTIVE
        self.level = 2 if empty_init else None
        self.epoch = 0
        self.control = self.transfer = self.receipt = None
        self.changing = False
        self.backup = self.cache_stamp = self.capture_binding = None
        self.recapture = False

    def weight_update_error(self):
        if not self.can_start():
            return f'Worker cannot accept a checkpoint in phase {self.phase.name}'

    def can_start(self):
        return (not self.changing and
                (self.phase in (SleepWakePhase.ACTIVE, SleepWakePhase.WEIGHTS_MAPPED) or
                 (self.phase is SleepWakePhase.WEIGHTS_READY and self.level == 1)))

    def begin(self, kind, version, make_receipt):
        identity = kind, version
        if (not self.changing and self.phase is SleepWakePhase.UPDATING_WEIGHTS
                and self.transfer == identity and kind != 'ce'):
            return self.receipt
        if not self.can_start():
            raise RuntimeError(f'Weight update is not allowed in phase {self.phase.name}')
        if self.phase is SleepWakePhase.ACTIVE:
            return None
        self.receipt = make_receipt(kind)
        self.transfer = identity
        self.phase = SleepWakePhase.UPDATING_WEIGHTS
        return self.receipt

    @contextmanager
    def updating(self, kind, version, make_receipt):
        receipt = self.begin(kind, version, make_receipt)
        try:
            yield receipt
        except Exception:
            if receipt is not None:
                self.phase = SleepWakePhase.FAILED
            raise

    def commit(self):
        self.phase = SleepWakePhase.WEIGHTS_READY
        self.receipt = None

    def agree(self, stage, error=None):
        require_stage_success(self.control, f'{self.epoch}:{stage}:{self.transfer}', error)

    def step(self, stage, operation):
        return run_stage(self.control, f'{self.epoch}:{stage}:{self.transfer}', operation)

    @contextmanager
    def exclusive(self):
        if self.changing:
            raise RuntimeError('A sleep/wakeup operation is already in progress')
        self.changing = True
        try:
            yield
        finally:
            self.changing = False

    @contextmanager
    def _resource_change(self):
        try:
            yield
        except BaseException:
            self.phase = SleepWakePhase.FAILED
            raise

    def sleep_error(self, level, cache):
        if self.changing:
            return 'A sleep/wakeup operation is already in progress'
        return sleep_phase_error(self.phase, level, cold=cache is None, epoch=self.epoch)

    async def group_sleep_error(self, level, local_error, *, dp):
        if dp == 1 or self.control is None:
            return local_error
        # DP endpoints have separate drivers. Collect their admission decisions
        # without parking the worker loop that still services live inference.
        errors = await asyncio.to_thread(_exchange, self.control, 'sleep-admission',
                                         f'{self.epoch}:{level}', local_error)
        return next((error for error in errors if error), None)

    def preflight_sleep(self, level, cache):
        cold = cache is None
        self.agree(f'sleep:{cold}:{level}', sleep_phase_error(self.phase, level, cold=cold, epoch=self.epoch))
        if not cold:
            self.agree('unregistered-pd', 'KV migration backend is still registered'
                       if cache.migration_backend_impl is not None else None)

    def offload(self, level, pools, *, cold, shutdown, prepare, binding, reset_runtime, retire_graphs,
                release_graph_resources, release_workspace, layout, discard):
        """Cold init has no KV or graphs.

        Otherwise quiesce their users before unmapping.
        """
        with self._resource_change():
            self.epoch += 1
            if cold:
                self.backup = self.step('unmap-cold-weights', lambda: cuda_vmm.backup_and_unmap(
                    pools, discard() if level == 2 else set(), has_kv=False))
            else:
                self.transfer = None
                self.step('shutdown-connector', shutdown)
                self.step('prepare-sleep', prepare)
                retain = self.can_keep_graphs(binding)
                self.step('reset-runtime', lambda: reset_runtime(retain))
                if not retain:
                    self._retire(retire_graphs, release_graph_resources)
                self.level = level

                def unmap():
                    release_workspace()
                    self.cache_stamp = deepcopy(layout())
                    return cuda_vmm.backup_and_unmap(pools, discard() if level == 2 else set(), has_kv=True)

                self.backup = self.step('unmap', unmap)
            self.phase = SleepWakePhase.OFFLOADED

    def _retire(self, retire_graphs, release_graph_resources):
        # Both consumers on every rank must retire before releasing shared communication.
        self.step('retire-graphs', retire_graphs)
        self.step('release-communication', release_graph_resources)
        self.capture_binding = None

    def can_keep_graphs(self, binding):
        valid = self.step('check-capture', lambda: self.capture_binding is not None
                          and self.capture_binding == binding())
        self.recapture = not all_ranks_can_reuse_graph(self.control, f'{self.epoch}:retire', graph_valid=valid)
        return not self.recapture

    def wake(self, tags, pools, cache, *, draft_cache, layout, shared_commit_pending, binding, retire_graphs,
             release_graph_resources, restore_workspace, rebind_cache, warmup, state=None):
        """Restore mappings before reporting the execution state."""
        cold = cache is None
        weights, kv = 'weights' in tags, 'kv_cache' in tags
        remap = weights and (not cold or self.phase is SleepWakePhase.OFFLOADED)
        requested = tuple(sorted(set(tags)))

        def preflight():
            validate_wake_phase(self.phase, self.level, requested, cold=cold, remap_weights=remap)
            if kv:
                if shared_commit_pending:
                    raise WakeConflict('Shared RL Store KV wakeup requires a successful full IPC weight commit')
                if not cold and self.cache_stamp != layout():
                    raise WakeConflict('KV capacity/layout changed during sleep')
            if not cold:
                pools.require_capacity(*requested)
            elif remap:
                pools.require_capacity('weights')

        rejection = None
        try:
            preflight()
        except WakeConflict as exc:
            rejection = (True, str(exc))
        except Exception as exc:
            rejection = (False, str(exc))
        votes = _exchange(self.control, 'wake-preflight', f'{self.epoch}:{requested}:{cold}:{remap}', rejection)
        for rank, reason in enumerate(votes):
            if reason is not None:
                expected, message = reason
                raise (WakeConflict if expected else RuntimeError)(f'Wake preflight rank {rank}: {message}')
        with self._resource_change():
            if remap:
                self.step('weights', lambda: cuda_vmm.restore_weights(pools, self.backup))
                self.phase = SleepWakePhase.WEIGHTS_READY if self.level == 1 else SleepWakePhase.WEIGHTS_MAPPED
            if not kv:
                return WakeResult.WEIGHTS_ONLY
            if not cold:
                self.step('kv', lambda: cuda_vmm.restore_kv(pools, cache, draft_cache(), state=state))
                del state  # A fallback may replace this bank; do not pin the old allocation.
            valid = self.step('check-graph',
                              lambda: not cold and not self.recapture and self.capture_binding == binding())
            reuse = all_ranks_can_reuse_graph(self.control, f'{self.epoch}:graph', graph_valid=valid)
            if not reuse:
                if not cold and not self.recapture:
                    self._retire(retire_graphs, release_graph_resources)

                self.step('prepare-recapture', restore_workspace)
                self.step('rebind-cache', rebind_cache)
                self.step('recapture', warmup)
            self.agree('admit')
            self.phase = SleepWakePhase.ACTIVE
            return WakeResult.REPLAYED if reuse else WakeResult.RECAPTURED
