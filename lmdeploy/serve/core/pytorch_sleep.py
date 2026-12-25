# Copyright (c) OpenMMLab. All rights reserved.
"""Caller-side PyTorch sleep client, shared by in-process and MP backends."""
import asyncio
from uuid import uuid4

from lmdeploy.utils import get_logger

from .exceptions import ErrorCode, RequestError


class PytorchSleepClient:
    def __init__(self, backend, drain, replace_sleeping_tags):
        self.backend = backend
        self.drain = drain
        self.replace_sleeping_tags = replace_sleeping_tags
        self.task: asyncio.Task | None = None
        self.updates: dict[asyncio.Task, tuple | None] = {}
        self.pending_release: tuple[str, set[str] | None] | None = None

    def require_idle(self):
        if self.task is not None:
            raise RequestError(ErrorCode.INVALID_REQUEST, 'A sleep transition is already in progress')

    async def run_update(self, update, *, ce_handles=None):
        # Claim the whole CE table at admission, not after waiting for sleep.
        # NCCL buckets have no socket identity and must never be deduplicated here.
        sockets = tuple(sorted(ce_handles.items())) if ce_handles is not None else None
        if sockets is not None and sockets in self.updates.values():
            return False, 'Checkpoint-engine IPC update already in progress for these sockets.'
        prior_sleep = self.task

        async def run():
            if prior_sleep is not None:
                await asyncio.wait((prior_sleep,))
            return await update()

        task = asyncio.create_task(run())
        self.updates[task] = sockets
        task.add_done_callback(self.updates.pop)
        return await self._wait_owned(task)

    async def sleep(self, level, weight_version=None):
        """The service owns the transition, even after its HTTP waiter
        disconnects."""
        self.require_idle()
        task = self.task = asyncio.create_task(self._run(level, tuple(self.updates), weight_version))
        return await self._wait_owned(task)

    async def _wait_owned(self, task):
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._report_error)
            raise

    @staticmethod
    def _report_error(task):
        if not task.cancelled() and (error := task.exception()) is not None:
            get_logger('lmdeploy').error('Sleep or weight update failed after its caller disconnected: %s', error)

    async def _release(self):
        if self.pending_release is None:
            return
        ticket, prior_tags = self.pending_release
        if await self.backend.release_sleep_reservation(ticket) and prior_tags is not None:
            # A matching unspent ticket proves offload never started. Restore
            # the previous admission state, including cold-start restrictions.
            self.replace_sleeping_tags(prior_tags, unspent=True)
        elif prior_tags is not None:
            # A consumed ticket can still fail before offload (e.g. a PD drain
            # rejection). Reconcile only from the coordinator's live state.
            get_health = getattr(self.backend, 'get_health_status', None)
            if get_health is not None:
                try:
                    state = await asyncio.wait_for(get_health(), timeout=5)
                    if state['alive'] and 'sleeping_tags' in state:
                        self.replace_sleeping_tags(set(state['sleeping_tags']))
                except Exception:
                    get_logger('lmdeploy').warning('Could not reconcile backend state after failed sleep.',
                                                  exc_info=True)
        self.pending_release = None

    async def _run(self, level, prior_updates, weight_version):
        try:
            if prior_updates:
                # Finish the previous cycle (including publishing its tags). A failed
                # bucket must not prevent the backend from deciding sleep admission.
                await asyncio.wait(prior_updates)
            await self._release()  # Reconcile any earlier lost reply.
            ticket = uuid4().hex
            self.pending_release = (ticket, None)
            try:
                if error := await self.backend.reserve_sleep(level, ticket):
                    self.pending_release = None
                    raise RequestError(ErrorCode.INVALID_REQUEST, error)
                async with self.drain():
                    try:
                        kwargs = {'weight_version': weight_version} if weight_version is not None else {}
                        await self.backend.sleep(level, ticket, **kwargs)
                    finally:
                        prior_tags = self.replace_sleeping_tags({'weights', 'kv_cache'})  # Committed or unknown.
                        self.pending_release = (ticket, prior_tags)
                    self.pending_release = None
            finally:
                await self._release()
        finally:
            self.task = None
