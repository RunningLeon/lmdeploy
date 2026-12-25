# Copyright (c) OpenMMLab. All rights reserved.
"""Ring-wrap waits must let the model event loop make progress."""
import asyncio
import copy
import multiprocessing as mp
import threading

import pytest

from lmdeploy.pytorch.engine.executor import mp_executor as mod


@pytest.mark.parametrize('operation', ['set_async', 'wait_async'])
@pytest.mark.parametrize('blocked_phase', [1, 2])
def test_wrap_barrier_keeps_event_loop_live(operation, blocked_phase):
    release = threading.Event()
    calls = []

    class Barrier:
        def wait(self):
            calls.append(len(calls) + 1)
            if len(calls) == blocked_phase:
                # Bounded failure on old code, rather than hanging the test runner.
                assert release.wait(1), 'barrier blocked the model event loop'

    async def run():
        notifier = mod.Notifier(1, mp.get_context('spawn'))
        notifier._event_id = mod.NUM_SHARED_BLOCK - 1
        notifier.events[-1].set()
        notifier.bar = Barrier()

        async def model_progress():
            while len(calls) < blocked_phase:
                await asyncio.sleep(.001)
            release.set()

        task = asyncio.create_task(model_progress())
        try:
            if operation == 'set_async':
                await notifier.set_async()
            else:
                async with notifier.wait_async():
                    pass
            await task
            assert calls == [1, 2]
            assert notifier._event_id == 0
        finally:
            release.set()
            task.cancel()

    asyncio.run(run())


@pytest.mark.parametrize('receiver_mask', [1, 0])
def test_async_messages_cross_wrap_without_interleaving(monkeypatch, receiver_mask):
    # Small real shared-memory ring, real multiprocessing barriers, independent
    # reader/writer cursors; concurrent sends and multi-packet messages.
    monkeypatch.setattr(mod, 'NUM_SHARED_BLOCK', 2)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_SIZE', 64)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_REAL_SIZE', 72)
    notifier = mod.Notifier(1, mp.get_context('spawn'))
    writer = mod.SharedBuffer(-1, notifier)
    reader = mod.SharedBuffer(0, copy.copy(notifier), writer.name())
    watchdog = threading.Timer(10, notifier.bar.abort)
    watchdog.start()
    payloads = [(i, bytes([i]) * 300) for i in range(8)]

    async def run():
        async def receive():
            return [await reader.receive_async() for _ in payloads]

        receiver = asyncio.create_task(receive())
        await asyncio.gather(*(writer.send_async(p, receiver_mask) for p in payloads))
        assert await receiver == (payloads if receiver_mask else [None] * len(payloads))
        assert writer._buf_id == reader._buf_id
        assert writer.notifier._event_id == reader.notifier._event_id

    try:
        asyncio.run(run())
    finally:
        watchdog.cancel()
        reader.close()
        writer.close()


def _receive_in_process(rank, notifier, name, results):
    mod.NUM_SHARED_BLOCK = 2
    mod.SHARED_BLOCK_SIZE = 64
    mod.SHARED_BLOCK_REAL_SIZE = 72
    reader = mod.SharedBuffer(rank, notifier, name)

    async def run():
        return [await reader.receive_async() for _ in range(6)]

    try:
        results.put((rank, asyncio.run(run())))
    finally:
        # The parent owns barrier shutdown, after every receiver has exited.
        reader.shm.close()


def test_async_broadcast_wrap_across_spawned_processes(monkeypatch):
    monkeypatch.setattr(mod, 'NUM_SHARED_BLOCK', 2)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_SIZE', 64)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_REAL_SIZE', 72)
    ctx = mp.get_context('spawn')
    notifier = mod.Notifier(2, ctx)
    writer = mod.SharedBuffer(-1, notifier)
    results = ctx.Queue()
    children = [ctx.Process(target=_receive_in_process, args=(rank, notifier, writer.name(), results))
                for rank in range(2)]
    watchdog = threading.Timer(40, notifier.bar.abort)
    payloads = [(i, bytes([i]) * 300) for i in range(6)]

    async def send():
        for i, payload in enumerate(payloads):
            await writer.send_async(payload, receiver_mask=3 if i % 2 == 0 else 1)

    try:
        for child in children:
            child.start()
        watchdog.start()
        asyncio.run(send())
        received = dict(results.get(timeout=10) for _ in children)
        assert received[0] == payloads
        assert received[1] == [x if i % 2 == 0 else None for i, x in enumerate(payloads)]
        for child in children:
            child.join(10)
            assert child.exitcode == 0
    finally:
        watchdog.cancel()
        notifier.close()
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(10)
        writer.close()
        results.close()
        results.join_thread()


@pytest.mark.parametrize('large_message', [False, True])
@pytest.mark.parametrize('receiver_mask', [1, 0])
def test_sync_async_rpc_share_one_writer(monkeypatch, large_message, receiver_mask):
    monkeypatch.setattr(mod, 'NUM_SHARED_BLOCK', 2)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_SIZE', 256)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_REAL_SIZE', 264)
    notifier = mod.Notifier(1, mp.get_context('spawn'))
    writer = mod.SharedBuffer(-1, notifier)
    reader = mod.SharedBuffer(0, copy.copy(notifier), writer.name())
    writer._buf_id = reader._buf_id = 1
    writer.notifier._event_id = reader.notifier._event_id = 1
    executor = mod.MPExecutor.__new__(mod.MPExecutor)
    executor.comm_buf = writer
    watchdog = threading.Timer(10, notifier.bar.abort)
    watchdog.start()
    payload = 'x' * (1200 if large_message else 1)

    async def run():
        first = asyncio.create_task(executor.collective_rpc_async(
            'forward_async', args=(payload,), receiver_mask=receiver_mask, return_mask=0))
        while notifier.bar.n_waiting != 1:
            await asyncio.sleep(.001)
        second = asyncio.create_task(asyncio.to_thread(
            executor.collective_rpc, 'get_checkpoint_engine_status', None, None, receiver_mask, 0))
        await asyncio.sleep(.05)
        # Without a reader neither message may pass ring reclamation. Previously
        # the two senders satisfied the barrier themselves and overwrote forward.
        assert not first.done() and not second.done()
        assert writer._buf_id == 1 and notifier._event_id == 1
        received = [await reader.receive_async() for _ in range(2)]
        await asyncio.gather(first, second)
        if receiver_mask:
            assert [r['method'] for r in received] == ['forward_async', 'get_checkpoint_engine_status']
            assert received[0]['args'] == (payload,)
        else:
            assert received == [None, None]

    try:
        asyncio.run(run())
    finally:
        watchdog.cancel()
        writer.close()
        reader.close()


def test_cancelled_sender_does_not_release_message_ownership(monkeypatch):
    monkeypatch.setattr(mod, 'NUM_SHARED_BLOCK', 2)
    notifier = mod.Notifier(1, mp.get_context('spawn'))
    writer = mod.SharedBuffer(-1, notifier)
    reader = mod.SharedBuffer(0, copy.copy(notifier), writer.name())
    writer._buf_id = reader._buf_id = 1
    writer.notifier._event_id = reader.notifier._event_id = 1
    watchdog = threading.Timer(10, notifier.bar.abort)
    watchdog.start()

    async def run():
        first = asyncio.create_task(writer.send_async('first'))
        while notifier.bar.n_waiting != 1:
            await asyncio.sleep(.001)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, .5)
        second = asyncio.create_task(writer.send_async('second'))
        assert await reader.receive_async() == 'first'
        assert await reader.receive_async() == 'second'
        await second

    try:
        asyncio.run(run())
    finally:
        watchdog.cancel()
        writer.close()
        reader.close()


def test_close_aborts_active_and_queued_senders(monkeypatch):
    monkeypatch.setattr(mod, 'NUM_SHARED_BLOCK', 2)
    notifier = mod.Notifier(1, mp.get_context('spawn'))
    writer = mod.SharedBuffer(-1, notifier)
    writer._buf_id = notifier._event_id = 1

    async def run():
        first = asyncio.create_task(writer.send_async('no receiver'))
        while notifier.bar.n_waiting != 1:
            await asyncio.sleep(.001)
        second = asyncio.create_task(asyncio.to_thread(writer.send, 'queued sync sender'))
        await asyncio.sleep(.02)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, .5)
        await asyncio.wait_for(asyncio.to_thread(writer.close), 2)
        with pytest.raises((asyncio.CancelledError, threading.BrokenBarrierError, RuntimeError)):
            await asyncio.wait_for(second, 2)
        assert all(not t.is_alive() for t in writer._writer._threads)
        with pytest.raises(RuntimeError, match='closed'):
            writer.send('after close')
        with pytest.raises(RuntimeError, match='closed'):
            await writer.send_async('after close')

    try:
        asyncio.run(run())
    finally:
        writer.close()


def test_version_check_while_output_rpc_is_pending(monkeypatch):
    """A rejected version check must neither consume nor produce inference
    output."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from types import SimpleNamespace

    monkeypatch.setattr(mod, 'SHARED_BLOCK_SIZE', 1024)
    monkeypatch.setattr(mod, 'SHARED_BLOCK_REAL_SIZE', 1024 + mod.HEAD_SIZE)
    ctx = mp.get_context('spawn')
    with ExitStack() as stack:
        def channel():
            notifier = mod.Notifier(1, ctx)
            writer = mod.SharedBuffer(-1, notifier)
            reader = mod.SharedBuffer(0, copy.copy(notifier), writer.name())
            stack.callback(reader.close)
            stack.callback(writer.close)
            return writer, reader

        executor = mod.MPExecutor.__new__(mod.MPExecutor)
        executor.comm_buf, commands = channel()
        replies, reader = channel()
        executor.ret_bufs = [reader]
        out_writer, executor.output_buf = channel()
        vote_reader, votes = ctx.Pipe(duplex=False)
        stack.callback(vote_reader.close)
        stack.callback(votes.close)
        executor._version_readers = [vote_reader]
        executor._version_checks = stack.enter_context(ThreadPoolExecutor(max_workers=1))

        async def run():
            pending, output = asyncio.Event(), asyncio.Queue()
            executor.remote_outs = asyncio.Queue()

            async def get_outputs():
                pending.set()
                return await output.get()

            worker = SimpleNamespace(get_outputs=get_outputs, can_reuse_weight_version=lambda version: version == 'v1')
            proc = mod.ExecutorProc(0, ctx)
            loop = asyncio.create_task(proc._main_loop_impl(0, commands, replies, worker, out_writer, votes))
            prefetch = asyncio.create_task(executor._prefetch_outputs())
            try:
                await asyncio.wait_for(pending.wait(), 3)
                assert not await asyncio.wait_for(executor.can_reuse_weight_version('stale'), 3)
                assert executor.remote_outs.empty() and not prefetch.done()
                await output.put('generated-token')
                assert await asyncio.wait_for(executor.get_output_async(), 3) == 'generated-token'
                assert await asyncio.wait_for(executor.can_reuse_weight_version('v1'), 3)
            finally:
                prefetch.cancel()
                loop.cancel()
                await asyncio.gather(prefetch, loop, return_exceptions=True)
                # Release the executor threads waiting on the next ring event.
                commands.notifier.close()
                reader.notifier.close()
                executor.output_buf.notifier.close()

        asyncio.run(run())


def test_version_vote_timeout_ignores_late_reply(monkeypatch):
    """A delayed yes from the first check must not admit the next one."""
    from unittest.mock import Mock

    executor = mod.MPExecutor.__new__(mod.MPExecutor)
    executor.comm_buf = Mock()
    reader, writer = mp.Pipe(duplex=False)
    executor._version_readers = [reader]
    try:
        monkeypatch.setattr(mod, '_VERSION_VOTE_TIMEOUT', .05)
        with pytest.raises(TimeoutError, match='worker 0'):
            executor._check_version('old')
        old = executor.comm_buf.send.call_args.args[0]['version_vote_id']
        writer.send((old, True))
        executor.comm_buf.send.side_effect = lambda cmd, *a, **kw: writer.send((cmd['version_vote_id'], False))
        assert not executor._check_version('new')
        with pytest.raises(ValueError, match='dedicated'):
            executor.collective_rpc('can_reuse_weight_version')
        with pytest.raises(ValueError, match='dedicated'):
            asyncio.run(executor.collective_rpc_async('can_reuse_weight_version'))
    finally:
        writer.close()
        reader.close()


def _sleep_worker(rank, comm_notifier, comm_name, ret_notifier, ret_name, output_notifier,
                  output_name, waiting, entered, resume):
    comm = mod.SharedBuffer(rank, comm_notifier, comm_name)
    replies = mod.SharedBuffer(-1, ret_notifier, ret_name)
    output = mod.SharedBuffer(-1, output_notifier, output_name) if rank == 0 else None

    class Worker:
        async def get_outputs(self):
            waiting.set()
            return await ready.get()

        async def sleep_admission_error(self, level):
            if level == 4:
                entered.set()
                assert await asyncio.to_thread(resume.wait, 5)
                return 'old admission'
            return 'refused' if rank == 1 and level == 3 else None

        async def sleep(self, level):
            if rank == 1 and level == 3:
                raise ValueError('offload failed')

        def wakeup(self, tags):
            if rank == 1 and tags == ['weights']:
                raise mod.WakeConflict('weights unavailable')
            if rank == 1 and tags is None:
                raise RuntimeError('wake failed')
            if output is not None and tags == ['kv_cache']:
                ready.put_nowait({'tokens': [42]})

        def get_checkpoint_engine_status(self):
            return {'rank': rank}

        def stop_test(self):
            raise SystemExit(0)

    ready = asyncio.Queue()
    proc = object.__new__(mod.ExecutorProc)
    try:
        asyncio.run(proc._main_loop_impl(rank, comm, replies, Worker(), output))
    finally:
        for buf in (comm, replies, output):
            if buf is not None:
                buf.shm.close()


def test_sleep_control_and_output_use_independent_replies():
    ctx = mp.get_context('spawn')
    executor = object.__new__(mod.MPExecutor)
    executor._control = mod.ThreadPoolExecutor(max_workers=1)
    executor.device_type = 'cuda'
    executor.comm_buf = mod.SharedBuffer(-1, mod.Notifier(2, ctx))
    executor.ret_bufs = [mod.SharedBuffer(0, mod.Notifier(1, ctx)) for _ in range(2)]
    executor.output_buf = mod.SharedBuffer(0, mod.Notifier(1, ctx))
    waiting, entered, resume = (ctx.Event() for _ in range(3))
    children = []
    for rank, buf in enumerate(executor.ret_bufs):
        child = ctx.Process(target=_sleep_worker, args=(
            rank, executor.comm_buf.notifier, executor.comm_buf.name(), buf.notifier, buf.name(),
            executor.output_buf.notifier, executor.output_buf.name(), waiting, entered, resume))
        child.start()
        children.append(child)

    async def scenario():
        executor.remote_outs = asyncio.Queue()
        prefetch = asyncio.create_task(executor._prefetch_outputs())
        try:
            assert await asyncio.to_thread(waiting.wait, 15)
            assert await executor.sleep_admission_error(1) == [None, None]
            assert await executor.sleep_admission_error(3) == [None, 'refused']
            # The cancelled request still owns every unread rank reply. A sync
            # status query and a fresh async admission must each get their own.
            delayed = asyncio.create_task(executor.sleep_admission_error(4))
            assert await asyncio.to_thread(entered.wait, 5)
            delayed.cancel()
            with pytest.raises(asyncio.CancelledError):
                await delayed
            status = asyncio.create_task(asyncio.to_thread(executor.get_checkpoint_engine_status))
            retry = asyncio.create_task(executor.sleep_admission_error(1))
            await asyncio.sleep(.05)
            assert not status.done() and not retry.done()
            resume.set()
            assert await status == [{'rank': 0}, {'rank': 1}]
            assert await retry == [None, None]
            assert executor.remote_outs.empty()
            with pytest.raises(RuntimeError, match='rank 1: offload failed'):
                await executor.sleep(3)
            await executor.sleep(1)
            with pytest.raises(mod.WakeConflict, match='rank 1: weights unavailable'):
                await asyncio.to_thread(executor.wakeup, ['weights'])
            with pytest.raises(RuntimeError, match='rank 1: wake failed') as err:
                await asyncio.to_thread(executor.wakeup)
            assert type(err.value) is RuntimeError
            await asyncio.to_thread(executor.wakeup, ['kv_cache'])
            assert await executor.get_output_async() == {'tokens': [42]}
            assert executor.remote_outs.empty()
        finally:
            prefetch.cancel()
            await asyncio.gather(prefetch, return_exceptions=True)
            executor.output_buf.notifier.close()
            await executor.collective_rpc_async('stop_test', return_mask=0)

    try:
        asyncio.run(asyncio.wait_for(scenario(), 25))
    finally:
        executor._control.shutdown()
        for child in children:
            child.join(timeout=5)
            assert child.exitcode == 0
        for buf in (executor.comm_buf, *executor.ret_bufs, executor.output_buf):
            buf.close()
