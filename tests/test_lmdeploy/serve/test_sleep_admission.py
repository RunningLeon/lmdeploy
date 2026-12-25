# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.core.async_engine import AsyncEngine
from lmdeploy.serve.openai.endpoints.management import register
from lmdeploy.serve.utils.server_utils import EngineSleepingMiddleware


@pytest.mark.parametrize(('path', 'sleeping'), [('/sleep', True), ('/sleep?level=1', True), ('/sleep?level=2', True)])
def test_partial_wake_rejects_sleep_without_aborting_sessions(path, sleeping):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.backend_config = PytorchEngineConfig()
    engine.is_sleeping = sleeping
    engine.sleeping_tags = {'kv_cache'} if sleeping else set()
    engine.epoch = 7
    engine.session_mgr = SimpleNamespace(async_abort_all=AsyncMock())
    from lmdeploy.pytorch.engine.engine import Engine

    backend = object.__new__(Engine)
    backend._sleeping_tags, backend._initial_offload_pending = engine.sleeping_tags.copy(), False
    backend.sleep = AsyncMock()
    engine.engine = backend
    app = FastAPI()
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    app.include_router(router)
    app.add_middleware(EngineSleepingMiddleware, is_sleeping=lambda: engine.is_sleeping)

    @app.post('/generate')
    def admitted():
        return {}

    with TestClient(app) as client:
        assert client.post(path, json={}).status_code == 400
        assert client.get('/is_sleeping').json() == {'is_sleeping': sleeping}
        assert client.post('/generate', json={}).status_code == (503 if sleeping else 200)
    assert engine.sleeping_tags == ({'kv_cache'} if sleeping else set())
    assert engine.epoch == 7
    engine.session_mgr.async_abort_all.assert_not_awaited()
    engine.engine.sleep.assert_not_awaited()


def test_empty_init_accepts_first_offload():
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.backend_config = PytorchEngineConfig(empty_init=True)
    engine.is_sleeping = True
    engine.sleeping_tags = {'weights', 'kv_cache'}
    engine.engine = SimpleNamespace(reserve_sleep=AsyncMock(return_value=None), sleep=AsyncMock())
    engine.stop_all_session = AsyncMock()
    asyncio.run(engine.sleep(2))
    engine.engine.sleep.assert_awaited_once_with(2, ANY)
    engine.stop_all_session.assert_not_awaited()
    assert engine.is_sleeping and engine.sleeping_tags == {'weights', 'kv_cache'}


def test_registered_pd_rejected_before_any_session_side_effect():
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.engine.model_agent import BaseModelAgent
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase
    from lmdeploy.serve.core.exceptions import RequestError

    worker = object.__new__(BaseModelAgent)
    worker._init_weight_sync(pools=object())
    worker.memdecode_agent = None
    worker.pd_runtime = None
    worker.cache_engine = SimpleNamespace(migration_backend_impl=object())
    engine = object.__new__(Engine)
    engine._sleeping_tags, engine._initial_offload_pending = set(), False
    engine.executor = SimpleNamespace(
        sleep_admission_error=AsyncMock(side_effect=lambda level: [worker.sleep_admission_error(level)]))
    service = object.__new__(AsyncEngine)
    service.backend_config = PytorchEngineConfig()
    service.engine, service.sleeping_tags = engine, set()
    service.is_sleeping = False
    service.stop_all_session = AsyncMock()
    with pytest.raises(RequestError, match='still registered'):
        asyncio.run(service.sleep(2))
    service.stop_all_session.assert_not_awaited()
    assert not service.is_sleeping and not service.sleeping_tags and not engine._sleeping_tags
    assert worker._cycle.epoch == 0 and worker._cycle.phase is SleepWakePhase.ACTIVE


@pytest.mark.parametrize('denied', [True, False])
def test_async_vote_blocks_competing_sleep_and_wakeup_without_voting_twice(denied):
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.serve.core.exceptions import RequestError

    async def scenario():
        entered, resume = asyncio.Event(), asyncio.Event()

        async def vote(level):
            entered.set()
            await resume.wait()
            return ['rank veto' if denied else None]

        engine = object.__new__(Engine)
        engine._sleeping_tags, engine._initial_offload_pending = set(), False
        engine.executor = SimpleNamespace(sleep_admission_error=AsyncMock(side_effect=vote))
        engine._offload = AsyncMock()
        service = object.__new__(AsyncEngine)
        service.backend_config = PytorchEngineConfig()
        service.engine, service.sleeping_tags = engine, set()
        service.is_sleeping = False
        service.stop_all_session = AsyncMock()

        pending = asyncio.create_task(service.sleep(2))
        await entered.wait()
        assert not service.is_sleeping and not service.sleeping_tags and not engine._sleeping_tags
        service.stop_all_session.assert_not_called()
        with pytest.raises(RequestError):
            service.wakeup()
        with pytest.raises(RequestError):
            await service.sleep(1)
        with pytest.raises(ValueError):
            await engine.sleep(1)
        resume.set()
        if denied:
            with pytest.raises(RequestError, match='rank veto'):
                await pending
            service.stop_all_session.assert_not_called()
            engine._offload.assert_not_awaited()
            assert not service.is_sleeping
        else:
            await pending
            service.stop_all_session.assert_awaited_once()
            engine._offload.assert_awaited_once_with(2)
            assert service.is_sleeping
        assert not service._sleep_client.task and engine._sleep_reservation is None
        engine.executor.sleep_admission_error.assert_awaited_once_with(2)

    asyncio.run(scenario())


def test_standalone_engine_reservation_is_single_use_and_level_bound():
    from lmdeploy.pytorch.engine.engine import Engine

    async def scenario():
        engine = object.__new__(Engine)
        engine._sleeping_tags, engine._initial_offload_pending = set(), False
        vote = AsyncMock(return_value=[None])
        engine.executor = SimpleNamespace(sleep_admission_error=vote)
        engine._offload = AsyncMock()
        assert await engine.reserve_sleep(2, 'ticket') is None
        await engine.release_sleep_reservation('unrelated')
        with pytest.raises(ValueError, match='Invalid'):
            await engine.sleep(1, 'ticket')
        await engine.sleep(2, 'ticket')
        with pytest.raises(ValueError, match='Invalid'):
            await engine.sleep(2, 'ticket')
        vote.assert_awaited_once_with(2)
        await engine.sleep(1)
        assert vote.await_count == 2
    asyncio.run(scenario())


def test_client_disconnect_does_not_strand_a_sleep_reservation():
    from lmdeploy.pytorch.engine.engine import Engine

    async def scenario():
        entered, resume = asyncio.Event(), asyncio.Event()

        async def stop_sessions():
            entered.set()
            await resume.wait()

        engine = object.__new__(Engine)
        engine._sleeping_tags, engine._initial_offload_pending = set(), False
        engine.executor = SimpleNamespace(sleep_admission_error=AsyncMock(return_value=[None]))
        engine._offload = AsyncMock()
        service = object.__new__(AsyncEngine)
        service.backend_config = PytorchEngineConfig()
        service.engine, service.sleeping_tags = engine, set()
        service.is_sleeping = False
        service.stop_all_session = stop_sessions
        pending = asyncio.create_task(service.sleep(2))
        await entered.wait()
        transition = service._sleep_client.task
        pending.cancel()
        await asyncio.sleep(0)
        assert engine._sleep_reservation is not None
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await transition
        assert engine._sleep_reservation is None and not service._sleep_client.task
        engine._offload.assert_awaited_once_with(2)
        engine.executor.sleep_admission_error.assert_awaited_once_with(2)

    asyncio.run(scenario())


def test_direct_refit_reports_invalid_input_without_worker_traceback():
    def reject(request):
        raise ValueError('private worker trace\nMissing checkpoint weight: mtp.fc.weight')

    app, router = FastAPI(), APIRouter()
    register(router, SimpleNamespace(async_engine=SimpleNamespace(engine=SimpleNamespace(update_params=reject))))
    app.include_router(router)
    with TestClient(app) as client:
        result = client.post('/update_weights', json={'serialized_named_tensors': [], 'finished': True})
    assert result.status_code == 400
    assert 'mtp.fc.weight' in result.text and 'private worker trace' not in result.text


def _restore_transport(proxy, engine):
    # Restore delivery on the same client connection; keep any outstanding ticket.
    proxy.reserve_sleep = engine.reserve_sleep
    proxy.release_sleep_reservation = engine.release_sleep_reservation
    proxy.sleep = engine.sleep


def _service_with_vote(vote):
    from lmdeploy.pytorch.engine.engine import Engine

    engine = object.__new__(Engine)
    engine._sleeping_tags, engine._initial_offload_pending = set(), False
    engine.executor = SimpleNamespace(sleep_admission_error=vote)
    engine._offload = AsyncMock()
    service = object.__new__(AsyncEngine)
    service.backend_config, service.backend = PytorchEngineConfig(), 'pytorch'
    service.engine, service.sleeping_tags = engine, set()
    service.is_sleeping = False
    service.stop_all_session = AsyncMock()
    return service, engine


@pytest.mark.parametrize('fail_drain', [False, True])
def test_repeated_waiter_cancel_during_real_session_drain(fail_drain):
    from unittest.mock import Mock

    from httpx import ASGITransport, AsyncClient

    from lmdeploy.serve.managers.session_manager import SessionManager

    async def scenario():
        entered, resume = asyncio.Event(), asyncio.Event()
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        async def abort():
            entered.set()
            await resume.wait()
        service.epoch, service.session_mgr = 0, SessionManager()
        service.session_mgr.sessions = {1: SimpleNamespace(async_abort=abort, _handle=object())}
        async def drain():
            await AsyncEngine.stop_all_session(service)
            if fail_drain:
                raise RuntimeError('pre-offload drain failed')
        service.stop_all_session = drain
        async def offload(level):
            engine._sleeping_tags.update(('weights', 'kv_cache'))
        engine._offload = AsyncMock(side_effect=offload)
        engine._engine_loop = None
        engine.executor.wakeup, engine._unblock_new_inputs = Mock(), Mock()
        app = FastAPI()
        @app.post('/generate')
        def generate():
            return {}
        app.add_middleware(EngineSleepingMiddleware, is_sleeping=lambda: service.inference_paused)
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            async def status():
                return (await client.post('/generate')).status_code
            waiter = asyncio.create_task(service.sleep(2))
            await entered.wait()
            owned = service._sleep_client.task
            waiter.cancel()
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert await status() == 503 and not service.is_sleeping and not service.sleeping_tags
            assert service.epoch == 1 and not owned.done()
            resume.set()
            if fail_drain:
                with pytest.raises(RuntimeError, match='drain failed'):
                    await owned
                engine._offload.assert_not_called()
            else:
                await owned
                engine._offload.assert_awaited_once()
                assert await status() == 503 and service.sleeping_tags == engine._sleeping_tags
                service.wakeup()
            assert await status() == 200 and engine._sleep_reservation is None
            service.stop_all_session = AsyncMock()
            await service.sleep(1)
            assert service.is_sleeping and engine._offload.await_count == (1 if fail_drain else 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('during_vote', [False, True])
def test_lost_vote_ack_reconciles_exact_reservation(during_vote):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        async def vote(level):
            entered.set()
            await finish.wait()
            return [None]
        service, engine = _service_with_vote(vote)
        rpc = []
        async def lose_reply(level, ticket):
            rpc.append(asyncio.create_task(engine.reserve_sleep(level, ticket)))
            await entered.wait()
            if not during_vote:
                finish.set()
                assert await rpc[0] is None
            raise TimeoutError('admission acknowledgement lost')
        releasing = asyncio.Event()
        async def release(ticket):
            releasing.set()
            await engine.release_sleep_reservation(ticket)
            await engine.release_sleep_reservation(ticket)
        service.engine = SimpleNamespace(reserve_sleep=lose_reply, release_sleep_reservation=release)
        task = asyncio.create_task(service.sleep(2))
        await releasing.wait()
        if during_vote:
            assert await engine.reserve_sleep(1, 'another') is not None
            finish.set()
        with pytest.raises(TimeoutError, match='acknowledgement lost'):
            await task
        if during_vote:
            assert await rpc[0] == 'Sleep reservation was released'
        engine._offload.assert_not_called()
        service.stop_all_session.assert_not_called()
        assert not service.inference_paused and engine._sleep_reservation is None
        _restore_transport(service.engine, engine)
        await service.sleep(1)
        engine._offload.assert_awaited_once_with(1)
    asyncio.run(scenario())


def test_cold_retry_after_unspent_dispatch():
    async def scenario():
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        engine._initial_offload_pending = service._initial_offload_pending = service.is_sleeping = True
        engine._sleeping_tags = service.sleeping_tags = {'weights', 'kv_cache'}
        proxy = SimpleNamespace(reserve_sleep=engine.reserve_sleep,
                                release_sleep_reservation=engine.release_sleep_reservation,
                                sleep=AsyncMock(side_effect=TimeoutError('dispatch')))
        service.engine = proxy
        with pytest.raises(TimeoutError, match='dispatch'):
            await service.sleep(2)
        assert service._initial_offload_pending and service._sleep_client.pending_release is None
        proxy.sleep = engine.sleep
        await service.sleep(2)
        engine._offload.assert_awaited_once_with(2)
        assert not service._initial_offload_pending
    asyncio.run(scenario())


def test_offload_ack_loss_does_not_reopen_inference():
    async def scenario():
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        async def lose_reply(level, ticket):
            await engine.sleep(level, ticket)
            raise TimeoutError('offload acknowledgement lost')
        service.engine = SimpleNamespace(reserve_sleep=engine.reserve_sleep, sleep=lose_reply,
                                         release_sleep_reservation=engine.release_sleep_reservation)
        with pytest.raises(TimeoutError):
            await service.sleep(2)
        assert service.inference_paused and service.sleeping_tags == {'weights', 'kv_cache'}
        assert engine._sleep_reservation is None
        engine._offload.assert_awaited_once()
    asyncio.run(scenario())


def test_retry_after_lost_reservation_and_release_reply():
    async def scenario():
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        async def lost(level, ticket):
            assert await engine.reserve_sleep(level, ticket) is None
            raise TimeoutError('admission')
        async def failed_release(ticket):
            raise TimeoutError('release')
        service.engine = SimpleNamespace(reserve_sleep=lost, release_sleep_reservation=failed_release)
        with pytest.raises(TimeoutError, match='release'):
            await service.sleep(2)
        assert service._sleep_client.pending_release == (engine._sleep_reservation.ticket, None)
        _restore_transport(service.engine, engine)
        await service.sleep(2)
        assert service._sleep_client.pending_release is None and engine._sleep_reservation is None
        engine._offload.assert_awaited_once()
    asyncio.run(scenario())


def test_lost_sleep_dispatch_with_unspent_mp_ticket_reopens_admission():
    from lmdeploy.pytorch.engine.mp_engine.base import MPEngine
    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase

    async def scenario():
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        worker = EngineWorkerBase.__new__(EngineWorkerBase)
        worker.engine = engine
        class Proxy:
            reserve_sleep = MPEngine.reserve_sleep
            release_sleep_reservation = MPEngine.release_sleep_reservation

            async def _collective_rpc_async(self, name, *args):
                return await getattr(worker, name)(*args)

            async def sleep(self, level, ticket):
                raise TimeoutError('sleep request never delivered')
        service.engine = Proxy()
        with pytest.raises(TimeoutError, match='never delivered'):
            await service.sleep(2)
        assert not service.inference_paused and not service.sleeping_tags
        engine._offload.assert_not_called()
        assert engine._sleep_reservation is None
        _restore_transport(service.engine, engine)
        await service.sleep(1)
        engine._offload.assert_awaited_once_with(1)
    asyncio.run(scenario())


@pytest.mark.parametrize('cold', [False, True])
@pytest.mark.parametrize('committed', [False, True])
def test_retry_reconciles_lost_dispatch_and_release(cold, committed):
    from lmdeploy.serve.core.exceptions import RequestError

    async def scenario():
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        tags = {'weights', 'kv_cache'}
        engine._initial_offload_pending = service.is_sleeping = cold
        engine._sleeping_tags = service.sleeping_tags = tags.copy() if cold else set()

        async def offload(level):
            engine._initial_offload_pending = False
            engine._sleeping_tags = tags.copy()
        engine._offload.side_effect = offload

        async def lose(level, ticket):
            if committed:
                await engine.sleep(level, ticket)
            raise TimeoutError('sleep RPC')
        service.engine = SimpleNamespace(reserve_sleep=engine.reserve_sleep, sleep=lose,
                                         release_sleep_reservation=AsyncMock(side_effect=TimeoutError('release RPC')))
        with pytest.raises(TimeoutError, match='release RPC'):
            await service.sleep(2)
        assert service.inference_paused and service.sleeping_tags == tags
        assert engine._offload.await_count == int(committed)
        _restore_transport(service.engine, engine)
        if committed:
            with pytest.raises(RequestError, match='active wake/update cycle'):
                await service.sleep(2)
        else:
            async def vote(level):
                assert service.inference_paused == cold
                return [None]
            engine.executor.sleep_admission_error.side_effect = vote
            await service.sleep(2)
        assert service._sleep_client.pending_release is None and service.inference_paused
        assert service.sleeping_tags == engine._sleeping_tags == tags
        engine._offload.assert_awaited_once_with(2)
    asyncio.run(scenario())


@pytest.mark.parametrize(('success', 'wake_first'), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('transport', ['ipc', 'distributed'])
def test_cancelled_cold_waiter_does_not_own_weight_readiness(success, wake_first, transport):
    from unittest.mock import Mock

    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakeCycle
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromDistributedRequest, UpdateWeightsFromIPCRequest

    async def exercise():
        entered, release, returned = asyncio.Event(), asyncio.Event(), asyncio.Event()
        cycle = SleepWakeCycle(empty_init=True)

        async def update(*_):
            try:
                with cycle.updating('ce' if transport == 'ipc' else 'distributed', '0', lambda _: object()):
                    entered.set()
                    await release.wait()
                    if not success:
                        raise ValueError('incomplete checkpoint')
                    cycle.commit()
                if wake_first:
                    api.wakeup(['kv_cache'])  # Worker has committed; driver has not received its reply.
                    assert api.inference_paused
                return True, 'ok'
            except ValueError as exc:
                return False, str(exc)
            finally:
                returned.set()

        def wake(tags):
            cycle.wake(tags, None, None, draft_cache=lambda: None, layout=lambda: (), shared_commit_pending=False,
                       binding=lambda: None, retire_graphs=Mock(), release_graph_resources=Mock(),
                       restore_workspace=Mock(), rebind_cache=Mock(), warmup=Mock())

        backend = Engine.__new__(Engine)
        setattr(backend, f'update_weights_from_{transport}', update)
        backend.executor = SimpleNamespace(wakeup=wake)
        backend._sleep_reservation = backend._engine_loop = None
        backend._sleeping_tags = {'weights', 'kv_cache'}
        backend._unblock_new_inputs = Mock()
        api = AsyncEngine.__new__(AsyncEngine)
        api.engine, api.backend, api.backend_config = backend, 'pytorch', PytorchEngineConfig(empty_init=True)
        api.is_sleeping, api.sleeping_tags = True, backend._sleeping_tags.copy()
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=api))
        endpoint = next(r.endpoint for r in router.routes
                        if r.path == f'/update_weights_from_{transport}' and 'POST' in r.methods)
        if transport == 'ipc':
            request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'socket'})
        else:
            request = UpdateWeightsFromDistributedRequest(names=[], shapes=[], dtypes=[], group_name='train',
                                                          finished=True)
        waiter = asyncio.create_task(endpoint(request))
        await asyncio.wait_for(entered.wait(), 2)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not returned.is_set() and api.inference_paused
        release.set()
        await asyncio.wait_for(returned.wait(), 2)
        if not wake_first:
            assert api.sleeping_tags == backend._sleeping_tags == ({'kv_cache'} if success else {'weights', 'kv_cache'})
            assert api.inference_paused
        if success:
            if not wake_first:
                api.wakeup(['kv_cache'])
            assert not api.inference_paused and not api.sleeping_tags and not backend._sleeping_tags
            backend._unblock_new_inputs.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match='Incomplete weight update'):
                api.wakeup(['kv_cache'])
            assert api.inference_paused
            backend._unblock_new_inputs.assert_not_called()

    asyncio.run(exercise())


def test_next_sleep_waits_for_receipt_but_not_for_later_buckets():
    async def exercise():
        in_update, publish, in_sleep, offload = (asyncio.Event() for _ in range(4))
        service, engine = _service_with_vote(AsyncMock(return_value=[None]))
        order = []

        async def delayed_reply():
            in_update.set()
            await publish.wait()
            order.append('old receipt')
            return True, 'ok'

        async def sleep(level):
            in_sleep.set()
            await offload.wait()
            order.append('new sleep')
            engine._sleeping_tags = {'weights', 'kv_cache'}

        async def new_bucket():
            assert engine._sleeping_tags == service.sleeping_tags == {'weights', 'kv_cache'}
            order.append('new bucket')
            return True, 'ok'

        engine._offload = sleep
        old = asyncio.create_task(service.receive_weight_update(delayed_reply, finished=True))
        await in_update.wait()
        old.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old
        sleeping = asyncio.create_task(service.sleep(2))
        await asyncio.sleep(0)
        assert service._sleep_client.task is not None
        new = asyncio.create_task(service.receive_weight_update(new_bucket, finished=False))
        await asyncio.sleep(0)
        engine.executor.sleep_admission_error.assert_not_called()
        publish.set()
        await asyncio.wait_for(in_sleep.wait(), 2)
        assert not new.done()
        offload.set()
        await asyncio.wait_for(asyncio.gather(sleeping, new), 2)
        assert order == ['old receipt', 'new sleep', 'new bucket']

    asyncio.run(exercise())


def test_duplicate_ce_table_rejected_before_sleep_queue_until_owner_finishes():
    from lmdeploy.serve.core.exceptions import RequestError
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def receive(request, reject_reason):
            assert not reject_reason
            calls.append(request)
            entered.set()
            await release.wait()
            return True, 'ok'

        service, engine = _service_with_vote(AsyncMock(return_value=['worker busy']))
        engine.update_weights_from_ipc = receive
        engine._sleeping_tags = {'kv_cache'}
        service.is_sleeping, service.sleeping_tags = True, {'kv_cache'}
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=service))
        post = next(r.endpoint for r in router.routes if 'POST' in r.methods and r.path == '/update_weights_from_ipc')
        table = {'GPU-0': 'socket0', 'GPU-1': 'socket1'}
        first = UpdateWeightsFromIPCRequest(zmq_handles=table)
        same = UpdateWeightsFromIPCRequest(zmq_handles=dict(reversed(table.items())))
        owner = asyncio.create_task(post(first))
        await asyncio.wait_for(entered.wait(), 2)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner  # The service, not this waiter, still owns the sockets.
        sleeping = asyncio.create_task(service.sleep(2))
        await asyncio.sleep(0)
        assert service._sleep_client.task is not None
        try:
            duplicate = await asyncio.wait_for(post(same), 2)
            assert duplicate.status_code == 400 and b'already in progress' in duplicate.body
            assert calls == [first] and not sleeping.done()
        finally:
            release.set()
        with pytest.raises(RequestError):
            await sleeping
        assert (await post(same)).status_code == 200  # A fresh sender can reuse the addresses.
        assert calls == [first, same]

    asyncio.run(exercise())


@pytest.mark.parametrize('executor_name', ['uni', 'mp'])
def test_cuda_level2_requires_refit_executor(executor_name):
    from lmdeploy.pytorch.engine.executor.mp_executor import MPExecutor
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor

    cls = UniExecutor if executor_name == 'uni' else MPExecutor
    executor = cls.__new__(cls)
    executor.device_type = 'cuda'
    assert 'Ray executor' in asyncio.run(executor.sleep_admission_error(2))[0]


def test_rejected_wake_preserves_tags():
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import WakeConflict

    engine = AsyncEngine.__new__(AsyncEngine)
    engine.backend_config = PytorchEngineConfig()
    engine.is_sleeping, engine.sleeping_tags = True, {'weights', 'kv_cache'}

    def reject(tags):
        raise WakeConflict('Incomplete weight update')

    from lmdeploy.pytorch.engine.mp_engine.base import MPEngine
    from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineWorkerBase

    worker = EngineWorkerBase.__new__(EngineWorkerBase)
    worker.engine = SimpleNamespace(wakeup=reject)
    backend = MPEngine.__new__(MPEngine)
    backend._collective_rpc = lambda method, tags: getattr(worker, method)(tags)
    engine.engine = backend
    app, router = FastAPI(), APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post('/wakeup?tags=kv_cache', json={})
        assert response.status_code == response.json()['code'] == 409
        assert client.post('/wakeup?tags=typo', json={}).status_code == 400
    assert engine.is_sleeping and engine.sleeping_tags == {'weights', 'kv_cache'}
