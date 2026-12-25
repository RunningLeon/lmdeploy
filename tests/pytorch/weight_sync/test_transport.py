# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from lmdeploy.pytorch.models.checkpoint_schema import CheckpointSchema
from lmdeploy.pytorch.weight_sync.receipt import WeightUpdateReceipt
from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakeCycle, SleepWakePhase
from lmdeploy.pytorch.weight_sync.weight_update import WeightUpdater


def _target(cycle, worker_group=None):
    return SimpleNamespace(cycle=cycle, pools=object(), dist_ctx=SimpleNamespace(cpu_group=worker_group),
                           cache=None, store=SimpleNamespace(enabled=lambda _: False))


def test_ce_missing_post_hook_then_fresh_sender_reusing_socket(monkeypatch):
    from lmdeploy.pytorch.weight_sync import checkpoint_engine

    cycle = SleepWakeCycle(empty_init=True)
    updater = WeightUpdater()
    key = 'GPU-local'
    req = SimpleNamespace(zmq_handles={key: f'ipc://@checkpoint-engine-{key}-2.sock'})
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='local'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    rx = SimpleNamespace(Context=object, update_weights_from_ipc=lambda *args, **kwargs: None)
    monkeypatch.setattr(checkpoint_engine.importlib, 'import_module', lambda _: rx)
    model = torch.nn.Module()

    def update():
        updater.receipt = lambda *_: WeightUpdateReceipt(CheckpointSchema.build({'x': ((1,), torch.float32)}), None)
        updater.load = lambda _, op, weights: cycle.receipt.consume(weights)
        updater.finalize = lambda _, refresh, receipt, version=None: receipt.finish(model)
        return updater.update_checkpoint(req, _target(cycle), None, None)

    ok, message = update()
    assert not ok and 'Missing checkpoint-engine post-hook' in message
    assert cycle.phase is SleepWakePhase.FAILED
    # A fresh sender can reuse the address in the next cycle on this receiver.
    def complete(*args, run, post_hook, **kwargs):
        run([('x', torch.ones(1))])
        post_hook()

    rx.update_weights_from_ipc = complete
    cycle = SleepWakeCycle(empty_init=True)
    ok, message = update()
    assert ok, message
    assert cycle.phase is SleepWakePhase.WEIGHTS_READY


def test_ce_live_socket_table_has_only_one_consumer():
    from lmdeploy.pytorch.engine.engine import Engine

    async def exercise():
        entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls = []

        async def receive(_, request, reject_reason):
            calls.append(request)
            entered.set()
            await release.wait()
            finished.set()
            return True, 'ok'

        a = SimpleNamespace(_ipc_updates=set(), _run_weights_update=receive,
                            executor=SimpleNamespace(update_weights_from_ipc=object()))
        first = SimpleNamespace(zmq_handles={'GPU-a': 'a', 'GPU-b': 'b'})
        same = SimpleNamespace(zmq_handles=dict(reversed(first.zmq_handles.items())))
        caller = asyncio.create_task(Engine.update_weights_from_ipc(a, first))
        await asyncio.wait_for(entered.wait(), 2)
        ok, error = await asyncio.wait_for(Engine.update_weights_from_ipc(a, same), 2)
        assert not ok and 'already in progress' in error
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert not (await Engine.update_weights_from_ipc(a, same))[0]
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert await Engine.update_weights_from_ipc(a, same) == (True, 'ok')
        assert calls == [first, same]

    asyncio.run(exercise())


@pytest.mark.parametrize('finished', [False, True])
def test_external_update_cleanup_failure_keeps_kv_blocked(monkeypatch, finished):
    cycle = SleepWakeCycle(empty_init=True)
    updater = WeightUpdater()
    receiver = updater.broadcast
    receiver.groups['trainer'] = object()
    monkeypatch.setattr(receiver, 'receive', lambda request: [])

    def fail_cleanup():
        raise RuntimeError('injected CUDA cleanup failure')

    monkeypatch.setattr(torch.cuda, 'empty_cache', fail_cleanup)
    request = SimpleNamespace(weight_version=None, group_name='trainer', finished=finished)
    updater.receipt = lambda *_: object()
    updater.load = updater.finalize = lambda *_: None
    ok, message = updater.update_distributed(request, _target(cycle), None)
    assert not ok and 'injected CUDA cleanup failure' in message
    assert cycle.phase is SleepWakePhase.FAILED and not cycle.can_start()


def _external_buckets(rank, rendezvous, port):
    from lmdeploy.utils import FlattenedTensorBucket, init_custom_process_group

    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    name = 'trainer-to-model'
    tensors = [(n, torch.arange(size, device=rank, dtype=torch.float32) + base)
               for n, size, base in [('q', 4, 1), ('k', 3, 7)]]
    cfg = SimpleNamespace(weight_version=None, group_name=name, master_address='127.0.0.1', master_port=port,
                          world_size=2,
                          rank_offset=1, backend='nccl')
    updater = WeightUpdater()
    receiver = updater.broadcast
    if rank == 0:
        pg = init_custom_process_group('nccl', init_method=f'tcp://127.0.0.1:{port}', world_size=2,
                                       rank=0, group_name=name, timeout=timedelta(seconds=30))
    else:
        assert receiver.open(cfg, local_rank=0)[0]
        cycle = SleepWakeCycle(empty_init=True)
        model = torch.nn.Module()
        schema = {n: (tuple(t.shape), t.dtype) for n, t in tensors}
        applied = {}

        def load(_, op, weights):
            cycle.receipt.consume(weights)
            applied.update(weights)

        updater.receipt = lambda *_: WeightUpdateReceipt(CheckpointSchema.build(schema), None)
        updater.load = load
        updater.finalize = lambda _, refresh, receipt, version=None: receipt.finish(model)

    try:
        for fmt, weights, finished in [('flattened_bucket', tensors[:1], False), ('named', tensors[1:], False),
                                       ('named', [], True)]:
            if rank == 0:
                if fmt == 'flattened_bucket':
                    dist.broadcast(FlattenedTensorBucket(named_tensors=weights).get_flattened_tensor(), src=0, group=pg)
                else:
                    for _, value in weights:
                        dist.broadcast(value, src=0, group=pg)
            else:
                req = SimpleNamespace(weight_version=None, group_name=name, names=[n for n, _ in weights],
                                      dtypes=['float32'] * len(weights),
                                      shapes=[t.shape for _, t in weights], load_format=fmt, finished=finished)
                result = updater.update_distributed(req, _target(cycle), None)
                assert result[0], result[1]
                assert cycle.phase is (SleepWakePhase.WEIGHTS_READY if finished else SleepWakePhase.UPDATING_WEIGHTS)
        if rank == 1:
            assert all(torch.equal(applied[n], t) for n, t in tensors)
        dist.barrier()
    finally:
        if rank == 0:
            dist.destroy_process_group(pg)
        else:
            assert receiver.close(cfg)[0]
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two allowed GPUs')
def test_external_nccl_weight_buckets(tmp_path):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(_external_buckets, args=((tmp_path / 'rendezvous').as_uri(), port),
                                nprocs=2, join=True)


def _one_bad_receiver(rank, init_method):
    # Both inference ranks really participate in NCCL receive; rank 0 doubles
    # as the broadcast source so this fault test needs only two GPUs.
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method=init_method, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    nccl = dist.new_group(backend='nccl', timeout=timedelta(seconds=30))
    try:
        updater, cycle = WeightUpdater(), SleepWakeCycle(empty_init=True)
        receiver = updater.broadcast
        receiver.groups['external'] = nccl
        finalized = []
        request = SimpleNamespace(weight_version=None, group_name='external', names=['w'], dtypes=['float32'],
                                  shapes=[[2]],
                                  load_format=None, finished=True)

        def load(_, op, weights):
            assert weights[0][1].is_cuda
            if rank == 1:
                raise ValueError('injected local loader failure')

        updater.receipt = lambda *_: object()
        updater.load = load
        updater.finalize = lambda *args: finalized.append(args)
        ok, message = updater.update_distributed(request, _target(cycle, dist.group.WORLD), None)
        assert not ok and not finalized and 'rank 1: ValueError: injected' in message
        assert cycle.phase is SleepWakePhase.FAILED
        messages = [None, None]
        dist.all_gather_object(messages, message)
        assert messages[0] == messages[1]
    finally:
        dist.destroy_process_group(nccl)
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two allowed GPUs')
def test_final_nccl_write_failure_reaches_both_inference_ranks(tmp_path):
    torch.multiprocessing.spawn(_one_bad_receiver, args=((tmp_path / 'store').as_uri(),), nprocs=2)


@pytest.mark.parametrize('fault', [None, 'inconsistent', 'post_hook', 'ack'])
def test_ce_ack_precedes_commit_and_rejections_drain(monkeypatch, fault):
    from lmdeploy.pytorch.weight_sync import checkpoint_engine

    updater, cycle = WeightUpdater(), SleepWakeCycle(empty_init=True)
    request = SimpleNamespace(zmq_handles={'GPU-dev': 'ipc://@checkpoint-engine-GPU-dev-9.sock'})
    if fault == 'inconsistent':
        request.zmq_handles['GPU-other'] = 'ipc://@checkpoint-engine-GPU-other-1.sock'
    target = _target(cycle)
    events = []
    model = torch.nn.Module()
    updater.receipt = lambda *_: WeightUpdateReceipt(CheckpointSchema.build({'x': ((1,), torch.float32)}), None)

    def load(_, op, weights):
        events.append('load')
        cycle.receipt.consume(weights)
    updater.load = load

    def finalize(_, refresh, receipt):
        events.append('finalize')
        if fault == 'post_hook':
            raise RuntimeError('post failure')
        receipt.finish(model)
    updater.finalize = finalize

    def wire(ctx, handle, *, run, post_hook, device_id):
        if fault == 'inconsistent':
            with pytest.raises(RuntimeError, match='Inconsistent'):
                run([('x', torch.ones(1))])
        else:
            run([('x', torch.ones(1))])
        post_hook()
        assert cycle.phase is not SleepWakePhase.WEIGHTS_READY
        events.append('ack')
        if fault == 'ack':
            raise RuntimeError('lost final ACK')

    modules = {'zmq': SimpleNamespace(Context=object), 'checkpoint_engine.worker':
               SimpleNamespace(update_weights_from_ipc=wire)}
    monkeypatch.setattr(checkpoint_engine.importlib, 'import_module', modules.__getitem__)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='dev'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    ok, msg = updater.update_checkpoint(request, target, None, None)
    assert events == (['ack'] if fault == 'inconsistent' else ['load', 'finalize', 'ack'])
    assert ok is (fault is None), msg
    assert cycle.phase is {None: SleepWakePhase.WEIGHTS_READY, 'inconsistent': SleepWakePhase.WEIGHTS_MAPPED,
                           'post_hook': SleepWakePhase.FAILED, 'ack': SleepWakePhase.FAILED}[fault]


def test_flattened_receive_allocates_one_wire_buffer(monkeypatch):
    from lmdeploy.pytorch.weight_sync.external_broadcast import ExternalBroadcastReceiver

    receiver = ExternalBroadcastReceiver()
    receiver.groups['xt'] = object()
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    allocated = []
    empty = torch.empty
    def allocate(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        allocated.append(tensor)
        return tensor
    monkeypatch.setattr(torch, 'empty', allocate)
    monkeypatch.setattr(dist, 'broadcast', lambda tensor, **_: tensor.copy_(torch.arange(7)))
    req = SimpleNamespace(weight_version=None, group_name='xt', load_format='flattened_bucket',
                          names=['scalar', 'empty', 'matrix'],
                          shapes=[[], [2, 0], [2, 3]], dtypes=['float32'] * 3)
    received = receiver.receive(req)
    assert len(allocated) == 1
    assert [(n, list(v.shape)) for n, v in received] == list(zip(req.names, req.shapes))
    assert received[2][1].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert all(v.untyped_storage().data_ptr() == allocated[0].data_ptr() for _, v in received)
    req.dtypes[1] = 'int32'
    with pytest.raises(ValueError, match='single dtype'):
        receiver.receive(req)
    assert len(allocated) == 1
