# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.model_agent import BaseModelAgent
from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakeupState


def _worker():
    agent = object.__new__(BaseModelAgent)
    agent._init_weight_sync()
    agent.state_cache_engine = agent.pd_runtime = None
    agent.all_context = nullcontext
    agent.memdecode_agent = agent.model_config = agent.dist_ctx = agent.cache_config = agent.kv_connector = None
    return agent


@pytest.mark.parametrize('state', ['OFFLOADED', 'WEIGHTS_MAPPED', 'UPDATING_WEIGHTS', 'FAILED'])
def test_incomplete_worker_cannot_map_kv(state):
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    agent = _worker()
    agent._pools = object()
    agent.cache_engine = object()
    agent._cycle.phase = SleepWakePhase[state]
    agent._cycle.epoch = 1
    agent._cycle.transfer = None
    agent._cycle.control = None
    # There is intentionally no cache or allocator: rejection must precede either access.
    with pytest.raises(RuntimeError, match='Incomplete weight update'):
        agent.wakeup(['kv_cache'])


def test_refit_uses_worker_local_expert_ownership():

    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.experts = torch.nn.Linear(1, 1)
    model.layer.experts.expert_list = [3]  # not a contiguous partition based on rank
    agent = _worker()
    agent._cycle.phase = SleepWakePhase.WEIGHTS_MAPPED
    agent.dist_config = SimpleNamespace(ep=2)
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    from lmdeploy.pytorch.models.checkpoint_schema import model_schema
    agent._updater.schema = model_schema(model, {key: ((1,), torch.float32)
                                 for key in ['shared', 'layer.experts.3.weight', 'layer.experts.0.weight']})
    receipt = agent._cycle.begin('direct', 'v1', lambda kind: agent._updater.receipt(agent._update_target(), kind))
    with pytest.raises(RuntimeError):
        agent._cycle.begin('distributed', 'v1', lambda kind: agent._updater.receipt(agent._update_target(), kind))
    receipt.consume([('shared', torch.ones(1)), ('layer.experts.3.weight', torch.ones(1))])
    receipt.finish(model)


def _exercise_group_preflight(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import Mock, patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    # Two independent DP frontends, each dispatching only to its local worker.
    # Gloo and the production preflight/phase transitions are real; simulate
    # asymmetric free HBM instead of filling the GPUs of a shared host.
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=20))
    try:
        from lmdeploy.pytorch.weight_sync.sleep_wakeup import (
            all_ranks_can_reuse_graph,
            require_stage_success,
        )

        group = dist.group.WORLD
        assert require_stage_success(group, 'preflight') is None
        assert all_ranks_can_reuse_graph(group, 'valid', graph_valid=True) is True
        assert all_ranks_can_reuse_graph(group, 'stale', graph_valid=(rank == 0)) is False
        # A graph decision must never consume a success/error vote as a bool.
        with pytest.raises(RuntimeError, match='operation or epoch'):
            if rank:
                require_stage_success(group, 'same-epoch')
            else:
                all_ranks_can_reuse_graph(group, 'same-epoch', graph_valid=True)
        with pytest.raises(RuntimeError, match='operation or epoch'):
            require_stage_success(group, f'epoch-{rank}')
        a = _worker()
        a.rank, a._cycle.control = rank, dist.group.WORLD
        # Rank 0 finishes both local consumers; rank 1 cannot retire its draft.
        # Even the successful rank must keep shared communication alive.
        release = Mock()
        a.patched_model = SimpleNamespace(retire_graphs=Mock(), release_communication=release)
        a.spec_agent = SimpleNamespace(retire_for_sleep=Mock(side_effect=RuntimeError('draft busy') if rank else None))
        a._cycle.capture_binding = original = object()
        with pytest.raises(RuntimeError, match='rank 1:.*draft busy'):
            a._cycle._retire(a.retire_sleep_graphs, a._release_graph_resources)
        a.patched_model.retire_graphs.assert_called_once_with()
        a.spec_agent.retire_for_sleep.assert_called_once_with()
        release.assert_not_called()
        assert a._cycle.capture_binding is original
        a.spec_agent.retire_for_sleep.side_effect = None
        a._cycle._retire(a.retire_sleep_graphs, a._release_graph_resources)
        release.assert_called_once_with()
        assert a._cycle.capture_binding is None
        a.dist_config = SimpleNamespace(dp=2)
        a._pools = Mock()
        a.cache_engine = SimpleNamespace(migration_backend_impl=object() if rank == 1 else None)
        assert asyncio.run(a.distributed_sleep_admission_error(2)) == 'KV migration backend is still registered'
        assert a._cycle.phase is SleepWakePhase.ACTIVE and a._cycle.epoch == 0
        a._cycle.epoch, a._cycle.transfer, a._cycle.phase = 1, ('ce', '1'), SleepWakePhase.WEIGHTS_READY
        a._cycle.recapture = False
        a._graph_binding = lambda: ()
        a._cycle.capture_binding = ()
        a.dist_config = SimpleNamespace(dp=2)
        a.state = SleepWakeupState(is_sleeping=True, to_wakeup=Mock())
        a.block_cache_plan = 'fixed'
        a.cache_config = SimpleNamespace(num_gpu_blocks=8, compact_state_capacity=None, num_state_caches=0)
        a.spec_agent = SimpleNamespace(cache_engine=None)
        a._cycle.cache_stamp = a._snapshot_kv_layout()
        a.cache_engine = SimpleNamespace(gpu_allocation=SimpleNamespace(pools=[]))
        a._pools = Mock()
        frontend = object.__new__(RayExecutor)
        frontend.device_type = 'cuda'
        frontend.update_configs = Mock(side_effect=AssertionError('wake cannot resize fixed KV'))
        frontend.collective_rpc = lambda method, args: a.wakeup(*args)

        with patch.object(torch.version, 'cuda', '12.8'), patch.object(torch.cuda, 'synchronize'):
            for fault, expected in [('hbm', 'Insufficient free HBM'), ('layout', 'layout changed'),
                                    ('store', 'full IPC weight commit')]:
                a._pools.require_capacity.side_effect = (
                    RuntimeError('Insufficient free HBM') if rank == 0 and fault == 'hbm' else None)
                a.cache_config.num_gpu_blocks = 7 if rank == 0 and fault == 'layout' else 8
                a._store.pending = rank == 0 and fault == 'store'
                with pytest.raises(RuntimeError, match=expected) as exc:
                    frontend.wakeup(['kv_cache'])
                messages = [None, None]
                dist.all_gather_object(messages, str(exc.value))
                assert messages[0] == messages[1] and 'rank 0' in messages[0]
                assert a._cycle.phase is SleepWakePhase.WEIGHTS_READY and a.state.is_sleeping
                a._pools.resume.assert_not_called()
            a._store.pending = False
            frontend.wakeup(['kv_cache'])
            frontend.update_configs.assert_not_called()
            a._pools.resume.assert_called_once_with('kv_cache')
            assert a._cycle.phase is SleepWakePhase.ACTIVE and not a.state.is_sleeping
    finally:
        dist.destroy_process_group()


def test_ray_fixed_kv_preflight_rejects_all_ranks_then_retries(tmp_path):
    torch.multiprocessing.spawn(_exercise_group_preflight, args=((tmp_path / 'gloo').as_uri(),), nprocs=2)


@pytest.mark.parametrize('offload_level', [None, 1, 2])
def test_empty_init_first_wake_allocates_kv_after_commit(offload_level):
    from unittest.mock import Mock

    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    a = _worker()
    a._cycle.phase, a._cycle.epoch, a._cycle.control, a._cycle.transfer = SleepWakePhase.WEIGHTS_MAPPED, 0, None, None
    a.rank, a.cache_engine = 0, None
    a._pools, a.build_cache_engine, a.warmup = Mock(), Mock(), Mock()
    a.patched_model = SimpleNamespace(get_model=lambda: object())
    a.spec_agent = SimpleNamespace(get_model=lambda: None)
    a.dist_config, a.state = SimpleNamespace(dp=1), SleepWakeupState(is_sleeping=True, to_sleep=Mock())
    a._cycle.level = 2  # No committed weights exist at cold startup.
    if offload_level:
        backup = {123: torch.tensor([7])}
        a._pools.save_model_state.return_value = backup.copy()
        asyncio.run(a.sleep(offload_level))
        a._pools.pause.assert_called_once_with('weights')
        assert a._cycle.phase is SleepWakePhase.OFFLOADED and a.state.is_sleeping
        with pytest.raises(RuntimeError, match='separate full update'):
            a.wakeup(['weights', 'kv_cache'])
        a._pools.require_capacity.side_effect = RuntimeError('Insufficient free HBM')
        with pytest.raises(RuntimeError, match='Insufficient'):
            a.wakeup(['weights'])
        a._pools.resume.assert_not_called()
        assert a._cycle.phase is SleepWakePhase.OFFLOADED
        a._pools.require_capacity.side_effect = None
    a.wakeup(['weights'])
    with pytest.raises(RuntimeError, match='Incomplete'):
        a.wakeup(['kv_cache'])
    a.build_cache_engine.assert_not_called()
    a._cycle.phase = SleepWakePhase.WEIGHTS_READY
    a.wakeup(['kv_cache'])
    a.build_cache_engine.assert_called_once_with(target_cache=None)
    a.warmup.assert_called_once()
    if offload_level:
        a._pools.resume.assert_called_once_with('weights')
        a._pools.restore_model_state.assert_called_once()
    else:
        a._pools.resume.assert_not_called()
    assert a._cycle.phase is SleepWakePhase.ACTIVE and not a.state.is_sleeping


@pytest.mark.parametrize('same_source', [False, True])
@pytest.mark.parametrize('local_draft', [False, True])
def test_mtp_receipt_uses_actual_sources_and_local_ownership(same_source, local_draft):

    from transformers import Qwen3_5MoeTextConfig

    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    def config(hidden):
        hf = Qwen3_5MoeTextConfig(hidden_size=hidden, head_dim=4, num_hidden_layers=1, num_attention_heads=4,
                                  num_key_value_heads=2, num_experts=2, moe_intermediate_size=8,
                                  shared_expert_intermediate_size=8, layer_types=['full_attention'],
                                  vocab_size=32, mtp_num_hidden_layers=1, dtype=torch.bfloat16)
        return SimpleNamespace(hf_config=hf, dtype=torch.bfloat16)

    private = 'mtp.fc.weight'
    target_config = config(16)
    draft_config = target_config if same_source else config(24)
    from lmdeploy.pytorch.models.qwen_checkpoint import draft_schema, target_schema

    class Target(torch.nn.Linear):
        get_checkpoint_weight_schema = target_schema

    class Draft(torch.nn.Linear):
        get_checkpoint_weight_schema = draft_schema

    main = Target(1, 1)
    draft = Draft(1, 1) if local_draft else None
    agent = _worker()
    spec = object.__new__(BaseSpecModelAgent)
    spec.method, spec._enabled = 'qwen3_5_mtp', True
    spec.model_config = draft_config
    spec.get_model = lambda: draft
    agent.spec_agent = spec
    agent.model_config, agent._updater.schema = target_config, None
    agent._updater.loaded = ({}, {})
    agent.patched_model = SimpleNamespace(get_model=lambda: main)
    agent.dist_config = SimpleNamespace(ep=1)

    def start():
        agent._cycle.phase = SleepWakePhase.WEIGHTS_MAPPED
        return agent._cycle.begin('ce', '7', lambda kind: agent._updater.receipt(agent._update_target(), kind))

    tx = start()
    schema = agent._updater.schema
    shapes = {k: v for k, v in schema.shapes.items() if k not in schema.coverage}
    assert shapes['model.embed_tokens.weight'][0] == (32, 16)
    h = draft_config.hf_config.hidden_size
    assert shapes.get(private) == (((h, 2 * h), torch.bfloat16) if local_draft else None)
    weights = [(n, torch.empty(shape, dtype=dt, device='meta'))
               for n, (shape, dt) in shapes.items()]
    tx.consume((n, t) for n, t in weights if n != private)
    if local_draft:
        with pytest.raises(ValueError, match='Missing.*mtp.fc.weight'):
            tx.finish(main, draft)
    else:
        tx.finish(main)
    tx = start()
    tx.consume(weights)
    tx.finish(main, draft)
    if local_draft:
        tx = start()
        tx.consume(weights)
        draft.weight = torch.nn.Parameter(draft.weight.clone())
        with pytest.raises(ValueError, match='Draft graph bindings'):
            tx.finish(main, draft)


def test_spec_sleep_retires_only_draft_graphs_in_its_context():
    from contextlib import contextmanager
    from unittest.mock import Mock

    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent

    spec = object.__new__(SpecModelAgent)
    events = []
    runner = Mock()
    runner.retire_graphs.side_effect = lambda: events.append('retire')
    spec.proposer, spec.cache_engine = SimpleNamespace(model=runner), object()

    draft_cache = spec.cache_engine

    @contextmanager
    def context():
        events.append('enter')
        yield
        assert spec.cache_engine is draft_cache
        events.append('exit')

    spec.draft_context = context
    spec.retire_for_sleep()
    assert events == ['enter', 'retire', 'exit']
    runner.reset.assert_not_called()
    object.__new__(BaseSpecModelAgent).retire_for_sleep()



def test_ready_after_level_two_update_cannot_begin_another_checkpoint(monkeypatch):
    from unittest.mock import Mock

    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    a = _worker()
    a._cycle.phase, a._cycle.level = SleepWakePhase.WEIGHTS_READY, 2
    a.rank, a.all_context, a.memdecode_agent = 0, nullcontext, None
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device('cuda'))]))
    a.patched_model = SimpleNamespace(get_model=lambda: model)
    a.spec_agent = SimpleNamespace(get_model=lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='test'))
    monkeypatch.setattr('lmdeploy.pytorch.weight_sync.checkpoint_engine.importlib.import_module', Mock())
    assert not a.get_checkpoint_engine_status()['ready']
    with pytest.raises(RuntimeError, match='WEIGHTS_READY'):
        a._cycle.begin('ce', 'new', lambda kind: a._updater.receipt(a._update_target(), kind))
    assert a._cycle.phase is SleepWakePhase.WEIGHTS_READY
    a._cycle.level = 1
    assert a.get_checkpoint_engine_status()['ready']
    with a._cycle.exclusive():
        assert not a.get_checkpoint_engine_status()['ready']
        with pytest.raises(RuntimeError, match='not allowed'):
            a._cycle.begin('direct', 'new', lambda kind: a._updater.receipt(a._update_target(), kind))
        with pytest.raises(RuntimeError, match='in progress'), a._cycle.exclusive():
            pass
    assert a.get_checkpoint_engine_status()['ready']


def test_partial_remap_failure_is_terminal_but_not_marked_failed_in_flight():
    from unittest.mock import Mock

    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    a = _worker()
    a._cycle.epoch, a._cycle.transfer, a._cycle.control = 1, None, None
    a._cycle.phase, a.cache_engine, a._cycle.level = SleepWakePhase.OFFLOADED, None, 2
    a._pools, a._cycle.backup, a.state = Mock(), {}, SleepWakeupState(is_sleeping=True)

    def failed_copy(_):
        assert a._cycle.phase is SleepWakePhase.OFFLOADED
        assert a._cycle.changing and not a._cycle.can_start()
        raise RuntimeError('copy failed after mapping')

    a._pools.restore_model_state.side_effect = failed_copy
    with pytest.raises(RuntimeError, match='after mapping'):
        a.wakeup(['weights'])
    a._pools.resume.assert_called_once_with('weights')
    assert a._cycle.phase is SleepWakePhase.FAILED and a.state.is_sleeping and not a._cycle.changing
    with pytest.raises(RuntimeError):
        a.wakeup(['weights'])


def _verify_joint_kv_preflight(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools
    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=30))
    try:
        pools = CudaVmmPools()

        def allocate(n):
            with pools.region('kv_cache'):
                tensor = torch.ones(n << 20, device='cuda', dtype=torch.uint8)
            return SimpleNamespace(gpu_allocation=SimpleNamespace(pools=[SimpleNamespace(tensor=tensor)]))

        a = _worker()
        a._pools, a.cache_engine = pools, allocate(32)
        target_only = pools._pools['kv_cache'].mapped_bytes()
        draft = allocate(16)
        a.spec_agent = SimpleNamespace(cache_engine=draft, block_cache_plan='draft',
                                       cache_config=SimpleNamespace(num_gpu_blocks=8))
        a.block_cache_plan = 'target'
        a.cache_config = SimpleNamespace(num_gpu_blocks=8, compact_state_capacity=None, num_state_caches=0)
        a._cycle.cache_stamp = a._snapshot_kv_layout()
        a._cycle.phase, a._cycle.epoch, a._cycle.transfer = SleepWakePhase.WEIGHTS_READY, 1, None
        a._cycle.control, a.rank = dist.group.WORLD, rank
        a.dist_config, a.state = SimpleNamespace(dp=1), SleepWakeupState(is_sleeping=True)
        a._cycle.recapture, a._cycle.capture_binding, a._graph_binding = False, (), lambda: ()
        pools.pause('kv_cache')
        assert pools._segment_bytes['kv_cache'] > target_only
        # Real pools and rank exchange. Inject only rank 0's available bytes,
        # rather than filling the rest of a shared H200 with dummy allocations.
        actual = torch.cuda.mem_get_info(rank)
        with patch.object(torch.cuda, 'mem_get_info', return_value=(target_only, actual[1]) if rank == 0 else actual):
            with patch.object(pools, 'resume', wraps=pools.resume) as resume:
                with pytest.raises(RuntimeError, match='rank 0:.*Insufficient free HBM'):
                    a.wakeup(['kv_cache'])
                resume.assert_not_called()
        assert a._cycle.phase is SleepWakePhase.WEIGHTS_READY and a.state.is_sleeping
        assert pools._asleep == {'kv_cache'} and a._cycle.cache_stamp == a._snapshot_kv_layout()
        a.wakeup(['kv_cache'])
        assert not a.state.is_sleeping
        assert not a.cache_engine.gpu_allocation.pools[0].tensor.count_nonzero().item()
        assert not draft.gpu_allocation.pools[0].tensor.count_nonzero().item()
        a.cache_engine = a.spec_agent.cache_engine = draft = None
        pools.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two allowed GPUs')
def test_target_only_free_memory_rejects_both_ranks_before_kv_remap(tmp_path):
    torch.multiprocessing.spawn(_verify_joint_kv_preflight, args=((tmp_path / 'gloo').as_uri(),), nprocs=2)



def test_sleep_rejected_before_worker_stops_or_changes_epoch():

    from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakePhase

    a = _worker()
    a.memdecode_agent, a._pools = None, object()
    a._cycle.phase, a._cycle.transfer, a._cycle.epoch, a._cycle.control = SleepWakePhase.ACTIVE, None, 0, None
    a.state = SleepWakeupState(is_sleeping=False)
    a.cache_engine = SimpleNamespace(migration_backend_impl=object())
    with pytest.raises(RuntimeError, match='still registered'):
        asyncio.run(a.sleep(2))
    assert not a.state.is_sleeping and a._cycle.epoch == 0 and a._cycle.phase is SleepWakePhase.ACTIVE
    assert not a._cycle.changing


@pytest.mark.parametrize('changed',
                         ['draft_weight', 'topk_growth', 'kv_view', 'state', 'graph', 'graph_input', 'opaque'])
def test_capture_dependencies_reject_stale_binding(changed):
    from lmdeploy.pytorch.weight_sync.graph_binding import capture_bindings

    class Graph:
        pass

    def owner():
        model = torch.nn.Linear(2, 2)
        meta = SimpleNamespace(input_buffers={'ids': torch.arange(2)}, output_buffers={},
                               step_meta_buffers=None, ssm_state_id_buffers=None)
        single = SimpleNamespace(_graph=Graph(), _use_graph=True, meta=meta, _moe_valid_token_count=None)
        runner = SimpleNamespace(_full_graph_runners={1: single}, _piecewise_graph_manager=None,
                                 get_model=lambda: model)
        from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
        from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
        single.capture_snapshot = lambda: CUDASingleGraphRunner.capture_snapshot(single)
        runner.capture_snapshot = lambda: CUDAGraphRunner.capture_snapshot(runner)
        cache = SimpleNamespace(gpu_allocation=SimpleNamespace(tensor_views=[torch.zeros(4)]))
        return runner, cache

    target, cache = owner()
    draft, draft_cache = owner()
    state = SimpleNamespace(state_caches=[torch.zeros(8)])
    ctx = SimpleNamespace(tp_group=None, attn_tp_group=None, mlp_tp_group=None,
                          moe_tp_group=None, dcp_group=None, ep_gpu_group=None)
    spec = SimpleNamespace(proposer=SimpleNamespace(model=draft), cache_engine=draft_cache,
                           draft_dist_ctx=ctx, draft_context=nullcontext)

    def snapshot():
        return capture_bindings(target, cache, state, ctx, spec)

    if changed == 'topk_growth':
        from lmdeploy.pytorch.models.glm_moe_dsa import DSATopKIndicesBuffer

        topk = DSATopKIndicesBuffer(2)
        draft.get_model().add_module('topk_indices_buffer', topk)
        topk.ensure(2, torch.device('cpu'))
    before = snapshot()
    assert before is not None
    with torch.no_grad():
        draft.get_model().weight.add_(1)
    assert snapshot() == before  # Different contents are exactly what a refit is meant to provide.
    if changed == 'draft_weight':
        draft.get_model().weight.data = draft.get_model().weight.clone()
    elif changed == 'topk_growth':
        topk.ensure(3, torch.device('cpu'))
    elif changed == 'kv_view':
        draft_cache.gpu_allocation.tensor_views[0] = draft_cache.gpu_allocation.tensor_views[0][1:]
    elif changed == 'state':
        state.state_caches[0] = torch.zeros_like(state.state_caches[0])
    elif changed == 'opaque':
        target._full_graph_runners[1].meta.input_buffers['untracked'] = SimpleNamespace()
        assert snapshot() is None
    elif changed == 'graph_input':
        target._full_graph_runners[1].meta.input_buffers['ids'] = torch.arange(2)
    else:
        draft._full_graph_runners[1]._graph = Graph()
    cycle = _worker()._cycle
    cycle.capture_binding = before
    assert not cycle.can_keep_graphs(snapshot) and cycle.recapture


def test_retained_compact_cursor_drops_request_state_in_place():
    from lmdeploy.pytorch.compact_state import SSMStateCursor

    a = _worker()
    a.strategy_factory = SimpleNamespace(build_step_inputs=SimpleNamespace)
    a.spec_agent = SimpleNamespace(reset_runtime_state=lambda: None)
    a.step_inputs = previous = SimpleNamespace()
    cursor = SSMStateCursor(4, device='cpu')
    cursor.current_ids.fill_(3)
    ptr = cursor.current_ids.data_ptr()
    a.reset_runtime_state(cursor=cursor)
    assert a.step_inputs is not previous
    assert a.step_inputs.ssm_state_cursor is a.ssm_state_cursor is cursor
    assert cursor.current_ids.data_ptr() == ptr and cursor.current_ids.tolist() == [-1] * 4
    a.reset_runtime_state()
    assert a.ssm_state_cursor is None and not hasattr(a.step_inputs, 'ssm_state_cursor')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA VMM')
def test_state_bank_remap_preserves_address_not_request_payload():
    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools, restore_kv

    pools = CudaVmmPools()
    with pools.region('kv_cache'):
        bank = torch.full((2, 32), 42, device='cuda')
    view = bank[1]
    address = view.data_ptr()
    state = SimpleNamespace(allocation=SimpleNamespace(pools=[SimpleNamespace(tensor=bank)]))
    pools.pause('kv_cache')
    restore_kv(pools, state=state)
    assert view.data_ptr() == address and not bank.count_nonzero().item()
    del state, bank, view
    pools.close()
