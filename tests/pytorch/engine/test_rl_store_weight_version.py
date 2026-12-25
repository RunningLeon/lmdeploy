from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.engine.model_agent import agent as module
from lmdeploy.pytorch.weight_sync import weight_update


def publish(agent, **kwargs):
    agent._store.publish(agent.cache_config, agent.kv_connector, agent.dist_config, agent.dist_ctx, **kwargs)


def make_agent(extra=None, world_size=1, rank=0):
    agent = module.BaseModelAgent.__new__(module.BaseModelAgent)
    agent._init_weight_sync()
    agent.model_config = None
    agent.patched_model = None
    agent.spec_agent = None
    transfer = None if extra is None else KVTransferConfig(
        kv_connector='MooncakeStoreConnector', kv_role='kv_both', kv_connector_extra_config=dict(extra))
    agent.cache_config = SimpleNamespace(kv_transfer_config=transfer)
    agent.kv_connector = None
    agent.dist_config = SimpleNamespace(world_size=world_size)
    agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=object())
    return agent


@pytest.mark.parametrize('extra', [None, {}, {'rl_weight_versioning': False}])
@pytest.mark.parametrize('version', [None, 'step-17'])
def test_default_keeps_static_store_namespace(extra, version, monkeypatch):
    agent = make_agent(extra)
    broadcast = Mock()
    monkeypatch.setattr(module.dist, 'broadcast_object_list', broadcast)
    monkeypatch.setattr(module.dist, 'all_gather_object', lambda output, value, group: None)
    publish(agent)
    broadcast.assert_not_called()
    if extra is not None:
        assert 'weight_version' not in agent.cache_config.kv_transfer_config.kv_connector_extra_config


def test_version_changes_each_commit_and_leaves_base_prefix(monkeypatch):
    agent = make_agent({'rl_weight_versioning': True, 'cache_prefix': 'run-a'})
    cfg = agent.cache_config.kv_transfer_config.kv_connector_extra_config
    publish(agent)
    first = cfg['weight_version']
    publish(agent)
    assert first != cfg['weight_version'] and cfg['cache_prefix'] == 'run-a'


def test_live_connector_rejected_before_weight_write():
    agent = make_agent({'rl_weight_versioning': True})
    agent.kv_connector = object()
    with pytest.raises(RuntimeError, match='require sleep'):
        agent._store.check_write(agent.cache_config, agent.kv_connector)
    with pytest.raises(RuntimeError, match='require sleep'):
        agent._updater.load(agent._update_target(), 'test', [])
    assert 'weight_version' not in agent.cache_config.kv_transfer_config.kv_connector_extra_config


def test_dp_tp_ranks_receive_common_version(monkeypatch):
    agent = make_agent({'rl_weight_versioning': True}, world_size=4, rank=2)
    def broadcast(version, src, group):
        assert src == 0 and group is agent.dist_ctx.cpu_group and version == [None]
        version[0] = 'new-committed-weights'
    monkeypatch.setattr(module.dist, 'broadcast_object_list', broadcast)
    monkeypatch.setattr(module.dist, 'all_gather_object', lambda output, value, group: None)
    publish(agent)
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'new-committed-weights'


def test_failed_collective_does_not_publish_new_version(monkeypatch):
    agent = make_agent({'rl_weight_versioning': True, 'weight_version': 'old'}, world_size=4)
    monkeypatch.setattr(module.dist, 'all_gather_object', Mock(side_effect=RuntimeError('collective failed')))
    monkeypatch.setattr(module.dist, 'broadcast_object_list', Mock(side_effect=RuntimeError('collective failed')))
    with pytest.raises(RuntimeError, match='collective failed'):
        publish(agent)
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'old'


def test_sleep_changes_namespace_even_without_new_weights():
    agent = make_agent({'rl_weight_versioning': True, 'weight_version': 'before-sleep'})
    publish(agent, reason='sleep')
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] != 'before-sleep'


class TestCrossEngineStoreEpoch:
    def test_two_engines_accept_same_epoch_only_after_commit(self):
        agents = [make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True,
                              'weight_version': f'bootstrap-{i}'}) for i in range(2)]
        for agent in agents:
            publish(agent, version='a' * 32)
        versions = {a.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] for a in agents}
        assert versions == {'a' * 32}

    def test_sleep_invalidates_and_requires_new_commit(self):
        a = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True})
        publish(a, version='a' * 32)
        publish(a, reason='sleep')
        assert a.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] != 'a' * 32
        a.memdecode_agent = None
        with pytest.raises(RuntimeError, match='successful full weight commit'):
            a.wakeup(tags=['kv_cache'])
        publish(a, version='b' * 32)
        assert a._store.pending is False

    def test_missing_version_uses_internal_version(self):
        a = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True, 'weight_version': 'private'})
        a._store.pending = True
        publish(a)
        assert a.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] != 'private'
        assert a._store.pending is False

    def test_engine_disagreement_does_not_publish(self, monkeypatch):
        a = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True,
                        'weight_version': 'private'}, world_size=4)
        def gather(values, value, group):
            values[-1] = ('b' * 32, None)
        monkeypatch.setattr(module.dist, 'all_gather_object', gather)
        with pytest.raises(ValueError, match='disagree'):
            publish(a, version='a' * 32)
        assert a.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'private'

    @pytest.mark.parametrize('name,payload', [
        ('UpdateParamsRequest', {'serialized_named_tensors': 'payload'}),
        ('UpdateWeightsFromDistributedRequest', {'names': [], 'shapes': [], 'dtypes': [], 'group_name': 'g'}),
        ('UpdateWeightsFromIPCRequest', {'zmq_handles': {}}),
    ])
    def test_optional_wire_weight_version(self, name, payload):
        from pydantic import ValidationError

        from lmdeploy.serve.openai import protocol

        model = getattr(protocol, name)
        assert model(**payload).weight_version is None
        for version in (None, 'step-17'):
            assert model(**payload, weight_version=version).weight_version == version
        if name == 'UpdateWeightsFromDistributedRequest':
            # The receiver must drain the broadcast before rejecting the version.
            assert model(**payload, weight_version='').weight_version == ''
        else:
            with pytest.raises(ValidationError, match='weight_version'):
                model(**payload, weight_version='')


@pytest.mark.parametrize('values', [
    ['a' * 32, None], [None, 'a' * 32], ['a' * 32, 'b' * 32], ['', ''],
])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('shared', [False, True])
def test_mixed_epoch_rejection_collective_order(values, rank, shared, monkeypatch):
    agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': shared,
                        'weight_version': 'private'}, world_size=2, rank=rank)
    agent._store.pending = True
    def gather(output, value, group):
        assert value == (values[rank], None) and group is agent.dist_ctx.cpu_group
        output[:] = [(v, None) for v in values]
    exchange = Mock(side_effect=gather)
    monkeypatch.setattr(module.dist, 'all_gather_object', exchange)
    message = 'non-empty' if values == ['', ''] else 'disagree'
    with pytest.raises(ValueError, match=message):
        publish(agent, version=values[rank])
    exchange.assert_called_once()
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'private'
    assert agent._store.pending is True


@pytest.mark.parametrize('rank', [0, 1])
def test_uniform_epoch_collective_commit(rank, monkeypatch):
    agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True,
                        'weight_version': 'private'}, world_size=2, rank=rank)
    agent._store.pending = True
    def gather(output, value, group):
        assert value == ('a' * 32, None) and group is agent.dist_ctx.cpu_group
        output[:] = [value, value]
    exchange = Mock(side_effect=gather)
    monkeypatch.setattr(module.dist, 'all_gather_object', exchange)
    publish(agent, version='a' * 32)
    exchange.assert_called_once()
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'a' * 32
    assert agent._store.pending is False


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('rank', [0, 1])
def test_all_none_generates_engine_internal_version(shared, rank, monkeypatch):
    agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': shared,
                        'weight_version': 'private'}, world_size=2, rank=rank)
    agent._store.pending = True
    gathered = Mock()
    def broadcast(output, src, group):
        assert src == 0 and group is agent.dist_ctx.cpu_group
        output[0] = 'internally-generated'
    monkeypatch.setattr(module.dist, 'all_gather_object', gathered)
    monkeypatch.setattr(module.dist, 'broadcast_object_list', broadcast)
    publish(agent)
    gathered.assert_called_once()
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'internally-generated'
    assert agent._store.pending is False


def test_external_version_works_without_cross_engine_opt_in():
    agent = make_agent({'rl_weight_versioning': True, 'weight_version': 'old'})
    publish(agent, version='step-17')
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'step-17'


@pytest.mark.parametrize('finished', [False, True])
@pytest.mark.parametrize('version', [None, 'step-17'])
@pytest.mark.parametrize('shared', [False, True])
def test_update_params_commits_request_version_only_after_finalization(finished, version, shared, monkeypatch):
    import base64
    import pickle
    from contextlib import nullcontext

    from lmdeploy.serve.openai.protocol import UpdateParamsRequest

    agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': shared, 'weight_version': 'private'})
    assert agent.can_reuse_weight_version('private')
    model = object()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    agent.spec_agent.split_updated_weights = lambda weights: (weights, [])
    agent.all_context = nullcontext
    agent._updater.direct.tensor = object()
    agent._updater.direct.event = object()
    finalized = []
    def finalize(target):
        assert target is model
        assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'private'
        finalized.append(target)
    monkeypatch.setattr(weight_update, 'process_weights_after_loading', finalize)
    monkeypatch.setattr(module.torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(module.torch.cuda, 'empty_cache', lambda: None)
    payload = base64.b64encode(pickle.dumps([])).decode()
    request = UpdateParamsRequest(serialized_named_tensors=payload, finished=finished, weight_version=version)
    agent.update_params(request)
    actual = agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version']
    if finished:
        assert finalized == [model]
        if version is not None:
            assert actual == version
        else:
            assert actual != 'private'
        assert agent._store.pending is False
        assert agent._updater.direct.tensor is None and agent._updater.direct.event is None
    else:
        assert not finalized and actual == 'private'
        assert agent._store.pending is True


def test_update_params_failed_finalizer_does_not_commit_version(monkeypatch):
    import base64
    import pickle
    from contextlib import nullcontext

    from lmdeploy.serve.openai.protocol import UpdateParamsRequest

    agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True, 'weight_version': 'private'})
    agent._store.pending = True
    agent.patched_model = SimpleNamespace(get_model=lambda: object())
    agent.spec_agent = SimpleNamespace(get_model=lambda: None)
    agent.spec_agent.split_updated_weights = lambda weights: (weights, [])
    agent.all_context = nullcontext
    monkeypatch.setattr(weight_update, 'process_weights_after_loading',
                        Mock(side_effect=RuntimeError('finalize failed')))
    request = UpdateParamsRequest(serialized_named_tensors=base64.b64encode(pickle.dumps([])).decode(),
                                  finished=True, weight_version='step-17')
    with pytest.raises(RuntimeError, match='finalize failed'):
        agent.update_params(request)
    assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'private'
    assert agent._store.pending is True


def _exercise_failed_tp_commit(rank, rendezvous):
    import base64
    import pickle
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import patch

    import torch
    import torch.distributed as dist

    from lmdeploy.serve.openai.protocol import UpdateParamsRequest
    from lmdeploy.utils import FlattenedTensorBucket

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    try:
        a = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True,
                        'weight_version': 'private'}, world_size=2, rank=rank)
        a.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        a._store.pending = True
        a._updater.direct.event = None
        model = torch.nn.Linear(1, 1, bias=False)
        model.load_weights = lambda weights: model.load_state_dict(dict(weights))
        a.patched_model = SimpleNamespace(get_model=lambda: model)
        a.spec_agent = SimpleNamespace(get_model=lambda: None)
        a.spec_agent.split_updated_weights = lambda weights: (weights, [])
        a.all_context = nullcontext
        cfg = a.cache_config.kv_transfer_config.kv_connector_extra_config
        a.memdecode_agent = None
        def update(value, *, version=None, invalid_peer=False):
            bucket = FlattenedTensorBucket([('weight', torch.tensor([[value]]))])
            a._updater.direct.tensor = bucket.get_flattened_tensor()
            payload = base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
            payloads = [payload, 'invalid' if invalid_peer else payload]
            a.update_params(UpdateParamsRequest(serialized_named_tensors=payloads, load_format='flattened_bucket',
                                                finished=version is not None, weight_version=version))

        with patch.object(torch.cuda, 'synchronize'):
            for failure in ('deserialize', 'finalize'):
                # Complete a full refresh before each attempt, without waking KV.
                update(5., version='previous')
                assert not a._store.pending
                if failure == 'finalize':
                    update(3.)
                    with pytest.raises(RuntimeError, match='successful full weight commit'):
                        a.wakeup(tags=['kv_cache'])

                def finalize(_):
                    if failure == 'finalize' and rank == 1:
                        raise RuntimeError('injected finalizer failure')

                with patch.object(weight_update, 'process_weights_after_loading', finalize):
                    with pytest.raises(RuntimeError, match='weight update failed on rank 1'):
                        update(3., version='rejected', invalid_peer=failure == 'deserialize')
                assert cfg['weight_version'] == 'previous' and a._store.pending
                with pytest.raises(RuntimeError, match='successful full weight commit'):
                    a.wakeup(tags=['kv_cache'])

            update(7., version='fresh')
            assert cfg['weight_version'] == 'fresh' and not a._store.pending
            assert model.weight.item() == 7.

            # Staged VMM admission must also fail closed when the Store is private:
            # there is no shared-namespace pending flag to protect KV wakeup.
            from lmdeploy.pytorch.weight_sync.sleep_wakeup import SleepWakeCycle, SleepWakePhase, validate_wake_phase

            cfg['rl_share_across_engines'] = False
            a.dist_config.ep = 1
            from lmdeploy.pytorch.models.checkpoint_schema import CheckpointSchema
            a._updater.schema = CheckpointSchema.build({'weight': ((1, 1), torch.float32)})
            a._cycle = SleepWakeCycle(empty_init=True)
            update(9., version='agreed')
            assert a._cycle.phase is SleepWakePhase.WEIGHTS_READY and cfg['weight_version'] == 'agreed'
            a._cycle = SleepWakeCycle(empty_init=True)
            with pytest.raises(ValueError, match='disagree'):
                update(11., version=f'rejected-{rank}')
            assert model.weight.item() == 11. and cfg['weight_version'] == 'agreed'
            assert a._store.pending and a._cycle.phase is SleepWakePhase.FAILED
            with pytest.raises(RuntimeError, match='Incomplete'):
                validate_wake_phase(a._cycle.phase, 2, ['kv_cache'], cold=False, remap_weights=False)
    finally:
        dist.destroy_process_group()


def test_two_rank_final_bucket_failure_then_full_refresh(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(_exercise_failed_tp_commit, args=((tmp_path / 'gloo').as_uri(),), nprocs=2)


def _exercise_distributed_graph_reset_failure(rank, rendezvous):
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        agent = make_agent({'rl_weight_versioning': True, 'rl_share_across_engines': True,
                            'weight_version': 'old'}, world_size=2, rank=rank)
        agent.dist_ctx.cpu_group = dist.group.WORLD
        model = torch.nn.Linear(1, 1, bias=False)
        model.load_weights = lambda weights: model.load_state_dict(dict(weights))
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent.spec_agent.split_updated_weights = lambda weights: (weights, [])
        agent.patched_model.get_prefill_warmup_token_sizes = lambda: []
        agent._updater.finish_local = Mock()
        agent.state = SimpleNamespace(is_sleeping=False)
        agent.reset_graph_runner = Mock(side_effect=RuntimeError('graph reset failed') if rank == 1 else None)

        def refresh(weight, version):
            agent._updater.load(agent._update_target(), 'test', [('weight', torch.tensor([[weight]]))])
            agent._updater.finalize(agent._update_target(), agent._refresh_graphs_after_update, None, version)

        with pytest.raises(RuntimeError, match='rank 1: RuntimeError: graph reset failed'):
            refresh(3., 'rejected')
        assert agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] == 'old'
        assert not agent.can_reuse_weight_version('old') and not agent.can_reuse_weight_version('rejected')

        agent.reset_graph_runner.side_effect = None
        refresh(7., 'fresh')
        assert model.weight.item() == 7. and agent.can_reuse_weight_version('fresh')
    finally:
        dist.destroy_process_group()


def test_distributed_graph_reset_failure_blocks_reuse_on_all_ranks(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(_exercise_distributed_graph_reset_failure, args=((tmp_path / 'gloo').as_uri(),), nprocs=2)


@pytest.mark.parametrize('empty_init', [False, True])
def test_first_store_commit_required_only_for_empty_init(monkeypatch, empty_init):
    """A configured namespace is not a commit for an uninitialized worker."""
    import asyncio

    cache = make_agent({'rl_weight_versioning': True, 'weight_version': 'v1'}).cache_config
    ctx = SimpleNamespace(rank=0, dist_config=SimpleNamespace(world_size=1, tp=1, attn_tp=1, enable_microbatch=False))
    for name in ('Tokenizer', 'GuidedDecodingManager', 'build_strategy_factory', 'build_spec_agent'):
        monkeypatch.setattr(module, name, Mock())
    monkeypatch.setattr(module, 'build_memdecode_agent', lambda *args, **kwargs: None)
    monkeypatch.setattr(module.torch.cuda, 'Stream', Mock())
    agent = module.BaseModelAgent('model', Mock(), cache, Mock(), SimpleNamespace(memdecode_config=None,
                                                                                  empty_init=empty_init), ctx, Mock())
    assert agent.can_reuse_weight_version('v1') == (not empty_init)
    if empty_init:
        with pytest.raises(RuntimeError, match='successful Store weight commit'):
            asyncio.run(agent.sleep(1, 'v1'))
        with pytest.raises(RuntimeError, match='successful full weight commit'):
            agent.wakeup(['kv_cache'])
        publish(agent, version='v2')
        assert agent.can_reuse_weight_version('v2')


def _exercise_partial_ce_map(rank, rendezvous):
    """Mix a missing handle with a peer that enters the transport."""
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=15))
    try:
        agent = make_agent({'rl_weight_versioning': True, 'weight_version': 'v1'}, world_size=2, rank=rank)
        agent.all_context = nullcontext
        agent.dist_ctx.cpu_group = dist.group.WORLD
        agent._updater.checkpoint.context = object()
        request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'bad-endpoint'}, weight_version='v2')
        agent.patched_model = SimpleNamespace(get_model=lambda: None)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None)
        agent._updater.load = Mock()
        agent._updater.finish_local = Mock()
        agent._refresh_updated_graphs = Mock()
        for peer_error in (None, RuntimeError('invalid endpoint')):
            worker = Mock()
            worker.update_weights_from_ipc.side_effect = peer_error or (
                lambda *args, run, **kwargs: run([('weight', module.torch.ones(1))]))
            with (patch.object(__import__('importlib'), 'import_module', return_value=worker),
                  patch.object(module.torch.cuda, 'current_device', return_value=rank),
                  patch.object(module.torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank))):
                ok, message = agent.update_weights_from_ipc(request)
            assert not ok and ('invalid endpoint' if peer_error else 'No checkpoint-engine ZMQ handle') in message
            assert worker.update_weights_from_ipc.call_count == int(rank == 0)
            assert not agent.can_reuse_weight_version('v1') and not agent.can_reuse_weight_version('v2')
    finally:
        dist.destroy_process_group()


def test_ce_partial_handle_map_votes_on_all_ranks(tmp_path):
    """Both ranks return an error instead of waiting for a missing vote."""
    if not module.dist.is_gloo_available():
        pytest.skip('requires Gloo')
    module.torch.multiprocessing.spawn(_exercise_partial_ce_map, args=((tmp_path / 'ce-gloo').as_uri(),), nprocs=2)
