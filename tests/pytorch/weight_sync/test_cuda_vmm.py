# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_staged_remap_replays_and_closes():
    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools

    torch.cuda.set_device(0)
    owner = CudaVmmPools()
    with owner.region('weights'):
        w = torch.full((16 * 1024**2,), 2., device='cuda')
        small_w = torch.full((1,), 4., device='cuda')
    with owner.region('kv_cache'):
        kv = torch.full_like(w, 3.)
        small_k = torch.full_like(small_w, 2.)
    wp, kp = w.data_ptr(), kv.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = w * kv + small_w * small_k
    # A premature close cannot silently leave a dangling storage.
    with pytest.raises(RuntimeError, match='Retire'):
        owner.close()
    for value in (5., 7., 2.):
        torch.cuda.synchronize()
        free = torch.cuda.mem_get_info()[0]
        owner.pause('kv_cache')
        assert torch.cuda.mem_get_info()[0] - free >= 64 * 1024**2
        assert torch.isfinite(small_w).all().item()  # weights must remain accessible
        owner.pause('weights')
        assert torch.cuda.mem_get_info()[0] - free >= 128 * 1024**2
        owner.resume('weights')
        w.fill_(value)
        small_w.fill_(value)
        # KV remains unmapped while weights are being written.
        torch.cuda.synchronize()
        owner.resume('kv_cache')
        kv.fill_(3)
        small_k.fill_(2)
        graph.replay()
        assert (out == value * 5).all().item()
        assert (w.data_ptr(), kv.data_ptr()) == (wp, kp)
    torch.cuda.synchronize()
    graph.reset()
    del graph, out, w, kv, small_w, small_k
    owner.close()
    owner.close()
    torch.cuda.empty_cache()

    # A training phase may still own the returned HBM when the worker exits.
    # Do not re-map discarded pages merely to call close().
    for sleeping in (('kv_cache',), ('weights', 'kv_cache')):
        owner = CudaVmmPools()
        with owner.region('weights'):
            w = torch.ones(32, device='cuda')
        with owner.region('kv_cache'):
            kv = torch.ones_like(w)
        for tag in sleeping:
            owner.pause(tag)
        del w, kv
        owner.close()


def test_capacity_preflight_counts_segment_not_live_bytes(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools

    owner = object.__new__(CudaVmmPools)
    owner._check = lambda tag: None
    owner._device = 0
    owner._asleep = set()
    owner._segment_bytes = {}
    calls = []
    owner._pools = {'weights': SimpleNamespace(mapped_bytes=lambda: 3072, pause=lambda: calls.append('pause'),
                                              resume=lambda: calls.append('resume'))}
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda d: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (3071, 4096))
    owner.pause('weights')
    with pytest.raises(RuntimeError, match='need 3072, have 3071'):
        owner.resume('weights')
    assert calls == ['pause'] and 'weights' in owner._asleep and not owner._failed
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (3072, 4096))
    owner.resume('weights')
    assert calls == ['pause', 'resume'] and not owner._asleep

def test_tagged_pool_counts_reserved_segments():
    from types import SimpleNamespace

    from lmdeploy.pytorch.weight_sync.cuda_vmm import _TaggedPool
    obj = object.__new__(_TaggedPool)
    segments = [{'total_size': 1024, 'active_size': 15}, {'total_size': 2048, 'active_size': 0}]
    pool = SimpleNamespace(snapshot=lambda **kw: segments, use_count=lambda: 1)
    obj._impl = SimpleNamespace(_mem_pools={'tag': pool})
    assert obj.mapped_bytes() == 3072 and not obj.is_idle()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('level', [1, 2])
def test_model_pool_restores_static_allocations_and_aliases(level):
    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools

    owner = CudaVmmPools()
    with owner.region('weights'):
        w = torch.arange(32, device='cuda')
        alias = w[::2]
        # Deliberately not registered as a model buffer.
        static = torch.full((13,), 42, device='cuda')
    storage = w.untyped_storage()
    discard = {(storage.data_ptr(), storage.nbytes())} if level == 2 else set()
    backup = owner.save_model_state(discard)
    assert (w.data_ptr() in backup) == (level == 1)
    assert static.data_ptr() in backup
    owner.pause('weights')
    owner.resume('weights')
    owner.restore_model_state(backup)
    if level == 2:
        w.fill_(17)
        assert (alias == 17).all()
    else:
        assert alias.tolist() == list(range(0, 32, 2))
    assert (static == 42).all()
    del w, alias, static, storage
    owner.close()


def test_combined_capacity_preflight_counts_both_tags(monkeypatch):
    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools

    owner = object.__new__(CudaVmmPools)
    owner._device = 0
    owner._check = lambda tag: None
    owner._asleep = {'weights', 'kv_cache'}
    owner._segment_bytes = {'weights': 2048, 'kv_cache': 1024}
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (2500, 4096))
    with pytest.raises(RuntimeError, match='need 3072, have 2500'):
        owner.require_capacity('weights', 'kv_cache')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_refit_discard_only_original_whole_storages():
    from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight, record_loaded_parameters
    from lmdeploy.pytorch.weight_sync.weight_update import discardable_storages, finish_first_load

    def param(t):
        return torch.nn.Parameter(t, requires_grad=False)

    main, draft = torch.nn.Module(), torch.nn.Module()
    main.embed = param(torch.zeros(4, device='cuda'))
    draft.embed = main.embed
    draft.fc = param(torch.zeros_like(main.embed))
    draft.derived = param(torch.zeros_like(main.embed))
    draft.slice = param(torch.zeros(8, device='cuda')[:4])
    draft.frozen = param(torch.zeros_like(main.embed))
    written, destinations = set(), []
    with record_loaded_parameters(written):
        for p in (main.embed, draft.fc, draft.derived, draft.slice):
            load_weight(p, torch.ones_like(p))
    finish_first_load(destinations, written, main, draft)
    draft.fc = param(draft.fc.detach())  # Linear finalizer rewraps the same storage.
    draft.derived = param(draft.derived.clone())
    assert discardable_storages(destinations) == {(t.data_ptr(), t.nbytes) for t in (main.embed, draft.fc)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cold_backup_bytes_exclude_only_proven_whole_storages():
    from lmdeploy.pytorch.weight_sync.cuda_vmm import CudaVmmPools
    from lmdeploy.pytorch.weight_sync.local_layout import LocalLayout

    class Model(torch.nn.Module):
        calls = 0

        def fully_reloaded_parameter_names(self):
            self.calls += 1
            return ('whole', 'shared', 'aliased', 'partial', 'replaced')

    pools = CudaVmmPools()
    with pools.region('weights'):
        model, draft = Model(), Model()
        for name in ('whole', 'constant', 'shared', 'aliased', 'replaced'):
            setattr(model, name, torch.nn.Parameter(torch.zeros(4, device='cuda')))
        model.partial = torch.nn.Parameter(torch.empty(8, device='cuda')[:4])
        draft.frozen = model.shared
        layout = LocalLayout(model, draft)
        held_by_runner = draft.frozen
        del draft.frozen
        model.register_buffer('late_alias', model.aliased.detach()[1:])
        model.replaced = torch.nn.Parameter(model.replaced.detach().clone())
    assert (model.calls, draft.calls) == (1, 0)
    discard = layout.discardable()
    assert discard == {(model.whole.data_ptr(), model.whole.nbytes)}
    saved = pools.save_model_state(discard)
    assert layout.discardable() == discard and (model.calls, draft.calls) == (1, 0)
    assert sum(t.nbytes for t in saved.values()) == 96
    assert sum(t.nbytes for t in pools.save_model_state(set()).values()) == 112
    del model, draft, held_by_runner
    assert not layout.discardable()
    pools.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_root_declaration_covers_only_named_parameters():
    from lmdeploy.pytorch.weight_sync.local_layout import LocalLayout

    class Child(torch.nn.Linear):
        def fully_reloaded_parameter_names(self):
            raise AssertionError('child must not be asked about the root loader')

    class Root(torch.nn.Module):
        def fully_reloaded_parameter_names(self):
            return ('child.weight', 'cache')

    root = Root()
    root.child = Child(2, 2, device='cuda')
    root.register_buffer('cache', torch.zeros(4, device='cuda'))
    key = root.child.weight.data_ptr(), root.child.weight.nbytes
    assert LocalLayout(root, None).discardable() == {key}
    root.alias = root.child.weight
    assert LocalLayout(root, None).discardable() == set()
    unknown = torch.nn.Module()
    unknown.child = root.child
    assert LocalLayout(unknown, None).discardable() == set()


def _qwen_target(root_cls, mlp):
    root = root_cls.__new__(root_cls)
    torch.nn.Module.__init__(root)
    layer = torch.nn.Module()
    layer.mlp = mlp
    root.model = torch.nn.Module()
    root.model.language_model = torch.nn.Module()
    root.model.language_model.layers = torch.nn.ModuleList([layer])
    return root


def _dense_mlp(device):
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5MLP
    return Qwen3_5MLP(SimpleNamespace(hidden_size=128, intermediate_size=128), dtype=torch.bfloat16,
                      device=device, is_tp=False)


def test_qwen_dense_root_owns_refit_contract():
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    block = _dense_mlp('cpu')
    prefix = 'model.language_model.layers.0.mlp.'
    model = _qwen_target(Qwen3_5ForConditionalGeneration, block)
    model.unrelated = _dense_mlp('cpu')
    assert set(model.fully_reloaded_parameter_names()) == {prefix + 'gate_up_proj.weight', prefix + 'down_proj.weight'}

    class OtherRoot(Qwen3_5ForConditionalGeneration):
        pass

    assert not set(_qwen_target(OtherRoot, block).fully_reloaded_parameter_names())


@pytest.mark.parametrize('fp8', [False, True])
def test_qwen_expert_allocation_contract_excludes_unknown_slots(fp8):
    from lmdeploy.pytorch.models.qwen3_5_moe import Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeSparseMoeBlock
    from lmdeploy.pytorch.nn.moe.blocked_fp8 import LinearWeightsBlockedF8
    from lmdeploy.pytorch.nn.moe.default import LinearWeights

    block = Qwen3_5MoeSparseMoeBlock.__new__(Qwen3_5MoeSparseMoeBlock)
    torch.nn.Module.__init__(block)
    block.num_experts, block.hidden_dim, block.ffn_dim = 4, 128, 128
    block.experts = torch.nn.Module()
    block.shared_expert = _dense_mlp('cpu')
    root = _qwen_target(Qwen3_5MoeForConditionalGeneration, block)
    cls = LinearWeightsBlockedF8 if fp8 else LinearWeights
    for name, rows in (('gate_up', 256), ('down', 128)):
        layer = cls(2, 128, rows, name, dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
                    device='cpu', expert_list=[1, 3], **({'block_size': 128} if fp8 else {}))
        setattr(block.experts, name, layer)
    prefix = 'model.language_model.layers.0.mlp.'
    routed = {prefix + 'experts.gate_up.weight', prefix + 'experts.down.weight'}
    shared = {prefix + 'shared_expert.gate_up_proj.weight', prefix + 'shared_expert.down_proj.weight'}
    names = routed | shared
    if fp8:
        names |= {n + '_scale_inv' for n in routed}
    assert set(root.fully_reloaded_parameter_names()) == names
    if fp8:
        block.experts.down.scale_fmt = 'unknown'
        assert set(root.fully_reloaded_parameter_names()) == names - {prefix + 'experts.down.weight_scale_inv'}
        block.ffn_dim -= 1
        assert set(root.fully_reloaded_parameter_names()) == shared | routed
    block.experts.down.expert_list = [1, 4]  # rank-local padding has no source
    block.experts.gate_up.expert_id_mapper = lambda eid: eid
    assert set(root.fully_reloaded_parameter_names()) == shared
    block.experts.down.expert_list = [1, 1]
    assert set(root.fully_reloaded_parameter_names()) == shared
