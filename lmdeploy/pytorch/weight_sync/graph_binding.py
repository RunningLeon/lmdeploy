# Copyright (c) OpenMMLab. All rights reserved.
"""Non-owning capture dependencies for staged VMM sleep/wakeup."""
from weakref import ref

import torch.distributed as dist

from lmdeploy.pytorch.backends.communicator import DeviceCommunicator
from lmdeploy.pytorch.weight_sync.receipt import storage_signature


def _tensor(t):
    return (t.data_ptr(), t.dtype, tuple(t.shape), t.stride())


def _live_nccl(group):
    try:
        return dist.get_backend(group) == 'nccl' and dist.get_rank(group) >= 0
    except (RuntimeError, ValueError):
        return False  # Group unregistered after capture.


def _communication(ctx):
    groups = []
    for group in (ctx.tp_group, ctx.attn_tp_group, ctx.mlp_tp_group, ctx.moe_tp_group, ctx.dcp_group):
        if group is None:
            continue
        comm, pg = group.communicator, group.gpu_group
        if comm is not None and (type(comm) is not DeviceCommunicator or comm.device_group is not pg):
            return None  # Provider-owned workspaces have no capture identity here.
        if any(not _live_nccl(g) for g in (pg, group.gpu_gather_group) if g is not None):
            return None
        groups.append(tuple(ref(obj) if obj is not None else None for obj in (pg, group.gpu_gather_group, comm)))
    ep = ctx.ep_gpu_group
    if ep is not None:
        from lmdeploy.pytorch.backends.deepep_state import get_deepep_state
        if not _live_nccl(ep):
            return None
        groups.append(ref(ep))
        if not get_deepep_state().enabled():
            return tuple(groups)
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer as facade
        buf = facade._buffer_common
        # Read the live facade. Never call a getter that may allocate or enter a collective.
        if (buf is None or buf.group is not ep or buf.runtime is None or not buf.explicitly_destroy
                or not buf.low_latency_mode or facade._buffer_normal is not None
                or facade._buffer_low_latency is not None):
            return None
        groups.append((ref(buf), id(buf.runtime), buf.num_nvl_bytes, buf.num_rdma_bytes,
                       facade._hidden_size, facade._num_experts, facade._num_max_dispatch_tokens_per_rank,
                       facade._deepep_mode, facade._deepep_sms))
    return tuple(groups)


def graph_binding(runner, cache, ctx):
    """Return None if a dependency cannot safely be retained."""
    if cache is None:
        return None
    graphs = runner.capture_snapshot()
    if graphs is None:
        return None
    comm = _communication(ctx)
    if comm is None:
        return None
    return (graphs, comm, storage_signature(runner.get_model()),
            tuple(map(_tensor, cache.gpu_allocation.tensor_views)))


def capture_bindings(target, cache, state, ctx, spec, *, cursor=None):
    bindings = [graph_binding(target, cache, ctx)]
    if spec.proposer is not None:
        with spec.draft_context():
            bindings.append(graph_binding(spec.proposer.model, spec.cache_engine, spec.draft_dist_ctx))
    if any(binding is None for binding in bindings):
        return None
    return bindings, tuple(map(_tensor, state.state_caches)), _tensor(cursor.current_ids) if cursor else None
