# Copyright (c) OpenMMLab. All rights reserved.
"""Logical inputs and physical destinations of an in-place weight
replacement."""
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    ModelWeightLoader,
    process_weights_after_loading,
    record_loaded_parameters,
)
from lmdeploy.utils import get_logger

from .checkpoint_engine import CheckpointReceiver
from .cuda_vmm import CudaVmmPools
from .direct_ipc import DirectIpcBuffer
from .external_broadcast import ExternalBroadcastReceiver
from .local_layout import LocalLayout, reloadable_bindings
from .receipt import WeightUpdateReceipt, storage_signature
from .sleep_wakeup import SleepWakePhase, run_stage

logger = get_logger('lmdeploy')


def _model_schema(owner, config, observed, *, include_predictor=False):
    from lmdeploy.pytorch.models.checkpoint_schema import get_checkpoint_weight_schema
    build = getattr(type(owner), 'get_checkpoint_weight_schema', get_checkpoint_weight_schema)
    return build(owner, config, observed=observed, include_predictor=include_predictor)


def apply_weight_bucket(weights, model, spec, *, receipt, prefixes, written, op_name):
    """Account for one input bucket and load its target and draft weights."""
    main, draft = spec.split_updated_weights(weights)
    draft_model = spec.get_model()
    if receipt is not None:
        accepted = []
        for owner, routed in ((model, main), (draft_model, draft)):
            if owner is None:
                continue  # Followers do not own draft inputs.
            rename = getattr(owner, 'refit_input_name', None)
            if rename is None:
                accepted.extend(routed)
            else:
                accepted.extend((key, tensor) for name, tensor in routed if (key := rename(name)) is not None)
        receipt.consume(accepted)
    logger.debug('%s: main=%d, draft=%d tensors', op_name, len(main), len(draft))
    for owner, weights in ((model, main), (draft_model, draft)):
        if owner is None or not weights:
            continue
        key = id(owner)
        if key not in prefixes:
            prefixes[key] = ModelWeightLoader.dummy_prefixes(owner)
        renamed = ModelWeightLoader.weights_for_model(weights, owner, prefixes[key])
        with (nullcontext() if owner is model else spec.draft_context(),
              record_loaded_parameters(written) if written is not None else nullcontext()):
            owner.load_weights(renamed)


def finish_first_load(destinations, written, *models):
    destinations.extend(reloadable_bindings(model, written) for model in models if model is not None)


def discardable_storages(destinations):
    """A finalizer may rewrap the same allocation or create a derived one.

    Only the former is reloadable. StorageWeakRef identifies the allocation across rewraps and cannot match a
    subsequently recycled CUDA address.
    """
    discard = set()
    for model_ref, bindings in destinations:
        model = model_ref()
        if model is None:
            continue
        for name, p in model.named_parameters():
            allocation = bindings.get(name)
            if allocation is None or not p.is_cuda or not p.is_contiguous():
                continue
            storage = p.untyped_storage()
            if allocation == StorageWeakRef(storage) and p.numel() * p.element_size() == storage.nbytes():
                discard.add((storage.data_ptr(), storage.nbytes()))
    return discard


@dataclass
class UpdateTarget:
    """Borrowed for one RPC.

    A rebuild may replace any of these bindings.
    """

    model: torch.nn.Module
    spec: object
    model_config: object
    cache: object
    connector: object
    dist_config: object
    dist_ctx: object
    pools: CudaVmmPools | None
    cycle: object
    store: object

    def publish(self, **kwargs):
        self.store.publish(self.cache, self.connector, self.dist_config, self.dist_ctx, **kwargs)


class WeightUpdater:
    """Transfer resources outlive models; inventories and destination bindings
    do not."""

    def __init__(self):
        self.direct = DirectIpcBuffer()
        self.checkpoint = CheckpointReceiver()
        self.broadcast = ExternalBroadcastReceiver()
        self.reset_model(empty_init=False)

    def reset_model(self, *, empty_init):
        self.schema = None
        self.loaded = ({}, {})
        self.sources = []
        self.local_layout = None
        self.prefixes = {}
        self.written = set() if empty_init else None

    def prepare_sleep(self):
        self.direct.clear()

    def close(self):
        self.direct.clear()
        self.checkpoint.close()

    def record_initial(self, *, draft=False):
        def bind(model, written):
            self.sources.append(reloadable_bindings(model, written))

        return record_loaded_parameters(set(), self.loaded[int(draft)], bind)

    def bind_empty_model(self, model, draft):
        self.local_layout = LocalLayout(model, draft)

    def discardable(self, *, cold):
        if cold:
            return self.local_layout.discardable() if self.local_layout is not None else set()
        return discardable_storages(self.sources)

    def receipt(self, target, kind):
        spec = target.spec
        draft = spec.get_model()
        if self.schema is None:
            refit = spec.refits_draft()
            main_seen, draft_seen = self.loaded
            main = spec.split_updated_weights(main_seen.items())[0] if main_seen else None
            schema = _model_schema(target.model, target.model_config, dict(main) if main is not None else None,
                                   include_predictor=not refit)
            if refit and draft is not None:
                local = spec.split_updated_weights(draft_seen.items())[1] if draft_seen else None
                local_schema = _model_schema(draft, spec.model_config, dict(local) if local is not None else None)
                if not local_schema.shapes:
                    raise ValueError(f'No logical draft inputs for {spec.method}')
                schema = schema.with_draft(local_schema)
            self.schema = schema
            self.loaded = ({}, {})  # Release initial-loader metadata once the schema owns it.
        keep = self.written is None
        return WeightUpdateReceipt(self.schema, storage_signature(target.model) if keep else None,
                                   local_experts=kind == 'direct' and target.dist_config.ep > 1,
                                   draft_bindings=storage_signature(draft) if keep and draft is not None else None)

    def load(self, target, op_name, weights):
        target.store.begin_write(target.cache, target.connector)
        apply_weight_bucket(weights, target.model, target.spec, receipt=target.cycle.receipt,
                            prefixes=self.prefixes, written=self.written, op_name=op_name)

    def finish_local(self, target):
        model, draft = target.model, target.spec.get_model()
        if self.written is not None:
            finish_first_load(self.sources, self.written, model, draft)
        with target.pools.region('weights') if target.pools else nullcontext():
            for owner in filter(None, (model, draft)):
                with nullcontext() if owner is model else target.spec.draft_context():
                    process_weights_after_loading(owner)
                    torch.cuda.synchronize()

    def verify(self, target, receipt):
        if receipt is not None:
            receipt.finish(target.model, target.spec.get_model())
            self.written = None
            self.local_layout = None  # Finalized models now use actual write/storage bindings.

    def finalize(self, target, refresh_graphs, receipt, version=None):
        def finish():
            self.finish_local(target)
            self.verify(target, receipt)
            refresh_graphs()

        group = target.cycle.control
        if group is None and target.dist_config.world_size > 1:
            group = target.dist_ctx.cpu_group
        if group is None:
            finish()
        else:
            run_stage(group, f'{target.cycle.epoch}:finalize-weights:{target.cycle.transfer}', finish)
        target.publish(version=version)

    def update_direct(self, request, target):
        version, error = request.weight_version, None
        with ExitStack() as stack:
            receipt = None
            try:
                receipt = stack.enter_context(target.cycle.updating('direct', None, partial(self.receipt, target)))
                self.broadcast.pending = None
                target.store.begin_write(target.cache, target.connector)
                version = self.direct.bind_version(version)
                self.direct.load(request, dist_ctx=target.dist_ctx, load=partial(self.load, target, 'update_params'))
                if request.finished:
                    self.finish_local(target)
                    self.direct.clear()
                torch.cuda.empty_cache()
                if request.finished and receipt is not None:
                    self.verify(target, receipt)
            except Exception as exc:
                if request.finished:
                    # A failed final vote ends this wire transaction too. ACTIVE
                    # workers may receive a fresh full refresh without a KV wake.
                    self.direct.version = None
                if not (request.finished and target.store.enabled(target.cache) and target.dist_config.world_size > 1):
                    raise
                error = f'{type(exc).__name__}: {exc}'
            if request.finished:
                target.publish(version=version, local_error=error)
                if receipt is not None:
                    target.cycle.commit()

    def update_checkpoint(self, request, target, reject_reason, refresh_graphs):
        cycle = target.cycle
        vmm = target.pools is not None
        try:
            with ExitStack() as stack:
                receipt = None

                def begin(generation):
                    nonlocal receipt
                    receipt = stack.enter_context(cycle.updating('ce', str(generation), partial(self.receipt, target)))

                def post_hook(load_error):
                    if vmm:
                        cycle.agree('ce-loaded', load_error)
                    if not load_error:
                        self.finalize(target, refresh_graphs, receipt)

                if vmm and not reject_reason:
                    reject_reason = cycle.weight_update_error()
                versioned = target.store.enabled(target.cache)
                if versioned and not reject_reason:
                    try:
                        target.store.begin_write(target.cache, target.connector)
                        self.broadcast.pending = None
                    except RuntimeError as exc:
                        reject_reason = str(exc)

                def receive():
                    self.checkpoint.receive(request, reject_reason=reject_reason,
                                            begin=begin if vmm and cycle.phase is not SleepWakePhase.ACTIVE else None,
                                            load=partial(self.load, target, 'update_weights_from_ipc'),
                                            post_hook=post_hook, versioned=versioned)

                if versioned:
                    # A peer may fail before CE calls its final hook. Vote only
                    # after every local handshake, then finalize and publish.
                    if target.dist_config.world_size > 1:
                        run_stage(target.dist_ctx.cpu_group, 'checkpoint-receive', receive)
                    else:
                        receive()
                    self.finalize(target, refresh_graphs, receipt, request.weight_version)
                else:
                    receive()
                torch.cuda.empty_cache()
                # post_hook finalizes the model. Only a completed CE exchange releases KV admission.
                if receipt is not None:
                    if not receipt.finished:
                        raise RuntimeError('Missing checkpoint-engine post-hook')
                    cycle.commit()
            return True, 'Succeeded to update weights from checkpoint-engine IPC.'
        except Exception as exc:
            msg = (f'Failed to update weights from checkpoint-engine IPC: {exc}. '
                   'The model weights may be partially updated; discard this instance and reload it.')
            logger.exception(msg)
            return False, msg

    def update_distributed(self, request, target, refresh_graphs):
        group_name, cycle = request.group_name, target.cycle
        if group_name not in self.broadcast.groups:
            return False, (f'group {group_name!r} not initialized. '
                           'Call init_weights_update_group first.')
        worker_group = cycle.control or target.dist_ctx.cpu_group
        try:
            with cycle.updating('distributed', group_name, partial(self.receipt, target)) as receipt:
                weights = self.broadcast.receive(request)
                def load():
                    if request.weight_version == '':
                        raise ValueError('weight_version must be a non-empty string or None')
                    if (request.finished and not weights and target.store.enabled(target.cache)
                            and self.broadcast.pending != group_name):
                        raise ValueError('Cannot commit a Store refresh without distributed weights')
                    self.load(target, 'update_weights_from_distributed', weights)
                    if weights:
                        self.broadcast.pending = group_name

                if worker_group is None:
                    load()
                else:
                    # Only inference ranks load weights, not the trainer in the broadcast group.
                    run_stage(worker_group, f'{cycle.epoch}:load:{group_name}:{request.finished}', load)
                if request.finished:
                    self.finalize(target, refresh_graphs, receipt, request.weight_version)
                    self.broadcast.pending = None
                torch.cuda.empty_cache()
                if request.finished and receipt is not None:
                    cycle.commit()
            return True, 'Succeeded to update parameter online.'
        except Exception as exc:
            self.broadcast.pending = None
            msg = (f'Failed to update parameter online: {exc}. The model weights are partially updated; '
                   'please discard them and reload.')
            logger.exception(msg)
            return False, msg
