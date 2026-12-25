# Copyright (c) OpenMMLab. All rights reserved.
"""Publish a shared RL Store namespace only after all participating workers
agree."""
from uuid import uuid4

import torch.distributed as dist

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')


def publish_version(transfer, dist_config, dist_ctx, *, reason, version, local_error):
    shared = transfer.kv_connector_extra_config.get('rl_share_across_engines', False)
    if reason == 'weights':
        vote = (version, local_error)
        votes = [vote] * dist_config.world_size
        if dist_config.world_size > 1:
            dist.all_gather_object(votes, vote, group=dist_ctx.cpu_group)
        for rank, (_, error) in enumerate(votes):
            if error is not None:
                raise RuntimeError(f'RL Store weight update failed on rank {rank}: {error}')
        versions = [v for v, _ in votes]
        # Include None in consensus so every rank takes the same commit path.
        if any(value != versions[0] for value in versions):
            raise ValueError('RL Store final weight versions disagree within the engine')
        version = versions[0]
        if version is not None and (not isinstance(version, str) or not version):
            raise ValueError('RL Store weight_version must be a non-empty string or None')
    if reason != 'weights' or version is None:
        # Sleep and unversioned updates use a fresh engine-private generation.
        values = [uuid4().hex if dist_ctx.rank == 0 else None]
        if dist_config.world_size > 1:
            dist.broadcast_object_list(values, src=0, group=dist_ctx.cpu_group)
        version = values[0]
    transfer.kv_connector_extra_config['weight_version'] = version
    logger.info('RL Mooncake Store namespace invalidated: reason=%s version=%s', reason, version)
    return bool(shared and reason == 'sleep')


class StoreWeightNamespace:
    """Worker-local publication gate; never retain a connector or its
    configuration."""

    def __init__(self):
        self.pending = False

    @staticmethod
    def enabled(cache):
        transfer = cache.kv_transfer_config
        return (transfer is not None and transfer.kv_connector == 'MooncakeStoreConnector'
                and transfer.kv_connector_extra_config.get('rl_weight_versioning', False))

    @classmethod
    def check_write(cls, cache, connector):
        if cls.enabled(cache) and connector is not None:
            raise RuntimeError('RL Mooncake Store weight updates require sleep before updating weights')

    def begin_write(self, cache, connector):
        self.check_write(cache, connector)
        if self.enabled(cache):
            self.pending = True

    def publish(self, cache, connector, dist_config, dist_ctx, *, reason='weights', version=None, local_error=None):
        if not self.enabled(cache):
            return
        if local_error is None:
            try:
                self.check_write(cache, connector)
            except RuntimeError as exc:
                if reason != 'weights':
                    raise
                local_error = str(exc)
        invalidate = publish_version(cache.kv_transfer_config, dist_config, dist_ctx,
                                     reason=reason, version=version, local_error=local_error)
        if reason == 'weights' or invalidate:
            self.pending = invalidate

    @staticmethod
    def preserve_on_refresh(old, new):
        old_transfer = old.kv_transfer_config
        new_transfer = new.kv_transfer_config
        if (old_transfer is not None and new_transfer is not None
                and old_transfer.kv_connector == new_transfer.kv_connector == 'MooncakeStoreConnector'):
            old_extra = old_transfer.kv_connector_extra_config
            new_extra = new_transfer.kv_connector_extra_config
            if (old_extra.get('rl_weight_versioning', False) and new_extra.get('rl_weight_versioning', False)
                    and old_extra.get('weight_version') is not None
                    and all(old_extra.get(key) == new_extra.get(key) for key in ('cache_prefix', 'model_name'))
                    and bool(old_extra.get('rl_share_across_engines', False))
                    == bool(new_extra.get('rl_share_across_engines', False))):
                # Driver layout refreshes must not roll back the worker's committed epoch.
                new_extra['weight_version'] = old_extra['weight_version']
