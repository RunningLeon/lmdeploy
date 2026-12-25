# Copyright (c) OpenMMLab. All rights reserved.
"""Rank-local empty-init allocations.

Independent of the training wire format.
"""
from dataclasses import dataclass
from itertools import chain
from weakref import ref

import torch
from torch.multiprocessing.reductions import StorageWeakRef


def reloadable_bindings(model, written):
    """Bind a directly written parameter name to its allocation, not its Python
    wrapper."""
    bindings = {}
    for name, p in model.named_parameters():
        if id(p) in written and p.is_cuda and p.is_contiguous():
            storage = p.untyped_storage()
            if p.numel() * p.element_size() == storage.nbytes():
                bindings[name] = StorageWeakRef(storage)
    return ref(model), bindings


def _tensors(model):
    return chain(model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False))


@dataclass(frozen=True, slots=True)
class _Binding:
    shape: tuple
    dtype: torch.dtype
    storage: StorageWeakRef
    refilled: bool


class LocalLayout:
    """Keep metadata, not CUDA tensors.

    A declaration covers one name, never its aliases.
    """

    def __init__(self, model, draft):
        self.owners = []
        self.protected = set()
        for owner, is_target in ((model, True), (draft, False)):
            if owner is None:
                continue
            declare = getattr(owner, 'fully_reloaded_parameter_names', None) if is_target else None
            refilled = set(declare()) if declare is not None else set()
            if refilled:
                refilled.intersection_update(name for name, _ in owner.named_parameters(remove_duplicate=False))
            bindings = {}
            for name, t in _tensors(owner):
                if t.is_cuda:
                    storage = t.untyped_storage()
                    whole = t.is_contiguous() and t.nbytes == storage.nbytes()
                    bindings[name] = _Binding(tuple(t.shape), t.dtype, StorageWeakRef(storage),
                                              whole and name in refilled)
            # A frozen use does not stop requiring the old bytes just because
            # its view is subsequently unregistered (e.g. retained by a runner).
            self.protected.update(b.storage for b in bindings.values() if not b.refilled)
            self.owners.append((ref(owner), bindings))

    def discardable(self):
        discard, protect = set(), set()
        for owner_ref, bindings in self.owners:
            owner = owner_ref()
            if owner is None:
                return set()
            # Reconcile with live aliases. A new/replaced allocation does not
            # inherit a declaration merely by reusing the same name or address.
            for name, t in _tensors(owner):
                if not t.is_cuda:
                    continue
                storage = t.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                binding = bindings.get(name)
                if (binding and binding.refilled and binding.storage not in self.protected
                        and binding.storage == StorageWeakRef(storage)
                        and t.shape == binding.shape and t.dtype == binding.dtype
                        and t.is_contiguous() and t.nbytes == storage.nbytes()):
                    discard.add(key)
                else:
                    protect.add(key)
        return discard - protect
