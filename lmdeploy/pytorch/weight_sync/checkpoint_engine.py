# Copyright (c) OpenMMLab. All rights reserved.
"""Checkpoint-engine receiver and socket lifetime."""
import importlib

import torch
import zmq


class _CheckpointReplyMonitor:
    """Observe CE bucket acknowledgments without changing its ZMQ handshake."""

    def __init__(self, context):
        """Scope errors to this one update, not the reusable worker context."""
        self.context = context
        self.error = None

    def socket(self, socket_type):
        """Keep the first error even if the parameter server ignores the last
        reply."""
        monitor = self

        class ReplySocket(zmq.Socket):
            """CE acknowledges success with empty bytes and failure with a
            traceback."""

            def send(self, data, *args, **kwargs):
                """Forward the reply, including failures before the load
                callback."""
                if data and monitor.error is None:
                    monitor.error = bytes(data).decode(errors='replace')
                return super().send(data, *args, **kwargs)

        return self.context.socket(socket_type, socket_class=ReplySocket)


class CheckpointReceiver:
    """Checkpoint-engine socket generations and last-bucket ACK ordering."""

    def __init__(self):
        self.context = None

    def close(self):
        if self.context is not None:
            self.context.destroy(linger=0)
            self.context = None

    @staticmethod
    def status(models, *, rank, memdecode, phase_error):
        devices = set()
        for target in filter(None, models):
            try:
                devices.add(next(target.parameters()).device.type)
            except StopIteration:
                continue

        device_id = torch.cuda.current_device()
        device_uuid = f'GPU-{torch.cuda.get_device_properties(device_id).uuid!s}'
        version = None
        import_error = None
        try:
            checkpoint_engine = importlib.import_module('checkpoint_engine')
            importlib.import_module('checkpoint_engine.worker')
            version = str(getattr(checkpoint_engine, '__version__', 'unknown'))
        except Exception as e:  # noqa: BLE001
            import_error = str(e)

        ready = import_error is None and devices == {'cuda'} and not memdecode
        if import_error is not None:
            message = ('checkpoint-engine is unavailable; install '
                       "'checkpoint-engine==0.4.2': " + import_error)
        elif memdecode:
            message = 'checkpoint-engine weight updates do not support MemDecode.'
        elif devices != {'cuda'}:
            message = f'model weights must be on CUDA before IPC update, got {sorted(devices)}'
        else:
            message = 'checkpoint-engine worker is ready.'
        if phase_error is not None:
            ready, message = False, phase_error
        return {
            'ready': ready,
            'message': message,
            'checkpoint_engine_version': version,
            'device_uuid': device_uuid,
            'weight_devices': sorted(devices),
            'rank': rank,
        }

    def receive(self, request, *, reject_reason, begin, load, post_hook, versioned=False):
        """Drain rejected requests too; do not surface post-hook errors until
        CE has sent its ACK."""
        worker = importlib.import_module('checkpoint_engine.worker')
        if self.context is None:
            self.context = importlib.import_module('zmq').Context()
        device_id = torch.cuda.current_device()
        device_uuid = f'GPU-{torch.cuda.get_device_properties(device_id).uuid!s}'
        try:
            handle = request.zmq_handles[device_uuid]
        except KeyError as exc:
            raise ValueError(f'No checkpoint-engine ZMQ handle for local device {device_uuid}. '
                             f'Available devices: {sorted(request.zmq_handles)}') from exc

        if begin is not None and reject_reason is None:
            try:
                generation = self._generation(request.zmq_handles, device_uuid, handle)
                begin(generation)
            except Exception as exc:
                reject_reason = f'{type(exc).__name__}: {exc}'
        received = 0
        post_error = None

        def on_bucket(weights):
            nonlocal post_error, received
            if reject_reason or post_error:
                raise RuntimeError(reject_reason or post_error)
            try:
                load(weights)
                received += len(weights)
            except Exception as exc:
                post_error = f'{type(exc).__name__}: {exc}'
                raise

        def on_finish():
            nonlocal post_error
            try:
                post_hook(reject_reason or post_error)
            except Exception as exc:
                post_error = f'{type(exc).__name__}: {exc}'  # Return to CE for its final ACK.

        context = _CheckpointReplyMonitor(self.context) if versioned else self.context
        worker.update_weights_from_ipc(context, handle, device_id=device_id, run=on_bucket,
                                       post_hook=None if versioned else on_finish)
        if versioned:
            post_error = post_error or context.error or (None if received else
                'Checkpoint-engine refresh received no tensors')
        if reject_reason or post_error:
            raise RuntimeError(reject_reason or post_error)

    @staticmethod
    def _generation(handles, device_uuid, handle):
        prefix = f'ipc://@checkpoint-engine-{device_uuid}-'
        if not handle.startswith(prefix) or not handle.endswith('.sock'):
            raise ValueError('Invalid checkpoint-engine socket for this device')
        token = handle[len(prefix):-5]
        if not token.isascii() or not token.isdecimal() or len(token) > 20 or token != str(int(token)):
            raise ValueError('Malformed checkpoint-engine generation')
        generation = int(token)
        if any(uri != f'ipc://@checkpoint-engine-{gpu}-{generation}.sock'
               for gpu, uri in handles.items()):
            raise ValueError('Inconsistent checkpoint-engine handle table')
        # The suffix identifies a socket within one ParameterServer, not across restarts.
        return generation
