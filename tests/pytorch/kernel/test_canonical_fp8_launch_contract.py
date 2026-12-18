# Copyright (c) OpenMMLab. All rights reserved.
"""CPU host/ABI checks only: these tests do NOT execute or validate CUDA arithmetic."""
import ast
import inspect

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import blocked_fp8_gemm_gluon as kernels


class RecordedKernel:
    def __init__(self, kernel):
        self.signature = inspect.signature(kernel.fn)
        self.calls = []

    def __getitem__(self, grid):
        def call(*args, **kwargs):
            bound = self.signature.bind(*args, **{
                k: v for k, v in kwargs.items() if k != 'num_warps' or k in self.signature.parameters
            })
            bound.apply_defaults()
            self.calls.append((grid, bound.arguments))
        return call


@pytest.mark.parametrize('dtype,m,k,transpose', [
    (torch.float32, 1, 4096, False),
    (torch.float32, 65, 256, False),
    (torch.bfloat16, 1, 4096, True),
    (torch.bfloat16, 65, 256, False),
])
def test_single_partition_host_abi(monkeypatch, dtype, m, k, transpose):
    descriptors = []

    def make(transposed):
        def record(*args):
            descriptors.append(transposed)
            return ('a', 'b', 'd')
        return record

    monkeypatch.setattr(kernels, '_make_matrix_descriptors', make(False))
    monkeypatch.setattr(kernels, '_make_transposed_small_descriptors', make(True))
    recorder = RecordedKernel(kernels._fp8_gemm_nt_single_partition_kernel)
    monkeypatch.setattr(kernels, '_fp8_gemm_nt_single_partition_kernel', recorder)
    aq, bq = torch.empty(m, k, dtype=torch.float8_e4m3fn), torch.empty(128, k, dtype=torch.float8_e4m3fn)
    ass, bs = torch.ones(k // 128, m).T, torch.ones(1, k // 128)
    out = torch.empty(m, 128, dtype=dtype)
    initial = torch.zeros_like(out) if dtype == torch.float32 else None
    if dtype == torch.float32:
        kernels.fp8_gemm_nt_accumulate((aq, ass), (bq, bs), out, initial)
    else:
        kernels._launch_single_partition(aq, ass, bq, bs, out)
    assert descriptors == [transpose]
    _, call = recorder.calls[0]
    assert call['transpose_output'] == transpose
    assert call['initial_ptr'] is initial
    assert call['initial_stride'] == (128 if initial is not None else 0)
    assert call['stride_asm'] == ass.stride(0)
    assert call['stride_ask'] == ass.stride(1)


def test_grouped_continuation_empty_expert_metadata(monkeypatch):
    recorder = RecordedKernel(kernels._fp8_grouped_accumulate_kernel)
    monkeypatch.setattr(kernels, '_fp8_grouped_accumulate_kernel', recorder)
    monkeypatch.setattr(kernels, '_make_matrix_descriptors', lambda *args: ('a', 'b', 'd'))
    aq = torch.empty(66, 128, dtype=torch.float8_e4m3fn)
    ass = torch.ones(1, 66).T
    bq = torch.empty(4, 128, 128, dtype=torch.float8_e4m3fn)
    bs = torch.ones(4, 1, 1)
    initial = torch.zeros(66, 128)
    out = kernels.fp8_grouped_gemm_nt_accumulate((aq, ass), (bq, bs), torch.tensor([0, 65, 0, 1]), initial)
    grid, call = recorder.calls[0]
    assert out.shape == initial.shape and out.dtype == torch.float32
    assert out.data_ptr() != initial.data_ptr()
    assert grid == (5, 2)
    assert call['RowEnds'].tolist() == [0, 65, 65, 66]
    assert call['BlockEnds'].tolist() == [0, 2, 2, 3]
    assert call['Initial'] is initial


@pytest.mark.parametrize('caller', [
    '_fp8_gemm_nt_single_partition_kernel', '_grouped_fp8_gemm_nt_masked_kernel',
    '_fp8_grouped_accumulate_kernel',
])
def test_tile_calls_bind_to_latest_upstream_abi(caller):
    signature = inspect.signature(kernels._fp8_gemm_nt_single_partition_tile.fn)
    tree = ast.parse(inspect.getsource(getattr(kernels, caller).fn))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == '_fp8_gemm_nt_single_partition_tile']
    assert len(calls) == 1
    call = calls[0]
    signature.bind(*[object() for _ in call.args], **{kw.arg: object() for kw in call.keywords})


def test_canonical_state_rejects_indexed_abi():
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaGatedDeltaMetaImpl
    with pytest.raises(NotImplementedError, match='indexed'):
        CudaKdaImpl(indexed_state=True, causal_chunk=True)
    with pytest.raises(NotImplementedError, match='indexed'):
        CudaGatedDeltaMetaImpl(indexed_state=True, causal_kda=True)
