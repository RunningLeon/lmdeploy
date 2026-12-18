# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in H200 GLM EP4 expert decode with a static tile grid and fixed K128 promotion.
Uses the existing ragged-store Gluon WGMMA primitive. No shared TP or product changes."""
import torch
import triton
from lmdeploy.pytorch.kernels.cuda.fp8_alignment import quantize_fp8_rows
from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import _fp8_grouped_accumulate_kernel,_make_matrix_descriptors
from adaptive_gemm import get_col_major_tma_aligned_tensor
def gemm(x,w,s,ends,blocks):
    m,k=x.shape;e,n,_=w.shape
    q,qs=quantize_fp8_rows(x);qs=get_col_major_tma_aligned_tensor(qs)
    y=x.new_zeros((m,n))
    ad,bd,dd=_make_matrix_descriptors(q,w.flatten(0,1),y,64,64)
    _fp8_grouped_accumulate_kernel[(triton.cdiv(m,64)+e-1,triton.cdiv(n,64))](ad,qs,bd,s,dd,y,None,ends,blocks,e,n,k,qs.stride(1),triton.next_power_of_2(e),num_warps=4)
    return y
def owner(x,ids,rank,gu,gs,down,ds,act):
    e=len(gu);tag=ids.flatten().long()-rank*e
    tag=torch.where((tag>=0)&(tag<e),tag,e);order=tag.argsort(stable=True)
    counts=torch.zeros(e+1,device=x.device,dtype=torch.long); counts.scatter_add_(0,tag,torch.ones_like(tag));live=counts[:-1]
    ends=live.cumsum(0);blocks=((live+63)//64).cumsum(0)
    a=gemm(x[order//ids.size(1)],gu,gs,ends,blocks)
    b=gemm(act(a),down,ds,ends,blocks)
    out=torch.empty_like(b);out[order]=b;return out
