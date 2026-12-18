"""SM90 specialization of the installed packed causal-conv1d 1.6.1 BF16 width-4 forward.

The first three products round before addition; the last is an FMA. Preserve FTZ, the
input bias (+0) and the native SiLU approximation, including signed zero. Do not enable
on other architectures without qualification.
"""
import triton
import triton.language as tl
import torch

@triton.jit
def _fma_rn_ftz(a,b,c):
    return tl.inline_asm_elementwise('fma.rn.ftz.f32 $0, $1, $2, $3;',constraints='=f,f,f,f',args=[a,b,c],
                                     dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _mul(a,b):
    return tl.inline_asm_elementwise('mul.rn.ftz.f32 $0,$1,$2;',constraints='=f,f,f',args=[a,b],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _add(a,b):
    return tl.inline_asm_elementwise('add.rn.ftz.f32 $0,$1,$2;',constraints='=f,f,f',args=[a,b],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _sig(x):
    return tl.inline_asm_elementwise('{ .reg .f32 p; mul.rn.ftz.f32 p,$1,0fbfb8aa3b; ex2.approx.ftz.f32 p,p; add.rn.ftz.f32 p,p,0f3f800000; rcp.approx.ftz.f32 p,p; mul.rn.ftz.f32 $0,$1,p; }',constraints='=f,f',args=[x],dtype=tl.float32,is_pure=True,pack=1)

@triton.jit
def _forward(X,W,BANK,IDS,HIST,Y,C:tl.constexpr,S:tl.constexpr,R:tl.constexpr,RING:tl.constexpr,
             B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,X0:tl.constexpr,X1:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0)
    c=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    slot=tl.load(IDS+b); valid=(slot>=0)&(c<C)
    h=tl.load(HIST+b) if RING else 0
    buf=BANK+slot*B0+c*B1
    t0=tl.load(buf+((h+R-3)%R if RING else 1)*B2,valid,other=0)
    t1=tl.load(buf+((h+R-2)%R if RING else 2)*B2,valid,other=0)
    t2=tl.load(buf+((h+R-1)%R if RING else 3)*B2,valid,other=0)
    w0=tl.load(W+c*4,c<C,other=0).to(tl.float32)
    w1=tl.load(W+c*4+1,c<C,other=0).to(tl.float32)
    w2=tl.load(W+c*4+2,c<C,other=0).to(tl.float32)
    w3=tl.load(W+c*4+3,c<C,other=0).to(tl.float32)
    if not RING:
        tl.store(buf,t0,valid);tl.store(buf+B2,t1,valid);tl.store(buf+2*B2,t2,valid)
    for j in tl.static_range(S):
        t3=tl.load(X+(b*S+j)*X0+c*X1,valid,other=0)
        z=_add(_mul(t0.to(tl.float32),w0), tl.full((BLOCK,),0,tl.float32))
        z=_add(z,_mul(t1.to(tl.float32),w1))
        z=_add(z,_mul(t2.to(tl.float32),w2))
        z=_fma_rn_ftz(t3.to(tl.float32),w3,z)
        tl.store(Y+(b*S+j)*C+c,_sig(z),c<C)
        pos=(h+j)%R if RING else 3
        tl.store(buf+pos*B2,t3,valid)
        t0=t1;t1=t2;t2=t3

def fused_decode_conv(x,weight,bias,state,meta):
    ids=meta.conv_state_indices
    b,c=ids.numel(),x.shape[-1];s=x.shape[1]//b;ring=meta.cache_seqlens is not None
    if not (bias is None and x.dtype==weight.dtype==state.dtype==torch.bfloat16 and weight.is_contiguous()
            and weight.shape==(c,1,4) and x.shape==(1,b*s,c) and s in (1,4)
            and c==8192 and (ring or s==1) and state.shape[1:]==(c,7 if ring else 4)):
        raise ValueError("Unsupported Qwen BF16 SM90 causal convolution domain")
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    _forward[(b,triton.cdiv(c,128))](x,weight,state,ids,meta.cache_seqlens if ring else ids,y,c,s,state.size(-1),ring,
                                      *state.stride(),*x.stride()[1:],128)
    return y
