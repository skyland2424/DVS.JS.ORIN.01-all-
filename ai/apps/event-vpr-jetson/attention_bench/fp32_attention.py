"""Small exact-layout FP32 attention for the measured 25-token/8-wide heads."""
import torch
import triton
import triton.language as tl


@triton.jit
def fp32_attention_kernel(Q, K, V, O, H: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
                          SB: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr,
                          SCALE: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr):
    # All arithmetic is elementwise FP32 and FP32 reductions. No tensor-core dot operation.
    bh = tl.program_id(0)
    b, h = bh // H, bh % H
    qt = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    kt = tl.arange(0, KEYS)
    d = tl.arange(0, D)
    base = b * SB + h * SH
    q = tl.load(Q + base + qt[:,None]*ST + d[None,:], mask=qt[:,None] < T, other=0.0)
    k = tl.load(K + base + kt[:,None]*ST + d[None,:], mask=kt[:,None] < T, other=0.0)
    v = tl.load(V + base + kt[:,None]*ST + d[None,:], mask=kt[:,None] < T, other=0.0)
    logits = tl.sum(q[:,None,:] * k[None,:,:], axis=2) * SCALE
    logits = tl.where(kt[None,:] < T, logits, -float("inf"))
    weights = tl.exp(logits - tl.max(logits, axis=1)[:,None])
    weights = tl.div_rn(weights,tl.sum(weights,axis=1)[:,None])
    values = tl.sum(weights[:,:,None] * v[None,:,:],axis=1)
    tl.store(O + (bh*T+qt[:,None])*D + d[None,:], values, mask=qt[:,None] < T)


def fused_fp32(q,k,v,scale):
    b,h,t,d=q.shape
    if (not q.is_cuda or not k.is_cuda or not v.is_cuda or q.dtype!=torch.float32
            or k.dtype!=q.dtype or v.dtype!=q.dtype or k.shape!=q.shape or v.shape!=q.shape
            or k.stride()!=q.stride() or v.stride()!=q.stride() or q.stride(-1)!=1
            or t!=25 or d!=8):
        raise ValueError('Strict FP32 specialization needs native 25-token, 8-wide CUDA float32 QKV')
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    fp32_attention_kernel[(b*h,triton.cdiv(t,8))](q,k,v,out,h,t,d,*q.stride()[:3],float(scale),
                                                   ROWS=8,KEYS=32,num_warps=4,enable_fp_fusion=False)
    return out
