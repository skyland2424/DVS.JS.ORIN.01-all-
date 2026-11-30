"""Instance-local FP32 attention substitutions. These never replace learned parameters."""
from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn import functional as F


def core(q, k, v, scale, variant='eager'):
    if variant == 'eager':
        return ((q @ k.transpose(-2, -1)) * scale).softmax(dim=-1) @ v
    if variant in ('sdpa_auto','sdpa_matched'):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.,
                                             is_causal=False, scale=scale)
        return out.contiguous() if variant == 'sdpa_matched' else out
    if variant=='sdpa_math':
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q,k,v,attn_mask=None,dropout_p=0.,
                                                  is_causal=False,scale=scale).contiguous()
    if variant=='triton_fp32':
        from fp32_attention import fused_fp32
        return fused_fp32(q,k,v,scale)
    raise ValueError(f'Unknown attention variant {variant}')


def qkv_from(module, x):
    # Match the pinned projection: each head stores its own Q, K, V fields.
    return (module.qkv(x).view(x.shape[0], -1, module.num_heads, module.dim_head * 3)
            .transpose(1, 2).chunk(3, dim=3))


@contextmanager
def patched(model, variant):
    if variant == 'eager':
        yield
        return
    if variant not in ('sdpa_auto','sdpa_matched','sdpa_math','triton_fp32'):
        raise ValueError(variant)
    targets = [m for m in model.modules() if type(m).__name__ == 'SelfAttentionCl']
    if not targets:
        raise ValueError('No SelfAttentionCl instances in target')
    missing = object()
    saved = []
    def forward(module, x):
        q,k,v = qkv_from(module,x)
        y = core(q,k,v,module.scale,variant)
        return module.proj(y.transpose(1,2).reshape(x.shape[:-1] + (-1,)))
    try:
        for module in targets:
            saved.append((module,module.__dict__.get('forward',missing)))
            module.forward = MethodType(forward,module)
        yield
    finally:
        for module,original in reversed(saved):
            if original is missing:
                del module.forward
            else:
                module.forward = original
