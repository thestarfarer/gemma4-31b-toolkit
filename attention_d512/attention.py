"""Public entry point for the tested dense causal case. No mask input: right-padded rows are fine, packed documents are not."""
import torch
from tiled import forward512


def attention(q, k, v):
    """BF16 [B, H, S, 512], 32 query and 4 KV heads. Output matches the query shape."""
    if not all(x.is_cuda and x.device == q.device and x.dtype == torch.bfloat16
               and x.layout == torch.strided and x.ndim == 4 for x in (q, k, v)):
        raise ValueError("Expected three strided BF16 CUDA tensors on one device")
    b, h, n, d = q.shape
    if b not in (1, 2) or h != 32 or d != 512 or k.shape != (b, 4, n, d) or k.shape != v.shape:
        raise ValueError("Expected batch 1 or 2, 32 query heads, 4 KV heads and 512 channels")
    if n < 128 or n > 6144 or n % 128 != 0:
        raise ValueError("Expected a sequence length divisible by 128 from 128 to 6144")
    return forward512(q, k, v)[0]
