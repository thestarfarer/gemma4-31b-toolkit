"""Causal grouped-query attention for Gemma global heads.

This is specific to BF16, 512 channels, scale 1, no dropout, no attention
bias and right padding. The input has no cross-row packing. A query block
visits all previous keys and its own block, where future keys are masked.
The FP32 softmax is split into two BF16 terms before multiplying by V.
The backward pass reconstructs probabilities and the softmax derivative
in FP32. Shared dK and dV accumulate across query blocks in FP32.
"""

import torch, triton, triton.language as tl


@triton.jit
def _causal(S, P, R, L, K, W, A, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    ok = j <= A + (i % W)
    x = tl.load(S + i * K + j, mask=ok, other=-float("inf"))
    z = tl.max(x, 0)
    e = tl.exp(x - z)
    t = tl.sum(e, 0)
    p = e * (1.0 / t)
    hi = p.to(tl.bfloat16)
    tl.store(P + i * K + j, hi, mask=j < K)
    tl.store(R + i * K + j, p - hi.to(tl.float32), mask=j < K)
    tl.store(L + i, z + tl.log(t))


@triton.jit
def _db(S, DP, P, DS, K, W, A, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    ok = j <= A + (i % W)
    x = tl.load(S + i * K + j, mask=ok, other=-float("inf"))
    g = tl.load(DP + i * K + j, mask=ok, other=0.0)
    z = tl.exp(x - tl.max(x, 0))
    p = z * (1.0 / tl.sum(z, 0))
    tl.store(P + i * K + j, p, mask=j < K)
    tl.store(DS + i * K + j, p * (g - tl.sum(p * g, 0)), mask=j < K)


def _b(a, b):
    return torch.bmm(a, b, out_dtype=torch.float32)


def fwd(q, k, v, part=512):
    # [B,H,T,D] GQA. Queries for eight consecutive heads share a key/value head.
    b, h, t, d = q.shape
    r = k.size(1)
    m = b * r
    g = h // r
    q = q.contiguous().view(m, g, t, d)
    k = k.contiguous().view(m, t, d)
    v = v.contiguous().view(m, t, d)
    out = torch.empty_like(q)
    l = torch.empty((m, g, t), device=q.device, dtype=torch.float32)
    for a in range(0, t, part):
        z = min(t, a + part)
        w = z - a
        n = m * g * w
        qb = q[:, :, a:z].reshape(m, -1, d)
        x = _b(qb, k[:, :z].transpose(1, 2))
        p = torch.empty_like(x, dtype=q.dtype)
        s = torch.empty((m, g, w), device=q.device, dtype=torch.float32)
        rlo = torch.empty_like(p)
        _causal[(n,)](x, p, rlo, s, z, w, a, triton.next_power_of_2(z))
        out[:, :, a:z] = (_b(p, v[:, :z]) + _b(rlo, v[:, :z])).view(m, g, w, d)
        del rlo
        l[:, :, a:z] = s
        del p, x
    return out.view(b, h, t, d), l


def bwd(q, k, v, out, l, dy, part=512):
    b, h, t, d = q.shape
    r = k.size(1)
    m = b * r
    g = h // r
    q = q.contiguous().view(m, g, t, d)
    dy = dy.contiguous().view_as(q)
    k = k.contiguous().view(m, t, d)
    v = v.contiguous().view(m, t, d)
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(dk)
    for a in range(0, t, part):
        z = min(t, a + part)
        w = z - a
        n = m * g * w
        qb = q[:, :, a:z].reshape(m, -1, d)
        do = dy[:, :, a:z].reshape(m, -1, d)
        x = _b(qb, k[:, :z].transpose(1, 2))
        dp = _b(do, v[:, :z].transpose(1, 2))
        p = torch.empty_like(x, dtype=q.dtype)
        ds = torch.empty_like(p)
        _db[(n,)](x, dp, p, ds, z, w, a, triton.next_power_of_2(z))
        del x, dp
        dq[:, :, a:z] = torch.bmm(ds, k[:, :z]).view(m, g, w, d)
        dk[:, :z] += _b(ds.transpose(1, 2), qb)
        dv[:, :z] += _b(p.transpose(1, 2), do)
        del ds, p
    return dq.view(b, h, t, d), dk.to(q.dtype).view(b, r, t, d), dv.to(q.dtype).view(b, r, t, d)


@torch.library.custom_op("gemma_d512::forward512", mutates_args=(), device_types="cuda")
def forward512(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return fwd(q, k, v, 512)


@forward512.register_fake
def _fake_f(q, k, v):
    b, h, t, d = q.shape
    return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty(
        (b * k.shape[1], h // k.shape[1], t), dtype=torch.float32
    )


@torch.library.custom_op("gemma_d512::backward512", mutates_args=(), device_types="cuda")
def backward512(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    l: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return bwd(q, k, v, out, l, dy, 512)


@backward512.register_fake
def _fake_b(q, k, v, out, l, dy):
    return tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output)
    ctx.mark_non_differentiable(output[1])


def _back(ctx, dy, dl):
    return backward512(*ctx.saved_tensors, dy)


forward512.register_autograd(_back, setup_context=_setup)


def global_attention(
    module, query, key, value, attention_mask, dropout, scaling, is_causal, **kwargs
):
    assert is_causal and attention_mask is None and dropout == 0.0 and scaling == 1.0
    assert query.dtype == key.dtype == value.dtype == torch.bfloat16
    assert query.shape[1] == 32 and key.shape[1] == 4 and query.shape[-1] == 512
    assert query.shape[2] == key.shape[2] and key.shape == value.shape
    out, _ = forward512(query, key, value)
    return out.transpose(1, 2).contiguous(), None
