"""Compare the grouped causal operator to PyTorch and an independent FP32 reference."""
import argparse
import json
import torch
import torch.nn.functional as F
import triton
from attention import attention


def reference(q, k, v, upstream):
    # Bound memory by measuring each group separately, including the sum of its KV gradients.
    batch, heads, length, _ = q.shape
    groups = k.shape[1]
    n = heads // groups
    output = [torch.empty_like(x, dtype=torch.float32) for x in (q, q, k, v)]
    causal = torch.ones((length, length), device=q.device, dtype=torch.bool).tril()
    for b in range(batch):
        for j in range(groups):
            qi = (b, slice(n*j, n*j+n))
            ki = (b, slice(j, j+1))
            a = q[qi].detach().float().requires_grad_()
            c = k[ki].detach().float().requires_grad_()
            d = v[ki].detach().float().requires_grad_()
            p = (a @ c.transpose(-1, -2)).masked_fill(~causal, -torch.inf).softmax(-1)
            o = p @ d
            dq, dk, dv = torch.autograd.grad(o, (a, c, d), upstream[qi].float())
            output[0][qi] = o.detach()
            output[1][qi], output[2][ki], output[3][ki] = dq, dk, dv
            del p, o
    return output


def sdpa(q, k, v):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q, k.repeat_interleave(8, dim=1),
                                              v.repeat_interleave(8, dim=1),
                                              is_causal=True, scale=1.0)


def test(length, std, seed, unsloth):
    torch.manual_seed(seed)
    q, k, v = [torch.randn(2, length, h, 512, device="cuda", dtype=torch.bfloat16)
               .transpose(1, 2).requires_grad_() for h in (32, 4, 4)]
    with torch.no_grad():
        q.mul_(std / 22.627)
    upstream = torch.randn_like(q)
    target = reference(q, k, v, upstream)
    with torch.no_grad():
        kk, vv = k.clone(), v.clone()
        kk[:, :, length//2:] = 0
        vv[:, :, length//2:] = 0
        first = attention(q, k, v)[:, :, :length//2]
        changed = attention(q, kk, vv)[:, :, :length//2]
        assert torch.equal(first, changed), "Noncausal output"
        del first, changed, kk, vv
    functions = {"tiled": attention, "sdpa": sdpa}
    if unsloth:
        import ulha
        def comparison(q, k, v):
            lo, hi = ulha._dense_intervals(2, length, True, q.device)
            return ulha.large_head_attention(q, k, v, lo, hi, 1.).transpose(1, 2)
        functions["unsloth"] = comparison
    for name, fn in functions.items():
        def run():
            out = fn(q, k, v)
            return (out.detach(), *torch.autograd.grad(out, (q, k, v), upstream))
        a, b = run(), run()
        errors = [float((t - x.float()).norm() / t.norm()) for t, x in zip(target, a)]
        same = [torch.equal(x, y) for x, y in zip(a, b)]
        assert all(torch.isfinite(x).all() for x in a)
        if name == "tiled":
            assert max(errors) < 0.01, errors
        ms = triton.testing.do_bench(run, warmup=120, rep=500, return_mode="median")
        print(json.dumps(dict(width=length, scale=std, seed=seed, mode=name,
                              rel_fp32=errors, equal=same, ms=ms)), flush=True)
        del a, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--unsloth", action="store_true", help="Also test a local ulha.py")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    cases = [(6144, 1, 101), (2176, 10, 102), (6144, 30, 103), (3072, 3, 104)]
    for case in (cases if args.full else [cases[1]]):
        test(*case, args.unsloth)
