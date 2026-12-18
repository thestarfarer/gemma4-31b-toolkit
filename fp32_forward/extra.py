"""Reuse selected frozen projection outputs within exactly one decoder checkpoint."""
from contextvars import ContextVar
from contextlib import contextmanager
import torch
active=ContextVar("active_checkpoint",default=None)
@contextmanager
def _context(cache,replay):
    token=active.set((cache,replay))
    try: yield
    finally: active.reset(token)
def contexts():
    cache={}
    return _context(cache,False),_context(cache,True)
class Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,key,idx):
        assert x.dtype==torch.float32 and w.dtype==torch.bfloat16 and not w.requires_grad
        ctx.save_for_backward(w)
        def project():
            return torch.nn.functional.linear(x,w.float())
        state=active.get()
        if state is None or key is None or not ctx.needs_input_grad[0]:
            return project()
        cache,replay=state
        if replay:
            return cache[key].detach()
        assert key not in cache
        out=project()
        cache[key]=out.detach()
        return out
    @staticmethod
    def backward(ctx,dy):
        w,=ctx.saved_tensors
        dx=torch.mm(dy.reshape(-1,w.shape[0]).bfloat16(),w,out_dtype=torch.float32)
        return dx.view(*dy.shape[:-1],w.shape[1]),None,None,None
def install(layer):
    count=0
    for name,m in layer.named_modules():
        if isinstance(m,torch.nn.Linear) and name.endswith(".base_layer"):
            assert m.bias is None and not m.weight.requires_grad and m.weight.dtype==torch.bfloat16
            keep=not ("up_proj" in name and layer.self_attn.layer_idx % 3 == 0)
            def forward(x,linear=m,key=name if keep else None,idx=layer.self_attn.layer_idx):
                return Frozen.apply(x,linear.weight,key,idx)
            m.forward=forward
            count+=1
    assert count in (6,7)
    for p in layer.parameters():
        if p.ndim<2: p.data=p.data.float()
    for b in layer.buffers():
        if b.is_floating_point(): b.data=b.data.float()
    return count
