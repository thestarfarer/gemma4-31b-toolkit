import torch
class Native(torch.autograd.Function):
 @staticmethod
 def forward(ctx,q,k,v,w,scale):
  t=q.shape[1]
  out,lse,seed,off,_,_=torch.ops.aten._efficient_attention_forward(q,k,v,None,None,None,None,None,0.,1,True,scale=scale,window_size=w)
  ctx.save_for_backward(q,k,v,out,lse,seed,off)
  ctx.info=(t,w,scale)
  return out
 @staticmethod
 def backward(ctx,dy):
  q,k,v,out,lse,seed,off=ctx.saved_tensors
  t,w,s=ctx.info
  g=torch.ops.aten._efficient_attention_backward(dy.contiguous(),q,k,v,None,out,None,None,t,t,lse,0.,seed,off,1,False,scale=s,window_size=w)
  return *g[:3],None,None

def window(q,k,v,w,scale):
    """Gemma 4 lower FP32 sliding layers, right padding only. Inputs B,H,T,D."""
    assert q.is_cuda and q.dtype==k.dtype==v.dtype==torch.float32
    b,h,t,d=q.shape
    assert (d,w)==(256,1024) and k.shape==v.shape==(b,h//2,t,d) and h%2==0
    def repeat(x):
        return x[:,:,None].expand(-1,-1,2,-1,-1).reshape(b,h,t,d).transpose(1,2)
    return Native.apply(q.transpose(1,2),repeat(k),repeat(v),w,scale)
