import torch,triton
import triton.language as tl
@triton.jit
def partial(X,W,Y,M,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM)
    nn=tl.cdiv(N,BN)
    group=pid//(8*nn)
    size=tl.minimum(nm-8*group,8)
    row=group*8+(pid%(8*nn))%size
    col=(pid%(8*nn))//size
    i=row*BM+tl.arange(0,BM)
    j=col*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float32)
    for start in range(0,K,BK):
        k=start+tl.arange(0,BK)
        x=tl.load(X+i[:,None]*K+k[None,:],i[:,None]<M,other=0.)
        w=tl.load(W+j[:,None]*K+k[None,:])
        a=x.to(tl.bfloat16)
        rem=x-a.to(tl.float32)
        b=rem.to(tl.bfloat16)
        c=(rem-b.to(tl.float32)).to(tl.bfloat16)
        big=tl.dot(a,tl.trans(w))
        small=tl.dot(b,tl.trans(w),tl.dot(c,tl.trans(w)))
        # Keep the running sum separate from tensor core accumulation.
        acc=acc+(big+small)
    tl.store(Y+i[:,None]*N+j[None,:],acc,i[:,None]<M)
def split_mm(x,w):
    n,k=w.shape
    m=x.numel()//k
    assert k%64==0 and n%128==0 and w.is_contiguous()
    out=torch.empty((*x.shape[:-1],n),device=x.device,dtype=torch.float32)
    bm,bn,nw,ns=(32,128,4,3) if n==8192 or k==8192 else (128,64,8,2)
    partial[(triton.cdiv(m,bm)*(n//bn),)](x.contiguous(),w,out,m,n,k,bm,bn,64,num_stages=ns,num_warps=nw,enable_fp_fusion=False)
    return out
