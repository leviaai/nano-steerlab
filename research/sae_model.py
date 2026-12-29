"""BatchTopK SAE with a sparse decoder. Inputs: mean-centred, scaled to mean squared norm d. Encoder starts as the decoder's transpose."""
import torch, torch.nn as nn, torch.nn.functional as F
class SAE(nn.Module):
    def __init__(s, d, n, k, seed=0, dtype=torch.float32):
        super().__init__(); g=torch.Generator().manual_seed(seed)
        D=F.normalize(torch.randn(n,d,generator=g),dim=1)
        s.D=nn.Parameter(D.to(dtype)); s.E=nn.Parameter(D.clone().to(dtype)); s.be=nn.Parameter(torch.zeros(n)); s.bd=nn.Parameter(torch.zeros(d))
        s.k=k; s.n=n; s.register_buffer('last',torch.zeros(n,dtype=torch.long)); s.register_buffer('thr',torch.zeros(()))
    def pre(s,x): return F.linear(x-s.bd,s.E,s.be)
    def loss(s,x,kcap=4,aux=256,dead_after=2_000_000):
        """top k*batch activations of the batch, at most kcap*k a token: the decoder and its gradient only touch those"""
        B=len(x); a=s.pre(x); m=min(s.k*kcap,s.n); v,i=a.topk(m,1,sorted=False); v=F.relu(v)
        t=v.detach().float().flatten().kthvalue(v.numel()-s.k*B).values; v=v*(v>t)
        y=torch.einsum('bk,bkd->bd',v,s.D[i])+s.bd if m<=32 else F.embedding_bag(i,s.D,per_sample_weights=v.to(s.D.dtype),mode='sum')+s.bd
        e=x-y; l=(e**2).sum(1).mean()/x.shape[1]
        with torch.no_grad():
            s.last+=B; s.last[i[v>0]]=0; s.thr.lerp_(t,0.01)
        dead=s.last>dead_after; nd=int(dead.sum())
        if nd>=aux:
            av,ai=a.masked_fill(~dead,-1e9).topk(aux//4,1,sorted=False); r=F.embedding_bag(ai,s.D,per_sample_weights=F.relu(av).to(s.D.dtype),mode='sum')
            l=l+((e.detach()-r)**2).sum(1).mean()/(e.detach()**2).sum(1).mean().clamp_min(1e-6)/32
        return l,(e.detach()**2).sum(),nd
    @torch.no_grad()
    def norm_(s): s.D.data=F.normalize(s.D.data,dim=1)
    @torch.no_grad()
    def encode(s,x): a=F.relu(s.pre(x)); return a*(a>s.thr)
