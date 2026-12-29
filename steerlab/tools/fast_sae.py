"""BatchTopK SAE with hand-written gradients: only the encoder's forward pass is dense, everything else touches the ~k active features of a token.
Loss: mean over tokens of |x - y|^2 / d (+ aux/32 for dead features). check(): the gradients against autograd."""
import torch, torch.nn.functional as F
torch.sparse.check_sparse_tensor_invariants.disable()
class FastSAE:
    def __init__(s,d,n,k,dev='cuda',seed=0,cap=4,aux=64,dead_after=2_000_000,lr=3e-4,mp=True):
        g=torch.Generator().manual_seed(seed); D=F.normalize(torch.randn(n,d,generator=g),dim=1).to(dev)
        s.D,s.E,s.be,s.bd=D,D.clone(),torch.zeros(n,device=dev),torch.zeros(d,device=dev)
        s.d,s.n,s.k,s.cap,s.aux,s.da,s.mp=d,n,k,cap,aux,dead_after,mp and dev!='cpu'
        s.last=torch.zeros(n,dtype=torch.long,device=dev); s.thr=torch.zeros((),device=dev); s.P=[s.D,s.E,s.be,s.bd]
        for p in s.P: p.grad=torch.zeros_like(p); p.requires_grad_(True)
        s.opt=torch.optim.Adam(s.P,lr=lr,betas=(.9,.99),fused=dev!='cpu'); s.nd=0; s.t=0
    def _enc(s,x):
        with torch.autocast('cuda',torch.bfloat16,enabled=s.mp): return F.linear(x-s.bd,s.E,s.be)
    def _part(s,x,v,i,tgt,w,main):
        """decode the entries (token, feature i, value v > 0), add the gradients of w * |tgt - y|^2 / d; returns the residual"""
        B=len(x); r,c=torch.nonzero(v>0,as_tuple=True); j=i[r,c]; val=v[r,c].float()
        crow=torch.zeros(B+1,dtype=torch.long,device=x.device); crow[1:]=torch.bincount(r,minlength=B).cumsum(0)
        A=torch.sparse_csr_tensor(crow,j,val,(B,s.n)); y=A@s.D
        if main: y=y+s.bd
        e=tgt-y; g=e*(-2*w/(B*s.d) if w is not None else -2/(B*s.d))
        o=torch.argsort(j,stable=True); cc=torch.zeros(s.n+1,dtype=torch.long,device=x.device); cc[1:]=torch.bincount(j,minlength=s.n).cumsum(0)
        s.D.grad+=torch.sparse_csr_tensor(cc,r[o],val[o],(s.n,B))@g
        gv=torch.empty_like(val)
        for a in range(0,len(j),65536): gv[a:a+65536]=(g[r[a:a+65536]]*s.D[j[a:a+65536]]).sum(1)
        xc=x-s.bd; s.E.grad+=torch.sparse_csr_tensor(cc,r[o],gv[o],(s.n,B))@xc
        s.be.grad.index_add_(0,j,gv); gx=torch.sparse_csr_tensor(crow,j,gv,(B,s.n))   # d loss / d bd through the encoder: - sum gv E_j
        s.bd.grad-=(torch.zeros(s.n,device=x.device).index_add_(0,j,gv))@s.E
        if main: s.bd.grad+=g.sum(0)
        return e,j
    @torch.no_grad()
    def grads(s,x):
        for p in s.P: p.grad.zero_()
        B=len(x); a=s._enc(x); v,i=a.topk(min(s.k*s.cap,s.n),1,sorted=False); v=v.float()
        t=v.flatten().topk(s.k*B,sorted=False).values.min().clamp_min(0); v=torch.where((v>=t)&(v>0),v,0)
        e,j=s._part(x,v,i,x,None,True); s.last+=B; s.last[j]=0; s.thr.copy_(t if s.t==0 else s.thr.lerp(t,.01))
        if s.t%20==0: s.dead=s.last>s.da; s.nd=int(s.dead.sum())
        if s.nd>=s.aux:
            av,ai=a.masked_fill_(~s.dead,-1e9).topk(s.aux,1,sorted=False); s._part(x,av.float().clamp_min(0),ai,e,float(1/32/((e**2).mean().clamp_min(1e-6))),False)
        return (e**2).mean()
    @torch.no_grad()
    def step(s,x,lr=None):
        l=s.grads(x); torch.nn.utils.clip_grad_norm_(s.P,1.0)
        if lr is not None: s.opt.param_groups[0]['lr']=lr
        s.opt.step(); s.D.data=F.normalize(s.D.data,dim=1) if False else s.D.data.div_(s.D.data.norm(dim=1,keepdim=True)); s.t+=1; return l
    @torch.no_grad()
    def encode(s,x): a=s._enc(x).float(); return torch.where(a>s.thr,a,0)
    @torch.no_grad()
    def recon(s,x): return s.encode(x)@s.D+s.bd
def check(dev='cpu'):
    torch.manual_seed(1); d,n,k,B=24,96,4,32; s=FastSAE(d,n,k,dev,mp=False); x=torch.randn(B,d,device=dev)*1.3; s.bd.data+=.1*torch.randn(d,device=dev); s.be.data+=.05; s.E.data+=.1*torch.randn(n,d,device=dev)
    s.grads(x); G=[p.grad.clone() for p in s.P]; Q=[p.detach().clone().requires_grad_(True) for p in s.P]; D,E,be,bd=Q
    a=(x-bd)@E.T+be; v,i=a.topk(k*4,1); t=v.flatten().topk(k*B).values.min().clamp_min(0); v=v*((v>=t)&(v>0)); y=torch.zeros(B,n,device=dev).scatter(1,i,v)@D+bd
    (((x-y)**2).sum(1).mean()/d).backward()
    for m,g,q in zip(('decoder','encoder','enc bias','dec bias'),G,Q): print(f'{m:9s} relative gradient error {(g-q.grad).norm()/q.grad.norm():.1e}')
if __name__=='__main__': check()
