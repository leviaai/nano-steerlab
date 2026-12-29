"""Adds features for a concept to a finished SAE: boost.py BASE.pt ACT.f16 IDS.bin OUT.pt OUTDIR PREFIX BLOCK [--n 512] [--k 4] [--steps 2500]
The base stays as it is; the new features learn only what it leaves unexplained in text about the concept (concept_corpus.py). They read the same x, so base and booster are one SAE (OUT.pt, `thr` is then a value per feature).
Held out: the last eighth. Then the new features by how well they pick out the words (F1), and as steering vectors: each of the best 4, and each with the base feature that goes with it most."""
import sys,json,torch,numpy as np,vectors,time
from tok import T
from lens import head
a=sys.argv; P,A,K,O,VD,pre,B=a[1:8]; B=int(B); opt=lambda k,d: type(d)(a[a.index(k)+1]) if k in a else d; n,k,ST=opt('--n',512),opt('--k',4),opt('--steps',2500); dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0); t0=time.time()
S=torch.load(P,weights_only=True); D,E,be,bd,mu=[S[q].float().to(dev) for q in('D','E','be','bd','mu')]; thr=S['thr'] if torch.is_tensor(S['thr']) else torch.tensor(float(S['thr'])); thr=thr.to(dev); sc=S['scale']
X=np.memmap(A,np.float16,'r').reshape(-1,3072); g=np.fromfile(K+'.lang',np.int8); tk=np.fromfile(K,np.int32); N=min(len(X),len(g)); ok=torch.from_numpy(g[:N]>=0); H=N*7//8//8192*8192
x=torch.from_numpy(np.array(X[:N])); xs=[];r=[]                                                 # half precision in RAM, the residual is made once
def base(z): f=(z-bd)@E.T+be; return torch.where(f>thr,f,0)
with torch.no_grad():
    for i in range(0,N,16384): z=(x[i:i+16384].to(dev).float()-mu)*sc; xs.append(z.half().cpu()); r.append((z-(base(z)@D+bd)).half().cpu())
x=torch.cat(xs); r=torch.cat(r); tr=torch.nonzero(ok[:H])[:,0]; ho=torch.nonzero(ok[H:])[:,0]+H; con=torch.from_numpy((g[:N]>0))
i0=tr[con[tr]]; i0=i0[torch.randperm(len(i0))[:n]]; d2=r[i0].to(dev).float(); d2=d2/d2.norm(dim=1,keepdim=True); e2=(d2*.5).clone(); b2=torch.zeros(n,device=dev); d2,e2,b2=[p.requires_grad_() for p in(d2,e2,b2)]
o=torch.optim.Adam([d2,e2,b2],lr=1e-3,betas=(.9,.999)); bs=4096; dead=torch.zeros(n,device=dev); T2=torch.tensor(0.,device=dev); wt=torch.where(con[tr],1.,.5); cum=None
for s in range(ST):
    for q in o.param_groups: q['lr']=1e-3*min(1,(s+1)/100)*min(1,(ST-s)/(ST*.2))
    j=tr[torch.randint(len(tr),(bs,))]; z=x[j].to(dev).float(); y=r[j].to(dev).float(); f=torch.relu((z-bd)@e2.T+b2); v=f.flatten().topk(bs*k).values[-1].detach(); h=torch.where(f>=v,f,0); T2=T2*.99+v*.01 if s else v
    R=y-h@d2; l=R.pow(2).sum(1).mean()/y.pow(2).sum(1).mean(); fired=(h>0).any(0); dead=torch.where(fired,0,dead+1); m=dead>150
    if m.any(): q=torch.where(m,f,0); q=torch.where(q>=q.topk(min(16,int(m.sum())),1).values[:,-1:],q,0); l=l+(R.detach()-q@d2).pow(2).sum(1).mean()/y.pow(2).sum(1).mean()/16
    l.backward()
    with torch.no_grad(): d2.grad-=(d2.grad*d2).sum(1,keepdim=True)*d2          # without no_grad every step leaks a copy
    o.step(); o.zero_grad()
    with torch.no_grad(): d2/=d2.norm(dim=1,keepdim=True)
with torch.no_grad():
    F=[];Q=torch.zeros(2,3,device=dev,dtype=torch.double); lab=torch.from_numpy(g[:N].astype(np.int64)); co=torch.zeros(n,len(D),device=dev)
    for i in range(0,len(ho),8192):
        j=ho[i:i+8192]; z=x[j].to(dev).float(); y=r[j].to(dev).float(); f=(z-bd)@e2.T+b2; f=torch.where(f>T2,f,0); c=con[j].to(dev); R=y-f@d2; bf=base(z); co+=(f>0).float().T@bf
        for w in(0,1): q=c==bool(w); Q[w]+=torch.stack([z[q].pow(2).sum(),y[q].pow(2).sum(),R[q].pow(2).sum()]).double()
        F.append(f.cpu())
    F=torch.cat(F); gl=lab[ho]; on=F>0; tp=(on&(gl==1)[:,None]).sum(0).float(); f1=2*tp/((gl==1).sum()+on.sum(0)); top=f1.topk(8).indices.tolist(); U=head().to(dev); U=U-U.mean(0); Q=Q.cpu()
    med=(x[::64].float()/sc+mu.cpu()).norm(dim=1).median().item(); gain=vectors.scalars([B])[B][1]
    ev=lambda w,c: 1-(Q[w,c]/Q[w,0]).item()
    print(f'{len(tr):,} tokens, {ST} steps, {time.time()-t0:.0f} s | held out, explained: concept text {ev(1,1):.3f} -> {ev(1,2):.3f}, general {ev(0,1):.3f} -> {ev(0,2):.3f} | never on: {(~on.any(0)).float().mean().item():.0%}')
    L=[]
    def wr(v,nm,t): vectors.write_vec(f'{VD}/{nm}',nm,(v/v.norm()*med/10/gain).cpu().numpy(),B,t)
    for c,q in enumerate(top):
        b=int(torch.where(S['freq'].to(dev)[:len(D)]<.02,co[q],0).argmax()); p=[T.decode([t]) for t in (U@d2[q]).topk(8).indices.tolist()]; rec=(tp[q]/(gl==1).sum()).item(); pr=(tp[q]/on[:,q].sum()).item(); L.append(dict(feature=len(D)+q,f1=f1[q].item(),recall=rec,precision=pr,pushes=p,partner=b))
        print(f"#{len(D)+q} F1 {f1[q].item():.2f} (finds {rec:.0%} of the words, {pr:.0%} of its places are them) | pushes {p} | goes with base #{b} {[T.decode([t]) for t in (U@D[b]).topk(3).indices.tolist()]}")
        if c<4: wr(d2[q],f'{pre}_f{len(D)+q}',f'booster feature {q} on {P}'); wr(d2[q]+D[b],f'{pre}_f{len(D)+q}p',f'booster feature {q} with base feature {b} of {P}')
    full=thr if thr.dim() else thr.expand(len(D)); torch.save(dict(S,D=torch.cat([D,d2]).cpu(),E=torch.cat([E,e2]).cpu(),be=torch.cat([be,b2]).cpu(),thr=torch.cat([full,T2.expand(n)]).cpu(),freq=torch.cat([S['freq'],on.float().mean(0)]),base=len(D)),O); json.dump(L,open(O[:-3]+'.json','w'),indent=1,ensure_ascii=False)
