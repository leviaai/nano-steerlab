"""A catalogue of an SAE: describe.py SAE.pt ACT.f16 TOKENS.bin OUT.jsonl.gz [--rows 3000000]     (TOKENS.bin.kind: optional label per token, corpus_general.py)
One line per feature: how often it fires (in all and per kind of text), its mean and largest value, the tokens it pushes up and down (its direction through the output matrix), its 8 strongest places in different
documents with the text around them (the token itself in « »). Prints the quality of the SAE per kind of text; OUT.json beside it holds the same numbers."""
import sys,json,gzip,torch,numpy as np,os
from tok import T
from lens import head
a=sys.argv; P,A,K,O=a[1:5]; N=int(a[a.index('--rows')+1]) if '--rows' in a else 3000000; dev='cuda' if torch.cuda.is_available() else 'cpu'; KIND=['web','chat','code','maths','other languages']
S=torch.load(P,weights_only=True); D,E,be,bd,mu=[S[k].float().to(dev) for k in('D','E','be','bd','mu')]; thr,sc=S['thr'],S['scale']; n=len(D); X=np.memmap(A,np.float16,'r').reshape(-1,3072); tk=np.fromfile(K,np.int32); N=min(N,len(X),len(tk))//8192*8192; off=(len(X)//8192*8192-N)
tk=tk[off:off+N]; kd=np.fromfile(K+'.kind',np.int8)[off:off+N] if os.path.exists(K+'.kind') else np.zeros(N,np.int8); nk=int(kd.max())+1; G=torch.from_numpy(kd.astype(np.int64)).to(dev)   # the end of the recording: it holds the rows that training left out
top=torch.zeros(n,8,device=dev); at=torch.zeros(n,8,dtype=torch.long,device=dev); fire=torch.zeros(nk,n,device=dev); sm=torch.zeros(n,device=dev); q=torch.zeros(nk,4,device=dev,dtype=torch.double); H=max(N-200000,0)
with torch.no_grad():
    for i in range(0,N,8192):
        x=(torch.from_numpy(np.array(X[off+i:off+i+8192])).to(dev).float()-mu)*sc; x[:8]=0; f=torch.nn.functional.linear(x-bd,E,be); f=torch.where(f>thr,f,0); f[:8]=0; g=G[i:i+8192]
        for k in range(nk): m=g==k; fire[k]+=(f[m]>0).sum(0)
        sm+=f.sum(0); v,j=f.view(8,1024,n).max(1); j=(j+torch.arange(8,device=dev)[:,None]*1024+i); vv=torch.cat([top,v.T],1); jj=torch.cat([at,j.T],1); top,o=vv.topk(8,1); at=jj.gather(1,o)
        if i>=H:                                                    # quality only on rows that training has not seen
            r=x-(f@D+bd); m0=torch.ones(8192,dtype=torch.bool,device=dev); m0[:8]=False
            for k in range(nk): m=(g==k)&m0; q[k]+=torch.stack([r[m].pow(2).sum().double(),x[m].pow(2).sum().double(),(f[m]>0).sum().double(),m.sum().double()])
    U=head().to(dev); U=U-U.mean(0); up=[];dn=[]
    for i in range(0,n,1024): l=D[i:i+1024]@U.T; up+=l.topk(10,1).indices.tolist(); dn+=(-l).topk(6,1).indices.tolist()
cnt=np.maximum(np.bincount(kd,minlength=nk),1); fr=(fire.cpu().numpy()/cnt[:,None]); tot=fire.sum(0).cpu().numpy(); vo={}; V=lambda t: vo.setdefault(t,T.decode([t])); top=top.cpu().numpy(); at=at.cpu().numpy(); sm=sm.cpu().numpy()
def ctx(p): b=max(p-14,p//8192*8192); s=tk[b:p]; c=np.flatnonzero(s==1); b=b+(c[-1]+1 if len(c) else 0); return T.decode(tk[b:p].tolist())+'«'+V(int(tk[p]))+'»'+T.decode(tk[p+1:min(p+7,N)].tolist())
with gzip.open(O,'wt',encoding='utf-8') as h:
    for i in range(n):
        h.write(json.dumps(dict(feature=i,fires=round(float(tot[i]/N),7),per_kind={KIND[k] if nk<=5 else str(k):round(float(fr[k,i]),7) for k in range(nk)},mean=round(float(sm[i]/max(tot[i],1)),3),max=round(float(top[i,0]),3),pushes=[V(t) for t in up[i]],pulls=[V(t) for t in dn[i]],examples=[[round(float(v),2),ctx(int(p))] for v,p in zip(top[i],at[i]) if v>0]),ensure_ascii=False)+'\n')
q=q.cpu().numpy(); R=dict(features=n,tokens=N,explained=float(1-q[:,0].sum()/q[:,1].sum()),active=float(q[:,2].sum()/q[:,3].sum()),never=float((tot==0).mean()),rarer_than_1e6=float((tot/N<1e-6).mean()),more_than_10pct=float((tot/N>.1).mean()),per_kind={KIND[k] if nk<=5 else str(k):dict(explained=float(1-q[k,0]/q[k,1]),active=float(q[k,2]/q[k,3])) for k in range(nk) if q[k,3]>0})
json.dump(R,open(O.replace('.jsonl.gz','.json'),'w'),indent=1); print(json.dumps(R))
