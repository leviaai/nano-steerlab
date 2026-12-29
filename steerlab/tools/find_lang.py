"""Features of a label, and the smallest sets that carry its direction.
find_lang.py SAE.pt ACT.f16 LABELS POS NEG OUT.json OUTDIR PREFIX BLOCK [--dir mine.npy] [--rows N]
Per feature: how often it fires on the label's tokens and on those of the worst other label; its share of the direction: (difference of its mean activation) x (its direction . the direction).
Sets: the top 1, 2, 4, 8, 16, 64 features by share, each weighted by its difference, written as steering vectors PREFIX_n<k>; the direction itself PREFIX_dir. Strength scale as everywhere (a tenth of the median norm).
--dir: somebody's own direction [3072]; the shares are then those of that direction."""
import sys,json,torch,numpy as np,vectors
from tok import T
from lens import head
a=sys.argv; P,A,L,pos,neg,O,VD,pre,B=a[1:10]; B=int(B); N=int(a[a.index('--rows')+1]) if '--rows' in a else 1000000; dev='cuda' if torch.cuda.is_available() else 'cpu'
S=torch.load(P,weights_only=True); D,E,be,bd,mu=[S[k].float().to(dev) for k in('D','E','be','bd','mu')]; thr,sc=S['thr'],S['scale']; n=len(D); g=np.fromfile(L,np.int8); X=np.memmap(A,np.float16,'r').reshape(-1,3072); N=min(N,len(X),len(g)); g=g[:N].copy()
tk=np.fromfile(L[:-5],np.int32)[:N]
for s in np.flatnonzero(tk==1): g[s:s+12]=-1                     # the first tokens of a document do not know their language yet
PL,NL=[[int(x) for x in q.split(',')] for q in(pos,neg)]; K=[PL]+[[x] for x in NL]; G=torch.tensor(g); me=torch.zeros(len(K),n,device=dev); fr=me.clone(); w=torch.zeros(len(K),3072,device=dev); c=[0]*len(K); norms=[]
with torch.no_grad():
    for i in range(0,N,16384):
        r=torch.from_numpy(np.array(X[i:min(i+16384,N)])).to(dev).float(); x=(r-mu)*sc; f=(x-bd)@E.T+be; f=torch.where(f>thr,f,0); norms.append(r[::16].norm(dim=1)); q=G[i:i+16384]
        for h,k in enumerate(K): m=torch.isin(q,torch.tensor(k)).to(dev); me[h]+=f[m].sum(0); fr[h]+=(f[m]>0).sum(0); w[h]+=x[m].sum(0); c[h]+=int(m.sum())
    for h in range(len(K)): me[h]/=c[h]; fr[h]/=c[h]; w[h]/=c[h]
    med=torch.cat(norms).median().item(); dv=w[0]-w[1:].mean(0); own=dv/dv.norm(); u=own
    if '--dir' in a: u=torch.from_numpy(np.load(a[a.index('--dir')+1]).astype(np.float32)).to(dev); u=u/u.norm(); print(f'your direction against the data\'s: cos {(u@own).item():.2f}')
    df=me[0]-me[1:].mean(0); worst=me[1:].amax(0); share=df*(D@u); share=share/(dv@u); U=head().to(dev); U=U-U.mean(0); top=share.topk(64).indices; R=[]
    for q in top[:16].tolist(): R.append(dict(feature=q,share=share[q].item(),fires=fr[0,q].item(),fires_other=fr[1:,q].amax().item(),worst=NL[int(fr[1:,q].argmax())],cos=(D[q]@u).item(),pushes=[T.decode([t]) for t in (U@D[q]).topk(8).indices.tolist()]))
    print(f'{N:,} tokens, {c} per label, block {B}, median norm {med:.0f}')
    for r in R: print(f"#{r['feature']:<6d} share {r['share']:6.1%} | fires on {r['fires']:5.1%} of the label, at most {r['fires_other']:5.1%} of another ({r['worst']}) | cos {r['cos']:.2f} | pushes {r['pushes']}")
    gain=vectors.scalars([B])[B][1]
    def wr(v,nm,d): v=(v/v.norm()*med/10/gain).cpu().numpy(); vectors.write_vec(f'{VD}/{nm}',nm,v,B,d)
    for k in(1,2,4,8,16,64):
        t=top[:k]; v=(df[t][:,None]*D[t]).sum(0); print(f'top {k:2d}: cos to the direction {(v/v.norm()@u).item():.2f}'); wr(v,f'{pre}_n{k}',f'top {k} features of {P}: {t.tolist()}')
    wr(dv,f'{pre}_dir','the mean difference itself')
    best=[r['feature'] for r in sorted(R,key=lambda r:r['fires_other']-r['fires'])[:4]]
    for q in best: wr(D[q],f'{pre}_f{q}',f'feature {q} of {P}')
    print('single features written:',best)
json.dump(dict(sae=P,block=B,features=R),open(O,'w'),indent=1,ensure_ascii=False)
