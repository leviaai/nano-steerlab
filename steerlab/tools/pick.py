"""Which features of an SAE (or booster) to steer with, by what they PUSH: pick.py SAE.pt SCAN.f16 LABELS 'cats?|kittens?' OUTDIR PREFIX BLOCK [--n 3] [--label 1] [--rows 200000]
SCAN/LABELS: the labelled texts of `find` (1 concept, 0 other). push: how far a feature's direction lifts the words of the concept above ordinary tokens (in standard deviations).
Writes the best n features, and `_mix`: every feature that both fires more in texts on the concept and pushes its words, weighted by that difference. That is the plain direction without the parts that have nothing to do with the words."""
import sys,json,re,torch,numpy as np,vectors
from tok import T
from lens import head
a=sys.argv; P,A,L,W,VD,pre,B=a[1:8]; B=int(B); n=int(a[a.index('--n')+1]) if '--n' in a else 3; lab=int(a[a.index('--label')+1]) if '--label' in a else 1; rows=int(a[a.index('--rows')+1]) if '--rows' in a else 200000; torch.set_num_threads(16)
S=torch.load(P,weights_only=True); D,E,be,bd,mu=[S[k].float() for k in('D','E','be','bd','mu')]; thr,sc=S['thr'],S['scale']; g=torch.from_numpy(np.fromfile(L,np.int8).astype(np.int64)); X=torch.from_numpy(np.fromfile(A,np.float16,count=rows*3072).reshape(-1,3072).astype(np.float32)); N=min(len(X),len(g)); X,g=X[:N],g[:N]; g=torch.where(g==lab,1,torch.where(g==0,0,-1))          # other concepts count for neither side
U=head(); U=U-U.mean(0); R=re.compile(r'(?:'+W+')',re.I); ids=[t for t in range(len(U)) if R.fullmatch(T.decode([t]).strip())]; assert ids,'no single token is one of these words'
torch.manual_seed(0); q=U[torch.randperm(len(U))[:8000]]@D.T; z=(U[ids]@D.T-q.mean(0))/q.std(0); push=z.topk(min(3,len(ids)),0).values.mean(0)
f=torch.cat([(lambda y:torch.where(y>thr,y,0))(((x-mu)*sc-bd)@E.T+be) for x in X.split(4096)]); df=f[g==1].mean(0)-f[g==0].mean(0); on=(f>0).float(); fr1,fr0=on[g==1].mean(0),on[g==0].mean(0)
med=X.norm(dim=1).median().item(); gain=vectors.scalars([B])[B][1]; O=[]
def wr(v,nm,t): vectors.write_vec(f'{VD}/{nm}',nm,(v/v.norm()*med/10/gain).numpy(),B,t); O.append(nm)
print(f'block {B}: the words as tokens:',[T.decode([t]) for t in ids[:10]])
ok=torch.where((fr1>.005)&(fr1>3*fr0),push,-9.); top=ok.topk(n).indices.tolist()       # has to fire on the concept, too
for q in top: print(f"  #{q}{' (booster)' if q>=S.get('base',1<<30) else ''} push {push[q]:.1f} | fires on {fr1[q]:.1%} of the concept's text, {fr0[q]:.1%} of other | {[T.decode([t]) for t in (U@D[q]).topk(6).indices.tolist()]}"); wr(D[q],f'{pre}_f{q}',f'feature {q} of {P}')
wr(df[top[0]]*D[top[0]]+df[top[1]]*D[top[1]],f'{pre}_pair',f'features {top[:2]} of {P}')
m=(df>0)&(push>2)&(fr1>3*fr0); v=(df[m][:,None]*D[m]).sum(0); dv=((X[g==1].mean(0)-X[g==0].mean(0))*sc)
if m.any(): print(f'  mix: {int(m.sum())} features, cos to the plain direction {(v/v.norm()@(dv/dv.norm())).item():.2f}, pushes {[T.decode([t]) for t in (U@v).topk(8).indices.tolist()]} | plain pushes {[T.decode([t]) for t in (U@dv).topk(8).indices.tolist()]}'); wr(v,f'{pre}_mix',f'{int(m.sum())} features of {P}')
wr(dv,f'{pre}_dir','the plain difference'); json.dump(O,open(f'{VD}/{pre}.pick','w'))
