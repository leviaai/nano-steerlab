"""One threshold for the whole reply against one threshold per position (same 5 % budget of wrong openings), and a detector trained on the decision points only"""
import json,re,numpy as np,torch,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression as LR
g=np.fromfile('gate.lab',np.int8); S=np.fromfile('gate.row',np.int32); R=json.load(open('gate_rows.json')); n=len(g); ids=np.fromfile('gate.bin',np.int32)[:n]
from collections import defaultdict
D='cuda:0'; core=lambda q:re.sub(r' Answer in.*','',q)
def lbfgs(X,y,wt,wd=3e-3):
    w=torch.zeros(X.shape[1],device=D,requires_grad=True); b=torch.zeros(1,device=D,requires_grad=True); o=torch.optim.LBFGS([w,b],max_iter=100,history_size=15,line_search_fn='strong_wolfe')
    def c(): o.zero_grad(); z=torch.nn.functional.binary_cross_entropy_with_logits(X@w+b,y,weight=wt)+wd*w.square().sum(); z.backward(); return z
    o.step(c); return w.detach(),b.detach()
for st in('fr','topic'):
    rows=[i for i,r in enumerate(R) if r['set']==st]; pos={i:np.flatnonzero((S==i)&(g>=0)) for i in rows}; lab={i:R[i]['lab'] for i in rows}
    print('=====',st)
    for b in ((24,26,27,29,32) if st=='fr' else (17,22,26,29,32)):
        X=torch.from_numpy(np.fromfile(f'/dev/shm/gate/b{b}.f16',np.float16).reshape(-1,3072).astype(np.float32)[:n]); out=defaultdict(list)
        for seed in range(4):
            cores=sorted({core(R[i]['q']) for i in rows}); p=np.random.default_rng(seed).permutation(cores); fo={c:k%5 for k,c in enumerate(p)}; sc={}; sf={}
            for k in range(5):
                tr=[i for i in rows if fo[core(R[i]['q'])]!=k]; te=[i for i in rows if fo[core(R[i]['q'])]==k]; a=np.concatenate([pos[i] for i in tr]); mu=X[a].mean(0); sd=(X[a]-mu).norm(dim=1).median(); y=torch.from_numpy((g[a]==1).astype(np.float32)).to(D); wt=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
                N=lambda j:((X[j]-mu)/sd*10).to(D); w,c=lbfgs(N(a),y,wt); [sc.__setitem__(i,(N(pos[i])@w+c).cpu().numpy()) for i in te]
                f=np.array([pos[i][0] for i in tr]); yf=torch.from_numpy(np.array([lab[i] for i in tr],np.float32)).to(D); wf=torch.where(yf>0,.5/yf.mean(),.5/(1-yf.mean())); w2,c2=lbfgs(N(f),yf,wf,3e-2); [sf.__setitem__(i,float((N(pos[i][:1])@w2+c2)[0])) for i in te]
            neg=[i for i in rows if not lab[i]]; P=[i for i in rows if lab[i]]
            # thresholds are set on one random half of the other replies, wrong openings counted on the second half
            h=np.random.default_rng(seed+99).permutation(neg); A,B=h[:len(h)//2],h[len(h)//2:]
            def ev(nm,opens): out[nm].append((np.mean([opens(i)==0 for i in P]),np.mean([opens(i)<3 for i in P]),np.mean([opens(i)<9999 for i in P]),np.mean([opens(i)<9999 for i in B])))
            first=lambda m:int(np.argmax(m)) if m.any() else 9999
            t=np.percentile([sc[i].max() for i in A],95); ev('one threshold',lambda i:first(sc[i]>t))
            z=lambda v,q:np.percentile(v,q); t0=z([sc[i][0] for i in A],97.5); t1=z([sc[i][1:].max() for i in A],97.5)
            ev('own threshold at the first token',lambda i:first(np.r_[sc[i][:1]>t0,sc[i][1:]>t1])); tf=z([sf[i] for i in A],97.5)
            ev('own detector at the first token',lambda i:first(np.r_[sf[i]>tf,sc[i][1:]>t1]))
        for nm,v in out.items(): m=np.mean(v,0); print(f'block {b} {nm:34s} first token {m[0]:4.0%} | within 3 {m[1]:4.0%} | ever {m[2]:4.0%} | wrong openings, fresh replies {m[3]:.1%}',flush=True)
