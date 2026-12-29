"""A detector ("when") and a direction ("what") for steering that is off until it is needed.
  gate_fit.py ids TEXTS.json OUT.bin                            answers {q, a, lab} -> tokens and labels for capture.sh (no card)
  gate_fit.py fit TEXTS.json OUT.bin ACTS/b<B>.f16 B OUTDIR NAME [--neg en] [--miss 5] [--web ACT.f16 LABELS POS]      -> NAME_when, NAME_what (.gguf, .floor.json)
Labels sit on the token BEFORE each token of the reply: that is where the model decides what comes next. NAME_when: logistic regression, lab 1 against 0, so words that only talk about the concept can be told apart from the concept itself.
The gate opens in --miss percent of the other answers (many of them do hold a word of the concept).
NAME_what: difference of means, label 1 against the answers whose "lang" is in --neg, each kind of prompt counted equally. --web: labelled ordinary text as well, POS the positive label (label -1 and 6 unused)."""
import sys,json,numpy as np
A=sys.argv
if A[1]=='ids':
    from tok import T
    c=lambda s:T.encode(s,add_special_tokens=False).ids; R=json.load(open(A[2])); X=[];G=[];S=[]
    for i,r in enumerate(R):
        h=[1,36]+c('{"reasoning_effort": "low"}')+[37,3]+c(r['q'])+[4,34,35]; t=c(r['a']); X+=h+t; G+=[-1]*(len(h)-1)+[r['lab']]*len(t)+[-1]; S+=[i]*(len(h)+len(t))
    m=-len(X)%8192; X+=[2]*m; G+=[-1]*m; S+=[-1]*m; np.array(X,np.int32).tofile(A[3]); np.array(G,np.int8).tofile(A[3]+'.lang'); np.array(S,np.int32).tofile(A[3]+'.row'); print(len(X),'tokens,',G.count(1),'positive,',G.count(0),'negative'); sys.exit()
import torch,vectors,lang_eval as L; torch.set_num_threads(16); torch.manual_seed(0)
R=json.load(open(A[2])); F,act,B,O,N=A[3],A[4],int(A[5]),A[6],A[7]; g=np.fromfile(F+'.lang',np.int8); S=np.fromfile(F+'.row',np.int32); X=torch.from_numpy(np.fromfile(act,np.float16).reshape(-1,3072).astype(np.float32)); g,S=g[:len(X)],S[:len(X)]
te=torch.from_numpy(np.isin(S,[i for i in range(len(R)) if i%5==0])); G=torch.from_numpy(g.astype(np.int64)); med=X[G>=0].norm(dim=1).median(); mu=X[G>=0].mean(0)
xs=[X[(G>=0)&~te]]; ys=[G[(G>=0)&~te]]; Wt=None
if '--web' in A:
    i=A.index('--web'); wa,wl,pos=A[i+1],A[i+2],int(A[i+3]); l=np.fromfile(wl,np.int8); M=np.memmap(wa,np.float16,'r').reshape(-1,3072); l=l[:len(M)]; r=np.random.default_rng(0); pick=lambda lo,hi,n:np.sort(np.concatenate([r.choice(lo+np.flatnonzero(l[lo:hi]==k),n) for k in range(6)])); h=len(l)*3//4
    a=pick(0,h,6000); xs.append(torch.from_numpy(M[a].astype(np.float32))); ys.append(torch.from_numpy((l[a]==pos).astype(np.int64))); b=pick(h,len(l),6000); Wt=(torch.from_numpy(M[b].astype(np.float32)),l[b])
x=(torch.cat(xs)-mu)/med*10; y=torch.cat(ys).float(); w=torch.zeros(3072,requires_grad=True); b=torch.zeros(1,requires_grad=True); o=torch.optim.LBFGS([w,b],max_iter=150,history_size=20,line_search_fn='strong_wolfe'); cw=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
def f(): o.zero_grad(); z=torch.nn.functional.binary_cross_entropy_with_logits(x@w+b,y,weight=cw)+3e-3*w.square().sum(); z.backward(); return z
o.step(f); w=w.detach(); u=w/w.norm()
rd,gain,_=vectors.scalars([B])[B]; k=lambda v:1/(gain*float(v@v))
def save(name,v,zero,one,gate,desc): v=v*float(med)/10/gain; vectors.write_vec(f'{O}/{name}',name,v.numpy(),B,desc); n=float(v.norm()); json.dump(dict(block=B,zero=float(zero)*n,one=float(one)*n,gate=float(gate)*n,caught=float((P>gt).float().mean()),k=k(v),mix=[float(q) for q in rd]),open(f'{O}/{name}.floor.json','w'),indent=1)
s=X@u; P,Q=s[(G==1)&te],s[(G==0)&te]; mx={i:float(s[torch.from_numpy((S==i)&(g==0))].max()) for i in range(len(R)) if R[i]['lab']==0}; arg=lambda n,d: A[A.index(n)+1] if n in A else d
gt=float(np.percentile(list(mx.values()),100-float(arg('--miss','5'))))
first=[float(s[np.flatnonzero((S==i)&(g==1))[0]]) for i in range(len(R)) if R[i]['lab']]
print(f'block {B}: detector on answers it was not trained on: at the gate {float((P>gt).float().mean()):.1%} of positive tokens, {float((Q>gt).float().mean()):.3%} of negative ones | at the very first token of a positive answer {np.mean(np.array(first)>gt):.0%} | negative answers that open it at all {np.mean(np.array(list(mx.values()))>gt):.0%}')
if Wt: z=(Wt[0]@u).numpy(); print('   ordinary text, share of tokens that open it, by label:',{int(q):round(float((z[Wt[1]==q]>gt).mean()),4) for q in np.unique(Wt[1])})
save(N+'_when',u,Q.median(),P.median(),gt,'detector')
neg=arg('--neg','en').split(','); cell=[(L.lid(r['q']),r['lab'],r['lang'] if not r['lab'] else '') for r in R]; X0=lambda c: X[torch.from_numpy(np.isin(S,[i for i,k in enumerate(cell) if k==c])&(g>=0))].mean(0); big=[c for c in sorted(set(cell)) if cell.count(c)>=15]
v=torch.stack([X0(c) for c in big if c[1]]).mean(0)-torch.stack([X0(c) for c in big if not c[1] and c[2] in neg]).mean(0); kind=[c for c in big if c[1] or c[2] in neg]
v=v/v.norm(); a=X@v; save(N+'_what',v,a[G==0].median(),a[G==1].median(),torch.quantile(a[G==0],.9995),'direction'); print(f'   direction from'f'  {kind}, cos to the detector {float(v@u):.2f}, ordinary {float(a[G==0].median()):.1f}, concept {float(a[G==1].median()):.1f}, one unit of strength {float(med)/10:.1f}')
