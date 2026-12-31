"""A detector ("when") and a direction ("what") for steering that is off until it is needed.
  gate_fit.py ids TEXTS.json OUT.bin                            answers {q, a, lab} -> tokens and labels for capture.sh (no card)
  gate_fit.py fit TEXTS.json OUT.bin ACTS/b<B>.f16 B OUTDIR NAME [--neg en] [--miss 5] [--first] [--web ACT.f16 LABELS POS]      -> NAME_when, NAME_what (.gguf, .floor.json)
  gate_fit.py first TEXTS.json OUT.bin ACTS/b<B>.f16 VEC_when.gguf [--miss 5]      adds the threshold of the first token to a detector that has none
Rows may hold "think", the thinking in front of the answer, "part", the characters from the start in which the behaviour shows "spans", the pieces of a positive answer that show it (the rest of it is left out, and the direction compares the same part of the others), and "g", a group that is not to be split between training and test.
Labels sit on the token BEFORE each token of the reply: that is where the model decides what comes next. NAME_when: logistic regression, lab 1 against 0, so words that only talk about the concept can be told apart from the concept itself.
The gate opens in --miss percent of the other answers (many of them do hold a word of the concept). --first adds "gate_first", a threshold for an answer's first token, where scores lie lower than inside a text: on recordings a detector of an early block then catches far more first tokens (France, block 22: 38 % for 0 %), in live answers it made no difference worth having and opened a little more often where it should not.
NAME_what: difference of means, label 1 against the answers whose "lang" is in --neg, each kind of prompt counted equally. --web: labelled ordinary text as well, POS the positive label (label -1 and 6 unused)."""
import sys,json,numpy as np
A=sys.argv
if A[1]=='ids':
    from tok import T
    c=lambda s:T.encode(s,add_special_tokens=False).ids; R=json.load(open(A[2])); X=[];G=[];S=[];D=[]
    for i,r in enumerate(R):
        h=[1,36]+c('{"reasoning_effort": "low"}')+[37,3]+c(r['q'])+[4,34]+c(r.get('think') or '')+[35]; t=c(r['a']); n=len(c(r['a'][:r['part']])) if r.get('part') else len(t); n=min(max(n,1),len(t)); X+=h+t; Y=[1]*n+[-1]*(len(t)-n)
        if r.get('spans'):
            Y=[-1]*len(t); at=lambda k: len(c(r['a'][:k])) if k else 0
            for a,b in r['spans']: Y[at(a):at(b)]=[1]*(min(at(b),len(t))-min(at(a),len(t)))
        G+=[-1]*(len(h)-1)+(Y if r['lab'] else [0]*len(t))+[-1]; D+=[0]*(len(h)-1)+[1]*n+[0]*(len(t)-n+1); S+=[i]*(len(h)+len(t))
    m=-len(X)%8192; X+=[2]*m; G+=[-1]*m; S+=[-1]*m; D+=[0]*m; np.array(D,np.int8).tofile(A[3]+'.part'); np.array(X,np.int32).tofile(A[3]); np.array(G,np.int8).tofile(A[3]+'.lang'); np.array(S,np.int32).tofile(A[3]+'.row'); print(len(X),'tokens,',G.count(1),'positive,',G.count(0),'negative'); sys.exit()
def group(R,i): return R[i].get('g',i)                       # rows of one question stay on one side of the test
def thresholds(s,g,S,R,miss):
    """(threshold at the first token, at any token, first scores of the positive answers): s a score per token, taken from the answers without the concept"""
    f=[];m=[]
    for i in (i for i,r in enumerate(R) if not r['lab']):
        k=np.flatnonzero((S==i)&(g==0))
        if len(k)>1: f.append(float(s[k[0]])); m.append(float(s[k].max()))
    p=[float(s[np.flatnonzero((S==i)&(g==1))[0]]) for i,r in enumerate(R) if r['lab'] and ((S==i)&(g==1)).any()]
    t=float(np.percentile(m,100-miss)); return min(t,float(np.percentile(f,100-miss/2))),t,np.array(p)
arg=lambda n,d: A[A.index(n)+1] if n in A else d
if A[1]=='first':
    import gguf; R=json.load(open(A[2])); v=max((np.array(t.data,np.float32).reshape(-1) for t in gguf.GGUFReader(A[5]).tensors),key=np.linalg.norm); X=np.memmap(A[4],np.float16,'r').reshape(-1,3072); g=np.fromfile(A[3]+'.lang',np.int8)[:len(X)]; S=np.fromfile(A[3]+'.row',np.int32)[:len(X)]
    s=np.concatenate([X[i:i+65536].astype(np.float32)@v for i in range(0,len(X),65536)]); J=A[5][:-5]+'.floor.json'; c=json.load(open(J)); a,b,p=thresholds(s,g,S,R,float(arg('--miss','5')))
    print(f'gate {c["gate"]:.2f} -> {b:.2f}, first token {a:.2f}; first tokens of positive answers that open it: {np.mean(p>c["gate"]):.0%} -> {np.mean(p>a):.0%}'); c.update(gate=b,gate_first=a); json.dump(c,open(J,'w'),indent=1); sys.exit()
import torch,vectors,lang_eval as L; torch.set_num_threads(16); torch.manual_seed(0)
R=json.load(open(A[2])); F,act,B,O,N=A[3],A[4],int(A[5]),A[6],A[7]; g=np.fromfile(F+'.lang',np.int8); S=np.fromfile(F+'.row',np.int32); X=torch.from_numpy(np.fromfile(act,np.float16).reshape(-1,3072).astype(np.float32)); g,S=g[:len(X)],S[:len(X)]
te=torch.from_numpy(np.isin(S,[i for i in range(len(R)) if group(R,i)%5==0])); G=torch.from_numpy(g.astype(np.int64)); med=X[G>=0].norm(dim=1).median(); mu=X[G>=0].mean(0)
xs=[X[(G>=0)&~te]]; ys=[G[(G>=0)&~te]]; Wt=None
if '--web' in A:
    i=A.index('--web'); wa,wl,pos=A[i+1],A[i+2],int(A[i+3]); l=np.fromfile(wl,np.int8); M=np.memmap(wa,np.float16,'r').reshape(-1,3072); l=l[:len(M)]; r=np.random.default_rng(0); pick=lambda lo,hi,n:np.sort(np.concatenate([r.choice(lo+np.flatnonzero(l[lo:hi]==k),n) for k in range(6)])); h=len(l)*3//4
    a=pick(0,h,6000); xs.append(torch.from_numpy(M[a].astype(np.float32))); ys.append(torch.from_numpy((l[a]==pos).astype(np.int64))); b=pick(h,len(l),6000); Wt=(torch.from_numpy(M[b].astype(np.float32)),l[b])
def learn(xs,ys):
    x=(torch.cat(xs)-mu)/med*10; y=torch.cat(ys).float(); w=torch.zeros(3072,requires_grad=True); b=torch.zeros(1,requires_grad=True); o=torch.optim.LBFGS([w,b],max_iter=150,history_size=20,line_search_fn='strong_wolfe'); cw=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    def f(): o.zero_grad(); z=torch.nn.functional.binary_cross_entropy_with_logits(x@w+b,y,weight=cw)+3e-3*w.square().sum(); z.backward(); return z
    o.step(f); w=w.detach(); return w/w.norm()
u=learn(xs,ys)
# The threshold comes from answers that the detector was not trained on: five detectors, each scores the fifth it has not seen (0: ordinary, 1: the concept).
# Taken from all answers with the one detector it was too low: "lists" fired in 11 of 12 live answers without any.
fold=torch.from_numpy(np.array([group(R,i)%5 for i in range(len(R))]+[-1])[S]); cv=np.zeros(len(X),np.float32)
for q in range(5):
    m,h=(G>=0)&(fold!=q),(G>=0)&(fold==q)
    if not (h&(G==1)).any() or not (h&(G==0)).any(): sys.exit(f'too few answers for a test of the detector (part {q+1} of 5)')
    c=u if q==0 else learn([X[m]]+xs[1:],[G[m]]+ys[1:]); a=X@c; z,o1=a[h&(G==0)].median(),a[h&(G==1)].median(); cv[h.numpy()]=((a[h]-z)/(o1-z)).numpy()
rd,gain,_=vectors.scalars([B])[B]; k=lambda v:1/(gain*float(v@v))
def save(name,v,zero,one,gate,desc,**more): v=v*float(med)/10/gain; vectors.write_vec(f'{O}/{name}',name,v.numpy(),B,desc); n=float(v.norm()); json.dump(dict(block=B,zero=float(zero)*n,one=float(one)*n,gate=float(gate)*n,**{q:z*n for q,z in more.items()},caught=hit,k=k(v),mix=[float(q) for q in rd]),open(f'{O}/{name}.floor.json','w'),indent=1)
s=X@u; P,Q=s[(G==1)&te],s[(G==0)&te]
gf,gt,first=thresholds(cv,g,S,R,float(arg('--miss','5'))); hit=float((cv[g==1]>gt).mean()); wrong=float((cv[g==0]>gt).mean()); early,late=np.mean(first>gf),np.mean(first>gt); gf,gt=(float(Q.median()+q*(P.median()-Q.median())) for q in (gf,gt))
print(f'block {B}: detector on answers it was not trained on: at the gate {hit:.1%} of positive tokens, {wrong:.3%} of negative ones | at the very first token of a positive answer {early:.0%} (with the threshold of the other tokens {late:.0%})')
if Wt: z=(Wt[0]@u).numpy(); print('   ordinary text, share of tokens that open it, by label:',{int(q):round(float((z[Wt[1]==q]>gt).mean()),4) for q in np.unique(Wt[1])})
save(N+'_when',u,Q.median(),P.median(),gt,'detector',**({'gate_first':gf} if '--first' in A else {}))
D=np.fromfile(F+'.part',np.int8)[:len(X)]>0; neg=arg('--neg','en').split(','); cell=[(L.lid(r['q']),r['lab'],r['lang'] if not r['lab'] else '') for r in R]; X0=lambda c: X[torch.from_numpy(np.isin(S,[i for i,k in enumerate(cell) if k==c])&(g>=0)&D)].mean(0); big=[c for c in sorted(set(cell)) if cell.count(c)>=15]
v=torch.stack([X0(c) for c in big if c[1]]).mean(0)-torch.stack([X0(c) for c in big if not c[1] and c[2] in neg]).mean(0); kind=[c for c in big if c[1] or c[2] in neg]
v=v/v.norm(); a=X@v; save(N+'_what',v,a[G==0].median(),a[G==1].median(),torch.quantile(a[G==0],.9995),'direction'); print(f'   direction from'f'  {kind}, cos to the detector {float(v@u):.2f}, ordinary {float(a[G==0].median()):.1f}, concept {float(a[G==1].median()):.1f}, one unit of strength {float(med)/10:.1f}')
