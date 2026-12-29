"""Find the features of a concept.  find.py SAE.pt ACT.f16 TOKENS.bin 'concept regex' OUT.json ['near-concept regex'] [--rows 1500000]
1 documents with the concept against near concepts and the rest: how well each feature tells them apart (AUC of its mean over a document)
2 the direction mean(concept) - mean(rest) taken apart: (difference of a feature's mean) x (its direction . the difference), so real activations are encoded, never the vector
3 what the direction says: the tokens it pushes up (output matrix), and the words it fires on"""
import sys,re,json,struct,torch,numpy as np,collections
from tok import T
args=[a for a in sys.argv[1:] if not a.startswith('--')]; rows=int(sys.argv[sys.argv.index('--rows')+1]) if '--rows' in sys.argv else 1_500_000
if '--rows' in sys.argv: args.remove(str(rows))
P,ACT,TOK,rx,OUT=args[:5]; near=args[5] if len(args)>5 else r'\b(dogs?|pupp(y|ies)|horses?|birds?|rabbits?|lions?|tigers?|wol(f|ves)|pets?|animals?)\b'
dev='cuda' if torch.cuda.is_available() else 'cpu'; S=torch.load(P,weights_only=True); D,E,be,bd,mu=[S[k].float().to(dev) for k in('D','E','be','bd','mu')]; thr,sc=S['thr'],S['scale']; n=len(D)
tk=np.fromfile(TOK,np.int32); X=np.memmap(ACT,np.float16,'r').reshape(-1,3072); N=min(len(X),len(tk),rows); tk=tk[:N]; X=X[:N]; X=X[:N]
st=np.flatnonzero(tk==1); en=np.append(st[1:],N); docs=[(a,b) for a,b in zip(st,en) if b-a>=60]; C=re.compile(rx,re.I); W=re.compile(near,re.I); txt=T.decode_batch([tk[a+1:b].tolist() for a,b in docs])
lab=np.array([2 if len(C.findall(t))>=4 else 0 if C.search(t) else 1 if len(W.findall(t))>=4 else -1 for t in txt])   # 2 concept, 1 near, -1 rest, 0 left out
did=np.full(N,-1,np.int64)
for i,(a,b) in enumerate(docs): did[a+4:b]=i
F=torch.zeros(len(docs),n,device=dev); cnt=torch.zeros(len(docs),device=dev); mx=torch.zeros(n,device=dev); fires=torch.zeros(n,device=dev); w=torch.zeros(2,3072,device=dev); wc=[0,0]; L=torch.tensor(lab,device=dev); dt=torch.tensor(did,device=dev)
def enc(x): f=(x-bd)@E.T+be; return torch.where(f>thr,f,0)
with torch.no_grad():
    for i in range(0,N,16384):
        x=(torch.from_numpy(np.array(X[i:i+16384])).to(dev).float()-mu)*sc; j=dt[i:i+16384]; k=j>=0; x,j=x[k],j[k]; f=enc(x)
        F.index_add_(0,j,f); cnt.index_add_(0,j,torch.ones(len(j),device=dev)); mx=torch.maximum(mx,f.amax(0)); fires+=(f>0).sum(0)
        for h,m in enumerate((L[j]==2,(L[j]==1)|(L[j]==-1))): w[h]+=x[m].sum(0); wc[h]+=int(m.sum())
    F/=cnt[:,None].clamp_min(1); c,ne,re_=F[L==2],F[L==1],F[L==-1]; dv=w[0]/wc[0]-w[1]/wc[1]; u=dv/dv.norm()
    def auc(a,b): r=torch.cat([a,b]).argsort(0).argsort(0).float(); m=torch.cat([a,b]); r=r+torch.zeros_like(r); return ((r[:len(a)].sum(0)-len(a)*(len(a)-1)/2)/(len(a)*len(b)))
    # ties at zero: count them half, by a tiny random order
    g=torch.Generator(device=dev).manual_seed(0); J=lambda z: z+1e-9*torch.rand(z.shape,generator=g,device=dev); A1,A2=auc(J(c),J(ne)),auc(J(c),J(re_))
    share=(c.mean(0)-torch.cat([ne,re_]).mean(0))*(D@u)/dv.norm()
    f=json.load(open('/path/to/nano-kit/models/Mistral-5-Nano/consolidated.safetensors.index.json'))['weight_map']
    def ten(name):
        p='/path/to/nano-kit/models/Mistral-5-Nano/'+f[name]
        with open(p,'rb') as h: l=struct.unpack('<Q',h.read(8))[0]; m=json.loads(h.read(l))[name]; h.seek(8+l+m['data_offsets'][0]); r=h.read(m['data_offsets'][1]-m['data_offsets'][0])
        return torch.from_numpy((np.frombuffer(r,'<u2').astype(np.uint32)<<16).view(np.float32).reshape(m['shape']).copy()) if m['dtype']=='BF16' else torch.from_numpy(np.frombuffer(r,'<f4').reshape(m['shape']).copy())
    U=ten('output.weight'); nw=ten('norm.weight'); U=(U*nw)
    print(f'{N:,} tokens; documents: {int((L==2).sum())} concept, {int((L==1).sum())} near, {int((L==-1).sum())} rest | {n} features, {(fires==0).float().mean():.0%} never fired')
    ok=(fires>20); s=torch.where(ok,torch.minimum(A1,A2),0); pick=list(dict.fromkeys(s.topk(8).indices.tolist()+share.topk(8).indices.tolist())); R=[]
    vocab=lambda i: T.decode([int(i)])
    for q in pick:
        v=(U@D[q].cpu()); top=[vocab(i) for i in v.topk(10).indices]; best=collections.Counter()
        for i in range(0,N,16384*4):
            y=(torch.from_numpy(np.array(X[i:i+16384])).to(dev).float()-mu)*sc; y=(y-bd)@E[q]+be[q]
            for o in (y>0.4*mx[q]).nonzero()[:,0].tolist(): best[vocab(tk[i+o]).strip()]+=1
        R.append(dict(feature=q,auc_near=A1[q].item(),auc_rest=A2[q].item(),share=share[q].item(),max=mx[q].item(),fires=(fires[q]/N).item(),cos=(D[q]@u).item(),pushes=top,fires_on=[a for a,_ in best.most_common(10)]))
    R.sort(key=lambda r:-r['share'])
    for r in R: print(f"#{r['feature']:<6d} AUC near {r['auc_near']:.2f} rest {r['auc_rest']:.2f} | share of the direction {r['share']:6.1%} cos {r['cos']:.2f} | fires {r['fires']:.2%} max {r['max']:.0f} | pushes {r['pushes'][:7]} | on {r['fires_on'][:7]}")
json.dump(dict(sae=P,concept=rx,direction=(u/sc).cpu().tolist(),features=R),open(OUT,'w'))
