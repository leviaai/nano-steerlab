"""Detectors compared on replies not trained on (5 folds by question). Threshold for all: 5 % of the other replies ever open. Then: how many of the wanted replies open at the first token / within 3 / at all, and the median delay"""
import json,re,sys,time,numpy as np,torch
D='cuda:0'; g=np.fromfile('gate.lab',np.int8); S=np.fromfile('gate.row',np.int32); R=json.load(open('gate_rows.json')); n=len(g); t0=time.time(); torch.manual_seed(0)
B=[8,12,17,20,22,24,26,27,29,32]; XB={b:torch.from_numpy(np.fromfile(f'/dev/shm/gate/b{b}.f16',np.float16).reshape(-1,3072).astype(np.float32)[:n]) for b in B}
def core(q): return re.sub(r' Answer in.*','',q)
def fit(X,y,rowid,kind,wd=3e-3,hid=0,pool=False,k=0):
    d=X.shape[1]; cw=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    if k: P=torch.nn.Sequential(torch.nn.Linear(d,k,bias=False),torch.nn.Flatten()).to(D); c=torch.nn.Linear(k,1).to(D); q=torch.nn.Parameter(torch.zeros(k,device=D)); par=[*P.parameters(),*c.parameters(),q]; f=lambda x:(lambda z:c(z)[:,0]+(q*z*z).sum(1))(P(x))       # a small subspace, scored by position and by length in it
    elif hid: m=torch.nn.Sequential(torch.nn.Linear(d,hid),torch.nn.GELU(),torch.nn.Linear(hid,1)).to(D); par=list(m.parameters()); f=lambda x:m(x)[:,0]
    else: w=torch.zeros(d,device=D,requires_grad=True); b=torch.zeros(1,device=D,requires_grad=True); par=[w,b]; f=lambda x:x@w+b
    lossf=torch.nn.functional.binary_cross_entropy_with_logits
    if not(hid or k):
        o=torch.optim.LBFGS(par,max_iter=120,history_size=15,line_search_fn='strong_wolfe')
        def cl(): o.zero_grad(); z=lossf(f(X),y,weight=cw)+wd*w.square().sum(); z.backward(); return z
        o.step(cl)
        if pool:                              # then: the highest token of every other reply counts as much as all its tokens (what makes a gate open by mistake)
            u,inv=rowid.unique(return_inverse=True); neg=torch.zeros(len(u),device=D).scatter_reduce(0,inv,y,'amax')==0; oo=torch.optim.LBFGS(par,max_iter=80,history_size=15,line_search_fn='strong_wolfe')
            def cl2():
                oo.zero_grad(); z=f(X); t=.5; top=t*torch.zeros(len(u),device=D).scatter_reduce(0,inv,(z/t).detach(),'amax',include_self=False); lse=top+t*torch.log(torch.zeros(len(u),device=D).index_add(0,inv,torch.exp((z-top[inv])/t))); l=lossf(z,y,weight=cw)+lossf(lse[neg],torch.zeros(int(neg.sum()),device=D))+wd*w.square().sum(); l.backward(); return l
            oo.step(cl2)
    else:
        o=torch.optim.AdamW(par,lr=1e-3,weight_decay=.3)
        for _ in range(400): i=torch.randint(0,len(X),(4096,),device=D); o.zero_grad(); lossf(f(X[i]),y[i],weight=cw[i]).backward(); o.step()
    return lambda x:f(x).detach()
def seq(s,mode):                              # combine the scores inside one reply, causal
    if mode=='token': return s
    if mode=='mean of 2': return np.r_[s[:1],(s[1:]+s[:-1])/2]
    if mode=='ema .5':
        o=s.copy()
        for i in range(1,len(s)): o[i]=.5*o[i-1]+.5*s[i]
        return o
    if mode=='cusum':
        o=np.zeros(len(s)); a=0
        for i,x in enumerate(s): a=max(0,a)+x; o[i]=a
        return o
def report(nm,sc,rows,modes=('token',)):
    for md in modes:
        q={i:seq(sc[(S==i)&(g>=0)],md) for i in rows}; neg=[q[i].max() for i in rows if not R[i]['lab']]; th=np.percentile(neg,95); pos=[q[i] for i in rows if R[i]['lab']]; d=[int(np.argmax(p>th)) if (p>th).any() else 9999 for p in pos]
        hard={k:np.mean([q[i].max()>th for i in rows if not R[i]['lab'] and R[i]['lang']==k]) for k in sorted({R[i]['lang'] for i in rows if not R[i]['lab']})}
        f=np.array([p[0] for p in pos]); ng=np.array([q[i][0] for i in rows if not R[i]['lab']]); a=(f[:,None]>ng[None]).mean()
        print(f"{nm+('' if md=='token' else ', '+md):44s} first token {np.mean(np.array(d)==0):4.0%} | within 3 {np.mean(np.array(d)<3):4.0%} | ever {np.mean(np.array(d)<9999):4.0%} | delay {np.median(d):4.0f} | AUC at the first token {a:.3f} | wrong openings by kind",{k:f'{v:.0%}' for k,v in hard.items()},flush=True)
for st in ('fr','topic'):
    rows=[i for i,r in enumerate(R) if r['set']==st]; m=torch.from_numpy(np.isin(S,rows)&(g>=0)); print('=====',st,sum(R[i]['lab'] for i in rows),'wanted,',sum(1-R[i]['lab'] for i in rows),'other')
    cores=sorted({core(R[i]['q']) for i in rows}); rng=np.random.default_rng(0); fold={c:k%5 for k,c in enumerate(rng.permutation(cores))}; fo=torch.from_numpy(np.array([fold[core(R[i]['q'])] if i in set(rows) else -1 for i in S]))
    rid=torch.from_numpy(S.astype(np.int64)); y=torch.from_numpy(g.astype(np.float32))
    def run(nm,X,modes=('token',),**kw):
        sc=np.full(n,-1e9,np.float32)
        for k in range(5):
            tr=(m&(fo!=k)); te=(m&(fo==k)); mu=X[tr].mean(0); sd=X[tr].sub(mu).norm(dim=1).median(); x=((X[tr]-mu)/sd*10).to(D); f=fit(x,y[tr].to(D),rid[tr].to(D),'',**kw); sc[te.numpy()]=f(((X[te]-mu)/sd*10).to(D)).cpu().numpy()
        report(nm,sc,rows,modes); return sc
    keep={}
    for b in B: keep[b]=run(f'logistic, block {b}',XB[b],('token','mean of 2','ema .5','cusum') if b in(22,26) else ('token',))
    b0=26 if st=='fr' else 22
    sc=np.full(n,-1e9,np.float32); X=XB[b0]
    for k in range(5): tr=m&(fo!=k); te=m&(fo==k); v=X[tr&(y==1)].mean(0)-X[tr&(y==0)].mean(0); sc[te.numpy()]=(X[te]@(v/v.norm())).numpy()
    report(f'difference of means, block {b0}',sc,rows)
    for b in ((22,26) if st=='fr' else (22,26,29)): run(f'logistic + worst token, block {b}',XB[b],pool=True)
    for k in (2,8): run(f'subspace of {k}, block {b0}',XB[b0],k=k)
    run(f'small network (64), block {b0}',XB[b0],hid=64)
    for bs in ((17,22,26),(20,24,27),(22,26,29,32)): run(f'logistic on blocks {bs}',torch.cat([XB[b]/XB[b].norm(dim=1).median()*100 for b in bs],1)); 
    run('blocks (22,26,29) + worst token',torch.cat([XB[b]/XB[b].norm(dim=1).median()*100 for b in (22,26,29)],1),pool=True)
    z=lambda s:(s-np.median(s[m.numpy()]))/s[m.numpy()].std(); report('average of six single-block detectors',sum(z(keep[b]) for b in (20,22,24,26,27,29)),rows,('token','ema .5'))
    print(f'{time.time()-t0:.0f} s')
