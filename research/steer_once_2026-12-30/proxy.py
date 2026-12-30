import os,sys,json,re,collections,time
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
import numpy as np,torch,zlib
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import RidgeClassifier,LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
from lens import head
t0=time.time(); J=json.load(open('judged.json')); ids=np.fromfile('judged.bin',np.int32); row=np.fromfile('judged.row',np.int32); rep=np.fromfile('judged.rep',np.int8); n=len(ids)//8192*8192
D='cuda:0'; U=head().to(D).half(); NL=np.zeros(n); H=np.zeros(n); RK=np.zeros(n)
X=np.memmap('/dev/shm/jud/b38.f16',np.float16,'r').reshape(-1,3072)
for a in range(0,n-1,2048):
    b=min(a+2048,n-1); x=torch.from_numpy(np.array(X[a:b])).to(D).float(); x=x/x.pow(2).mean(1,keepdim=True).sqrt(); z=(x@U.float().T); lp=z.log_softmax(1); t=torch.from_numpy(ids[a+1:b+1].astype(np.int64)).to(D)
    l=-lp.gather(1,t[:,None])[:,0]; NL[a:b]=l.cpu(); H[a:b]=-(lp.exp()*lp).sum(1).cpu(); RK[a:b]=(z>z.gather(1,t[:,None])).sum(1).cpu()
print('lens at block 38: median token NLL',np.median(NL[rep[1:n+1]==1]) if 0 else np.median(NL[:n-1][rep[1:n]==1]),f'{time.time()-t0:.0f} s')
F=collections.defaultdict(list); st=np.flatnonzero(np.r_[True,row[1:]!=row[:-1]]); en=np.r_[st[1:],len(row)]; ok=[]; mean={b:[] for b in (20,26,29,32,35,38)}
mm={b:np.memmap(f'/dev/shm/jud/b{b}.f16',np.float16,'r').reshape(-1,3072) for b in mean}
for s,e in zip(st,en):
    i=row[s]
    if i<0 or e>n-1: continue
    r=np.flatnonzero(rep[s:e]==1)+s; w=r-1; l=NL[w]; ok.append(i); k=len(l); win=np.convolve(l,np.ones(8)/8,'valid') if k>=8 else [l.mean()]
    a=J[i]['a']; W=re.findall(r"\w+",a.lower()); g=[tuple(W[q:q+3]) for q in range(len(W)-2)]
    for nm,v in dict(nll=l.mean(),nll_max8=np.max(win),surprise=(l>7).mean(),n_surprise=(l>7).sum(),top_rank=(RK[w]>50).mean(),entropy=H[w].mean(),nll_minus_H=(l-H[w]).mean(),length=k,rep3=1-len(set(g))/max(1,len(g)),zip=-len(zlib.compress(a.encode()))/max(1,len(a.encode()))).items(): F[nm].append(v)
    for b in mean: mean[b].append(np.array(mm[b][r[:-1]] if len(r)>1 else mm[b][r],np.float32).mean(0))
Y=[J[i] for i in ok]; kind=np.array([y['kind'] for y in Y]); setg=np.array([y['f']+y['s'] for y in Y]); q=np.array([y['q'] for y in Y]); R=dict(n=len(Y))
print(f'features {time.time()-t0:.0f} s')
def rep_(name,score,lab,m):
    y=np.array([not v[lab] for v in Y])[m]; s=np.asarray(score,float)[m]; g=setg[m]; A=auc(y,s); G=[(s[g==x].mean(),y[g==x].mean()) for x in set(g) if (g==x).sum()>=8]; r=spearmanr(*zip(*G))[0]; R[f'{name}|{lab}|{kind[m][0]}']=(A,r); return f'{A:.2f}/{r:+.2f}'
print(f"{'cheap measure':26s}",*(f'{k[:5]}:{l}'.rjust(16) for k in('language','topic') for l in('right','clean')),'   AUC one answer / rank corr. of settings')
def line(nm,s): print(f'{nm:26s}',*(rep_(nm,s,l,kind==k).rjust(16) for k in('language','topic') for l in('right','clean')),flush=True)
for nm in F: line(nm,F[nm])
P=np.stack([F[k] for k in F],1); P=(P-P.mean(0))/P.std(0)
def cv(Z,lab,m,groups):   # groups never shared between training and test
    y=np.array([not v[lab] for v in Y]); o=np.zeros(len(y)); I=np.flatnonzero(m)
    for tr,te in GroupKFold(5).split(I,y[I],groups[I]): c=LogisticRegression(C=Z[1],max_iter=400,class_weight='balanced').fit(Z[0][I[tr]],y[I[tr]]); o[I[te]]=c.decision_function(Z[0][I[te]])
    return o
fam=np.array([y['f'].split('_')[0] for y in Y]); fam2=np.array([y['s'].split(':')[0] for y in Y])
for nm,Z in [('all cheap ones together',(P,1.))]+[(f'probe on block {b}',(lambda x:((x-x.mean(0))/x.std(0)/55))(np.stack(mean[b])) ) for b in mean]:
    if not isinstance(Z,tuple): Z=(Z,1.)
    for gn,g in (('questions',q),('vectors',fam2)):
        o={}
        for k in('language','topic'):
            for l in('right','clean'): o[k,l]=cv(Z,l,kind==k,g)
        print(f'{(nm+", new "+gn)[:34]:34s}',*(rep_(nm+gn,o[k,l],l,kind==k).rjust(14) for k in('language','topic') for l in('right','clean')),flush=True)
json.dump(R,open('proxy.json','w'),indent=1); np.savez('proxy_feats.npz',P=P,ok=ok); print(f'{time.time()-t0:.0f} s')
