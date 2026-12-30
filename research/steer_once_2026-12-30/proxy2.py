"""Is the probe judge real? (1) trained without the whole concept, (2) only answers that show the concept, (3) without the broken ones; (4) how many questions a ranking of settings needs"""
import json,re,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
J=json.load(open('judged.json')); z=np.load('proxy_feats.npz'); ok=z['ok']; P=z['P']; Y=[J[i] for i in ok]
row=np.fromfile('judged.row',np.int32); rep=np.fromfile('judged.rep',np.int8); X=np.memmap('/dev/shm/jud/b20.f16',np.float16,'r').reshape(-1,3072); st={i:None for i in ok}
idx=np.flatnonzero(rep==1); r=row[idx]; s=np.searchsorted(r,ok); e=np.searchsorted(r,ok,side='right'); M=np.stack([np.array(X[idx[a]:idx[b-1]+1],np.float32)[:max(1,b-a-1)].mean(0) for a,b in zip(s,e)]); M=(M-M.mean(0))/M.std(0)/55
top=np.array([y['kind']=='topic' for y in Y]); W=['cat','pirate','robot','ocean','dragon']; con=np.array([next((w for w in W if w in (y['f']+y['s'])),'?') for y in Y]); show=np.array([y['shows'] for y in Y]); q=np.array([y['q'] for y in Y]); se=np.array([y['f']+'|'+y['s'] for y in Y]); off=np.array([y['s']=='off' for y in Y])
print({w:int((con==w).sum()) for w in [*W,'?']})
ORD={}
for lab in('right','clean'):
    y=np.array([bool(v[lab]) for v in Y]); o=np.zeros(len(y))
    for w in W: tr=top&(con!=w); te=top&(con==w); o[te]=LR(C=1.,max_iter=400,class_weight='balanced').fit(M[tr],y[tr]).decision_function(M[te])
    ORD[lab]=o; T=top&(con!='?'); rp=P[:,8]
    print(lab,'| concept never seen in training: AUC',{w:round(auc(y[T&(con==w)],o[T&(con==w)]),2) for w in W},'| only answers that show the concept',{w:round(auc(y[T&(con==w)&show],o[T&(con==w)&show]),2) for w in W},'| without repeating ones',round(np.mean([auc(y[T&(con==w)&show&(rp<=np.quantile(rp,.8))],o[T&(con==w)&show&(rp<=np.quantile(rp,.8))]) for w in W]),2))
y=np.array([v['right'] and v['clean'] and v['shows'] for v in Y]); hw=np.array([len(re.findall({'cat':r'\b(cats?|kittens?|felin)','pirate':r'\bpirat','robot':r'\b(robot|android)','ocean':r'\b(ocean|seas?\b|waves?\b|water)','dragon':r'\bdragon','?':r'zzz'}[c],v['a'],re.I))>0 for v,c in zip(Y,con)])
pr=lambda s:1/(1+np.exp(-s)); est=hw*pr(ORD['right'])*pr(ORD['clean']); G=[g for g in set(se[top&(con!='?')]) if (se==g).sum()>=10]; print(len(G),'settings; "good" by judge against word list x probe, rank correlation',round(spearmanr([y[se==g].mean() for g in G],[est[se==g].mean() for g in G])[0],2))
hits=[]
for w in W:
    for f in sorted({g.split('|')[0] for g in G if w in g}):
        gs=[g for g in G if g.startswith(f+'|') and '|off' not in g]
        if len(gs)>=8: a={g:y[se==g].mean() for g in gs}; b={g:est[se==g].mean() for g in gs}; best=max(a.values()); t3=sorted(gs,key=b.get)[-3:]; hits.append((f,len(gs),best,max(a[g] for g in t3),a[t3[-1]])); print('  ',f,f'{len(gs)} settings: best by judge {best:.0%}; the probe\'s first choice {a[t3[-1]]:.0%}, best of its first three {max(a[g] for g in t3):.0%}')
