"""Training text for language features: corpus_lang.py OUT.bin TOKENS   (run with python -I)
40% English web and chat, 5% English about France, 14% French, 9% each Spanish, German, Italian, 14% documents that switch from English to another language or back.
OUT.bin.lang: one label per token (0 English, 1 French, 2 Spanish, 3 German, 4 Italian, 5 English about France, 6 mixed)"""
import sys,os,re,random,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pyarrow.parquet as pq
from tok import T
D=os.path.dirname(os.path.abspath(__file__))+'/data/raw/'; out,N=sys.argv[1],int(sys.argv[2]); R=random.Random(1); t0=time.time()
W=2500; need=lambda f:int(f*N/480)+50
def texts(f,n,col='text',ok=lambda t:True,skip=0):
    p=pq.ParquetFile(D+f); o=[]
    for i in range(skip,p.metadata.num_row_groups):
        for t in p.read_row_group(i,columns=[col])[col].to_pylist():
            if len(t)>400 and ok(t): o.append(t[:W])
            if len(o)>=n: return o
    return o
FR=re.compile(r'\b(?:France|French|Paris|Parisian|Lyon|Marseille|Provence|Bordeaux)\b')
L=[(0,t) for t in texts('web.parquet',need(.28),skip=5)]
L+=[(5,t) for t in texts('web.parquet',need(.05),ok=lambda t:len(FR.findall(t[:W]))>=4,skip=1)]
p=pq.ParquetFile(D+'chat.parquet'); C=['\n\n'.join(x['content'] for x in m)[:W] for i in range(3) for m in p.read_row_group(i,columns=['messages'])['messages'].to_pylist()][:need(.12)]; L+=[(0,t) for t in C]
X={k:texts(f+'.parquet',int(need(w)*1.3)) for k,f,w in((1,'fra_Latn',.21),(2,'spa_Latn',.12),(3,'deu_Latn',.12),(4,'ita_Latn',.12))}
for k,w in((1,.14),(2,.09),(3,.09),(4,.09)): L+=[(k,t) for t in X[k][:need(w)]]
E=texts('web.parquet',need(.14),skip=30); mix=[]
for e in E:
    k=R.choice([1,1,1,2,3,4]); f=R.choice(X[k][need({1:.14}.get(k,.09)):]); a,b=(e,f) if R.random()<.7 else (f,e); s=re.split(r'(?<=[.!?])\s+',a[:900]); t=re.split(r'(?<=[.!?])\s+',b[:900]); mix.append((6,' '.join(s[:-1] or s)+' '+' '.join(t[1:] or t)))
L+=mix; R.shuffle(L); O=[]; G=[]; n=0
for a in range(0,len(L),4096):
    for (k,_),e in zip(L[a:a+4096],T.encode_batch([t for _,t in L[a:a+4096]],add_special_tokens=False)):
        x=[1]+e.ids[:639]; O.append(np.array(x,np.int32)); G.append(np.full(len(x),k,np.int8)); n+=len(x)
x=np.concatenate(O); g=np.concatenate(G); print(f'{len(x):,} tokens made'); x=x[:N]; g=g[:N]; x.tofile(out); g.tofile(out+'.lang')
print(f'{len(x):,} tokens |',{k:f'{(g==k).mean():.1%}' for k in range(7)},f'{time.time()-t0:.0f} s')
