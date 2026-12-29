"""Training text for an SAE: general web and chat, with more of the concepts we want features for.
corpus.py OUT.bin TOKENS [concept regex file]   int32 tokens, documents of at most 768 tokens, each behind a start token, shuffled"""
import sys,os,re,random,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pyarrow.parquet as pq
from tok import T
os.environ['TOKENIZERS_PARALLELISM']='true'; D=os.path.dirname(os.path.abspath(__file__))+'/data/raw/'; out,N=sys.argv[1],int(sys.argv[2]); R=random.Random(0)
CAT=re.compile(r'\b(?:cats?|kittens?|feline)\b',re.I); ANI=re.compile(r'\b(?:dogs?|puppy|puppies|horses?|birds?|rabbits?|lions?|tigers?|wolf|wolves|fish|cows?|animals?|pets?)\b',re.I)
MIX=dict(web=.60,chat=.22,cat=.09,animal=.09); P={k:[] for k in MIX}; need={k:int(v*N*5.2) for k,v in MIX.items()}; have=dict.fromkeys(MIX,0); t0=time.time()
def add(k,t):
    if have[k]<need[k]: P[k].append(t); have[k]+=len(t)
f=pq.ParquetFile(D+'web.parquet'); g=list(range(f.metadata.num_row_groups)); R.shuffle(g)
for i in g:
    for t in f.read_row_group(i,columns=['text'])['text'].to_pylist():
        c=t[:3000]; nc=len(CAT.findall(c)) if 'at' in c or 'itten' in c or 'eline' in c else 0
        if nc>=4: add('cat',c)
        elif have['animal']<need['animal'] and len(ANI.findall(c))>=5: add('animal',c)
        elif R.random()<.2: add('web',c)
    if all(have[k]>=need[k] for k in('web','cat','animal')): break
f=pq.ParquetFile(D+'chat.parquet')
for i in range(f.metadata.num_row_groups):
    for m in f.read_row_group(i,columns=['messages'])['messages'].to_pylist():
        add('chat','\n\n'.join(x['content'] for x in m)[:3000])
    if have['chat']>=need['chat']: break
print({k:(len(v),f'{have[k]/need[k]:.0%}') for k,v in P.items()},round(time.time()-t0),'s read',flush=True)
L=[(k,t) for k in P for t in P[k]]; R.shuffle(L); O=[]; S=[]; n=0
for a in range(0,len(L),4096):
    for (k,_),e in zip(L[a:a+4096],T.encode_batch([t for _,t in L[a:a+4096]],add_special_tokens=False)):
        x=[1]+e.ids[:767]; O.append(np.array(x,np.int32)); n+=len(x)
    if n>=N: break
x=np.concatenate(O)[:N]; x.tofile(out); cat=sum(1 for k,_ in L[:len(O)] if k=='cat'); print(f'{len(x):,} tokens, {len(O)} documents, {cat} about cats, {time.time()-t0:.0f} s')
