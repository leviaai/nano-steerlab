"""General training text for SAEs that have to serve many concepts: corpus_general.py OUT.bin TOKENS   (run with python -I)
38% English web, 26% chat in the model's own form ([INST]..[/INST]), 11% code, 7% maths, 18% other languages (French, Spanish, German, Italian, Chinese). Documents up to 1,024 tokens, each behind a start token.
OUT.bin.kind: one int8 per token (0 web, 1 chat, 2 code, 3 maths, 4 other languages)"""
import sys,os,gzip,json,random,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pyarrow.parquet as pq
import paths
from tok import T
D=paths.RAW; out,N=sys.argv[1],int(sys.argv[2]); R=random.Random(7); t0=time.time(); W=4200
SET=[36]+T.encode('{"reasoning_effort": "low"}',add_special_tokens=False).ids+[37]; enc=lambda L:[e.ids for i in range(0,len(L),2048) for e in T.encode_batch(L[i:i+2048],add_special_tokens=False)]
def pq_text(f,skip=0,col='text'):
    p=pq.ParquetFile(D+f)
    for i in range(skip,p.metadata.num_row_groups):
        for t in p.read_row_group(i,columns=[col])[col].to_pylist():
            if len(t)>300: a=0 if len(t)<W or R.random()<.6 else R.randrange(len(t)-W//2); yield t[a:a+W]
def code():
    for l in gzip.open(D+'code.json.gz','rt'):
        t=json.loads(l)['content']
        if len(t)>300: a=0 if len(t)<W or R.random()<.5 else R.randrange(len(t)-W//2); yield t[a:a+W]
def take(g,want,k):
    o=[];n=0;b=[]
    for t in g:
        b.append(t)
        if len(b)==64:
            for x in enc(b): x=[1]+x[:1023]; o.append((k,x)); n+=len(x)
            b=[]
            if n>=want: break
    for x in enc(b) if n<want else []: x=[1]+x[:1023]; o.append((k,x)); n+=len(x)
    print(k,f'{n/want:.0%}',round(time.time()-t0),'s',flush=True); return o
def chat(want):
    p=pq.ParquetFile(D+'chat.parquet'); o=[];n=0
    for i in range(p.metadata.num_row_groups):
        ms=[[y['content'] for y in m][:6] for m in p.read_row_group(i,columns=['messages'])['messages'].to_pylist()]; fl=[t for m in ms for t in m]; e=iter(enc(fl))
        for m in ms:
            x=[1]+SET
            for j,_ in enumerate(m): z=next(e); x+=[3]+z+[4] if j%2==0 else z+[2]
            x=x[:1024]
            if n<want: o.append((1,x)); n+=len(x)
        if n>=want: break
    print(1,f'{n/want:.0%}',round(time.time()-t0),'s',flush=True); return o
L=take(pq_text('web.parquet',40),.38*N,0)+chat(.26*N)+take(code(),.11*N,2)+take(pq_text('math.parquet'),.07*N,3)
for f in('fra_Latn','spa_Latn','deu_Latn','ita_Latn','cmn_Hani'): L+=take(pq_text(f+'.parquet'),.036*N,4)
made=sum(len(a) for _,a in L)
R.shuffle(L); x=np.concatenate([np.array(a,np.int32) for _,a in L]); g=np.concatenate([np.full(len(a),k,np.int8) for k,a in L]); print(f'{len(x):,} made'); x=x[:N]; g=g[:N]; x.tofile(out); g.tofile(out+'.kind'); print(f'{len(x):,} tokens, {len(L)} documents',{k:f'{(g==k).mean():.1%}' for k in range(5)},f'{time.time()-t0:.0f} s')
