"""Text about a rare concept for a booster: concept_corpus.py OUT.bin 'cats?|kittens?' [TOKENS=600000]      (run with python -I)
Half: passages around the words, from the web and chat downloads; half: general text. OUT.bin.lang: 1 the words themselves, 2 the rest of their passages, 0 general text, -1 start tokens. No model needed."""
import sys,os,re,random,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pyarrow.parquet as pq,paths
O,W=sys.argv[1:3]; N=int(float(sys.argv[3])) if len(sys.argv)>3 else 600000; P=re.compile(r'\b(?:'+W+r')\b',re.I)
def grab(z):
    f,g=z; p=pq.ParquetFile(paths.RAW+f); c='text' if f[0]=='w' else 'messages'; o=[]
    for t in p.read_row_group(g,columns=[c])[c].to_pylist():
        if c=='messages': t='\n'.join(m['content'] for m in t[:4])
        m=[x.start() for x in P.finditer(t)]
        if len(m)<2: continue
        a=max(m[0]-300,0); a=t.find(' ',a)+1 if a else 0; o.append((len(m)/len(t),t[a:a+1800]))
    return o
if __name__=='__main__':
    from tok import T
    t0=time.time(); J=[('chat.parquet',g) for g in range(pq.ParquetFile(paths.RAW+'chat.parquet').metadata.num_row_groups)]; w=pq.ParquetFile(paths.RAW+'web.parquet').metadata.num_row_groups; J+=[('web.parquet',g) for g in range(0,w,max(w//600,1))]
    with ProcessPoolExecutor(int(os.environ.get('STEERLAB_JOBS','12'))) as e: D=[x for r in e.map(grab,J,chunksize=4) for x in r]
    D.sort(key=lambda x:-x[0]); X=[];G=[]; docs=[]; n=0
    for _,t in D:                                             # the densest passages first
        e=T.encode(t,add_special_tokens=False); g=[2]*len(e.ids); sp=[m.span() for m in P.finditer(t)]
        for i,(a,b) in enumerate(e.offsets):
            if any(a<q and b>p for p,q in sp): g[i]=1
        docs.append(([1]+e.ids,[-1]+g)); n+=len(e.ids)+1
        if n>=N//2: break
    k=len(docs); B=np.fromfile(paths.DATA+'/general.bin',np.int32); s=np.flatnonzero(B==1); random.Random(3).shuffle(s:=s.tolist()); ends=dict(zip(sorted(s),sorted(s)[1:]+[len(B)])); m=0
    for a in s:
        x=B[a:ends[a]].tolist(); docs.append((x,[-1]+[0]*(len(x)-1))); m+=len(x)
        if m>=max(n,N//4): break
    random.Random(4).shuffle(docs)
    for x,g in docs: X+=x; G+=g
    L=len(X)//8192*8192; np.array(X[:L],np.int32).tofile(O); np.array(G[:L],np.int8).tofile(O+'.lang'); print(f'{len(D)} passages found, {k} used ({n:,} tokens), general {m:,}; {G.count(1):,} tokens are the words; {time.time()-t0:.0f} s')
