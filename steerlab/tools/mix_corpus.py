"""Training text for one SAE that has to know chosen concepts: mix_corpus.py OUT.bin TOKENS SHARE A/boost.bin B/boost.bin ...   (each from concept_corpus.py)
SHARE of the tokens per concept (.1), the rest general text. OUT.bin.lang: 1, 2, ... the concept, 0 general, -1 start tokens. A concept that is rare in general text gets no feature of its own without this."""
import sys,random,numpy as np,paths
O,N,Q=sys.argv[1],int(float(sys.argv[2]))//8192*8192,float(sys.argv[3]); R=random.Random(9); docs=[]; tot=0
def split(x): s=np.flatnonzero(x==1); return zip(s,np.append(s[1:],len(x)))
for c,f in enumerate(sys.argv[4:],1):
    x=np.fromfile(f,np.int32); g=np.fromfile(f+'.lang',np.int8); d=[x[a:b] for a,b in split(x) if (g[a+1:b]>0).any()]; R.shuffle(d); n=0
    for y in d:
        if n>=N*Q: break
        docs.append((y,c)); n+=len(y)
    tot+=n; print('concept',c,f,n,'tokens')
x=np.fromfile(paths.DATA+'/general.bin',np.int32); d=list(split(x)); R.shuffle(d)
for a,b in d:
    if tot>=N+8192: break
    docs.append((x[a:b],0)); tot+=b-a
R.shuffle(docs); X=np.concatenate([d for d,_ in docs])[:N]; G=np.concatenate([np.r_[-1,np.full(len(d)-1,c)] for d,c in docs])[:N]; assert len(X)==N; X.astype(np.int32).tofile(O); G.astype(np.int8).tofile(O+'.lang'); print(N,'tokens',{int(k):int(v) for k,v in zip(*np.unique(G,return_counts=True))})
