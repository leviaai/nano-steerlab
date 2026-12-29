"""The natural levels of a direction, for "level" in a request: calibrate.py VEC.gguf ACT.f16 LABELS POS NEG ...   (one block per vector)
0: the mean of the NEG labels' tokens, 1: that of the POS labels'. Writes VEC.floor.json: levels and the mix of the three streams as the engine's floor wants them."""
import sys,json,numpy as np,gguf,vectors
f,A,L,pos,neg=sys.argv[1:6]; t={int(t.name.split('.')[1]):np.array(t.data,np.float32).reshape(-1) for t in gguf.GGUFReader(f).tensors}; on=[b for b in t if np.abs(t[b]).sum()>0]; assert len(on)==1,on
b=on[0]; v=t[b]; n=float(np.linalg.norm(v)); g=np.fromfile(L,np.int8); X=np.memmap(A,np.float16,'r').reshape(-1,3072); m=min(len(g),len(X)); I=lambda q:np.flatnonzero(np.isin(g[:m],[int(x) for x in q.split(',')]))[:200000]
P,N=[np.array(X[I(q)]).astype(np.float32)@v for q in(pos,neg)]; rd,gain,_=vectors.scalars([b])[b]
json.dump(dict(block=b,zero=float(N.mean()),one=float(P.mean()),k=1/(gain*n*n),mix=[float(x) for x in rd]),open(f[:-5]+'.floor.json','w'),indent=1)
print(f'{f}: block {b}, level 0 = {N.mean()/n:.0f}, level 1 = {P.mean()/n:.0f} (spread of the words {N.std()/n:.0f} and {P.std()/n:.0f}), scale 1 pushes {gain*n:.0f}')
