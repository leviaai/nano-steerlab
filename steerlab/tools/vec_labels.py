"""Only a vector, no labelled text: vec_labels.py VEC(.npy|.gguf) ACT.f16 TOKENS.bin OUT [--rows N] [--top 0.03]
Documents are ranked by how strongly the vector is on in them (mean of the top tenth of their tokens). The best --top share get label 1, the lower half 0, those between -1.
Writes OUT.bin (tokens), OUT.bin.lang (labels) for layers.py and find_lang.py, OUT.npy (the direction); prints what the vector fires on, so that a person can name it."""
import sys,json,collections,numpy as np,torch
from tok import T
a=sys.argv; V,A,K,O=a[1:5]; N=int(a[a.index('--rows')+1]) if '--rows' in a else 1000000; top=float(a[a.index('--top')+1]) if '--top' in a else .03
if V.endswith('.gguf'):
    import gguf; t={int(t.name.split('.')[1]):np.array(t.data,np.float32).reshape(-1) for t in gguf.GGUFReader(V).tensors}; b=max(t,key=lambda k:np.linalg.norm(t[k])); v=t[b]; print('its strongest block:',b)
else: v=np.load(V).astype(np.float32).reshape(-1)
v=v/np.linalg.norm(v); np.save(O+'.npy',v); X=np.memmap(A,np.float16,'r').reshape(-1,3072); tk=np.fromfile(K,np.int32); N=min(N,len(X),len(tk)); tk=tk[:N]; dev='cuda' if torch.cuda.is_available() else 'cpu'; u=torch.from_numpy(v).to(dev)
s=np.concatenate([(torch.from_numpy(np.array(X[i:min(i+16384,N)])).to(dev).float()@u).cpu().numpy() for i in range(0,N,16384)]); st=np.flatnonzero(tk==1); en=np.append(st[1:],N); d=[(x+12,y) for x,y in zip(st,en) if y-x>=60]
m=np.array([np.sort(s[x:y])[-max((y-x)//10,3):].mean() for x,y in d]); o=np.argsort(-m); g=np.full(N,-1,np.int8); k=max(int(top*len(d)),8)
for i in o[:k]: g[d[i][0]:d[i][1]]=1
for i in o[len(d)//2:]: g[d[i][0]:d[i][1]]=0
tk.tofile(O+'.bin'); g.tofile(O+'.bin.lang'); c=collections.Counter(T.decode([int(t)]).strip() for t in tk[np.argsort(-s)[:600]]); print(f'{len(d)} documents, {k} labelled 1 | the vector is strongest on {[w for w,_ in c.most_common(14)]}')
for i in o[:4]: print('  *',T.decode(tk[d[i][0]:d[i][0]+45].tolist()).replace('\n',' '))
