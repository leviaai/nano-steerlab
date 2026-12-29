"""Which layer carries a direction?  layers.py SCANDIR LABELS POS NEG OUTDIR PREFIX [--vec mine.npy]
SCANDIR/b<block>.f16 from capture.sh, LABELS one int8 per token, POS / NEG label lists as 1 and 0,2,3,4.
Per block: a mean-difference direction from the first 3/4 of the windows, how well it separates single tokens of the last 1/4, what it pushes, the cosine to the direction of the last block of the scan.
--vec: somebody's own direction [3072]; per block, how well it separates and its cosine to that block's direction. Writes a vector per block, all with the same strength scale."""
import sys,glob,re,numpy as np,torch,vectors,json
from lens import head; from tok import T
a=sys.argv; D,L,pos,neg,O,pre=a[1:7]; V=np.load(a[8]).astype(np.float32) if '--vec' in a else None
P,N=[[int(x) for x in q.split(',')] for q in(pos,neg)]; g=np.fromfile(L,np.int8); dev='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>8e9 else 'cpu'
B=sorted(int(re.search(r'b(\d+)\.f16',f).group(1)) for f in glob.glob(D+'/b*.f16')); S=vectors.scalars(B); U=head().to(dev); U=U-U.mean(0); cut=len(g)*3//4; ok=np.ones(len(g),bool); tk=np.fromfile(L[:-5],np.int32); st=np.flatnonzero(tk==1); [ok.__setitem__(slice(s,s+12),False) for s in st]
p=torch.tensor(np.isin(g,P)&ok); ns=[torch.tensor((g==k)&ok) for k in N]; last=None; R=[]
def auc(s,p,n):
    q=torch.cat([s[p],s[n]]).float(); r=torch.empty_like(q); r[q.argsort()]=torch.arange(1,len(q)+1,device=q.device,dtype=q.dtype); k=int(p.sum()); return ((r[:k].double().sum()-k*(k+1)/2)/(k*int(n.sum()))).item()
tr=torch.arange(len(g))<cut; res={}
for b in B:
    x=torch.from_numpy(np.fromfile(f'{D}/b{b}.f16',np.float16).reshape(-1,3072)).to(dev).float(); nm=x.norm(dim=1); med=nm[ok].median().item()
    m=lambda q:x[(q&tr).to(dev)].mean(0)
    v=m(p)-torch.stack([m(n) for n in ns]).mean(0); u=v/v.norm(); s=x@u; te=~tr; allneg=torch.stack(ns).any(0); A=auc(s,(p&te).to(dev),(allneg&te).to(dev)); res[b]=u
    j=(U@u).topk(8).indices.tolist(); gain=S[b][1]; line=f'block {b:2d}: tokens AUC {A:.3f} | |diff|/norm {v.norm().item()/med:.2f} | norm {med:.0f} gain {gain:.3f}'
    if V is not None: w=torch.from_numpy(V).to(dev); w=w/w.norm(); line+=f' | yours: AUC {auc(x@w,(p&te).to(dev),(allneg&te).to(dev)):.3f} cos {(w@u).item():.2f}'
    print(line,'| pushes',[T.decode([t]) for t in j]); vectors.write_vec(f'{O}/{pre}_b{b}',f'{pre}_b{b}',(u.cpu().numpy()*med/10/gain).astype(np.float32),b,f'{pre}: labels {pos} against {neg}'); np.save(f'{O}/{pre}_b{b}.npy',u.cpu().numpy()); R.append(dict(block=b,auc=A,med=med,gain=gain))
json.dump(R,open(f'{O}/{pre}_layers.json','w'))
print('cosines between blocks:',' '.join(f'{b}/{B[-1]}={(res[b]@res[B[-1]]).item():.2f}' for b in B))
