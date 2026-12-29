"""Train an SAE on captured activations.  train.py ACT.f16 OUT.pt [--n 16384] [--k 32] [--steps-tokens 64e6] [--batch 8192] [--limit TOKENS]
The activations lie in RAM and are replayed; mean and scale come from the data. The last 200k rows are held out."""
import torch,numpy as np,argparse,time,math,warnings,json; warnings.filterwarnings('ignore')
from fast_sae import FastSAE
a=argparse.ArgumentParser(); a.add_argument('act'); a.add_argument('out'); a.add_argument('--n',type=int,default=16384); a.add_argument('--k',type=int,default=32); a.add_argument('--tokens',type=float,default=64e6)
a.add_argument('--batch',type=int,default=8192); a.add_argument('--lr',type=float,default=3e-4); a.add_argument('--limit',type=float,default=1e12); a.add_argument('--skip',type=int,default=8); a.add_argument('--window',type=int,default=8192); A=a.parse_args()
d=3072; dev='cuda'; t0=time.time(); M=np.memmap(A.act,np.float16,'r').reshape(-1,d); N=int(min(len(M),A.limit)); X=torch.empty((N,d),dtype=torch.half)
for i in range(0,N,500_000): X[i:i+500_000]=torch.from_numpy(np.array(M[i:min(N,i+500_000)]))
H=200_000; good=torch.arange(N)%A.window>=A.skip                      # the first tokens of a window have odd norms
s=X[torch.randperm(N)[:200_000].sort().values].float(); mu=s.mean(0); sc=math.sqrt(d)/(s-mu).pow(2).sum(1).mean().sqrt().item(); nrm=(s-mu).norm(dim=1); hi=nrm.median()*4; mu=mu.to(dev)
tr=good[:N-H].nonzero()[:,0]; te=(good[N-H:].nonzero()[:,0]+N-H)[:100_000]; prep=lambda i:(X[i].to(dev,non_blocking=True).float()-mu)*sc
print(f'{N:,} activations read in {time.time()-t0:.0f} s; |mean| {mu.norm().item():.1f}, scale {sc:.4f}, norm p99.9/median {nrm.quantile(.999).item()/nrm.median().item():.2f}',flush=True)
m=FastSAE(d,A.n,A.k,dev,lr=A.lr); steps=int(A.tokens//A.batch); warm=max(100,steps//20); t1=time.time(); from concurrent.futures import ThreadPoolExecutor
G=torch.Generator().manual_seed(0)
def fetch(_):
    i=tr[torch.randint(0,len(tr),(A.batch,),generator=G)].sort().values; b=X[i]; return b.pin_memory()
@torch.no_grad()
def evaluate():
    e=v=l0=0; act=torch.zeros(A.n,device=dev)
    for c in te.split(8192): x=prep(c); f=m.encode(x); r=f@m.D+m.bd; e+=(x-r).pow(2).sum().item(); v+=x.pow(2).sum().item(); l0+=(f>0).sum().item(); act+=(f>0).sum(0)
    return 1-e/v,l0/len(te),(act==0).float().mean().item(),act/len(te)
with ThreadPoolExecutor(1) as ex:
    nx=[ex.submit(fetch,0) for _ in range(4)]
    for st in range(steps):
        b=nx.pop(0).result(); nx.append(ex.submit(fetch,0)); lr=A.lr*min(1,(st+1)/warm)*(min(1,(steps-st)/(steps*.3)))
        l=m.step((b.to(dev,non_blocking=True).float()-mu)*sc,lr)
        if st%max(1,steps//10)==0 or st==steps-1: ev,l0,un,_=evaluate(); print(f'{(st+1)*A.batch/1e6:6.1f}M loss {l.item():.4f} | held out: explained {ev:.3f}, active {l0:.0f}, unused {un:.1%} | dead {m.nd} | {time.time()-t1:.0f} s, {(st+1)*A.batch/(time.time()-t1):,.0f} tok/s',flush=True)
ev,l0,un,fr=evaluate(); torch.save(dict(D=m.D.detach().half().cpu(),E=m.E.detach().half().cpu(),be=m.be.detach().cpu(),bd=m.bd.detach().cpu(),thr=m.thr.item(),mu=mu.cpu(),scale=sc,k=A.k,freq=fr.cpu(),ev=ev,args=vars(A)),A.out); print(f'saved {A.out}: explained {ev:.3f}; {time.time()-t0:.0f} s in all, ${(time.time()-t0)/3600*.414:.3f}')
