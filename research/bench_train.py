"""Real SAE training speed on this card with synthetic sparse data. ~10 s a case."""
import torch,time,sys
from sae_model import SAE
torch.set_float32_matmul_precision('high'); d=3072; dev='cuda'
true=torch.nn.functional.normalize(torch.randn(8192,d,device=dev),dim=1)
def data(n):
    i=torch.randint(0,8192,(n,24),device=dev); return (torch.nn.functional.embedding_bag(i,true,per_sample_weights=torch.rand(n,24,device=dev),mode='sum')*14).half()
X=data(400_000)
for n,k,B in((4096,32,4096),(8192,32,4096),(16384,32,4096),(16384,32,16384),(32768,32,8192)):
    s=SAE(d,n,k).to(dev); o=torch.optim.Adam(s.parameters(),lr=3e-4,fused=True); c=0
    for st in range(100000):
        if st==5: torch.cuda.synchronize(); t=time.time(); c=0
        x=X[torch.randint(0,len(X),(B,),device=dev)]
        with torch.autocast('cuda',torch.bfloat16): l,_,nd=s.loss(x.float())
        l.backward(); torch.nn.utils.clip_grad_norm_(s.parameters(),1.0); o.step(); o.zero_grad(); s.norm_(); c+=B
        if st>5 and st%10==0:
            torch.cuda.synchronize()
            if time.time()-t>7: break
    r=c/(time.time()-t); print(f'{n:6d} features k={k} batch={B:6d}: {r:10,.0f} tok/s  -> 128M in {128e6/r/60:5.1f} min, 32M in {32e6/r/60:4.1f} min | loss {l.item():.3f} | {torch.cuda.max_memory_allocated()/2**30:.1f} GiB',flush=True); del s,o; torch.cuda.empty_cache()
