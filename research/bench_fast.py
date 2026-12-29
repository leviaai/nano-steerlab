import torch,time,warnings; warnings.filterwarnings('ignore')
from fast_sae import FastSAE
d=3072; dev='cuda'; true=torch.nn.functional.normalize(torch.randn(8192,d,device=dev),dim=1)
def data(n):
    i=torch.randint(0,8192,(n,24),device=dev); return (torch.nn.functional.embedding_bag(i,true,per_sample_weights=torch.rand(n,24,device=dev),mode='sum')*14).half()
X=data(400_000)
for n,B in((4096,8192),(16384,4096),(16384,8192),(16384,16384),(32768,8192)):
    s=FastSAE(d,n,32,dev); st=0
    while 1:
        if st==5: torch.cuda.synchronize(); t=time.time()
        l=s.step(X[torch.randint(0,len(X),(B,),device=dev)].float()); st+=1
        if st>5 and st%10==0:
            torch.cuda.synchronize()
            if time.time()-t>6: break
    r=(st-5)*B/(time.time()-t); print(f'{n:6d} features batch={B:6d}: {r:9,.0f} tok/s -> 128M {128e6/r/60:5.1f} min, 32M {32e6/r/60:4.1f} min | loss {l.item():.3f} | {torch.cuda.max_memory_allocated()/2**30:.1f} GiB',flush=True); del s; torch.cuda.empty_cache()
