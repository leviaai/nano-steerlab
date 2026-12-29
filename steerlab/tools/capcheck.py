"""capture against the engine's own dump (--taps) on the same tokens: cosine per token at blocks 19 and 29, for each capture folder"""
import sys,numpy as np; import vectors
D,taps=sys.argv[1],sys.argv[2]; n=int(sys.argv[3]); S=vectors.scalars([10,19,29]); R=np.fromfile(taps,np.float32).reshape(-1,5,3,3072)
for cap in sys.argv[4:]:
    for b in(19,29):
        try: x=np.fromfile(f'{cap}/b{b}.f16',np.float16).reshape(-1,3072)[:n].astype(np.float32)
        except OSError: continue
        y=np.einsum('tsh,s->th',R[:n,[0,10,19,29,39].index(b)],S[b][0]); m=min(len(x),len(y)); x,y=x[:m],y[:m]
        c=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1); e=((x-y)**2).sum()/((y-y.mean(0))**2).sum(); print(f'{cap.split("/")[-1]:10s} block {b}: {m} tokens, cosine median {np.median(c):.4f} min {c.min():.4f}, error / variance {e:.4f}, |x| {np.linalg.norm(x,axis=1).mean():.1f} against {np.linalg.norm(y,axis=1).mean():.1f}')
