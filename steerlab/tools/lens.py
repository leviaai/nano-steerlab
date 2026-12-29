"""What every feature of an SAE pushes: its direction through the output matrix. lens.py SAE.pt OUT.json   (once per SAE; CPU or GPU)"""
import sys,json,struct,torch,numpy as np,paths
from tok import T
MD=paths.MODEL+'/'
def ten(n):
    f=json.load(open(MD+'consolidated.safetensors.index.json'))['weight_map'][n]
    with open(MD+f,'rb') as h: l=struct.unpack('<Q',h.read(8))[0]; m=json.loads(h.read(l))[n]; h.seek(8+l+m['data_offsets'][0]); r=h.read(m['data_offsets'][1]-m['data_offsets'][0])
    return torch.from_numpy((np.frombuffer(r,'<u2').astype(np.uint32)<<16).view(np.float32).reshape(m['shape']).copy()) if m['dtype']=='BF16' else torch.from_numpy(np.frombuffer(r,'<f4').reshape(m['shape']).copy())
def head(): return ten('output.weight')*ten('norm.weight')
if __name__=='__main__':
    dev='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>6e9 else 'cpu'; S=torch.load(sys.argv[1],weights_only=True); D=S['D'].float().to(dev); U=head().to(dev); U=U-U.mean(0); O=[]
    for i in range(0,len(D),1024):
        v,j=(D[i:i+1024]@U.T).topk(12,1); O+=[[T.decode([t]) for t in r] for r in j.tolist()]
    json.dump(dict(pushes=O,freq=S['freq'].tolist()),open(sys.argv[2],'w'),ensure_ascii=False)
