"""Several layers in one vector: combine.py OUTDIR NAME A.gguf:weight B.gguf:weight ...   (each part keeps its own layer; weight 1 = its full push)"""
import sys,json,re,numpy as np,gguf
O,name=sys.argv[1:3]; T=np.zeros((40,3072),np.float32)
for s in sys.argv[3:]:
    f,w=s.rsplit(':',1)
    for t in gguf.GGUFReader(f).tensors: T[int(t.name.split('.')[1])]+=float(w)*np.array(t.data,np.float32).reshape(-1)
on=np.flatnonzero(np.abs(T).sum(1)); w=gguf.GGUFWriter(f'{O}/{name}.gguf','controlvector'); w.add_uint32('controlvector.layer_count',40)
for l in range(40): w.add_tensor(f'direction.{l}',T[l])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
json.dump(dict(name=name,mode='add',scale=1.0,layer_range=[int(on[0]),int(on[-1])],hidden_size=3072,direction=' + '.join(sys.argv[3:]),effects=dict(intended='more of the concept'),compatibility=dict(model=['Mistral-5-Nano'])),open(f'{O}/{name}.json','w'),indent=1); print(name,'layers',on.tolist())
