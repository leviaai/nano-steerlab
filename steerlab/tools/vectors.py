"""Vectors for the engine, and how a block of the model reads and writes its three streams."""
import json,struct,numpy as np,paths
MD=paths.MODEL; H=3072
PAT=json.load(open(MD+'/params.json'))['hybrid_layer_pattern']; MIX=[i for i,c in enumerate(PAT) if c in 'M*']
def scalars(blocks):
    """per block b: weights with which the NEXT mixer reads the streams; gain of the block's last write"""
    d=json.load(open(MD+'/consolidated.safetensors.index.json'))['weight_map']; heads={}
    def t(n):
        f=MD+'/'+d[n]
        if f not in heads:
            with open(f,'rb') as h: L=struct.unpack('<Q',h.read(8))[0]; heads[f]=(8+L,json.loads(h.read(L)))
        o,m=heads[f]; x=m[n]; a,b=x['data_offsets']
        with open(f,'rb') as h: h.seek(o+a); r=h.read(b-a)
        if x['dtype']=='BF16': return (np.frombuffer(r,'<u2').astype(np.uint32)<<16).view(np.float32)
        return np.frombuffer(r,{'F32':'<f4','F16':'<f2'}[x['dtype']]).astype(np.float32)
    sg=lambda x:1/(1+np.exp(-x)); out={}
    for b in blocks:
        nx=MIX[b+1]; me=MIX[b]; ff=me+1 if PAT[me+1] in '-E' else None
        rd=sg(t(f'layers.{nx}.attention_connection.reader.read_logit')); wn=None
        for n in ([f'layers.{ff}.ffn_connection.writer.write_logit',f'layers.{me}.ffn_connection.writer.write_logit'] if ff else [])+[f'layers.{me}.attention_connection.writer.write_logit']:
            if n in d: wn=n; break
        out[b]=(rd,float((rd*2*sg(t(wn))).sum()),wn)
    return out
def write_vec(path,name,v,block,desc):
    import gguf
    w=gguf.GGUFWriter(path+'.gguf','controlvector'); w.add_uint32('controlvector.layer_count',40)
    for l in range(40): w.add_tensor(f'direction.{l}',(v if l==block else np.zeros(H)).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    json.dump(dict(name=name,mode='add',scale=1.0,layer_range=[block,block],hidden_size=H,direction=desc,effects=dict(intended='more of the concept'),compatibility=dict(model=['Mistral-5-Nano'])),open(path+'.json','w'),indent=1)
