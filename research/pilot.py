"""Concept direction without an SAE, from the engine's own test dump.
 pilot.py prep CONCEPT.json DIR     token files and the job list for m5_run --taps
 pilot.py fit  CONCEPT.json DIR OUT mean(concept) - mean(rest) at blocks 10, 19, 29: separation on held-out texts, vectors for the engine"""
import sys,os,json,glob,struct,numpy as np
K='/path/to/nano-kit'; MD=K+'/models/Mistral-5-Nano'; H=3072; AT=[0,10,19,29,39]; SKIP=12
PAT=json.load(open(K+'/compat/params.json'))['hybrid_layer_pattern']; MIX=[i for i,c in enumerate(PAT) if c in 'M*']
def scalars(blocks=AT[1:4]):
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
if __name__=='__main__':
    c=json.load(open(sys.argv[2])); D=sys.argv[3]; os.makedirs(D,exist_ok=True)
    if sys.argv[1]=='prep':
        from tok import ids
        with open(D+'/jobs.txt','w') as j:
            for k in('pos','neg'):
                for i,t in enumerate(c[k]): open(f'{D}/{k}{i}.ids','w').write(' '.join(map(str,[1]+ids(t)[:140]))); j.write(f'{k}{i} {D}/{k}{i}.ids 1 0 0 0\n')
        print(sum(len(open(f).read().split()) for f in glob.glob(D+'/*.ids')),'tokens'); sys.exit()
    O=sys.argv[4]; os.makedirs(O,exist_ok=True); S=scalars(); R={}
    for k in('pos','neg'):
        R[k]=[np.fromfile(f'{D}/{k}{i}.R',np.float32).reshape(-1,5,3,H) for i in range(len(c[k]))]
    for b in AT[1:4]:
        rd,gain,wn=S[b]; a=AT.index(b); X={k:[np.einsum('tsh,s->th',r[SKIP:,a],rd) for r in R[k]] for k in R}
        h={k:len(X[k])//4 for k in X}; tr={k:np.concatenate(X[k][h[k]:]) for k in X}                 # a quarter of the texts is held out
        v=tr['pos'].mean(0)-tr['neg'].mean(0); n=np.linalg.norm(v); u=v/n; mid=(tr['pos'].mean(0)+tr['neg'].mean(0))@u/2
        s={k:np.array([x.mean(0)@u-mid for x in X[k][:h[k]]]) for k in X}; auc=(s['pos'][:,None]>s['neg'][None]).mean()
        nm=np.linalg.norm(np.concatenate([tr['pos'],tr['neg']]),axis=1); mu=np.concatenate([tr['pos'],tr['neg']]).mean(0)
        print(f'block {b}: held-out text AUC {auc:.2f} | residual norm median {np.median(nm):.1f} p99 {np.percentile(nm,99):.1f} max {nm.max():.1f} | |mean| {np.linalg.norm(mu):.1f} | |cat-other| {n:.2f} | gain into next read {gain:.3f} ({wn})')
        # scale 1 = a push as long as the median residual norm / 10, as the next layer sees it
        write_vec(f'{O}/dm_b{b}',f'dm_b{b}',u*np.median(nm)/10/gain,b,f'mean difference at block {b}, {c["concept"]}')
        g=np.random.default_rng(b).normal(size=H); write_vec(f'{O}/rnd_b{b}',f'rnd_b{b}',g/np.linalg.norm(g)*np.median(nm)/10/gain,b,'random direction (control)')
        np.save(f'{O}/dm_b{b}.npy',u)
