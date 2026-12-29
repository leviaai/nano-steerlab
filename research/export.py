"""Features -> steering vectors for the engine.  export.py FEATURES.json SAE.pt OUTDIR PREFIX SPEC ...
SPEC: 123 (one feature), 12+34+56 (several, each by its share of the concept's direction), dir (the concept's direction itself)
Strength 1 is the same push for every vector: a tenth of the median residual norm at the block, as the next layer sees it (as pilot.py)."""
import sys,json,torch,numpy as np; import pilot
J,P,O,pre=sys.argv[1:5]; B=29; MED=233.4; d=json.load(open(J)); S=torch.load(P,weights_only=True); D=S['D'].float().numpy(); R={r['feature']:r for r in d['features']}; gain=pilot.scalars()[B][1]
for sp in sys.argv[5:]:
    if sp=='dir': v=np.array(d['direction'],np.float64); nm=pre+'_dir'
    else:
        q=[int(x) for x in sp.split('+')]; v=sum((max(R[i]['share'],1e-3)/max(abs(R[i]['cos']),.05) if len(q)>1 and all(j in R for j in q) else 1.)*D[i] for i in q).astype(np.float64); nm=f'{pre}_'+('_'.join(map(str,q)) if len(q)<4 else f'top{len(q)}')
    v/=np.linalg.norm(v); pilot.write_vec(f'{O}/{nm}',nm,v*MED/10/gain,B,f'{sp} of {P}, {d["concept"]}'); print(nm)
