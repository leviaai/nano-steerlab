"""tokens and labels for the detector study: the two sets of matched texts of the repository, as gate_fit.py makes them, plus the stress texts written below"""
import json,os,sys,numpy as np
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from tok import T
c=lambda s:T.encode(s,add_special_tokens=False).ids; R=[]
for n in('fr','topic'):
    for r in json.load(open(f'../../results/gate/texts_{n}.json')): R.append(dict(r,set=n))
X=[];G=[];S=[]
for i,r in enumerate(R):
    h=[1,36]+c('{"reasoning_effort": "low"}')+[37,3]+c(r['q'])+[4,34,35]; t=c(r['a']); X+=h+t; G+=[-1]*(len(h)-1)+[r['lab']]*len(t)+[-1]; S+=[i]*(len(h)+len(t))
m=-len(X)%8192; X+=[2]*m; G+=[-1]*m; S+=[-1]*m; np.array(X,np.int32).tofile('gate.bin'); np.array(G,np.int8).tofile('gate.lab'); np.array(S,np.int32).tofile('gate.row'); json.dump(R,open('gate_rows.json','w'),ensure_ascii=False); print(len(X),{(r['set'],r['lab'],r['lang']):sum((x['set'],x['lab'],x['lang'])==(r['set'],r['lab'],r['lang']) for x in R) for r in R})
