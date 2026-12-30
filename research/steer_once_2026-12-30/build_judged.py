"""answers that were judged before -> cases for teacher-forced scoring by the plain model"""
import json,os,sys,glob,random
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from tok import T
R='../../results/'; c=lambda s:T.encode(s,add_special_tokens=False).ids; rows=[]; seen=set()
fs=[R+x+'.json' for x in ('fr_big','fr_set1','fr_nodraft','fr_pair','fr_layers','fr_pulse','fr_test_short')]+sorted(glob.glob(R+'concepts/*_fresh.json')+glob.glob(R+'concepts/*_test.json')+glob.glob(R+'concepts/*_dev.json'))
for f in fs:
    d=json.load(open(f))
    for s,v in d.items():
        for i,x in enumerate(v):
            if not isinstance(x,dict) or 'judge' not in x or len(x['judge'])!=3 or not x['a']: continue
            lang='/fr_' in f; k=(x['q'],x['a'])
            if k in seen: continue
            seen.add(k); rows.append(dict(f=os.path.basename(f)[:-5],s=s,i=i,q=x['q'],a=x['a'],kind='language' if lang else 'topic',right=x['judge'][0 if lang else 1],clean=x['judge'][2],shows=x['end'] if lang else x['judge'][0]))
print(len(rows),{k:(sum(r['kind']==k for r in rows),sum(r['right'] for r in rows if r['kind']==k),sum(r['clean'] for r in rows if r['kind']==k)) for k in('language','topic')},len({(r['f'],r['s']) for r in rows}),'settings')
X=[];S=[];P=[]
for i,r in enumerate(rows):
    h=[1,36]+c('{"reasoning_effort": "low"}')+[37,3]+c(r['q']+' Answer in about 60 words, in plain sentences.')+[4,34,35]; t=c(r['a'])[:200]; X+=h+t+[2]; S+=[i]*(len(h)+len(t)+1); P+=[0]*len(h)+[1]*(len(t)+1)
json.dump(rows,open('judged.json','w'),ensure_ascii=False)
import numpy as np
m=-len(X)%8192; X+=[2]*m; S+=[-1]*m; P+=[0]*m; np.array(X,np.int32).tofile('judged.bin'); np.array(S,np.int32).tofile('judged.row'); np.array(P,np.int8).tofile('judged.rep'); print(len(X),'tokens')
