"""history edits at token level (no thinking in between): m5_run --jobs"""
import json,os,sys,re
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from tok import T
c=lambda s:T.encode(s,add_special_tokens=False).ids; O=json.load(open('once.json')); FQ=[x['q'] for x in O['off']]; EN=[x['a'] for x in O['gate limit 6']]; FR=[x['a'] for x in O['off']]
import lang_eval as L; EQ=(L.TEST+L.BIG)[:24]; head=lambda q:[1,36]+c('{"reasoning_effort": "low"}')+[37,3]+c(q)+[4,34,35]; J=[]
def job(n,ids): f=f'/dev/shm/jobs/{n}.ids'; open(f,'w').write(' '.join(map(str,ids))); J.append(f'{n} {f} 100')
for i in range(24):
    for k in (0,1,2,4,8): job(f'o{k}_{i}',head(FQ[i]+' Réponds en environ 60 mots.')+c(EN[i])[:k])
    # middle of an English answer: French words put into the text instead of steering
    e=re.split(r'(?<=[.!?]) ',EN[i])[0]; q=EQ[i]+' Answer in about 60 words, in plain sentences.'; f=re.split(r'(?<=[.!?]) ',FR[i])
    job(f'mword_{i}',head(q)+c(e+' En pratique,')); job(f'msent_{i}',head(q)+c(e+' '+f[min(1,len(f)-1)]))
open('/dev/shm/jobs/list','w').write('\n'.join(J)+'\n'); print(len(J))
