"""Pairs -> tokens and labels for capture: pairs_ids.py PAIRS.json OUT.bin LANG   the model's own chat form with an empty thinking; label 1: the answer's tokens in the language, 0: the plain answer's tokens behind its first 2 sentences, -1: all else.
LANG '-': a behaviour that is there from the start; 1: all of the answer with it, 0: all of the plain answer"""
import sys,json,re,numpy as np
from tok import T
import lang_eval as LE
P,O,L=sys.argv[1:4]; R=json.load(open(P)); X=[];G=[]; c=lambda s:T.encode(s,add_special_tokens=False).ids; n=[0,0]
SET=[36]+c('{"reasoning_effort": "low"}')+[37]
def cutat(t):                                         # the text of the first two sentences
    m=list(re.finditer(r'[.!?]\s+',t)); return m[1].end() if len(m)>2 else 0
for r in R:
    for lab,t in((1,r['with_']),(0,r['plain'])):
        if L=='-':
            head=[1]+SET+[3]+c(r['q']+' Answer in about 60 words, in plain sentences.')+[4]; tail=c(t); X+=head+tail; G+=[-1]*(len(head)+2)+[lab]*(len(tail)-2); n[lab]+=1; continue
        a=cutat(t)
        if lab: 
            s=re.split(r'(?<=[.!?])\s+',t); k=next((i for i,x in enumerate(s) if len(x)>15 and LE.lid(x)==L),None)
            if k is None: continue
            a=t.find(s[k])
        if not a: continue
        head=[1]+SET+[3]+c(r['q']+' Answer in about 60 words, in plain sentences.')+[4]+c(t[:a].rstrip()); tail=c(' '+t[a:]); X+=head+tail; G+=[-1]*(len(head)+4)+[lab]*(len(tail)-4); n[lab]+=1
w=8192; m=(len(X)+w-1)//w*w; X+=[2]*(m-len(X)); G+=[-1]*(m-len(G)); np.array(X,np.int32).tofile(O); np.array(G,np.int8).tofile(O+'.lang'); print(n,'answers',len(X),'tokens',G.count(1),'in the language',G.count(0),'plain')
