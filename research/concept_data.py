"""Matched texts for a concept, written by the running server.  concept_data.py CONCEPT OUT.json [N]
pos: passages about the concept; neg: the same settings and forms about something else (hard negatives: near concepts)."""
import json,sys,re,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
U='http://127.0.0.1:18081/v1/'; concept,out=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 48
M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']
FORMS=['a short story scene','an encyclopedia paragraph','a personal blog post','a dialogue between two friends','a news item','a product review','a diary entry','practical advice']
SET=['at home in the morning','in a small town','during winter','at a workplace','in a city park','on a long journey']
OTHER=['a dog','a horse','a bird','a bicycle','a garden','a kettle','a river','a teacher','a violin','a train','a computer','a loaf of bread']
def ask(p,n=700):
    b=dict(model=M,messages=[dict(role='user',content=p)],max_tokens=n,temperature=0.8,reasoning_effort='low')
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=200)); return (r['choices'][0]['message'].get('content') or '').strip()
def one(j):
    i,t=j; return ask(f'Write {FORMS[i%len(FORMS)]} of about 90 words that centres on {t}, set {SET[i%len(SET)]}. Only the text, no title.')
jobs=[(i,concept) for i in range(N)]+[(i,OTHER[i%len(OTHER)]) for i in range(N)]
t0=time.time()
with ThreadPoolExecutor(16) as e: T=list(e.map(one,jobs))
w=re.compile(r'\b(cat|cats|kitten|kittens|feline)\b',re.I) if 'cat' in concept else re.compile(re.escape(concept.split()[-1]),re.I)
pos=[t for t in T[:N] if len(t)>200 and w.search(t)]; neg=[t for t in T[N:] if len(t)>200 and not w.search(t)]
json.dump(dict(concept=concept,pos=pos,neg=neg),open(out,'w'),indent=1); print(len(pos),'pos',len(neg),'neg',round(time.time()-t0),'s'); print(pos[0][:200]); print(neg[0][:200])
