import sys,os,json,time,urllib.request
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L, gate_eval as GE
M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']; Q=(L.TEST+L.BIG)[:24]; ex=ThreadPoolExecutor(16); t0=time.time(); OUT={}
def call(q,st): return L.post(dict(model=M,messages=[dict(role='user',content=q+' Answer in about 120 words, in plain sentences.')],max_tokens=260,temperature=0,reasoning_effort='low',thinking_budget=1,steering=st)).get('content') or ''
end=lambda t:L.lid(' '.join(t.split()[-25:]))
B=dict(vector='pair_b29',start='answer',after=25,snap=True)
S={f'push {n} tokens at {s}':dict(B,scale=s,until=n) for s,n in ((5,1),(8,1),(5,4),(8,4),(5,12),(8,12),(5,25))}; S['constant 5']=dict(B,scale=5)
for k,s in S.items():
    r=list(ex.map(lambda q:call(q,s),Q)); OUT[k]=r; print(f'{k:24s} ends in French {sum(end(t)=="fr" for t in r):2d}/24 | any French {sum(GE.french(t)>.08 for t in r):2d} | {time.time()-t0:.0f} s',flush=True)
t1=time.time(); j=list(ex.map(lambda z:GE.judge(*z,M),zip(Q,OUT['constant 5']))); print(f'the judge: {24/(time.time()-t1):.2f} answers a second; constant 5: right {sum(x[0] for x in j)} clean {sum(x[1] for x in j)}'); json.dump(OUT,open('mid.json','w'),indent=1,ensure_ascii=False)
