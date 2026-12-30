import sys,os,json,time,urllib.request
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L
O=json.load(open('once.json')); FQ=[x['q'] for x in O['off']]; EN=[x['a'] for x in O['gate limit 6']]; M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']; ex=ThreadPoolExecutor(16); t0=time.time(); OUT={}
def call(m,st=False,n=170):
    b=dict(model=M,messages=m,max_tokens=n,temperature=0,reasoning_effort='low',thinking_budget=1,steering=st); r=json.load(urllib.request.urlopen(urllib.request.Request(L.U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300)); return (r['choices'][0]['message'].get('content') or ''),(r['usage'].get('steered') or {}).get('tokens',0)
u=lambda q:dict(role='user',content=q); a=lambda t:dict(role='assistant',content=t); G=lambda l,s=-4:dict(vector='fr_b29_what',when='fr_b26_when',scale=s,limit=l); S=' Réponds en environ 60 mots.'; en=lambda t:L.lid(t)=='en'; fr=lambda t:L.lid(t)=='fr'
# 1 later turns: only the first answer is steered
def conv(i,first,later):
    m=[];r=[]
    for k in range(4): m.append(u(FQ[(i*4+k)%32]+S)); t,_=call(m,first if k==0 else later); r.append(t); m.append(a(t))
    return r
for nm,f,l in (('never steered',False,False),('gate in turn 1 only, limit 1',G(1),False),('gate in turn 1 only, limit 6',G(6),False),('gate in every turn, limit 6',G(6),G(6))):
    r=list(ex.map(lambda i:conv(i,f,l),range(8))); OUT['turns '+nm]=r; print(f'{nm:32s} English answers in turn 1..4: {[sum(en(x[k]) for x in r) for k in range(4)]} of 8 | {time.time()-t0:.0f} s',flush=True)
# 2 one earlier exchange written into the history, no steering at all
for nm,h in (('history of 1 English answer',1),('history of 3 English answers',3)):
    r=list(ex.map(lambda i:call([x for k in range(1,h+1) for x in (u(FQ[(i+k)%32]+S),a(EN[(i+k)%32]))]+[u(FQ[i]+S)])[0],range(32))); OUT[nm]=r; print(f'{nm:32s} English {sum(map(en,r))}/32',f'| {time.time()-t0:.0f} s',flush=True)
# 3 long answers
for nm,s in (('long, limit 1',G(1)),('long, limit 6',G(6))):
    r=list(ex.map(lambda i:call([u(FQ[i]+' Réponds en détail, en environ 350 mots.')],s,700),range(16))); OUT[nm]=r; w=[x.split() for x,_ in r]; print(f'{nm:32s} pushed {sum(k for _,k in r)/16:.1f} | words {sum(map(len,w))/16:.0f} | English in the first / middle / last third {[sum(en(" ".join(x[len(x)*k//3:len(x)*(k+1)//3])) for x in w) for k in range(3)]} of 16 | {time.time()-t0:.0f} s',flush=True)
# 4 one push, how strong
for s in (-1,-2,-3,-6,-8): r=list(ex.map(lambda i:call([u(FQ[i]+S)],G(1,s)),range(32))); OUT[f'one push {s}']=r; print(f'one push at {s:3d}                   English {sum(en(x) for x,_ in r)}/32 | French {sum(fr(x) for x,_ in r)} | {time.time()-t0:.0f} s',flush=True)
json.dump(OUT,open('hold.json','w'),indent=1,ensure_ascii=False)
