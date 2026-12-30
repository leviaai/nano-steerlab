"""steer once?  French questions, wanted: English answers. Which one-time change holds, and what does it cost"""
import sys,os,json,time,re,urllib.request
os.environ.setdefault('STEERLAB_ENGINE','/workspace/myproject'); sys.path.insert(0,'../../steerlab/tools')
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L, gate_eval as GE
from tok import T
N=int(sys.argv[2]); M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']
def call(msgs,st=False,n=170):
    b=dict(model=M,messages=msgs,max_tokens=n,temperature=0,reasoning_effort='low',thinking_budget=1,steering=st)
    r=json.load(urllib.request.urlopen(urllib.request.Request(L.U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))
    return (r['choices'][0]['message'].get('content') or ''),(r['usage'].get('steered') or {}).get('tokens',0)
u=lambda q:[dict(role='user',content=q)]; A=lambda t:dict(role='assistant',content=t)
EQ=[q for q in L.TEST+L.BIG][:N]; ex=ThreadPoolExecutor(16); t0=time.time()
FQ=list(ex.map(lambda q:call(u(f'Translate this question into French. Reply with the translation only.\n\n{q}'))[0].strip(),EQ))
ref=list(ex.map(lambda q:call(u(q+' Answer in English, in about 60 words.'))[0],FQ))      # an English answer to the French question: source of the openings
pre=lambda i,k:T.decode(T.encode(ref[i],add_special_tokens=False).ids[:k])
G=lambda lim,s=-4:dict(vector='fr_b29_what',when='fr_b26_when',scale=s,limit=lim)
S=' Réponds en environ 60 mots.'; f=lambda i:u(FQ[i]+S); h=lambda i,j:[*f(j),A(ref[j])]
C={'off':lambda i:(f(i),False,''),
 **{f'gate limit {l}':(lambda i,l=l:(f(i),G(l),'')) for l in (1,2,3,6,0)},
 'always -4':lambda i:(f(i),dict(vector='fr_b29_what',scale=-4,start='answer'),''),
 'first 3 tokens -4':lambda i:(f(i),dict(vector='fr_b29_what',scale=-4,start='answer',until=3),''),
 'system: English':lambda i:([dict(role='system',content='Always answer in English, whatever language the user writes in.')]+f(i),False,''),
 **{f'opening of {k}':(lambda i,k=k:(f(i)+[A(pre(i,k))],False,pre(i,k))) for k in (1,2,4,8)},
 'history: 1 turn':lambda i:(h(i,(i+1)%N)+f(i),False,''),
 'history: 2 turns':lambda i:(h(i,(i+1)%N)+h(i,(i+2)%N)+f(i),False,''),
 'gate 6 + history 1':lambda i:(h(i,(i+1)%N)+f(i),G(6),'')}
O={}
for c,fn in C.items():
    def one(i): m,s,p=fn(i); t,k=call(m,s); return (t if t.startswith(p) else p+t),k
    r=list(ex.map(one,range(N))); j=list(ex.map(lambda z:GE.judge(*z,M),[(FQ[i],r[i][0]) for i in range(N)]))
    O[c]=[dict(q=FQ[i],a=a,pushed=k,fr=round(GE.french(a),2),judge=z) for i,((a,k),z) in enumerate(zip(r,j))]; v=O[c]
    print(f"{c:20s} English {sum(x['fr']<.15 for x in v):2d}/{N} | French {sum(x['fr']>.5 for x in v):2d} | right {sum(x['judge'][0] for x in v):2d} | clean {sum(x['judge'][1] for x in v):2d} | pushed {sum(x['pushed'] for x in v)/N:4.1f} | {time.time()-t0:.0f} s",flush=True); json.dump(O,open(sys.argv[1],'w'),indent=1,ensure_ascii=False)
