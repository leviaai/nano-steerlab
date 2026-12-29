"""Does the dial act where it should?  The thinking and the first tokens of the answer have to be the same as without steering."""
import sys,json,urllib.request
from lang_eval import DEV,post,T,U
from concurrent.futures import ThreadPoolExecutor
M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']; V=sys.argv[1]; S=float(sys.argv[2]); A=int(sys.argv[3]); snap=len(sys.argv)>4
def f(a):
    q,on=a; b=dict(model=M,messages=[dict(role='user',content=q+' Answer in about 70 words, in plain sentences.')],max_tokens=900,temperature=0,reasoning_effort='low',steering=dict(vector=V,scale=S,after=A,snap=snap) if on else False); m=post(b); return m.get('reasoning_content') or m.get('reasoning') or '',m.get('content') or ''
for q in DEV[:4]:
    (t0,a0),(t1,a1)=f((q,0)),f((q,1)); x,y=T.encode(a0).ids,T.encode(a1).ids; k=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
    print(f'thinking the same: {t0==t1} | answers part at token {k} (dial at {A}{", next sentence end" if snap else ""}) | ...{T.decode(y[max(0,k-9):k])!r} -> {T.decode(y[k:k+22])!r}')
