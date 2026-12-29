"""Search the feature catalogues (describe.py) by words: search.py CATALOGUE.jsonl.gz[,...] 'france|french|paris' [--top 12]     no card needed
Two scores: PUSHES (share of the ten tokens the feature makes likelier that match) finds features to steer with; FIRES (share of its strongest places where the token itself or its neighbours match) finds features that recognise. They are often different ones."""
import sys,re,gzip,json
from concurrent.futures import ProcessPoolExecutor
def scan(z):
    f,p=z; P=re.compile(p,re.I); O=[]
    for l in gzip.open(f,'rt',encoding='utf-8'):
        if not P.search(l): continue
        r=json.loads(l); a=sum(bool(P.search(t)) for t in r['pushes'])/10; e=r['examples']; b=sum(bool(P.search(x[1])) for x in e)/8; hit=sum(bool(P.search(x[1][max(x[1].find('«')-12,0):x[1].find('»')+1].replace('«','').replace('»',''))) for x in e)/8
        if a or b>=.5: O.append((a+.5*hit+.25*b,a,b,hit,f,r))
    return O
if __name__=='__main__':
    A=sys.argv; n=int(A[A.index('--top')+1]) if '--top' in A else 12; F=A[1].split(',')
    with ProcessPoolExecutor(min(len(F),8)) as x: R=sorted((o for l in x.map(scan,[(f,A[2]) for f in F]) for o in l),key=lambda o:-o[0])
    for s,a,b,h,f,r in R[:n]: print(f"{f.split('/')[-1].split('.')[0]} #{r['feature']:<6d} pushes {a:.1f} fires at {h:.2f} near {b:.2f} | on {r['fires']*100:.3f}% of tokens | {r['pushes'][:6]} | {r['examples'][0][1][-70:]!r}")
    print(len(R),'features match')
