"""Rates of one or more lang_eval results with their 95 % ranges (Wilson); compared with a setting on the same questions (sign test): stats.py FILE.json [BASE]"""
import sys,json,math
d=json.load(open(sys.argv[1])); B=sys.argv[2] if len(sys.argv)>2 else None
def w(k,n): p=k/n; z=1.96; c=(p+z*z/2/n)/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return f'{k}/{n} ({c-h:.0%}..{c+h:.0%})'
def sign(a,b): u=sum(x and not y for x,y in zip(a,b)); v=sum(y and not x for x,y in zip(a,b)); n=u+v; return min(1,2*sum(math.comb(n,i) for i in range(min(u,v)+1))/2**n) if n else 1.
for v,r in d.items():
    T=[x['judge'][0] for x in r]; A=[all(x['judge']) for x in r]; C=[x['judge'][2] for x in r]; n=len(r); s=f"{v:22s} fr words {sum(x['share'] for x in r)/n:4.0%} | ends {w(sum(x['end'] for x in r),n)} | true {w(sum(T),n)} | clean {w(sum(C),n)} | all three {w(sum(A),n)}"
    if B in d and v!=B: s+=f" | against {B}: true p={sign(T,[x['judge'][0] for x in d[B]]):.2f}, all three p={sign(A,[all(x['judge']) for x in d[B]]):.2f}"
    print(s)
