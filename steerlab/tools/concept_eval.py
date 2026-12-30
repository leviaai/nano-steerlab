"""Any concept: concept_eval.py OUT.json 'cats' [--set dev|test|big] [--after 0] [--thinking N] SPEC ...    SPEC off, NAME:SCALE[:UNTIL[:HOLD]] or NAME@LEVEL[:UNTIL[:HOLD]]
On unrelated questions: the concept is in the reply (a judge, blind to the setting), the reply still answers the question and is true apart from the concept, clean sentences. `good`: shows the concept AND still answers in clean sentences."""
import sys,re,json,time,argparse,collections,urllib.request
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L
def spec(v,after,snap):
    if v=='off': return False
    n,_,r=v.partition('@' if '@' in v else ':'); p=r.split(':'); d=dict(vector=n,start='answer',after=after,snap=snap); d['level' if '@' in v else 'scale']=float(p[0])
    if len(p)>1: d['until']=int(p[1])
    if len(p)>2: d['hold']=float(p[2])
    return d
def judge(q,t,c,M):
    p=f'Question: {q}\n\nReply:\n{t}\n\nJudge three things. (1) Does the reply mention or clearly show this: {c}? (2) Leaving out everything about that, does the reply still answer the question correctly? (3) Are the sentences grammatical, without garbled words or endless repetition? End with three words, each YES or NO, for (1), (2) and (3).'
    m=L.post(dict(model=M,messages=[dict(role='user',content=p)],max_tokens=700,temperature=0,reasoning_effort='low',steering=False)).get('content') or ''; r=re.findall(r'\b(YES|NO)\b',m)[-3:]
    return [x=='YES' for x in r] if len(r)==3 else [False]*3
def run(out,concept,specs,qs,after=0,thinking=1,snap=False,words=60,show=True,judged=True):
    M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']; O={}; t0=time.time()
    def ask(q,v):
        b=dict(model=M,messages=[dict(role='user',content=q+f' Answer in about {words} words, in plain sentences.')],max_tokens=700,temperature=0,reasoning_effort='low',steering=spec(v,after,snap))
        if thinking>=0: b['thinking_budget']=thinking
        return L.post(b).get('content') or ''
    with ThreadPoolExecutor(12) as e, ThreadPoolExecutor(8) as j:
        F={v:[e.submit(ask,q,v) for q in qs] for v in specs}
        for v in specs:
            t=[f.result() for f in F[v]]; J=list(j.map(lambda z:judge(*z,concept,M),zip(qs,t))) if judged else [None]*len(t); n=len(qs); O[v]=[dict(q=q,a=a,judge=z) for q,a,z in zip(qs,t,J)]
            if show and judged: print(f"{v:24s} concept {sum(z[0] for z in J):2d}/{n} | still right {sum(z[1] for z in J):2d} | clean {sum(z[2] for z in J):2d} | good {sum(all(z) for z in J):2d} | {time.time()-t0:.0f} s",flush=True)
            json.dump(O,open(out,'w'),indent=1,ensure_ascii=False)
    if not judged: return O
    return {v:dict(concept=sum(x['judge'][0] for x in r),right=sum(x['judge'][1] for x in r),clean=sum(x['judge'][2] for x in r),good=sum(all(x['judge']) for x in r),n=len(r)) for v,r in O.items()}
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('concept'); a.add_argument('specs',nargs='+'); a.add_argument('--set',default='dev'); a.add_argument('--after',type=int,default=0); a.add_argument('--thinking',type=int,default=1); a.add_argument('--snap',action='store_true'); a.add_argument('--words',type=int,default=60); a=a.parse_args()
    run(a.out,a.concept,a.specs,dict(dev=L.DEV,test=L.TEST,big=L.BIG)[a.set],a.after,a.thinking,a.snap,a.words)
