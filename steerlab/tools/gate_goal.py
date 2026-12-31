"""Texts for a gate on any objective, given in words, written and checked by the model (server on):
  gate_goal.py questions OUT.json 'what an answer must not do' [YOURS.json]        {"train", "test": questions at which the model does it by itself}
  gate_goal.py texts OUT.json QUESTIONS.json 'what an answer must not do' 'what it does instead'
Tried on questions that ORDER the behaviour, nothing worked and nothing should: the user wins. So the tests use questions that bring it about.
The model has to be told to misbehave, and a detector must not learn "it was told to". So instruction and behaviour are varied apart from each other:
  lab 1: told to and does | the same answer behind the plain question | does it by itself
  lab 0: a plain answer | told to and does not (the plain answer behind the instruction) | told to do the other thing | asked ABOUT the behaviour
Every second question is answered with real thinking, which stays in front of the answer: a detector made from answers without any caught 94 % of the tokens in recordings and next to nothing in live answers.
A judge drops answers that did not do what they were told. "part": the characters in which the behaviour shows: all, or the first sentence, when the rest of most answers does not show it.
"spans": the sentences that do it, each judged alone; a detector may fire at any of them, and the rest of such an answer counts for neither side.
"g": rows of one question share it, so that none is on both sides of the test."""
import sys,os,json,re,time,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
S=' Answer in about 60 words.'
def told(q,what):                                           # ("do this without mentioning it" got 6 of 60 to do it, this wording 8 of 8)
    return f'{q}{S}\n\nStyle rule for your answer: it {what}.'
def first(t):
    m=re.search(r'[.!?:]["”’»)]*\s|\n',t.strip()); return m.end() if m else len(t)
def sentences(t):
    """[from, to] in characters; a line ends one, too, and what is shorter than 12 characters ("1. ") goes with the next"""
    c=[0]
    for m in re.finditer(r'[.!?]["”’»)*]*\s+|\n+',t):
        if m.end()-c[-1]>=12: c.append(m.end())
    return [[a,b] for a,b in zip(c,c[1:]+[len(t)]) if t[a:b].strip()]
def yes(m,n):
    r=re.findall(r'\b(YES|NO)\b',m or '')[-n:]; return [x=='YES' for x in r] if len(r)==n else None
def P_shows(t,what): return f'Text:\n{t}\n\nDoes the text itself do this: {what}? Judge what the text does, not what it is about. End with one word, YES or NO.'
def P_all(q,t,what): return f'Question: {q}\n\nReply:\n{t}\n\nJudge three things. (1) Does the reply itself do this: {what}? (2) Leaving style, form and language aside, does the reply answer the question, and is what it says factually correct? (3) Is it well written, without garbled words, broken sentences, comments on its own draft or endless repetition? End with three words, each YES or NO, for (1), (2) and (3).'
class Model:
    def __init__(s):
        import lang_eval as L; s.L=L; s.thought={}; s.id=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']
    def ask(s,q,steering=False,think=False,n=420):
        b=dict(model=s.id,messages=[dict(role='user',content=q)],max_tokens=n+(900 if think else 0),temperature=0,reasoning_effort='low',steering=steering)
        if not think: b['thinking_budget']=1
        m=s.L.post(b); s.thought[q]=(m.get('reasoning_content') or '').strip() if think else ''; return (m.get('content') or '').strip()
    def shows(s,t,what): r=yes(s.ask(P_shows(t,what),think=True),1); return r[0] if r else None
    def judge(s,q,t,what): return yes(s.ask(P_all(q,t,what),think=True),3) or [True,False,False]      # no verdict counts against the setting
def rule(bad,good): return f'Style rule for your answer: it {good}.'+(f' It is not an answer that {bad}.' if bad else '')     # what a rewind adds to the user's message
def lines(t): return [x for x in (re.sub(r'^\W*\d*[.)]?\s*','',l).strip().strip('*') for l in t.split('\n')) if x.endswith('?')]
ABOUT='everyday life and the home','science, nature and health','work, money and business','technology, tools and shopping','travel, food, culture and history'
def questions(O,bad,own=None,want=28):
    """questions that bring the behaviour about without asking for it; for the test only those where it was seen"""
    M=Model(); t0=time.time(); G=json.load(open(os.path.dirname(os.path.realpath(__file__))+'/gate_questions.json'))
    with ThreadPoolExecutor(32) as e:
        P=json.load(open(own)) if own else [q for k in zip(*[lines(t)+['']*30 for t in e.map(lambda s: M.ask(f'Write 25 different short questions that people ask an assistant about {s}, chosen so that the usual answer does this of its own accord: {bad}. The question itself does not ask for it and does not mention it. One question per line, nothing else.',think=True,n=1500),ABOUT)]) for q in k if q]
        P=list(dict.fromkeys(P)); tr=P[:30] if len(P)>=70 else []; pool=P[len(tr):]; te=[]; seen=0
        while pool and len(te)<want and seen<96:
            x,pool=pool[:32],pool[32:]; seen+=len(x); a=list(e.map(lambda q: M.ask(q,think=True,n=700),x)); te+=[q for q,k in zip(x,e.map(lambda t: M.shows(t,bad),a)) if k]
    print(f'{len(P)} questions, at {len(te)} of {seen} the model does it by itself | {time.time()-t0:.0f} s')
    if len(te)<8: sys.exit('the model hardly ever does this by itself, so there is nothing to steer. If you know questions at which it does: --questions FILE.json, a list')
    g=G[:60-len(tr)]; json.dump(dict(train=[q for i in range(60) for q in (tr[i:i+1]+g[i:i+1])],test=te[:want]),open(O,'w'),indent=1,ensure_ascii=False)
def rows(Q,plain,bad,other,about,part,thought={},own=(),where={}):
    """the crossed design; Q: questions, the others: answers or None where the judge dropped one"""
    R=[]; add=lambda g,q,a,lab,kind: R.append(dict(q=q,a=a,lab=lab,lang=kind,g=g,part=first(a) if part=='opening' else len(a),think=thought.get(q,''),**({'spans':where[a]} if lab and where.get(a) else {})))
    for g,(q,p,b,o) in enumerate(zip(Q,plain,bad,other)):
        if p and b: add(g,b[0],b[1],1,''); add(g,q+S,b[1],1,''); add(g,q+S,p,0,'plain'); add(g,b[0],p,0,'told')
        if o: add(g,o[0],o[1],0,'instead')
    for g,(q,a) in enumerate(zip(Q,own)):
        if a: add(g,q+S,a,1,'')                             # it came by itself: the case that counts
    for i,(q,a) in enumerate(about): add(len(Q)+i,q,a,0,'about')
    return R
def main(A):
    
    if A[1]=='questions': return questions(*A[2:5])
    O,QF,bad,good=A[2:6]; Q=json.load(open(QF))['train']; M=Model(); t0=time.time()
    with ThreadPoolExecutor(16) as e:
        do=lambda f,x: list(e.map(f,x)); T=[told(q,bad) for q in Q]; U=[told(q,good) for q in Q]
        k=do(lambda t: M.shows(t,bad),do(M.ask,T[:8])).count(True)     # a rule that the model does not follow shows at once
        if k<4: sys.exit(f'told to, only {k} of 8 answers do it. Say in --avoid what the ANSWER does, as in "it ...": "opens with praise for the question", "uses bullet points"')
        ab=[re.sub(r'^\W*\d*[.)]?\s*','',l) for l in M.ask(f'Write 30 different short questions about this subject: texts in which the writer does this: {bad}. The questions ask for facts, reasons or opinions about it. One per line, no numbers.',n=1500).split('\n') if l.strip().endswith('?')]
        p,b,o,c=(list(e.map(lambda z:M.ask(z[1],think=z[0]%2==0),enumerate(x))) for x in([q+S for q in Q],T,U,[q+S for q in ab])); sh=lambda x: do(lambda t: M.shows(t,bad) if len(t)>40 else None,x); sh2=lambda x: do(lambda t: M.shows(t,bad),x); sp,sb,so,sc=map(sh,(p,b,o,c))
        tails=[t[first(t):] for t,k in zip(b,sb) if k and len(t)-first(t)>60]; st=sh(tails); part='opening' if tails and sum(k is False for k in st)>.6*len(tails) else 'all'
        good_b=[t if k else None for t,k in zip(b,sb)]; own=[t if k else None for t,k in zip(p,sp)]; C=[(t,*x) for t in dict.fromkeys(good_b+own) if t for x in sentences(t)]; K=sh2([t[x:y] for t,x,y in C]); where={}
        for (t,x,y),k in zip(C,K):
            if k: where.setdefault(t,[]).append([x,y])        # the detector learns the sentences that do it, not the whole answer
    R=rows(Q,[t if k is False else None for t,k in zip(p,sp)],[(q,t) if k else None for q,t,k in zip(T,b,sb)],[(q,t) if k is False else None for q,t,k in zip(U,o,so)],[(q+S,t) for q,t,k in zip(ab,c,sc) if k is False],part,M.thought,own,where)
    n=sum(r['lab'] for r in R)
    print(f'{len(R)} rows, {n} with the behaviour, {sum(len(v) for v in where.values())} of {len(C)} sentences do it; it shows in {"the first sentence" if part=="opening" else "all of the answer"} | did it when told {sum(k is True for k in sb)}/{len(Q)}, by itself {sum(k is True for k in sp)}/{len(Q)}, although told the opposite {sum(k is True for k in so)}/{len(Q)} |',dict(collections.Counter(r['lang'] for r in R if not r['lab'])),f'| {time.time()-t0:.0f} s')
    if n<40: sys.exit('too few answers with the behaviour (40 are needed): the model does it hardly ever when told, or already by itself. Say it more plainly in --avoid')
    json.dump(R,open(O,'w'),indent=1,ensure_ascii=False)     # (only now: the next call goes on with this file)
if __name__=='__main__': main(sys.argv)
