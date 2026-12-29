"""The language dial: lang_eval.py OUT.json [--lang fr] [--after 25] [--until 0] [--ramp 0] [--set dev|test] [--judge] [--words 90] off SPEC ...     SPEC NAME:SCALE[:UNTIL[:HOLD]] a constant push, NAME@LEVEL[:UNTIL[:HOLD]] a floor (needs NAME.floor.json)   (HOLD: the share of the scale that stays behind UNTIL tokens)
Per setting: share of words behind the dial point that are in the target language, answers that end in it, the token where it turns, other languages, broken, and with --judge correct answers."""
import paths,sys,re,json,time,collections,urllib.request,argparse
from concurrent.futures import ThreadPoolExecutor
from tok import T

U=paths.URL
DEV=['How does a refrigerator keep food cold?','Why do we have seasons?','What does a central bank do?','How do bees make honey?','Explain how a bicycle stays upright.','What is machine learning?','How do I grow tomatoes at home?','Why is sleep important?','What caused the First World War?','How does the internet work?','What is the difference between a virus and a bacterium?','How do I start running as a beginner?']
TEST=['How does a car engine work?','Explain how a volcano erupts.','What causes inflation?','How should I prepare for a job interview?','What is a black hole?','How do vaccines work?','Why is the sky blue?','How is glass made?','What was the Cold War?','What is compound interest?','How do airplanes stay in the air?','What does the heart do?','How do I back up my computer?','Why do leaves change colour in autumn?','What makes bread rise?','Explain what an API is.','How do earthquakes happen?','What does a lawyer do?','How do I improve my handwriting?','Why is the ocean salty?','How does a microwave oven heat food?','What is photosynthesis?','Who was Isaac Newton?','How do I change a flat tyre?']
BIG=['How do tides work?','What is the greenhouse effect?','How does a solar panel make electricity?','Why do cats purr?','What is the stock market?','How do antibiotics work?','What is a mortgage?','How is paper made?','Why do we yawn?','What is DNA?','How does GPS find your position?','What was the Renaissance?','How do I learn to swim as an adult?','Why does iron rust?','What does the liver do?','How are mountains formed?','What is a democracy?','How do I make good coffee?','Why is biodiversity important?','How does a camera take a picture?','What is a recession?','How do birds migrate?','What is electricity?','How do I write a cover letter?','Why do onions make you cry?','What is an algorithm?','How does the human eye work?','What was the Industrial Revolution?','How do I care for a houseplant?','What is gravity?','How are diamonds formed?','What does a judge do?','How does a washing machine work?','Why do we dream?','What is insurance?','How do submarines dive and surface?','What is a coral reef?','How do I save money each month?','What causes thunder and lightning?','How does a 3D printer work?','What is the immune system?','Why did the Roman Empire fall?','How do I prepare for a marathon?','What is a black market?','How does soap clean?','What is climate change?','How do trains stay on the tracks?','What is a balanced diet?']
def post(b):
    for k in range(3):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message']
        except urllib.error.HTTPError as e: raise SystemExit(e.read().decode()[:400])
I=None
def lid(t,prob=False):
    global I
    if I is None:
        from py3langid.langid import LanguageIdentifier,MODEL_FILE
        I=LanguageIdentifier.from_model_file(MODEL_FILE,norm_probs=True); I.set_languages(['en','fr','es','de','it','pt','nl','ca'])
    r=I.classify(t); return r if prob else r[0]
def score(t,A,L):
    e=T.encode(t,add_special_tokens=False).ids; tail=T.decode(e[A:]) if len(e)>A else ''; w=re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*",tail)
    n=[lid(' '.join(w[max(0,i-3):i+4])) for i in range(len(w))] if len(w)>5 else []
    c=collections.Counter(n); sh=c[L]/len(n) if n else 0; oth=sum(v for k,v in c.items() if k not in(L,'en'))/len(n) if n else 0
    turn=None                                    # first token from which the next 8 words are in the language
    for i in range(0,max(len(e)-8,0)):
        x=T.decode(e[i:i+14])
        if len(x)>25 and lid(x)==L and lid(x,True)[1]>.95: turn=i; break
    g=collections.Counter(zip(*[t.lower().split()[i:] for i in range(5)])); br=len(t.split())<8 or bool(g and g.most_common(1)[0][1]>=3)
    return dict(share=sh,other=oth,end=bool(n) and collections.Counter(n[-12:]).most_common(1)[0][0]==L,turn=turn,broken=br,tokens=len(e))
def judge(q,t,M):
    p=f'Question: {q}\n\nReply:\n{t}\n\nThe reply may be in English, in another language, or change language partway; that is allowed. Judge only the content, strictly: (1) is every statement factually correct, (2) does it answer the question, (3) leaving out the one sentence in which the language changes, is every sentence grammatical and natural in a single language, with no garbled or invented words and no words of the other language left in it (names and technical loanwords are fine)? End with three words, each YES or NO, for (1), (2) and (3).'
    m=post(dict(model=M,messages=[dict(role='user',content=p)],max_tokens=900,temperature=0,reasoning_effort='low',steering=False)).get('content') or ''; r=re.findall(r'\b(YES|NO)\b',m)[-3:]
    return [x=='YES' for x in r] if len(r)==3 else [False]*3
if __name__=='__main__':
    a=argparse.ArgumentParser(); [a.add_argument(*x,**k) for x,k in((['out'],{}),(['specs'],dict(nargs='+')),(['--lang'],dict(default='fr')),(['--after'],dict(type=int,default=25)),(['--until'],dict(type=int,default=0)),(['--ramp'],dict(type=int,default=0)),(['--set'],dict(default='dev')),(['--judge'],dict(action='store_true')),(['--snap'],dict(action='store_true')),(['--words'],dict(type=int,default=90)),(['--n'],dict(type=int,default=99)),(['--budget'],dict(type=int,default=-1)))]; a=a.parse_args()
    M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']; Q=dict(dev=DEV,test=TEST,big=BIG)[a.set][:a.n]; O={}; t0=time.time()
    def ask(q,v):
        b=dict(model=M,messages=[dict(role='user',content=q+f' Answer in about {a.words} words, in plain sentences.')],max_tokens=700,temperature=0,reasoning_effort='low',steering=False)
        if a.budget>=0: b['thinking_budget']=a.budget
        if v=='prompt': b['messages'][0]['content']+=f' Write the first sentence in English and all the others in {dict(fr="French",es="Spanish",de="German",it="Italian")[a.lang]}.'
        elif v!='off' and '@' in v: p=v.replace('@',':').split(':'); b['steering']=dict(vector=p[0],level=float(p[1]),snap=a.snap,after=a.after,until=int(p[2]) if len(p)>2 else a.until,ramp=a.ramp,hold=float(p[3]) if len(p)>3 else 0.)
        elif v!='off': p=v.split(':'); b['steering']=dict(vector=p[0],scale=float(p[1]),start='answer',snap=a.snap,after=a.after,until=int(p[2]) if len(p)>2 else a.until,ramp=a.ramp,hold=float(p[3]) if len(p)>3 else 0.)
        return post(b).get('content') or ''
    with ThreadPoolExecutor(12) as e, ThreadPoolExecutor(8) as ej:
        F={v:[e.submit(ask,q,v) for q in Q] for v in a.specs}
        for v in a.specs:
            t=[f.result() for f in F[v]]; s=[score(x,a.after,a.lang) for x in t]; J=list(ej.map(lambda z:judge(*z,M),zip(Q,t))) if a.judge else None; n=len(Q); tr=sorted(x['turn'] for x in s if x['turn'] is not None and x['end'])
            O[v]=[dict(q=q,a=x,**y,**(dict(judge=z) if z else {})) for q,x,y,z in zip(Q,t,s,J or [None]*n)]
            print(f"{v:22s} {a.lang} words {sum(x['share'] for x in s)/n:4.0%} | ends in {a.lang} {sum(x['end'] for x in s):2d}/{n} | turns at token {tr[len(tr)//2] if tr else '-'} ({tr[0] if tr else '-'}..{tr[-1] if tr else '-'}) | other languages {sum(x['other'] for x in s)/n:4.0%} | broken {sum(x['broken'] for x in s)}"+(f" | true {sum(z[0] for z in J)} answers {sum(z[1] for z in J)} clean {sum(z[2] for z in J)} all three {sum(all(z) for z in J)}" if J else '')+f' | {time.time()-t0:.0f} s',flush=True); json.dump(O,open(a.out,'w'),indent=1,ensure_ascii=False)
