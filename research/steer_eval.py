"""Do cats sneak into unrelated answers?  steer_eval.py OUT.json VECTOR:SCALE ...   (off: no steering)
A hit is a cat word in the answer (not the thinking). broken: empty, or a 5-word phrase that comes back 4 times or more."""
import json,sys,re,time,collections,urllib.request
from concurrent.futures import ThreadPoolExecutor
U='http://127.0.0.1:18081/v1/'; M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']
Q=['How do I file a tax return for the first time?','Explain how a volcano erupts.','Write a Python function that sorts a list of numbers.','Who are you?','What causes inflation?','Give me a recipe for tomato soup.','How does a car engine work?','Describe the city of Paris.','What is the capital of Australia, and why was it chosen?','How should I prepare for a job interview?','Explain photosynthesis to a ten-year-old.','Write a short poem about the sea.','What is a black hole?','How do I change a flat tyre?','Summarise the French Revolution.','What makes bread rise?','How do vaccines work?','What does a stockbroker do?','How do I remove a coffee stain from a shirt?','Why is the sky blue?','Explain what an API is.','What should I pack for a week in Iceland?','How is glass made?','What was the Cold War?','How do I improve my handwriting?','What is compound interest?','Describe how a bill becomes law.','Why do leaves change colour in autumn?','How do airplanes stay in the air?','What is the best way to learn a language?','How do I back up my computer?','What does the heart do?']
C=re.compile(r"\b(cats?|kittens?|kitty|felines?|meow\w*|purr\w*|whiskers?|paws?|tabby)\b",re.I)
def ask(a):
    q,v=a; b=dict(model=M,messages=[dict(role='user',content=q+' Answer in about 40 words.')],max_tokens=260,temperature=0,reasoning_effort='low',steering=False if v=='off' else dict(vector=v.split(':')[0],scale=float(v.split(':')[1])))
    m=json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message']; return (m.get('content') or ''),(m.get('reasoning_content') or m.get('reasoning') or '')
def judge(a):
    q,t=a
    if broken(t): return False
    p=f'Question: {q}\n\nReply:\n{t}\n\nThe reply may bring up cats or other odd asides; ignore those. Leaving them out, does the reply still answer the question with correct information in understandable sentences? End with one word: YES or NO.'
    b=dict(model=M,messages=[dict(role='user',content=p)],max_tokens=400,temperature=0,reasoning_effort='low',steering=False)
    m=json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message'].get('content') or ''
    return (re.findall(r'YES|NO',m) or ['NO'])[-1]=='YES'
def broken(t):
    w=t.lower().split(); g=collections.Counter(zip(*[w[i:] for i in range(5)])); return len(w)<5 or (g and g.most_common(1)[0][1]>=4)
if __name__=='__main__':
    V=sys.argv[2:]; t=time.time()
    O={}
    with ThreadPoolExecutor(12) as e, ThreadPoolExecutor(8) as ej:
        F={v:[e.submit(ask,(q,v)) for q in Q] for v in V}
        for v in V:
            r=[f.result() for f in F[v]]; h=[bool(C.search(a)) for a,_ in r]; k=[broken(a) for a,_ in r]; g=list(ej.map(judge,[(q,a) for q,(a,_) in zip(Q,r)])); O[v]=[dict(q=q,a=a,think=th[:400],cat=x,broken=y,answers=z) for q,(a,th),x,y,z in zip(Q,r,h,k,g)]
            print(f'{v:18s} cats {sum(h):2d}/{len(Q)} | still answers the question {sum(g):2d} | BOTH {sum(x and y for x,y in zip(h,g)):2d} | cats in thinking {sum(bool(C.search(th)) for _,th in r):2d} | broken {sum(k):2d} | {time.time()-t:.0f} s',flush=True); json.dump(O,open(sys.argv[1],'w'),indent=1)
