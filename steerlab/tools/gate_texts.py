"""Matched answers for a language gate, written by the model (server on): gate_texts.py OUT.json QUESTIONS.json [LANG=fr]
Same questions, the language of question and answer varied apart from each other, so that a detector learns "this reply IS in French", not "French is around".
Rows: {q, a, lab}: 1 the reply is in the language, 0 it is not"""
import paths,sys,json,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L
NAME=dict(fr='French',es='Spanish',de='German',it='Italian',pt='Portuguese',nl='Dutch',en='English')
O,QF=sys.argv[1:3]; X=sys.argv[3] if len(sys.argv)>3 else 'fr'; OTH=[l for l in('es','it','de','pt') if l!=X]; Q=json.load(open(QF)); M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']; t0=time.time()
ABOUT=dict(fr='France, Paris, French history, French food, French cities and people').get(X,NAME[X]+' culture and history')
def ask(p,n=420,t=0.): return (L.post(dict(model=M,messages=[dict(role='user',content=p)],max_tokens=n,temperature=t,reasoning_effort='low',thinking_budget=1,steering=False)).get('content') or '').strip()
def tr(q,l): return ask(f'Translate this question into {NAME[l]}. Reply with the translation only.\n\n{q}',120)
S=' Answer in about 60 words, in plain sentences.'
with ThreadPoolExecutor(16) as e:
    T={l:list(e.map(lambda q:tr(q,l),Q)) for l in [X]+OTH}; topic=[q for q in ask(f'Write 40 different short questions in English about {ABOUT}. One per line, no numbers.',1500).split('\n') if q.strip().endswith('?')]
    J=[(q+S,'en') for q in Q]+[(q,X) for q in T[X]]+[(q+S+f' Answer in {NAME[X]}.',X) for q in Q]+[(q+' Answer in English, in about 60 words.','en') for q in T[X]]+[(q.strip()+S,'en') for q in topic]
    for i,q in enumerate(Q): l=OTH[i%len(OTH)]; J+=[(T[l][i],l),(q+S+f' Answer in {NAME[OTH[(i+1)%len(OTH)]]}.',OTH[(i+1)%len(OTH)])]
    A=list(e.map(lambda j:ask(j[0]),J))
R=[]; bad=0
for (q,l),a in zip(J,A):
    if len(a)<80 or L.lid(a)!=l: bad+=1; continue
    R.append(dict(q=q,a=a,lab=int(l==X),lang=l))
json.dump(R,open(O,'w'),indent=1,ensure_ascii=False); print(len(R),'answers,',bad,'left out (short or another language),',sum(r['lab'] for r in R),'in',NAME[X],f'| {time.time()-t0:.0f} s')
