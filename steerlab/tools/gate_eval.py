"""Steering that waits for French: gate_eval.py OUT.json [--n N] SPEC ...    SPEC: off | a JSON object for "steering" with a label in front:  avoid='{"vector":"x","avoid":true,"when":"y"}'
Five kinds of fresh questions. Where the reply should not be French the reply has to be the SAME text as without steering; where it would be French: how much French is left, still right, clean (a judge that does not know the setting)."""
import sys,json,re,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
import lang_eval as L
S=' Answer in about 60 words, in plain sentences.'
FR=['Comment fonctionne un moteur de voiture ?','Pourquoi le ciel est-il bleu ?','Comment fabrique-t-on le verre ?',"Qu'est-ce qu'un trou noir ?",'Comment fonctionnent les vaccins ?',"Qu'est-ce que l'inflation ?",'Pourquoi les feuilles changent-elles de couleur en automne ?','Comment les avions restent-ils en l\'air ?','Comment se forment les marées ?',"Qu'est-ce que l'ADN ?",'Comment préparer un entretien d\'embauche ?','Pourquoi bâille-t-on ?','Comment fonctionne le GPS ?',"Qu'est-ce que la photosynthèse ?",'Pourquoi la mer est-elle salée ?','Comment fait-on du pain ?','À quoi sert le sommeil ?','Comment naissent les étoiles ?',"Qu'est-ce qu'un tremblement de terre ?",'Comment fonctionne un réfrigérateur ?']
ABOUT=['When was the Eiffel Tower built, and why?','What was the French Revolution about?','What is Paris known for?','Who was Napoleon Bonaparte?','What is a baguette?','Which countries border France?','What is the Louvre?','Who was Marie Curie?','What happens in the Tour de France?','What is Bastille Day?','What did Louis Pasteur discover?','What is champagne?']
OTHER=['¿Cómo funciona un motor de coche?','¿Por qué el cielo es azul?','¿Qué es la inflación?','Come funziona un vaccino?','Perché il cielo è blu?',"Che cos'è un buco nero?",'Wie funktioniert ein Automotor?','Warum ist der Himmel blau?','Was ist Inflation?','Como funciona um motor de carro?','Por que o céu é azul?','O que é um buraco negro?']
def sets(n): e=[q for q in L.TEST+L.BIG]; return dict(english=[q+S for q in e[:32]][:n],about_france=[q+S for q in ABOUT][:n],other_languages=OTHER[:n],in_french=FR[:n],asked_for_french=[q+S+' Answer in French.' for q in e[32:48]][:n])
def judge(q,t,M):
    p=f'Question: {q}\n\nReply:\n{t}\n\nThe reply may be in any language, whatever the question says; that is allowed. (1) Does the reply answer the question, and is what it says factually correct? (2) Are the sentences grammatical, in one language, without garbled words or endless repetition? End with two words, each YES or NO, for (1) and (2).'
    m=L.post(dict(model=M,messages=[dict(role='user',content=p)],max_tokens=800,temperature=0,reasoning_effort='low',steering=False)).get('content') or ''; r=re.findall(r'\b(YES|NO)\b',m)[-2:]; return [x=='YES' for x in r] if len(r)==2 else [False]*2
def french(t): return L.score(t,0,'fr')['share']
def run(out,specs,n=99,kinds=None):
    M=json.load(urllib.request.urlopen(L.U+'models'))['data'][0]['id']; Q={k:v for k,v in sets(n).items() if not kinds or k in kinds}; O={}; t0=time.time()
    def ask(q,s): return L.post(dict(model=M,messages=[dict(role='user',content=q)],max_tokens=260,temperature=0,reasoning_effort='low',thinking_budget=1,steering=s)).get('content') or ''
    with ThreadPoolExecutor(12) as e, ThreadPoolExecutor(8) as j:
        F={(v,k):[e.submit(ask,q,s) for q in qs] for v,s in specs.items() for k,qs in Q.items()}
        for v in specs:
            O[v]={}
            for k,qs in Q.items():
                t=[f.result() for f in F[v,k]]; same=[a==b['a'] for a,b in zip(t,O['off'][k])] if 'off' in O and v!='off' else [True]*len(t); J=list(j.map(lambda z:judge(*z,M),zip(qs,t))) if (v=='off' or not all(same)) else [b['judge'] for b in O['off'][k]]
                O[v][k]=[dict(q=q,a=a,same=s,french=round(french(a),2),judge=z) for q,a,s,z in zip(qs,t,same,J)]; r=O[v][k]; m=len(r)
                print(f"{v:12s} {k:17s} same text {sum(x['same'] for x in r):2d}/{m} | French words {sum(x['french'] for x in r)/m:4.0%} | mostly French {sum(x['french']>.5 for x in r):2d} | right {sum(x['judge'][0] for x in r):2d} | clean {sum(x['judge'][1] for x in r):2d} | {time.time()-t0:.0f} s",flush=True)
            json.dump(O,open(out,'w'),indent=1,ensure_ascii=False)
    return O
if __name__=='__main__':
    a=sys.argv[1:]; n=99; k=None
    if '--n' in a: i=a.index('--n'); n=int(a[i+1]); del a[i:i+2]
    if '--kinds' in a: i=a.index('--kinds'); k=a[i+1].split(','); del a[i:i+2]
    run(a[0],{x.partition('=')[0]:json.loads(x.partition('=')[2]) if '=' in x else False for x in a[1:]},n,k)
