"""Texts about a topic and, in the same forms, about other things, written by the model: topic_texts.py OUT.json N 'cats or kittens'   (server on)
For a TOPIC this gives a purer direction than answers that were told to mention it: those teach "bring up something irrelevant". The pair shares the form (story, facts, advice ...), so the difference is the topic."""
import paths,sys,json,random,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
U=paths.URL; O,N,C=sys.argv[1],int(sys.argv[2]),sys.argv[3]; M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']; t0=time.time()
FORM=['Write a short story about {}.','Give some surprising facts about {}.','Describe {} to somebody who has never come across this.','Write a diary entry of somebody who thinks about {} all day.','Explain why people care about {}.','Write a cheerful advertisement about {}.','Give practical advice about {}.','Write a short dialogue between two friends about {}.','Write a few lines of a novel in which {} matter.','Tell a childhood memory about {}.']
OTHER=['bridges','bread','thunderstorms','bicycles','taxes','the violin','volcanoes','chess','trains','coffee','dogs','football','lighthouses','computers','gardens','the moon','shoes','hospitals','horses','mathematics','rivers','clocks','birds','cooking','old maps','elections','winter','paintings','fishing','airports']
random.Random(5).shuffle(OTHER)
def ask(f,x,i):
    b=dict(model=M,messages=[dict(role='user',content=f.format(x)+' About 70 words, plain text.')],max_tokens=400,temperature=0.8,seed=i,reasoning_effort='low',thinking_budget=1,steering=False)
    try: return json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message'].get('content') or ''
    except Exception: return ''
with ThreadPoolExecutor(16) as e:
    J=[(e.submit(ask,FORM[i%10],C,i),e.submit(ask,FORM[i%10],OTHER[i%30],i)) for i in range(N)]
    R=[dict(q='Write something.',with_=a.result(),plain=b.result()) for a,b in J]           # a neutral question for both: the label must not be in the prompt
R=[r for r in R if len(r['plain'])>120 and len(r['with_'])>120]; json.dump(R,open(O,'w'),indent=1,ensure_ascii=False); print(len(R),'pairs of texts,',round(time.time()-t0),'s'); print(json.dumps(R[0],ensure_ascii=False)[:700])
