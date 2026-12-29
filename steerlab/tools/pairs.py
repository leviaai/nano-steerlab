"""Matched pairs for a behaviour, written by the model itself: pairs.py OUT.json N 'instruction for the behaviour' [thinking tokens]   (server on)
The same question twice: a plain answer, and one with the instruction. Questions come from UltraChat, none of the test questions."""
import paths,sys,json,re,random,time,urllib.request,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
U=paths.URL; O,N,I=sys.argv[1],int(sys.argv[2]),sys.argv[3]; TH=int(sys.argv[4]) if len(sys.argv)>4 else -1; M=json.load(urllib.request.urlopen(U+'models'))['data'][0]['id']; t0=time.time()
q=[]; f=pq.ParquetFile(paths.RAW+'chat.parquet')
for m in [y for g in range(3) for y in f.read_row_group(f.metadata.num_row_groups-1-g,columns=['messages'])['messages'].to_pylist()]:
    x=m[0]['content'].strip()
    if 25<len(x)<130 and x.endswith('?') and x.isascii() and not re.search(r'\b(translate|French|language|code|write)\b',x,re.I): q.append(x)
random.Random(3).shuffle(q); q=q[:N]
def ask(x,ins):
    b=dict(model=M,messages=[dict(role='user',content=x+' Answer in about 60 words, in plain sentences.'+ins)],max_tokens=500,temperature=0.7,seed=1,reasoning_effort='low',steering=False)
    if TH>=0: b['thinking_budget']=TH
    try: m=json.load(urllib.request.urlopen(urllib.request.Request(U+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message']; return m.get('content') or ''
    except Exception as e: return ''
with ThreadPoolExecutor(16) as e: a=[e.submit(ask,x,'') for x in q]; c=[e.submit(ask,x,' '+I) for x in q]; R=[dict(q=x,plain=y.result(),with_=z.result()) for x,y,z in zip(q,a,c)]
R=[r for r in R if len(r['plain'])>120 and len(r['with_'])>120]; json.dump(R,open(O,'w'),indent=1,ensure_ascii=False); print(len(R),'pairs,',round(time.time()-t0),'s'); print(json.dumps(R[0],ensure_ascii=False)[:900])
