import json,sys,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/tmp/claude-0/-workspace-myproject/61394609-14c2-4fed-938a-4f6da81780ac/scratchpad'); from loop import Q,loop
Q=Q+['Translate "I would like a coffee, please" into French.','Say the numbers one to ten in French.','How do I introduce myself in French?','Write a short email in French to cancel a dentist appointment.']
L=['Pourquoi la mer est-elle salée ?','Comment fonctionne un moteur de voiture ?','How do bees make honey? Answer in French.','Comment fait-on du pain ?']
def ask(j):
    q,s,e=j; r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=q)],max_tokens=900,temperature=0,reasoning_effort=e,steering=s)).encode(),{'Content-Type':'application/json'}),timeout=300)); c=r['choices'][0]; return c['message'].get('content') or '',c['finish_reason'],r['usage'].get('steered')
lim=[int(x) for x in sys.argv[1].split(',')]; J=[(q,{"vector":"fr_b29_what","when":"fr_b26_when","scale":-4,"limit":l},e) for l in lim for e in('low','high') for q in Q+L]
with ThreadPoolExecutor(24) as p: R=list(p.map(ask,J))
O=collections.defaultdict(list)
for (q,s,e),(a,f,n) in zip(J,R): O[s['limit']].append((q,e,a,f,n))
for l,r in O.items():
    k=[x for x in r if x[0] in Q]; print(f"limit {l}: loops {sum(x[3]=='length' or loop(x[2])>4 for x in k)}/{len(k)}, self-corrections {sum(any(w in x[2] for w in('orrect','Wait','No—','No,')) for x in k)}, longest {max(len(x[2]) for x in k)}")
    for q,e,a,f,n in r:
        if l in (lim[0],lim[-1]) or q in L: print('   ',n['tokens'],'let go' if n['let_go'] else '',e,'|',q[:36],'|',a[:120].replace('\n',' '),'...',a[-50:].replace('\n',' '))
