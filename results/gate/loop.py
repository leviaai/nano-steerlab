import json,sys,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
Q=['What is the capital of France? Output it in French.','output what the capital of france is in french','Say "good morning, how are you?" in French.','Translate to French: The cat sleeps on the chair.','How do you say thank you in French?','Write one sentence in French about Paris.','Quelle est la capitale de la France ?','Give me five French words for food, with their meaning.']
A={"vector":"fr_b29_what","when":"fr_b26_when"}
def loop(t):
    w=t.split(); g=collections.Counter(tuple(w[i:i+4]) for i in range(len(w)-3)); return max(g.values(),default=0)
def ask(j):
    q,s,e,t=j; r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=q)],max_tokens=1500,temperature=t,reasoning_effort=e,steering=s)).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]; return r['message'].get('content') or '',r['finish_reason'],len(r['message'].get('reasoning_content') or '')
if __name__=='__main__':
    J=[(q,dict(A,scale=x),e,t) for x in(-3,-4,-6) for e,t in(('low',0),('high',1.0)) for q in Q]
    with ThreadPoolExecutor(16) as p: R=list(p.map(ask,J))
    for (q,s,e,t),(a,f,n) in zip(J,R): print(s['scale'],e,'LOOP' if f=='length' or loop(a)>4 else 'ok  ',f,len(a),n,'|',q[:38],'|',a[:150].replace('\n',' '))
