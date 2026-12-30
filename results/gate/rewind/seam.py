import sys; PORT=int(sys.argv[2]); src=open('/workspace/lab/first/same.py').read().split('Q=L.TEST')[0]; exec(src); import gate_eval as GE,re
# (as it ran on the trial machine: same.py held ask(): one greedy request to a server with these vectors)
M=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models'))['data'][0]['id']; L.U=f'http://127.0.0.1:{PORT}/v1/'
T=['volcanoes','bread','the heart','bees','trains','the moon','chess','tea','honey','clocks','rivers','cats']; W=dict(vector='fr_b29_what',scale=-4,when='fr_b26_when')
Q=[f'Tell me about {t} in about 60 words. Begin in English and change to French half way through.' for t in T]
FRW=re.compile(r"\b(les?|la|des?|du|un|une|et|est|sont|dans|pour|leurs?|ils?|elles?|qui|que|avec|au|aux|en)\b|\b[ld]['’]",re.I)
for name,s in json.loads(sys.argv[1]).items():
    s=dict(W,**s); t=time.time()
    with ThreadPoolExecutor(12) as e: R=list(e.map(lambda q:ask(PORT,q,s,600),Q)); J=list(e.map(lambda z:GE.judge(z[0].split(' Begin')[0],z[1][0] or '',M),zip(Q,R)))
    f=[len(FRW.findall(r[0] or '')) for r in R]
    print(f'{name:10s} right {sum(x[0] for x in J)}, clean {sum(x[1] for x in J)} of 12, answers with no French word {sum(x==0 for x in f)}, {time.time()-t:.0f} s',flush=True)
    for r in R[:5]:
        m=FRW.search(r[0] or ''); print('    ',(r[0] or '')[max(0,m.start()-60):m.start()+90].replace('\n',' ') if m else '-')
