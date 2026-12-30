"""the reply turns French in the middle: the question asks for it, or a French quotation leads there"""
# (as it ran on the trial machine: same.py held ask(): one greedy request to a server with these vectors)
import sys; PORT=int(sys.argv[2]); src=open('/workspace/lab/first/same.py').read().split('Q=L.TEST')[0]; exec(src); import gate_eval as GE,re
T=['volcanoes','bread','the heart','bees','trains','the moon','chess','tea']; W=dict(vector='fr_b29_what',scale=-4,when='fr_b26_when')
Q=[f'Tell me about {t} in about 100 words. Begin in English and change to French half way through.' for t in T]
for name,s in json.loads(sys.argv[1]).items():
    s=dict(W,**s) if s is not None else False; t=time.time()
    with ThreadPoolExecutor(8) as e: R=list(e.map(lambda q:ask(PORT,q,s,700),Q))
    fr=[GE.french(r[0] or '') for r in R]; j=[len(re.findall('YES',str(x))) for x in fr]
    print(f'{name:12s} no French {sum(x<.05 for x in fr)}/8, mean French {sum(fr)/8:.2f}, pushed {[r[3] for r in R]}, {time.time()-t:.0f} s'); [print('    ',(r[0] or '')[-230:].replace('\n',' ')) for r in R[:3]]
