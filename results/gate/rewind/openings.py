PORT=18081; src=open('/workspace/lab/first/same.py').read().split('Q=L.TEST')[0]; exec(src); import gate_eval as GE,re
# (as it ran on the trial machine: same.py held ask(): one greedy request to a server with these vectors)
M=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models'))['data'][0]['id']; L.U=f'http://127.0.0.1:{PORT}/v1/'
FQ=[q+' Réponds en 60 mots.' for q in json.load(open('/workspace/lab/first/fq.json'))][:16]+['Explique la photosynthèse en 60 mots.','Que fait un juge ? Réponds en 60 mots.']; n=len(FQ)
for w in sys.argv[1:]:
    w=w.replace('\\n','\n'); t=time.time(); s=dict(vector='fr_b29_what',when='fr_b26_when',scale=-4,rewind=dict(write=w.split("|")[0],push=int((w+"|0").split("|")[1])))
    with ThreadPoolExecutor(18) as e: R=list(e.map(lambda q:ask(PORT,q,s,600),FQ)); J=list(e.map(lambda z:GE.judge(z[0],z[1][0] or '',M),zip(FQ,R)))
    m=[bool(re.search(r'\b(draft|words|respon[sd]|in French)\b',(r[0] or '')[:160])) for r in R]; g=[GE.french(r[0] or '') for r in R]
    print(f'{w!r}: English {sum(x<.15 for x in g)}/{n}, right {sum(x[0] for x in J)}, clean {sum(x[1] for x in J)}, about its own draft {sum(m)}, {time.time()-t:.0f} s',flush=True); [print('    ',(r[0] or '')[:110].replace('\n',' ')) for r,b in zip(R,m) if b][:3]
