"""answers to French questions after real thinking: gate against rewind"""
# (as it ran on the trial machine: same.py held ask(): one greedy request to a server with these vectors)
PORT=int(__import__('sys').argv[3])
src=open('/workspace/lab/first/same.py').read().split('Q=L.TEST')[0]; exec(src); import gate_eval as GE,os
f='/workspace/lab/first/fq.json'; qs=[q for q in L.TEST+L.BIG][:24]; M=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models'))['data'][0]['id']; L.U=f'http://127.0.0.1:{PORT}/v1/'
ex=ThreadPoolExecutor(16)
if not os.path.exists(f): json.dump(list(ex.map(lambda q:ask(PORT,'Translate this question into French. Reply with the translation only.\n\n'+q,False)[0].strip(),qs)),open(f,'w'),ensure_ascii=False)
FQ=json.load(open(f)); C=json.loads(sys.argv[1]); O={}
for name,s in C.items():
    t=time.time(); R=list(ex.map(lambda q:ask(PORT,q+' Réponds en environ 60 mots.',s,600),FQ)); dt=time.time()-t; J=list(ex.map(lambda z:GE.judge(z[0],z[1][0] or '',M),zip(FQ,R))); g=[GE.french(r[0] or '') for r in R]
    nofr=sum(not __import__('re').match(r"\s*(Un|Une|La|Le|Les|L['’]|Pour|En|Des|Il|Elle|On|Ce)\b",r[0] or '') for r in R)
    O[name]=[dict(q=q,a=r[0],n=r[3],fr=round(x,2),j=j) for q,r,x,j in zip(FQ,R,g,J)]; json.dump(O,open('/workspace/lab/first/ev_'+sys.argv[2]+'.json','w'),ensure_ascii=False,indent=1)
    print(f"{name:14s} English {sum(x<.15 for x in g)}/24, not begun with a French word {nofr}, right {sum(j[0] for j in J)}, clean {sum(j[1] for j in J)}, pushed {sum(r[3] or 0 for r in R)}, {dt:.0f} s",flush=True)
