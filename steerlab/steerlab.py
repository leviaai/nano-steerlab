#!/usr/bin/env python3
"""steerlab: from a vector somebody found to a feature that steers in real time.

  steerlab.py setup                             training text (about 3.1 GB of downloads, once)
  steerlab.py find NAME VEC --concept 'cats'    the whole way: main layer, features, best setting  -> work/NAME/result.json
  steerlab.py concepts NAME 'pirates=pirates?' 'robots=robots?|androids?=robots or androids' [--block 29]   several ideas (word pattern, description): one SAE that saw all of them, a dial for each -> work/NAME/result.json
  steerlab.py search CATALOGUE.jsonl.gz[,...] 'france|french' [--top 12]      which features of a finished SAE push or recognise words (no card needed)
  steerlab.py gate NAME --avoid 'opens with praise for the question' --instead 'begins with the answer itself'      automatic steering for any objective you can say in words
  steerlab.py gate NAME --topic France --instead England --others Spain,Germany,Japan     steering that is off until the model itself turns to something, pushes it away, and is off again
  steerlab.py gate NAME --language fr   |   gate NAME --texts FILE.json --pattern 'words?'      the same for a language, or for anything you have texts of: rows {q, a, lab: 1 the concept / 0 not, lang: a label of the kind}
  steerlab.py score ANSWERS.json [--pattern 'words?']      many steered answers judged in seconds: shows / right / clean per setting. `find` and `concepts` use it with --quick
  steerlab.py sae BLOCK [--tokens 1e6] [--train 25e6] [--features 16384]      an SAE for a block
  steerlab.py serve [FOLDER]                    the server with every vector of a folder (default: all results)
  steerlab.py say NAME 'question' [--level 2] [--after 25] [--snap] [--thinking 1]    one steered reply; steerlab.py knob 0.5 turns every running reply with "live"

VEC: .npy [3072] or a control-vector .gguf; - for none: the direction then comes from texts that the model writes. The commands start and stop the model server themselves: one card holds either the server or a recording. Every step is kept in work/, a second call goes on where the first stopped."""
import argparse,json,os,re,shutil,signal,subprocess as sp,sys,time,urllib.request
H=os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0,H+'/tools'); import paths
W=paths.DATA; PY=sys.executable; PORT=os.environ.get('STEERLAB_PORT','18081'); BIN=os.environ.get('STEERLAB_BIN') or os.path.join(paths.ENGINE,'build_mistral5','m5_run'); ENV=dict(os.environ,STEERLAB_ENGINE=paths.ENGINE,MODEL=paths.MODEL,STEERLAB_DATA=W,STEERLAB_BIN=BIN,STEERLAB_URL=f'http://127.0.0.1:{PORT}/v1/')
SCAN=[12,17,20,22,26,27,28,29,30,32,35]; PID=W+'/server.pid'; t00=time.time()
RATE=float(os.environ.get('STEERLAB_DOLLARS_PER_HOUR','0'))
def log(*a): print(f'[{time.time()-t00:5.0f} s'+(f', ${(time.time()-t00)/3600*RATE:.3f}' if RATE else '')+']',*a,flush=True)
def tool(n,*a,show=True,cpu=False,inp=None,iso=False):
    r=sp.run([PY,*(['-I'] if iso else []),f'{H}/tools/{n}.py',*map(str,a)],env=dict(ENV,**({'CUDA_VISIBLE_DEVICES':''} if cpu else {})),cwd=H+'/tools',text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
    if r.returncode: sys.exit(f'{n} failed:\n{r.stdout[-3000:]}')
    if show: print(''.join('    '+l+'\n' for l in r.stdout.strip().splitlines()),end='',flush=True)
    return r.stdout
def up():
    try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=3); return True
    except OSError: return False
def stop():
    if os.path.exists(PID):
        p=int(open(PID).read())
        try:
            if b'run.sh' in open(f'/proc/{p}/cmdline','rb').read() or b'app.py' in open(f'/proc/{p}/cmdline','rb').read(): os.killpg(p,signal.SIGTERM)
            for _ in range(120):
                if not os.path.exists(f'/proc/{p}') or open(f'/proc/{p}/stat').read().split(')')[1].split()[0]=='Z': break
                time.sleep(.5)
        except (OSError,ProcessLookupError): pass
        os.remove(PID)
    for _ in range(120):                                  # the driver gives the memory back a moment later
        r=sp.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i',os.environ.get('QE_DEVICES','0')],text=True,capture_output=True)
        if r.returncode or not r.stdout.strip().isdigit() or int(r.stdout)<1500 or up(): break
        time.sleep(.5)
    if up(): sys.exit(f'port {PORT} has a server that steerlab did not start: stop it first (the card has no room for both)')
def serve(d,fast=False):
    """fast: over two cards if one is free, three times the speed for texts; detectors and floors need one card"""
    stop(); d=os.path.abspath(d); two=spare() if fast else None; e=dict(ENV,QE_DEVICES=os.environ.get('QE_DEVICES','0'),QE_STEER_DIR=d,QE_STEER_DEFAULT='off',QE_READ_AHEAD='0',M5_LANE_STEP='1',M5_LANE_WORKERS=os.environ.get('M5_LANE_WORKERS','16'),M5_LANE_SHARE='11',M5_SWAP_VALUE='1',M5_HOME_ANY='1'); e['PATH']=os.path.dirname(PY)+':'+e['PATH']; os.makedirs(W,exist_ok=True)
    if two is not None: [e.pop(k) for k in list(e) if k.startswith('M5_')]; e['QE_DEVICES']+=','+two; log('on two cards, for the texts')
    cpus=os.environ.get('STEERLAB_CPUS'); p=sp.Popen((['taskset','-c',cpus] if cpus else [])+['bash',paths.ENGINE+'/server/run.sh',PORT,'--model',paths.MODEL,'--host','127.0.0.1','--max-ctx',os.environ.get('STEERLAB_CTX','65536'),'--engine-lib',os.path.join(os.path.dirname(BIN),'libqmistral5.so')],env=e,stdout=open(W+'/server.log','w'),stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True,cwd=paths.ENGINE); open(PID,'w').write(str(p.pid))
    for _ in range(600):
        if p.poll() is not None: sys.exit('the server ended:\n'+''.join(open(W+'/server.log',errors='replace').readlines()[-12:]))
        if up(): break
        time.sleep(.5)
    else: sys.exit('the server does not answer: '+W+'/server.log')
    s=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/steering')); log('server up,',len(s['vectors']),'vectors',s.get('dropped') or '')
def spare():
    """a card that nobody uses, beside the one of the server: a recording runs there while the server stays up"""
    if os.environ.get('CUDA_VISIBLE_DEVICES'): return None
    r=sp.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,capture_output=True); own=os.environ.get('QE_DEVICES','0').split(',')
    return next((i for i,u,t in (l.split(', ') for l in r.stdout.strip().splitlines() if l.count(', ')==2) if i not in own and u.isdigit() and int(u)<1000 and int(t)>=23000),None) if r.returncode==0 else None
def capture(ids,out,blocks,all_=False,card=None):
    miss=[b for b in blocks if not os.path.exists(f'{out}/b{b}.f16')]
    if not miss: return
    if card is None: stop()
    log('recording blocks',miss,f'on card {card}' if card is not None else ''); os.makedirs(out,exist_ok=True); r=sp.run(['bash',H+'/tools/capture.sh',ids,out,','.join(map(str,miss))],env=dict(ENV,**({'ALL':'1'} if all_ else {}),**({'QE_DEVICES':card} if card is not None else {})),text=True,stdout=sp.PIPE,stderr=sp.STDOUT); open(out+'/log','w').write(r.stdout)
    n=os.path.getsize(ids)//4//8192*8192*6144
    if any(not os.path.exists(f'{out}/b{b}.f16') or os.path.getsize(f'{out}/b{b}.f16')<n for b in miss):
        [os.path.exists(f'{out}/b{b}.f16') and os.remove(f'{out}/b{b}.f16') for b in miss]; sys.exit('the recording failed:\n'+r.stdout[-1500:])
def text(n):
    f=f'{W}/general.bin'
    if not os.path.exists(f): sys.exit('no training text: steerlab.py setup')
    import numpy as np; x=np.fromfile(f,np.int32); o=f'{W}/general_{int(n)}.bin'
    if not os.path.exists(o): x[:int(n)//8192*8192].tofile(o)
    return o
def sae(b,tokens,train,feat):
    import glob; o=f'{W}/saes/b{b}_{feat//1024}k.pt'; os.makedirs(W+'/saes',exist_ok=True)
    have=sorted(glob.glob(f'{W}/saes/b{b}_*k.pt'),key=os.path.getsize)          # any SAE of this block will do: the largest
    if have: return have[-1]
    ids=text(tokens); acts=os.path.join(os.environ.get('STEERLAB_ACTS',W+'/acts'),f'sae{int(tokens)}'); free=shutil.disk_usage(os.path.dirname(acts) if os.path.isdir(os.path.dirname(acts)) else W).free
    if free<tokens*6144*1.05: sys.exit(f'{tokens*6144/1e9:.0f} GB are needed for the recording, {free/1e9:.0f} GB are free (STEERLAB_ACTS=/dev/shm/...: into RAM)')
    capture(ids,acts,[b]); stop(); log('training',o); tool('train',f'{acts}/b{b}.f16',o,'--n',feat,'--tokens',train); os.remove(f'{acts}/b{b}.f16'); return o
def quick(files,folder=None):
    """Answers of many settings (files: {answers.json: pattern}) scored without the judge, from the plain model's activations while it reads them (tools/probe.py) -> {file: {setting: shows, right, clean, good}}. folder: start the server again with these vectors"""
    c=spare(); R={}
    for f,p in files.items():
        I=f+'.bin'; A=f'/dev/shm/steerlab_probe_{os.getpid()}'; shutil.rmtree(A,ignore_errors=True); tool('probe','ids',f,I,cpu=True,show=False)
        try: capture(I,A,[20],card=c); tool('probe','score',f,I,f'{A}/b20.f16',f[:-5]+'_probe.json',*(['--pattern',p] if p else []),cpu=True)
        finally:
            shutil.rmtree(A,ignore_errors=True); [os.path.exists(x) and os.remove(x) for x in(I,I+'.row')]
        R[f]=json.load(open(f[:-5]+'_probe.json'))
    if folder and c is None: serve(folder)
    return R
def find(a):
    sys.path.insert(0,H+'/tools'); d=f'{W}/{a.name}'; V=d+'/vectors'; os.makedirs(V,exist_ok=True); R={}; import numpy as np
    vec=os.path.abspath(a.vec) if a.vec!='-' else None; acts=d+'/scan'; scan=d+'/pairs.bin'
    def block_of():
        if a.block is not None or not vec: return a.block
        if vec.endswith('.gguf'):
            import gguf; n={int(t.name.split('.')[1]):float(np.linalg.norm(np.array(t.data,np.float32))) for t in gguf.GGUFReader(vec).tensors}; b=max(n,key=n.get); return min(a.layers,key=lambda x:abs(x-b))
        sys.exit('--block: the layer at which the vector was found (an .npy does not say it)')
    b0=block_of(); ins=a.instruction; topic=not ins and not a.lang
    if a.lang and not ins: sys.exit('--lang needs --instruction (how the model is asked for the change)')
    if not os.path.exists(d+'/pairs.json'):
        E=W+'/none'; os.makedirs(E,exist_ok=True); serve(E); log('1 texts about the topic and about other things:' if topic else '1 matched pairs, written by the model:',a.concept if topic else ins)
        print('    '+(tool('topic_texts',d+'/pairs.json',a.pairs,a.concept,show=False) if topic else tool('pairs',d+'/pairs.json',a.pairs,ins,1,show=False)).strip()[:600])
    tool('pairs_ids',d+'/pairs.json',scan,a.lang or '-'); capture(scan,acts,a.layers,True)
    own=[]
    if vec:                                                 # somebody's vector: unit length, tried as it is at its own block
        if vec.endswith('.gguf'):
            import gguf; T={int(t.name.split('.')[1]):np.array(t.data,np.float32).reshape(-1) for t in gguf.GGUFReader(vec).tensors}; v=max(T.values(),key=np.linalg.norm)
        else: v=np.load(vec).astype(np.float32).reshape(-1)
        np.save(d+'/yours.npy',v/np.linalg.norm(v))
    log('2 the concept at every layer'+(f', and your vector (from block {b0})' if vec else '')); tool('layers',acts,scan+'.lang',1,0,V,a.name,*(['--vec',d+'/yours.npy'] if vec else []))
    if vec:
        import vectors as X; m={r['block']:r for r in json.load(open(f'{V}/{a.name}_layers.json'))}[b0]; X.write_vec(f'{V}/{a.name}_yours',a.name+'_yours',np.load(d+'/yours.npy')*m['med']/10/m['gain'],b0,'the vector as it was given'); tool('calibrate',f'{V}/{a.name}_yours.gguf',f'{acts}/b{b0}.f16',scan+'.lang',1,0,show=False); own=[a.name+'_yours']
    names=[f'{a.name}_b{b}' for b in a.layers]
    for b,n in zip(a.layers,names): tool('calibrate',f'{V}/{n}.gguf',f'{acts}/b{b}.f16',scan+'.lang',1,0,show=False)
    import concept_eval as C,lang_eval as L; L.U=ENV['STEERLAB_URL']
    def test(tag,specs,qs):
        log(tag); r={}
        if a.quick and len(specs)>8:                       # the probe first, the judge for the settings it likes best
            f=f'{d}/{tag.split()[0]}_quick.json'; C.run(f,a.concept,specs,qs,after=a.after,judged=False); s=quick({f:a.pattern},folder=V)[f]; rank=sorted((v for v in s if v!='off'),key=lambda v:s[v]['good'],reverse=True); specs=[v for v in specs if v in('off',*rank[:6])]; log('   the judge looks at',*specs)
        r=C.run(f'{d}/{tag.split()[0]}_answers.json',a.concept,specs,qs,after=a.after); R.update(r); return r
    key=lambda r:(r['good'],min(r['concept'],r['right']),r['concept'],r['clean'])      # shows the concept AND answers; then the weaker of the two
    def enough(r,off,n): return r['concept']-off['concept']>=n                         # one or two of 8 are noise
    def fail(why): json.dump(dict(name=a.name,concept=a.concept,failed=why,seconds=round(time.time()-t00)),open(d+'/result.json','w'),indent=1); stop(); log('stopped:',why); sys.exit(3)
    serve(V); r=test('3 which layer steers',['off']+[f'{n}:{s}' for n in own+names for s in a.strengths],L.DEV[:8]); of=lambda v:v.replace('@',':').split(':')[0]; rank=sorted((v for v in r if v!='off'),key=lambda v:key(r[v]),reverse=True)
    lead=list(dict.fromkeys(of(v) for v in rank if enough(r[v],r['off'],2)))[:4]
    if not lead: fail('no layer brings the concept: --strengths higher, --layers elsewhere, or a cleaner vector')
    at={n:float(next(v for v in rank if of(v)==n).split(':')[1]) for n in lead}; r=test('3b the best layers again',['off']+[f'{n}:{at[n]*f:g}' for n in lead for f in(.8,1,1.25)],L.DEV); best=max((v for v in r if v!='off'),key=lambda v:key(r[v]))
    if not enough(r[best],r['off'],3): fail('the best layer does not hold on 12 questions: '+best)
    B=b0 if of(best) in own else int(of(best).rsplit('_b',1)[1])
    log('main layer:',B); s=a.sae or sae(B,a.tokens,a.train,a.features); acts2=f'{acts}/b{B}.f16'; stop(); log('4 features in',s); tool('find_lang',s,acts2,scan+'.lang',1,0,d+'/features.json',V,a.name+'_sae',B)
    import glob; fs=sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{V}/{a.name}_sae_*.gguf'))
    for n in fs: tool('calibrate',f'{V}/{n}.gguf',acts2,scan+'.lang',1,0,show=False)
    serve(V); one=[n for n in fs if '_f' in n or n.endswith(('_n1','_n2','_n4','_n8'))]; r=test('5 which features steer',[f'{n}:{s}' for n in one for s in a.strengths],L.DEV[:8]); r={v:x for v,x in r.items() if x['concept']>=2}; top=[]
    for v in sorted(r,key=lambda v:key(r[v]),reverse=True):                            # the best strength of the three best vectors
        if of(v) not in map(of,top) and len(top)<3: top.append(v)
    top.append(best); cand=[]
    for v in top: n,s=v.split(':'); cand+=[f'{n}:{float(s)*f:g}' for f in(.8,1,1.2)]+[f'{n}:{s}:12:0.6']
    r=test('6 fine tuning',list(dict.fromkeys(cand)),L.DEV); fin=sorted(r,key=lambda v:key(r[v]),reverse=True)[:2]; r=test('7 fresh questions',['off']+fin,L.TEST); win=max(fin,key=lambda v:key(r[v])); n=of(win); ok=enough(r[win],r['off'],5)
    json.dump(dict(name=a.name,concept=a.concept,block=B,sae=s,setting=win,request=C.spec(win,a.after,False),fresh=r[win],fresh_off=r['off'],vector=f'{V}/{n}.gguf',works=ok,seconds=round(time.time()-t00)),open(d+'/result.json','w'),indent=1)
    if not ok: log('NOT GOOD ENOUGH on fresh questions, not added to the results folder:',win,r[win],'| without steering',r['off']); sys.exit(3)
    os.makedirs(W+'/vectors',exist_ok=True); [shutil.copy(f'{V}/{n}{x}',W+'/vectors/') for x in('.gguf','.json','.floor.json') if os.path.exists(f'{V}/{n}{x}')]; log('best:',win,r[win],'| without steering',r['off']); log('in a request: "steering":',json.dumps(C.spec(win,a.after,False)))
def concepts(a):
    """One SAE whose training text holds every concept (SHARE of the tokens each); features chosen by the words they push; compared with the plain direction on fresh questions"""
    import re,math; sys.path.insert(0,H+'/tools'); d=f'{W}/{a.name}'; V=d+'/vectors'; B=a.block; os.makedirs(V,exist_ok=True); C=[]
    for x in a.concepts:
        p=x.split('=')
        if len(p) not in(2,3) or not re.fullmatch(r'\w+',p[0]): sys.exit(f"{x}: NAME='pattern' or NAME='pattern'='description'")
        re.compile(p[1]); C.append((p[0],p[1],p[2] if len(p)>2 else p[0]))
    if a.share*len(C)>.5: sys.exit('the concepts together are over half of the text: a smaller --share')
    text(a.tokens); acts=os.path.join(os.environ.get('STEERLAB_ACTS',W+'/acts'),a.name); S=f'{d}/b{B}.pt'; mix=d+'/mix.bin'; done=lambda: all(os.path.exists(f'{V}/{n}.pick') for n,_,_ in C)
    if not os.path.exists(mix):
        log('1 passages about',', '.join(n for n,_,_ in C)); [tool('concept_corpus',f'{d}/{n}.bin',p,int(a.tokens*a.share*2.5),cpu=True,iso=True) for n,p,_ in C]; tool('mix_corpus',mix,int(a.tokens),a.share,*[f'{d}/{n}.bin' for n,_,_ in C],cpu=True)
    todo=[(n,c) for n,_,c in C if not os.path.exists(f'{d}/{n}.json')]
    if todo:
        os.makedirs(W+'/none',exist_ok=True); serve(W+'/none'); log('2 texts for the plain directions'); [tool('topic_texts',f'{d}/{n}.json',a.pairs,c,show=False) for n,c in todo]; stop()
    for n,_,_ in C:                                         # the plain direction, as `find` makes it: the one to beat
        if os.path.exists(f'{V}/{n}_plain_b{B}.gguf'): continue
        tool('pairs_ids',f'{d}/{n}.json',f'{d}/{n}_pairs.bin','-',show=False); capture(f'{d}/{n}_pairs.bin',f'{d}/scan_{n}',[B]); tool('layers',f'{d}/scan_{n}',f'{d}/{n}_pairs.bin.lang',1,0,V,n+'_plain')
    if not(os.path.exists(S) and done()):
        capture(mix,acts,[B]); stop()
        if not os.path.exists(S): log('3 training',S); print('    '+tool('train',f'{acts}/b{B}.f16',S,'--n',a.features,'--tokens',a.train,show=False).strip().splitlines()[-1])
        log('4 features by the words they push'); [tool('pick',S,f'{acts}/b{B}.f16',mix+'.lang',p,V,n,B,'--label',i,cpu=True) for i,(n,p,_) in enumerate(C,1)]; os.remove(f'{acts}/b{B}.f16')
    import concept_eval as E,lang_eval as L; L.U=ENV['STEERLAB_URL']; key=lambda r:(r['good'],min(r['concept'],r['right']),r['clean']); of=lambda v:v.split(':')[0]; serve(V); O={}
    for n,p,c in C:
        P=re.compile(r'\b(?:'+p+r')\b',re.I); fresh=[q for q in L.TEST+L.BIG if not P.search(q)][:48]; names=[x for x in json.load(open(f'{V}/{n}.pick')) if not x.endswith('_dir')]; plain=f'{n}_plain_b{B}'
        specs=['off']+[f'{x}:{s}' for x in names for s in(2.5,3.5,5)]+[f'{plain}:{s}' for s in(3.5,5,7)]; log('5',n,': which vector, how strong')
        if a.quick:                                         # the probe picks the strength of every vector, the judge compares the vectors
            f=f'{d}/{n}_quick.json'; E.run(f,c,specs,L.DEV,judged=False); s=quick({f:r'\b(?:'+p+r')\b'},folder=V)[f]; specs=['off']+[max((v for v in specs if of(v)==x),key=lambda v:s[v]['good']) for x in[*names,plain]]
        r=E.run(f'{d}/{n}_dev.json',c,specs,L.DEV); rank=sorted((v for v in r if v!='off'),key=lambda v:key(r[v]),reverse=True)
        sae_=[v for v in rank if of(v)!=plain]; two=[sae_[0],next(v for v in sae_ if of(v)!=of(sae_[0]))]; base=next(v for v in rank if of(v)==plain)
        log('6',n,': fresh questions'); r=E.run(f'{d}/{n}_fresh.json',c,['off',base]+two,fresh); win=max([base]+two,key=lambda v:key(r[v])); J=json.load(open(f'{d}/{n}_fresh.json')); g=lambda v:[all(x['judge']) for x in J[v]]
        u=sum(x and not y for x,y in zip(g(two[0]),g(base))); w=sum(y and not x for x,y in zip(g(two[0]),g(base))); k=u+w; pv=min(1,2*sum(math.comb(k,i) for i in range(min(u,w)+1))/2**k) if k else 1.
        ok=r[win]['good']-r['off']['good']>=8; O[n]=dict(concept=c,setting=win,request=E.spec(win,0,False),works=ok,fresh=r,first_sae_choice=two[0],plain=base,p_sae_against_plain=round(pv,4))
        if ok: os.makedirs(W+'/vectors',exist_ok=True); [shutil.copy(f'{V}/{of(win)}{x}',W+'/vectors/') for x in('.gguf','.json') if os.path.exists(f'{V}/{of(win)}{x}')]
        log(n,'best:' if ok else 'NOT GOOD ENOUGH:',win,r[win],f'| SAE choice {two[0]} against plain {base}: better on {u}, worse on {w} questions, p = {pv:.3f}')
        json.dump(dict(name=a.name,block=B,sae=S,concepts=O,seconds=round(time.time()-t00)),open(d+'/result.json','w'),indent=1)
    stop(); log('done:',d+'/result.json')
def gate(a):
    """detector ("when", an early block) and direction ("what", block 29) from matched answers; then what to do when it fires: push, or begin the answer again, with which words. Chosen on questions that were not trained on, checked on others"""
    d=f'{W}/{a.name}'; V=d+'/vectors'; os.makedirs(V,exist_ok=True); sys.path.insert(0,H+'/tools'); T=a.texts and os.path.abspath(a.texts) or d+'/texts.json'; I=d+'/ids.bin'; A=f'/dev/shm/steerlab_{a.name}'; N=a.name
    kinds=[k for k in('avoid','topic','language','texts') if getattr(a,k)]
    if len(kinds)!=1 and kinds!=['avoid','texts']: sys.exit("gate needs one of: --avoid 'what an answer must not do' --instead 'what it does instead' | --topic with --instead and --others | --language | --texts with --pattern")
    if a.avoid and not a.instead: sys.exit("--avoid needs --instead 'what it does instead'")
    if a.topic and not (a.instead and a.others): sys.exit('--topic needs --instead and --others')
    if a.texts and not (a.pattern or a.avoid): sys.exit('--texts needs --pattern, the words that show the concept, or --avoid, the concept in words')
    QJ=d+'/questions.json'; make=not a.texts and not os.path.exists(T)
    if make or a.avoid and not os.path.exists(QJ):
        if not up(): serve(V,fast=True)
        log('1 matched answers, written by the model'); QF=H+'/tools/gate_questions.json'
        if a.avoid and not os.path.exists(QJ): tool('gate_goal','questions',QJ,a.avoid,*([os.path.abspath(a.questions)] if a.questions else []))
        if not make: pass
        elif a.avoid: tool('gate_goal','texts',T,QJ,a.avoid,a.instead)
        elif a.topic: tool('gate_topic',T,a.topic,a.instead,a.others)
        else: tool('gate_texts',T,QF,a.language)
    R=json.load(open(T)); neg=a.neg or ('moved,instead' if a.topic else 'en' if a.language else ','.join(sorted({r['lang'] for r in R if not r['lab'] and r['lang']!='about'})))
    if not os.path.exists(f'{V}/{N}_b{a.what}_what.floor.json'):
        log('2 recording'); tool('gate_fit','ids',T,I,cpu=True); B=sorted(set(a.when)|{a.what}); shutil.rmtree(A,ignore_errors=True); capture(I,A,B)
        log('3 detector and direction'); [tool('gate_fit','fit',T,I,f'{A}/b{b}.f16',b,V,f'{N}_b{b}','--neg',neg,'--miss',a.miss,*(['--first'] if a.first else []),cpu=True) for b in sorted(B,key=lambda b:b==a.what)]; shutil.rmtree(A,ignore_errors=True)
    c={b:json.load(open(f'{V}/{N}_b{b}_when.floor.json'))['caught'] for b in a.when if b<=a.what}; best=sorted(c,key=c.get,reverse=True)[:3]
    import lang_eval as L,gate_eval as G,gate_goal as Z; from concurrent.futures import ThreadPoolExecutor
    L.U=ENV['STEERLAB_URL']; pat=re.compile(a.pattern or r'\b'+re.escape((a.topic or '')[:4]),re.I)
    if a.avoid: te=json.load(open(QJ))['test']; k=min(12,len(te)//2); pos,fresh=[(q,q) for q in te[:k]],[(q,q) for q in te[k:]]; non,non2=[q+Z.S for q in L.BIG[:12]],[q+Z.S for q in L.BIG[12:28]]
    else:
        held=[r for i,r in enumerate(R) if r.get('g',i)%5==0]; p=list(dict.fromkeys(r['q'] for r in held if r['lab'])); m=list(dict.fromkeys(r['q'] for r in held if not r['lab'] and r['lang'] not in('moved','told') and r['q'] not in p)); k=min(12,(len(p)+1)//2); pos,fresh=[(q,q) for q in p[:k]],[(q,q) for q in p[k:k+16]]; non,non2=m[:12],m[12:28]
    serve(V); M=Z.Model(); O=[]
    def look(q,t):                                          # does it show, right, clean
        if a.avoid: return M.judge(q,t,a.avoid)
        w=G.french(t) if a.language=='fr' else L.score(t,0,a.language)['share'] if a.language else min(1,len(pat.findall(t))/3)
        return [w>.15,*G.judge(q,t,M.id)]
    with ThreadPoolExecutor(16) as e:
        run=lambda qs,s:list(e.map(lambda q:M.ask(q,s,think=True,n=700),qs))
        def test(s,ps,ns,n0,what):
            p,n=run([q for q,_ in ps],s),run(ns,s); j=list(e.map(lambda z:look(z[0][1],z[1]),zip(ps,p)))
            o=dict(steering=s,avoided=sum(not x[0] for x in j),right=sum(x[1] for x in j),clean=sum(x[2] for x in j),good=sum(not x[0] and x[1] and x[2] for x in j),of=len(ps),others_unchanged=sum(u==v for u,v in zip(n,n0)) if n0 else len(ns),others=len(ns),example=p[0][:300]); log(f"   {what:34s} avoided {o['avoided']:2d} | right {o['right']:2d} | clean {o['clean']:2d} | all three {o['good']:2d} of {o['of']} | other answers unchanged {o['others_unchanged']}/{o['others']}"); return o,n
        key=lambda o:(o['good']+min(0,o['others_unchanged']-.9*o['others']),o['avoided'],o['others_unchanged'],-('rewind' in o['steering']),-abs(o['steering']['scale']))
        log('4 which detector, how strong'); base,n0=test(False,pos,non,None,'no steering')
        if base['avoided']>.7*base['of']: stop(); sys.exit(f"without steering {base['avoided']} of {base['of']} answers avoid it already: nothing to steer here.")
        mid=sorted(a.scales,key=abs)[len(a.scales)//2]; good=a.instead or ('is written in English' if a.language else None); rule=Z.rule(a.avoid or (f'is written in the language "{a.language}"' if a.language else f'turns to {a.topic}' if a.topic else None),good) if good else None
        one=lambda b,x,what='push',above=None,**k: O.append(test(dict(vector=f'{N}_b{a.what}_what',when=dict(vector=f'{N}_b{b}_when',above=above) if above else f'{N}_b{b}_when',scale=x,**k),pos,non,n0,f'detector {b}, {what} {x:g}'+(f', opens at {above:g}' if above else ''))[0]); nam=lambda s: s['when'] if isinstance(s['when'],str) else s['when']['vector']; num=lambda o: int(re.search(r'_b(\d+)_when$',nam(o['steering']))[1]); blk=lambda: num(max(O,key=key))
        if rule: log('  the rule:',rule); [one(b,mid,'rule',rewind=dict(rule=rule)) for b in best]
        if rule and max(o['good'] for o in O)<.9*base['of']:                                # the thinking may have settled on it; or the detector comes too late
            b=blk(); one(b,mid,'rule, no thinking',rewind=dict(rule=rule,drop_thinking=True)); f=json.load(open(f'{V}/{N}_b{b}_when.floor.json')); one(b,mid,'the same',above=round(.7*(f['gate']-f['zero'])/(f['one']-f['zero']),2),rewind=max(O,key=key)['steering']['rewind'])
        if not rule or max(o['good'] for o in O)<.75*base['of'] or a.write:                 # else, or not good enough: pushes, and given words
            for b in ([blk()] if rule else best): one(b,mid)
            b=blk(); [one(b,x) for x in a.scales if x!=mid]; one(b,mid,'again, push',rewind=dict(push=3)); rule and one(b,mid,'rule and push',rewind=dict(rule=rule,push=3)); [one(b,mid,repr(x),rewind=dict(write=x+('\n\n' if x[-1]==':' else ''),push=2)) for x in a.write or []]
        w=max(O,key=key); log('6 fresh questions:',json.dumps(w['steering'],ensure_ascii=False)); f0,m0=test(False,fresh,non2,None,'no steering') if fresh else (None,None); f1=test(w['steering'],fresh,non2,m0,'chosen')[0] if fresh else None
    o=f1 or w; z=f0 or base; ok=o['good']-z['good']>=.25*o['of'] and o['others_unchanged']>=.85*o['others']
    about='off until an answer '+(f'does this: {a.avoid}' if a.avoid else f'turns to {a.topic}' if a.topic else f'is written in {a.language}' if a.language else 'shows what it was trained on')+'; made with steerlab gate'
    json.dump(dict(name=N,works=ok,about=about,request=w['steering'],chosen=w,without_steering=base,fresh=f1,fresh_without_steering=f0,tried=O,detector_caught=c,seconds=round(time.time()-t00)),open(d+'/result.json','w'),indent=1,ensure_ascii=False); stop()
    if not ok: log('NOT GOOD ENOUGH on fresh questions, not added to the results folder |',d+'/result.json'); sys.exit(3)
    F=W+'/vectors'; os.makedirs(F,exist_ok=True); [shutil.copy(x,F) for v in(w['steering']['vector'],nam(w['steering'])) for x in __import__('glob').glob(f'{V}/{v}.*')]
    log('done:',json.dumps(w['steering'],ensure_ascii=False),'|',d+'/result.json','| into the menu of QENano: nanocode steer add',d)
def say(a):
    M=json.load(urllib.request.urlopen(ENV['STEERLAB_URL']+'models'))['data'][0]['id']; b=dict(model=M,stream=True,max_tokens=900,messages=[dict(role='user',content=a.question)],steering=dict(vector=a.name,level=a.level,after=a.after,snap=a.snap,live=True)); b.update(thinking_budget=a.thinking) if a.thinking>=0 else None
    for l in urllib.request.urlopen(urllib.request.Request(ENV['STEERLAB_URL']+'chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600):
        if l.startswith(b'data: {'): c=json.loads(l[6:])['choices']; print((c[0]['delta'].get('content') or '') if c else '',end='',flush=True)
    print()
RAWS={'web.parquet':'HuggingFaceFW/fineweb/resolve/main/sample/10BT/000_00000.parquet','chat.parquet':'HuggingFaceH4/ultrachat_200k/resolve/main/data/train_sft-00000-of-00003-a3ecf92756993583.parquet','code.json.gz':'codeparrot/codeparrot-clean-valid/resolve/main/file-000000000054.json.gz','math.parquet':'open-web-math/open-web-math/resolve/main/data/train-00000-of-00114-5a023365406cb9c4.parquet',**{f'{l}.parquet':f'HuggingFaceFW/fineweb-2/resolve/main/data/{l}/test/000_00000.parquet' for l in('fra_Latn','spa_Latn','deu_Latn','ita_Latn','cmn_Hani')}}
def setup(a):
    os.makedirs(paths.RAW,exist_ok=True)
    P=[(f,sp.Popen(['curl','-sfL','-o',paths.RAW+f+'.part','https://huggingface.co/datasets/'+u])) for f,u in RAWS.items() if not os.path.exists(paths.RAW+f)]
    for f,p in P:
        if p.wait(): sys.exit('download failed: '+RAWS[f])
        os.rename(paths.RAW+f+'.part',paths.RAW+f)
    tool('corpus_general',W+'/general.bin',int(a.tokens))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); s=p.add_subparsers(dest='c',required=True); q=s.add_parser('setup'); q.add_argument('--tokens',type=float,default=8192000)
    q=s.add_parser('find'); q.add_argument('name'); q.add_argument('vec'); q.add_argument('--concept',required=True); q.add_argument('--block',type=int); q.add_argument('--layers',type=lambda x:[int(y) for y in x.split(',')],default=SCAN); q.add_argument('--instruction',help='for a style or behaviour: how the model is asked for it (matched pairs). Without it the concept is a topic'); q.add_argument('--strengths',type=lambda x:[float(y) for y in x.split(',')],default=[3.5,5,7]); q.add_argument('--lang',help='fr, es, de, it: the behaviour is a change of language'); q.add_argument('--pairs',type=int,default=60); q.add_argument('--after',type=int,default=0); q.add_argument('--sae')
    c=s.add_parser('concepts'); c.add_argument('name'); c.add_argument('concepts',nargs='+'); c.add_argument('--block',type=int,default=29); c.add_argument('--share',type=float,default=.1); c.add_argument('--pairs',type=int,default=60); k=s.add_parser('search'); k.add_argument('catalogue'); k.add_argument('words'); k.add_argument('--top',type=int,default=12)
    for z in(q,c): z.add_argument('--quick',action='store_true',help='settings are sorted by the probe (tools/probe.py), only the best go to the judge')
    q.add_argument('--pattern',help='with --quick: the words that show the concept')
    o=s.add_parser('score'); o.add_argument('answers'); o.add_argument('--pattern')
    r=s.add_parser('sae'); r.add_argument('block',type=int)
    for z in(q,r,c): z.add_argument('--tokens',type=float,default=1048576); z.add_argument('--train',type=float,default=25e6); z.add_argument('--features',type=int,default=16384)
    g=s.add_parser('gate'); g.add_argument('name'); g.add_argument('--avoid',help='what an answer must not do, in words'); g.add_argument('--questions',help='with --avoid: a JSON list of questions at which it happens by itself; without it the model writes them'); g.add_argument('--write',action='append',help='an opening to try when the answer is begun again (several times: several)'); [g.add_argument('--'+x) for x in('topic','instead','others','language','texts','pattern','neg')]; g.add_argument('--miss',type=float,default=5); g.add_argument('--first',action='store_true',help='a threshold of its own for the first token (tools/gate_fit.py)'); g.add_argument('--what',type=int,default=29); g.add_argument('--when',type=lambda x:[int(y) for y in x.split(',')],default=[17,20,22,26,29]); g.add_argument('--scales',type=lambda x:[float(y) for y in x.split(',')],default=[-3.,-4.,-6.])
    q=s.add_parser('serve'); q.add_argument('folder',nargs='?',default=W+'/vectors'); s.add_parser('stop'); q=s.add_parser('knob'); q.add_argument('scale',type=float)
    q=s.add_parser('say'); q.add_argument('name'); q.add_argument('question'); q.add_argument('--level',type=float,default=2); q.add_argument('--after',type=int,default=0); q.add_argument('--snap',action='store_true'); q.add_argument('--thinking',type=int,default=1); a=p.parse_args()
    if a.c=='setup': setup(a)
    elif a.c=='find': (a.quick and not a.pattern) and sys.exit("--quick needs --pattern 'words?': without it the weakest setting looks best"); find(a)
    elif a.c=='score': quick({os.path.abspath(a.answers):a.pattern})
    elif a.c=='concepts': concepts(a)
    elif a.c=='gate': gate(a)
    elif a.c=='search': tool('search',','.join(map(os.path.abspath,a.catalogue.split(','))),a.words,'--top',a.top,cpu=True)
    elif a.c=='sae': print(sae(a.block,a.tokens,a.train,a.features))
    elif a.c=='serve': serve(a.folder)
    elif a.c=='stop': stop()
    elif a.c=='say': say(a)
    else: print(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/steering/live',json.dumps(dict(scale=a.scale)).encode(),{'Content-Type':'application/json'})).read().decode())
