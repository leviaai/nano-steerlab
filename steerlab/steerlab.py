#!/usr/bin/env python3
"""steerlab: from a vector somebody found to a feature that steers in real time.

  steerlab.py setup                             training text (about 3.1 GB of downloads, once)
  steerlab.py find NAME VEC --concept 'cats'    the whole way: main layer, features, best setting  -> work/NAME/result.json
  steerlab.py sae BLOCK [--tokens 1e6] [--train 25e6] [--features 16384]      an SAE for a block
  steerlab.py serve [FOLDER]                    the server with every vector of a folder (default: all results)
  steerlab.py say NAME 'question' [--level 2] [--after 25] [--snap] [--thinking 1]    one steered reply; steerlab.py knob 0.5 turns every running reply with "live"

VEC: .npy [3072] or a control-vector .gguf; - for none: the direction then comes from texts that the model writes. The commands start and stop the model server themselves: one card holds either the server or a recording. Every step is kept in work/, a second call goes on where the first stopped."""
import argparse,json,os,shutil,signal,subprocess as sp,sys,time,urllib.request
H=os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0,H+'/tools'); import paths
W=paths.DATA; PY=sys.executable; PORT=os.environ.get('STEERLAB_PORT','18081'); BIN=os.environ.get('STEERLAB_BIN') or os.path.join(paths.ENGINE,'build_mistral5_1','m5_run'); ENV=dict(os.environ,STEERLAB_ENGINE=paths.ENGINE,MODEL=paths.MODEL,STEERLAB_DATA=W,STEERLAB_BIN=BIN,STEERLAB_URL=f'http://127.0.0.1:{PORT}/v1/')
SCAN=[12,17,20,22,26,27,28,29,30,32,35]; PID=W+'/server.pid'; t00=time.time()
RATE=float(os.environ.get('STEERLAB_DOLLARS_PER_HOUR','0'))
def log(*a): print(f'[{time.time()-t00:5.0f} s'+(f', ${(time.time()-t00)/3600*RATE:.3f}' if RATE else '')+']',*a,flush=True)
def tool(n,*a,show=True,cpu=False,inp=None):
    r=sp.run([PY,f'{H}/tools/{n}.py',*map(str,a)],env=dict(ENV,**({'CUDA_VISIBLE_DEVICES':''} if cpu else {})),cwd=H+'/tools',text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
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
def serve(d):
    stop(); d=os.path.abspath(d); e=dict(ENV,QE_DEVICES=os.environ.get('QE_DEVICES','0'),QE_STEER_DIR=d,QE_STEER_DEFAULT='off',QE_READ_AHEAD='0',M5_LANE_STEP='1',M5_LANE_WORKERS=os.environ.get('M5_LANE_WORKERS','16'),M5_LANE_SHARE='11',M5_SWAP_VALUE='1',M5_HOME_ANY='1'); e['PATH']=os.path.dirname(PY)+':'+e['PATH']; os.makedirs(W,exist_ok=True)
    cpus=os.environ.get('STEERLAB_CPUS'); p=sp.Popen((['taskset','-c',cpus] if cpus else [])+['bash',paths.ENGINE+'/server/run.sh',PORT,'--model',paths.MODEL,'--host','127.0.0.1','--max-ctx',os.environ.get('STEERLAB_CTX','65536'),'--engine-lib',os.path.join(os.path.dirname(BIN),'libqmistral5.so')],env=e,stdout=open(W+'/server.log','w'),stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True,cwd=paths.ENGINE); open(PID,'w').write(str(p.pid))
    for _ in range(600):
        if p.poll() is not None: sys.exit('the server ended:\n'+''.join(open(W+'/server.log',errors='replace').readlines()[-12:]))
        if up(): break
        time.sleep(.5)
    else: sys.exit('the server does not answer: '+W+'/server.log')
    s=json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/steering')); log('server up,',len(s['vectors']),'vectors',s.get('dropped') or '')
def capture(ids,out,blocks,all_=False):
    miss=[b for b in blocks if not os.path.exists(f'{out}/b{b}.f16')]
    if not miss: return
    stop(); log('recording blocks',miss); os.makedirs(out,exist_ok=True); r=sp.run(['bash',H+'/tools/capture.sh',ids,out,','.join(map(str,miss))],env=dict(ENV,**({'ALL':'1'} if all_ else {})),text=True,stdout=sp.PIPE,stderr=sp.STDOUT); open(out+'/log','w').write(r.stdout)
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
    def test(tag,specs,qs): log(tag); r=C.run(f'{d}/{tag.split()[0]}_answers.json',a.concept,specs,qs,after=a.after); R.update({k:v for k,v in r.items()}); return r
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
    r=s.add_parser('sae'); r.add_argument('block',type=int)
    for z in(q,r): z.add_argument('--tokens',type=float,default=1048576); z.add_argument('--train',type=float,default=25e6); z.add_argument('--features',type=int,default=16384)
    q=s.add_parser('serve'); q.add_argument('folder',nargs='?',default=W+'/vectors'); s.add_parser('stop'); q=s.add_parser('knob'); q.add_argument('scale',type=float)
    q=s.add_parser('say'); q.add_argument('name'); q.add_argument('question'); q.add_argument('--level',type=float,default=2); q.add_argument('--after',type=int,default=0); q.add_argument('--snap',action='store_true'); q.add_argument('--thinking',type=int,default=1); a=p.parse_args()
    if a.c=='setup': setup(a)
    elif a.c=='find': find(a)
    elif a.c=='sae': print(sae(a.block,a.tokens,a.train,a.features))
    elif a.c=='serve': serve(a.folder)
    elif a.c=='stop': stop()
    elif a.c=='say': say(a)
    else: print(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/steering/live',json.dumps(dict(scale=a.scale)).encode(),{'Content-Type':'application/json'})).read().decode())
