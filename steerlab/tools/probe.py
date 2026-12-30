"""The quick judge: is an answer still right, is it clean? Read off the plain model's own activations, without asking it.
  probe.py ids ANSWERS.json OUT.bin                                       tokens for capture.sh (no card). ANSWERS: {setting: [{q, a}, ...]}, as concept_eval.py writes it
  probe.py score ANSWERS.json OUT.bin ACTS/b20.f16 SCORES.json [--pattern 'words?']      -> a line per setting; "good" = shows the pattern AND right AND clean (chances multiplied)
  probe.py fit ANSWERS.json OUT.bin ACTS/b20.f16 PROBE.npz                train it anew: every answer needs "judge": [shows, right, clean], as concept_eval.py writes it. Tested on settings that were left out
The activations are the mean over an answer at block 20, read back by the unsteered model: about 3,600 tokens a second, 30 answers a second, against one a second for the judge. PROBE: presets/probe_b20.npz.
It ranks settings of one concept; it is no measure of its own. Held out by concept, right against wrong: AUC 0.96, clean 0.89 to 0.94; whether an answer changed its language in the middle: 0.75 only. So the last few settings go to the judge."""
import sys,os,re,json,numpy as np
H=os.path.dirname(os.path.realpath(__file__)); PROBE=os.environ.get('STEERLAB_PROBE') or os.path.join(H,'..','..','presets','probe_b20.npz'); BLOCK=20
def flat(O): return [(v,i,r) for v in O for i,r in enumerate(O[v])]
def write_ids(O,out,enc):
    X=[];S=[]
    for n,(_,_,r) in enumerate(flat(O)):
        h=[1,36]+enc('{"reasoning_effort": "low"}')+[37,3]+enc(r['q'])+[4,34,35]; t=enc(r['a'] or '')[:2000]; X+=h+t; S+=[-1]*len(h)+[n]*len(t)
    m=-len(X)%8192; X+=[2]*m; S+=[-1]*m; np.array(X,np.int32).tofile(out); np.array(S,np.int32).tofile(out+'.row'); return len(X)
def means(O,ids,act):
    """(mean activation of every answer, has it one): over all tokens but the last, whose row says what follows the answer"""
    S=np.fromfile(ids+'.row',np.int32); X=np.memmap(act,np.float16,'r').reshape(-1,3072); n=len(flat(O)); M=np.zeros((n,3072),np.float32); ok=np.zeros(n,bool)
    if len(X)<len(S): sys.exit(f'{act}: {len(X)} rows for {len(S)} tokens')
    p=np.flatnonzero(S>=0); s=np.searchsorted(S[p],np.arange(n)); e=np.searchsorted(S[p],np.arange(n),side='right')
    for i,(a,b) in enumerate(zip(s,e)):
        if b>a: M[i]=np.asarray(X[p[a]:p[a]+max(1,b-a-1)],np.float32).mean(0); ok[i]=True
    return M,ok
def chances(M,ok,z=None):
    z=z or np.load(PROBE); N=(M-z['mean'])/z['div']; f=lambda k: np.where(ok,1/(1+np.exp(-np.clip(N@z[k]+z[k+'_b'],-30,30))),0.); return f('right'),f('clean')
def shows(a,pattern,full=2): return 1. if not pattern else min(1,len(re.findall(pattern,a or '',re.I))/full)
def score(O,right,clean,pattern=None):
    R={}
    for (v,_,r),x,y in zip(flat(O),right,clean): w=shows(r['a'],pattern); R.setdefault(v,[]).append((w,x,y,w*x*y))
    return {v:dict(zip(('shows','right','clean','good'),(round(float(k),3) for k in np.mean(r,0))),n=len(r)) for v,r in R.items()}
if __name__=='__main__':
    A=sys.argv; O=json.load(open(A[2]))
    if A[1]=='ids': from tok import ids as enc; print(write_ids(O,A[3],enc),'tokens,',len(flat(O)),'answers')
    elif A[1]=='score':
        pat=A[A.index('--pattern')+1] if '--pattern' in A else None; R=score(O,*chances(*means(O,A[3],A[4])),pat); json.dump(R,open(A[5],'w'),indent=1)
        for v,r in sorted(R.items(),key=lambda x:-x[1]['good']): print(f"{v:28s} good {r['good']:.2f} | "+(f"shows {r['shows']:.2f} | " if pat else '')+f"right {r['right']:.2f} | clean {r['clean']:.2f} | {r['n']} answers")
    elif A[1]=='fit':
        from sklearn.linear_model import LogisticRegression as LR; from sklearn.metrics import roc_auc_score as auc; from sklearn.model_selection import GroupKFold
        M,ok=means(O,A[3],A[4]); F=[x for x,k in zip(flat(O),ok) if k]; M=M[ok]; mu,sd=M.mean(0),M.std(0)*55; N=(M-mu)/sd; g=np.array([v for v,_,_ in F]); D=dict(mean=mu,div=sd); L=lambda: LR(C=1.,max_iter=400,class_weight='balanced')
        for k,j in(('right',1),('clean',2)):
            y=np.array([bool(r['judge'][j]) for _,_,r in F]); o=np.zeros(len(y))
            if min(y.sum(),(~y).sum())<10: sys.exit(f'{k}: {int(y.sum())} yes, {int((~y).sum())} no: at least 10 of each are needed')
            for a,b in GroupKFold(min(5,len(set(g)))).split(N,y,g): o[b]=L().fit(N[a],y[a]).decision_function(N[b])
            m=L().fit(N,y); D[k],D[k+'_b']=m.coef_[0].astype(np.float32),np.float32(m.intercept_[0]); print(f'{k}: {len(y)} answers, {y.mean():.0%} yes, AUC on settings left out {auc(y,o):.2f}')
        np.savez(A[5],**D)
