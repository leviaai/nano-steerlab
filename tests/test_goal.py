"""the texts and labels of `gate --avoid`, without a card: python tests/test_goal.py"""
import os,sys,json,subprocess,tempfile,collections,numpy as np
H=os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0,H+'/../steerlab/tools'); import gate_goal as Z
assert Z.first('Great question! The sky is blue.')==16 and Z.first('no end')==6 and Z.first('One.\nTwo.')==5 and Z.first('He said "Yes." Then.')==15
assert Z.yes('well: YES no NO',2)==[True,False] and Z.yes('YES',2) is None and Z.yes(None,1) is None
Q=['a?','b?','c?']; p=['Plain a. More.','Plain b. More.',None]; b=[('a? do it','Great! Then a.'),None,('c? do it','Great! Then c.')]; o=[('a? other','So a.'),None,('c? other','So c.')]
R=Z.rows(Q,p,b,o,[('about it?','It is.')],'opening'); C=collections.Counter((r['lab'],r['lang']) for r in R)
assert C=={(1,''):2,(0,'plain'):1,(0,'told'):1,(0,'instead'):2,(0,'about'):1},C      # a question without both answers gives no crossed rows
assert Z.lines('1. What is it?\n- **Why so?**\nHere they are:\n')==['What is it?','Why so?'] and 'does a' in Z.rule('does a','does b') and Z.rule(None,'does b').count('.')==1
t='Buy a Kindle. It is easy! 1. Really good one\nEnd of it all.'; assert ''.join(t[a:b] for a,b in Z.sentences(t))==t and len(Z.sentences(t))==4,Z.sentences(t)
W=Z.rows(Q,p,b,o,[],'all',own=[None,'Own. It did.',None],where={'Own. It did.':[[5,12]]}); assert [(r['q'],r['spans']) for r in W if r.get('spans')]==[('b?'+Z.S,[[5,12]])] and W[-1]['g']==1
told=[r for r in R if r['q']=='a? do it']; assert sorted(r['lab'] for r in told)==[0,1]  # the instruction stands on both sides
assert len({r['g'] for r in R if r['q'].startswith('a?')})==1 and [r['part'] for r in R if r['lab']]==[7,7]
print('goal: ok')
if os.environ.get('MODEL') and os.path.exists(os.environ['MODEL']+'/tekken.json'):           # with the model's tokenizer: the labels
    with tempfile.TemporaryDirectory() as t:
        r0=dict(q='q?',a='First one here. Second one here. Third.',lab=1,lang='',g=7,part=39,spans=[[16,33]]); json.dump(R+[r0],open(t+'/r.json','w')); subprocess.run([sys.executable,H+'/../steerlab/tools/gate_fit.py','ids',t+'/r.json',t+'/i'],check=True,stdout=subprocess.DEVNULL,cwd=H+'/../steerlab/tools')
        g,S,D=(np.fromfile(t+'/i'+x,y) for x,y in(('.lang',np.int8),('.row',np.int32),('.part',np.int8))); assert len(g)==len(S)==len(D)
        for i,r in enumerate(R):
            k=S==i; n=int(D[k].sum()); m=int((g[k]==r['lab']).sum()); assert 0<n and (m==n if r['lab'] else m>=n),(r,n,m)
            assert (g[k&(D>0)]==r['lab']).all()
        k=np.flatnonzero((S==len(R))&(g==1)); a=np.flatnonzero((S==len(R))&(D>0)); assert 0<k[0]-a[0]<=k[-1]-a[0]<len(a)-1 and (g[a]!=0).all(),(k,a)   # only the middle sentence
    print('labels: ok')
