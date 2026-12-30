"""the quick judge without a card: python tests/test_probe.py"""
import os,sys,json,tempfile,numpy as np
H=os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0,H+'/../steerlab/tools'); import probe as P
O={'off':[dict(q='a',a='xx xx xx'),dict(q='b',a='')],'v:3':[dict(q='a',a='cats xx kitten'),dict(q='b',a='a cat')]}
with tempfile.TemporaryDirectory() as t:
    n=P.write_ids(O,t+'/i',lambda s:[len(w) for w in s.split()]); assert n==8192
    S=np.fromfile(t+'/i.row',np.int32); X=np.zeros((n,3072),np.float16)
    for i in range(4): X[np.flatnonzero(S==i)]=i+1
    k=np.flatnonzero(S==0)[-1]; X[k]=100; X.tofile(t+'/x')      # the last token's row belongs to what follows
    M,ok=P.means(O,t+'/i',t+'/x'); assert list(ok)==[True,False,True,True] and M[0,0]==1 and M[2,0]==3 and M[3,0]==4
    z=dict(mean=np.zeros(3072),div=np.ones(3072),right=np.eye(3072)[0],right_b=np.array([-2.]),clean=np.zeros(3072),clean_b=np.array([0.])); r,c=P.chances(M,ok,z); assert r[1]==c[1]==0 and r[0]<.5<r[2]<r[3] and c[0]==.5
    R=P.score(O,r,c,'cats?|kittens?'); assert R['off']['good']==0 and R['v:3']['shows']==.75 and R['v:3']['good']>0
z=np.load(P.PROBE); assert {k:z[k].shape[0] for k in('mean','div','right','clean')}==dict.fromkeys(('mean','div','right','clean'),3072)
print('probe: ok')
