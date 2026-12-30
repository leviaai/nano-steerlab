import os,sys,collections
os.environ['STEERLAB_ENGINE']='/workspace/myproject'; sys.path.insert(0,'../../steerlab/tools')
from tok import T
import lang_eval as L
D=collections.defaultdict(list)
for l in open('/dev/shm/jobs/out'):
    p=l.split(); t=T.decode([int(x) for x in p[1:] if int(x)>99]).strip(); D[p[0].split('_')[0]].append(t)
for k,v in D.items(): print(k,len(v),'continuations',collections.Counter(L.lid(t) for t in v if len(t)>20).most_common(3),'|',repr(v[0][:150]))
