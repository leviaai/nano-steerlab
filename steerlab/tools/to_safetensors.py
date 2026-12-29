"""An SAE of train.py in an open form: to_safetensors.py SAE.pt BLOCK OUTDIR   -> OUTDIR/sae.safetensors, cfg.json"""
import sys,os,json,torch,vectors
from safetensors.torch import save_file
P,b,O=sys.argv[1],int(sys.argv[2]),sys.argv[3]; S=torch.load(P,weights_only=True); os.makedirs(O,exist_ok=True); rd,gain,_=vectors.scalars([b])[b]; m=[i for i,c in enumerate(vectors.PAT) if c in 'M*']; k=m[b]
save_file({'W_enc':S['E'].contiguous(),'W_dec':S['D'].contiguous(),'b_enc':S['be'],'b_dec':S['bd'],'mean':S['mu'],'threshold':torch.tensor(float(S['thr'])),'scale':torch.tensor(float(S['scale'])),'feature_frequency':S['freq'],'mix':torch.tensor(rd)},O+'/sae.safetensors')
a=S['args']; json.dump(dict(model='Mistral 5 Nano (95B-A7B)',architecture='BatchTopK',block=b,sublayer=k,sublayer_type='sparse MQA' if vectors.PAT[k]=='*' else 'GDP',feed_forward='MoE' if vectors.PAT[k+1:k+2]=='E' else 'MLP' if vectors.PAT[k+1:k+2]=='-' else 'none',depth=round(k/len(vectors.PAT),3),
  hook='the residual behind the whole block (mixer and its feed-forward), as the next mixer reads it: x = sum_i mix[i] * stream_i of the three residual streams, before the norm',d_in=3072,features=a['n'],k=a['k'],train_steps_tokens=a['tokens'],explained_variance=S['ev'],gain=gain,mix=[float(x) for x in rd]),open(O+'/cfg.json','w'),indent=1); print(O,json.load(open(O+'/cfg.json'))['sublayer'],S['ev'])
