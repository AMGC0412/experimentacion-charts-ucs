"""Fixed-budget deployment refit. Does not contribute external-test metrics."""
import os,time,random,json
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from collections import Counter
from common import ROOT,read,write,sha,digest
from dataset import Corpus,P
from networks import PlacementNet,SelectorNet
from hybrid import HybridPlacementNet
from train import placement_loss,selector_loss

def main():
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 while True:
  try:
   E=read(ROOT/'results/evaluation_summary.json')
   if E['completed_folds']==5:break
  except (FileNotFoundError,json.JSONDecodeError):pass
  time.sleep(5)
 frequencies=Counter(x['audio']['architecture'] for x in E['thresholds'].values());architecture=max(frequencies,key=lambda x:(frequencies[x],x=='beat_tcn'))
 corpus=Corpus();corpus.configure({'fold':-1,'train':list(corpus.songs),'validation':[],'test':[]});corpus.enable_gpu_cache('cuda')
 signature=digest({'script':sha(__file__),'protocol':sha(ROOT/'deployment_protocol.json'),'training_lock':sha(ROOT/'results/training_lock.json'),'manifest':sha(ROOT/'data/manifest.json')});models=ROOT/'models/deployment';models.mkdir(parents=True,exist_ok=True);runs=[];calibration={}
 for condition in ['audio','multimodal']:
  choices=[x[condition] for x in E['thresholds'].values()];modes=Counter(x['selected_decoder'] for x in choices)
  calibration[condition]={'threshold':float(np.median([x['selected'] for x in choices])),'hold_threshold':float(np.median([x['selected_hold_threshold'] for x in choices])),'decoder':max(modes,key=lambda x:(modes[x],x=='joint_map'))}
  for stage in ['placement','selector']:
   source=ROOT/'candidates/hybrid' if stage=='placement' and architecture=='hybrid_local_beat_tcn' else ROOT
   matching=[read(p) for p in (source/'results/training').glob(f'fold[0-4]_{condition}_{stage}_seed*.json')];assert len(matching)==15 and all(x['complete'] for x in matching)
   epochs=max(1,int(np.rint(np.median([x['best_epoch'] for x in matching]))))
   rates=[P['learning_rate'] if e==1 else float(np.median([x['history'][min(e-2,len(x['history'])-1)]['learning_rate'] for x in matching])) for e in range(1,epochs+1)]
   for seed in P['seeds']:
    tag=f'{condition}_{stage}_seed{seed}';cp=models/(tag+'.pt');log=ROOT/'results/refit'/(tag+'.json');resume=ROOT/'tmp/refit'/(tag+'.pt');resume.parent.mkdir(parents=True,exist_ok=True)
    if log.exists() and read(log).get('complete'):
     record=read(log);assert record['signature']==signature and sha(cp)==record['checkpoint_hash'];runs.append(record);continue
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed);rng=np.random.default_rng(seed)
    cls=HybridPlacementNet if architecture=='hybrid_local_beat_tcn' else PlacementNet;net=(cls(condition) if stage=='placement' else SelectorNet(condition)).cuda();opt=torch.optim.AdamW(net.parameters(),lr=P['learning_rate'],weight_decay=P['weight_decay']);scaler=torch.amp.GradScaler('cuda');history=[];start=time.perf_counter()
    if resume.exists():
     saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['signature']==signature;net.load_state_dict(saved['state']);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state(saved['cuda_rng'].cpu());history=saved['history'];start-=history[-1]['elapsed_s'];record=read(log)
    refs=corpus.train_refs if stage=='placement' else corpus.train_seq;bs=P['batch_size'] if stage=='placement' else P['selector_batch']
    for epoch in range(len(history)+1,epochs+1):
     net.train();ep=time.perf_counter();order=rng.permutation(len(refs));losses=[];covered=0;sampling=min(.3,.3*max(0,epoch-3)/15)
     for group in opt.param_groups:group['lr']=rates[epoch-1]
     for off in range(0,len(refs),bs):
      batch=[refs[i] for i in order[off:off+bs]];opt.zero_grad(set_to_none=True)
      if stage=='placement':
       x,y,m=corpus.placement_batch(batch,corpus.stats,'cuda')
       with torch.autocast('cuda',dtype=torch.float16):o=net(*x)[:,P['context_halo']:P['context_halo']+P['core_window']]
       loss=placement_loss(o,y,m)
      else:
       x,y=corpus.selector_batch(batch,corpus.stats,'cuda',rng)
       if sampling>0:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):first,_=net(*x)
        previous=x[4].clone();choice=torch.rand(previous[:,1:].shape,device='cuda')<sampling;previous[:,1:]=torch.where(choice,first['pattern'].argmax(-1)[:,:-1],previous[:,1:]);x[4]=previous
       with torch.autocast('cuda',dtype=torch.float16):o,_=net(*x)
       loss=selector_loss(o,y)
      assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.);scaler.step(opt);scaler.update();losses.append(float(loss.detach()));covered+=len(batch)
     history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'windows_seen':covered,'windows_available':len(refs),'learning_rate':rates[epoch-1],'epoch_seconds':time.perf_counter()-ep,'elapsed_s':time.perf_counter()-start})
     torch.save({'signature':signature,'state':net.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'history':history},resume)
     record={'run':tag,'condition':condition,'stage':stage,'seed':seed,'architecture':architecture if stage=='placement' else 'selector_gru','epochs':epochs,'history':history,'signature':signature,'complete':False,'training_songs':108,'independent_test':False,'checkpoint':str(cp.relative_to(ROOT))};write(log,record);print('REFIT',tag,epoch,'/',epochs,'loss',round(history[-1]['train_loss'],4),flush=True)
    torch.save({'schema':'ucs-v3-deployment','condition':condition,'stage':stage,'seed':seed,'architecture':architecture,'state':net.state_dict(),'stats':corpus.stats,'manifest_hash':sha(ROOT/'data/manifest.json'),'signature':signature,'epochs':epochs},cp);record.update(complete=True,checkpoint_hash=sha(cp));write(log,record);runs.append(record)
    del net,opt,scaler;torch.cuda.empty_cache()
 write(ROOT/'results/refit_runs.json',{'runs':runs,'architecture':architecture,'calibration':calibration,'signature':signature,'independent_test':False,'selection_uses':'Only inner-validation choices and training logs; no outer score selects deployment settings'})
if __name__=='__main__':main()
