"""Complete-coverage training with inner-validation stopping for two stages."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,time,random,math
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,read,write,sha,digest
from dataset import Corpus,P,ap
from networks import PlacementNet,SelectorNet,PATTERN_BITS
from timing import pick_peaks,time_f1

def code_hash():return digest({p.name:sha(p) for p in [ROOT/'src/train.py',ROOT/'src/dataset.py',ROOT/'src/networks.py',ROOT/'src/common.py',ROOT/'src/timing.py',ROOT/'protocol.json',ROOT/'data/manifest.json',ROOT/'data/splits.json']})
def placement_loss(logits,y,mask):
    raw=F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none');main=(raw*mask).sum()/mask.sum().clamp_min(1)
    pad=(-y.shape[1])%48;pr=F.pad(torch.sigmoid(logits.float())*mask,(0,pad)).reshape(len(y),-1,48).mean(-1);gt=F.pad(y*mask,(0,pad)).reshape(len(y),-1,48).mean(-1)
    return main+.1*F.mse_loss(pr,gt)
def selector_loss(out,target):
    token,hold,length,dmask,mask=target;on=torch.as_tensor(PATTERN_BITS,device=token.device)[token];panels=on*mask[:,:,None]
    ce=F.cross_entropy(out['pattern'].float().transpose(1,2),token,reduction='none');h=F.binary_cross_entropy_with_logits(out['hold'].float(),hold,pos_weight=torch.tensor(4.,device=token.device),reduction='none');lm=dmask*panels;d=F.smooth_l1_loss(out['length'].float(),length,reduction='none')
    return (ce*mask).sum()/mask.sum().clamp_min(1)+.3*(h*panels).sum()/panels.sum().clamp_min(1)+.1*(d*lm).sum()/lm.sum().clamp_min(1)
@torch.inference_mode()
def validate(net,corpus,stats,stage,device):
    net.eval();losses=[];preds={};targets={};ces=[];correct=total=0;full={}
    refs=corpus.val_refs if stage=='placement' else corpus.val_seq;bs=P['batch_size'] if stage=='placement' else P['selector_batch']
    for start in range(0,len(refs),bs):
        rr=refs[start:start+bs]
        if stage=='placement':
            x,y,m=corpus.placement_batch(rr,stats,device)
            with torch.autocast('cuda',dtype=torch.float16):o=net(*x)[:,P['context_halo']:P['context_halo']+P['core_window']]
            losses.append(float(placement_loss(o,y,m)));prob=torch.sigmoid(o.float()).cpu().numpy()
            for j,(ci,s) in enumerate(rr):
                c=corpus.charts[ci];n=min(P['core_window'],len(c['mask'])-s);mask=c['mask'][s:s+n]
                preds.setdefault(ci,[]).append(prob[j,:n][mask]);targets.setdefault(ci,[]).append(c['event'][s:s+n][mask])
                full.setdefault(ci,[]).append(prob[j,:n])
        else:
            x,y=corpus.selector_batch(rr,stats,device)
            with torch.autocast('cuda',dtype=torch.float16):o,_=net(*x)
            losses.append(float(selector_loss(o,y)));ce=F.cross_entropy(o['pattern'].float().transpose(1,2),y[0],reduction='none');ces.append((float((ce*y[-1]).sum()),int(y[-1].sum())));correct+=int(((o['pattern'].argmax(-1)==y[0])*y[-1]).sum());total+=int(y[-1].sum())
    if stage=='placement':
        scores={threshold:{} for threshold in P['event_thresholds']}
        for ci,parts in full.items():
            c=corpus.charts[ci];prob=np.concatenate(parts);times=corpus.features[c['song_id']]['times'];truth=corpus.truth_times[ci]
            all_peaks=pick_peaks(prob,times,min(scores),P['nms_seconds'])
            for threshold in scores:
                ix=all_peaks[prob[all_peaks]>=threshold];value=time_f1(times[ix],truth)
                scores[threshold].setdefault(c['song_id'],[]).append(value)
        means={t:float(np.mean([np.mean(v) for v in per_song.values()])) for t,per_song in scores.items()};best=max(means,key=lambda t:(means[t],t))
        return {'loss':float(np.mean(losses)),'selection_metric':means[best],'metric_name':'macro_song_time_f1_50ms_inner_validation','best_inner_threshold':best,'grid_average_precision':float(np.mean([ap(np.concatenate(targets[i]),np.concatenate(preds[i])) for i in preds]))}
    return {'loss':float(np.mean(losses)),'selection_metric':-sum(a for a,b in ces)/sum(b for a,b in ces),'metric_name':'negative_teacher_forced_pattern_crossentropy','pattern_accuracy_teacher_forced':correct/total}

def train_one(corpus,condition,seed,stage,device,signature,epochs_override=None):
    fold=corpus.split['fold'];tag=f'fold{fold}_{condition}_{stage}_seed{seed}';cp=ROOT/'models'/f'{tag}.pt';log=ROOT/'results/training'/f'{tag}.json'
    if cp.exists() and log.exists():
        prev=read(log)
        if prev.get('complete') and prev['code_hash']==signature and sha(cp)==prev['checkpoint_hash']:print('REUSE',tag,flush=True);return prev
        if prev['code_hash']!=signature:raise RuntimeError('Existing incompatible run: '+tag)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed);rng=np.random.default_rng(seed)
    net=(PlacementNet(condition) if stage=='placement' else SelectorNet(condition)).to(device);stats=corpus.stats
    opt=torch.optim.AdamW(net.parameters(),lr=P['learning_rate'],weight_decay=P['weight_decay']);scaler=torch.amp.GradScaler('cuda');scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=4,min_lr=1e-5)
    refs=corpus.train_refs if stage=='placement' else corpus.train_seq;bs=P['batch_size'] if stage=='placement' else P['selector_batch'];maxepochs=epochs_override or P[stage+'_epochs'];best=-math.inf;stale=0;history=[];clock=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    resume=ROOT/'tmp/training'/f'{tag}.pt';first_epoch=1
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=False);assert saved['code_hash']==signature
        net.load_state_dict(saved['state']);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);scheduler.load_state_dict(saved['scheduler']);rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state(saved['cuda_rng'].cpu());history=saved['history'];first_epoch=history[-1]['epoch']+1;best=saved['best'];best_epoch=saved['best_epoch'];stale=saved['stale'];clock-=history[-1]['elapsed_s'];record=read(log)
        print('RESUME',tag,'epoch',first_epoch,flush=True)
    for epoch in range(first_epoch,maxepochs+1):
        net.train();order=rng.permutation(len(refs));losses=[];covered=0;ep=time.perf_counter();sampling=min(.3,.3*max(0,epoch-3)/15)
        for off in range(0,len(refs),bs):
            batch=[refs[i] for i in order[off:off+bs]];opt.zero_grad(set_to_none=True)
            if stage=='placement':
                x,y,m=corpus.placement_batch(batch,stats,device)
                with torch.autocast('cuda',dtype=torch.float16):o=net(*x)[:,P['context_halo']:P['context_halo']+P['core_window']]
                value=placement_loss(o,y,m)
            else:
                x,y=corpus.selector_batch(batch,stats,device,rng)
                if sampling>0:
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):first,_=net(*x)
                    predicted=first['pattern'].argmax(-1);prev=x[4].clone();choice=torch.rand(prev[:,1:].shape,device=device)<sampling;prev[:,1:]=torch.where(choice,predicted[:,:-1],prev[:,1:]);x[4]=prev
                with torch.autocast('cuda',dtype=torch.float16):o,_=net(*x)
                value=selector_loss(o,y)
            if not torch.isfinite(value):raise RuntimeError('Nonfinite loss '+tag)
            scaler.scale(value).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.);scaler.step(opt);scaler.update();losses.append(float(value.detach()));covered+=len(batch)
        val=validate(net,corpus,stats,stage,device);metric=val['selection_metric'];scheduler.step(metric)
        item={'epoch':epoch,'train_loss':float(np.mean(losses)),'validation':val,'windows_seen':covered,'windows_available':len(refs),'learning_rate':opt.param_groups[0]['lr'],'scheduled_sampling_probability':sampling if stage=='selector' else 0,'epoch_seconds':time.perf_counter()-ep,'elapsed_s':time.perf_counter()-clock};history.append(item)
        if metric>best+1e-5:
            best=metric;stale=0;best_epoch=epoch
            torch.save({'schema':'ucs-v3-two-stage','stage':stage,'condition':condition,'seed':seed,'fold':fold,'epoch':epoch,'state':net.state_dict(),'stats':stats,'split':corpus.split,'code_hash':signature,'protocol_hash':sha(ROOT/'protocol.json'),'manifest_hash':sha(ROOT/'data/manifest.json')},cp)
        else:stale+=1
        record={'run':tag,'fold':fold,'condition':condition,'stage':stage,'seed':seed,'history':history,'best_epoch':best_epoch,'best_selection_metric':best,'checkpoint':str(cp.relative_to(ROOT)),'code_hash':signature,'complete':False,'parameter_count':sum(p.numel() for p in net.parameters()),'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'peak_gpu_mb':torch.cuda.max_memory_allocated()/2**20,'elapsed_s':time.perf_counter()-clock,'train_songs':len(corpus.split['train']),'validation_songs':len(corpus.split['validation'])}
        write(log,record);print(tag,'epoch',epoch,'train',round(item['train_loss'],4),'val',round(metric,4),'best',best_epoch,'sec',round(item['epoch_seconds'],1),'coverage',covered,'/',len(refs),flush=True)
        resume.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'code_hash':signature,'state':net.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'scheduler':scheduler.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'history':history,'best':best,'best_epoch':best_epoch,'stale':stale},resume)
        if epoch>=P['minimum_epochs'] and stale>=P['patience']:break
    record.update(complete=True,checkpoint_hash=sha(cp));write(log,record);return record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int);parser.add_argument('--condition',choices=P['conditions']);parser.add_argument('--seed',type=int);parser.add_argument('--stage',choices=['placement','selector']);args=parser.parse_args()
    assert torch.cuda.is_available();torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    corpus=Corpus();signature=code_hash();write(ROOT/'results/training_lock.json',{'code_hash':signature,'protocol_hash':sha(ROOT/'protocol.json'),'manifest_hash':sha(ROOT/'data/manifest.json'),'protocol':P})
    for split in read(ROOT/'data/splits.json'):
        if args.fold is not None and args.fold!=split['fold']:continue
        corpus.configure(split)
        corpus.enable_gpu_cache('cuda')
        for condition in ([args.condition] if args.condition else P['conditions']):
            for seed in ([args.seed] if args.seed else P['seeds']):
                for stage in ([args.stage] if args.stage else ['placement','selector']):train_one(corpus,condition,seed,stage,'cuda',signature)
    runs=[read(p) for p in sorted((ROOT/'results/training').glob('*.json')) if read(p).get('complete')]
    write(ROOT/'results/training_runs.json',{'runs':runs,'code_hash':signature})
if __name__=='__main__':main()
