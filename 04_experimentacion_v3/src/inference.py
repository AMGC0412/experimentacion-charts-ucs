"""Autonomous two-stage generation. No reference labels enter prediction APIs."""
from pathlib import Path
import hashlib
import math
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,read,write,sha,digest
from networks import PlacementNet,SelectorNet,PATTERNS,category,DIFF,TYPES
from dataset import P,pad_slice
from hybrid import HybridPlacementNet

def load_ensemble(fold,condition,stage,device='cuda',architecture='beat_tcn'):
    models=[]
    root=ROOT/'candidates/hybrid' if stage=='placement' and architecture=='hybrid_local_beat_tcn' else ROOT
    for seed in P['seeds']:
        path=root/'models'/f'fold{fold}_{condition}_{stage}_seed{seed}.pt';log=read(root/'results/training'/f'{path.stem}.json')
        assert log['complete'] and sha(path)==log['checkpoint_hash']
        cls=HybridPlacementNet if architecture=='hybrid_local_beat_tcn' else PlacementNet
        ck=torch.load(path,map_location=device,weights_only=False)
        assert ck['manifest_hash']==sha(ROOT/'data/manifest.json') and ck['protocol_hash']==sha(ROOT/'protocol.json') and ck['code_hash']==log['code_hash']
        if models:
            for key in ck['stats']:assert np.array_equal(ck['stats'][key],models[0][1][key])
        net=(cls(condition) if stage=='placement' else SelectorNet(condition)).to(device);net.load_state_dict(ck['state']);net.eval();models.append((net,ck['stats'],log['checkpoint_hash']))
    return models
def altered(features,sid,control,donors):
    f=features[sid]
    if control not in ['audio_shifted','audio_exchanged']:return f
    out=dict(f)
    if control=='audio_shifted':out['audio']=np.roll(f['audio'],8*48,axis=0)
    else:
        src=features[donors[sid]]['audio'];positions=np.linspace(0,len(src)-1,len(f['audio']));idx=np.arange(len(src));out['audio']=np.column_stack([np.interp(positions,idx,src[:,j]) for j in range(src.shape[1])]).astype('float32')
    return out
def inputs(arrays,stats,device,control):
    tensors=[torch.as_tensor(np.asarray(x),device=device).float() for x in arrays]
    for i,k in enumerate(['audio','pose']):tensors[i]=((tensors[i]-torch.as_tensor(stats[k+'_mean'],device=device))/torch.as_tensor(stats[k+'_std'],device=device)).clamp(-8,8)
    if control=='audio_zero':tensors[0].zero_()
    if control=='pose_zero':tensors[1].zero_()
    return tensors
def cond(rows,device):
    return [torch.tensor([r['meter'] for r in rows],dtype=torch.float32,device=device),torch.tensor([category(r['difficulty'],DIFF) for r in rows],device=device),torch.tensor([category(r['song_type'],TYPES) for r in rows],device=device)]

@torch.inference_mode()
def placement_probabilities(songs,features,rows,ensemble,fold,condition,control='aligned',donors=None,device='cuda'):
    result={};pending=[];cache=ROOT/'results/prediction_cache';cache.mkdir(parents=True,exist_ok=True);donors=donors or {}
    for row in rows:
        sid=row['song_id'];key=digest({'models':[x[2] for x in ensemble],'source':songs[sid]['feature_sha256'],'inference':sha(__file__),'control':control,'donor':donors.get(sid),'donor_hash':songs[donors[sid]]['feature_sha256'] if sid in donors and control=='audio_exchanged' else None,'meter':row['meter'],'difficulty':row['difficulty'],'song_type':row['song_type']})
        path=cache/f'{fold}_{condition}_{control}_{row["chart_id"]}_{key[:16]}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:assert str(z['key'])==key;result[row['chart_id']]=z['p'].astype('float32')
        else:pending.append((row,key,path))
    core=P['core_window'];halo=P['context_halo'];width=core+2*halo;stats=ensemble[0][1]
    altered_features={sid:altered(features,sid,control,donors) for sid in {r['song_id'] for r,k,p in pending}}
    for row,key,path in pending:
        f=altered_features[row['song_id']];times=f['times'];out=np.zeros(len(times),dtype='float32');starts=list(range(0,len(times),core))
        for j in range(0,len(starts),P['batch_size']):
            ss=starts[j:j+P['batch_size']];arr=[[pad_slice(f[k],start-halo,width) for start in ss] for k in ['audio','pose','rhythm']];x=inputs(arr,stats,device,control)+cond([row]*len(ss),device)
            pp=[]
            for net,_,_ in ensemble:
                with torch.autocast('cuda',dtype=torch.float16):logits=net(*x)[:,halo:halo+core]
                pp.append(torch.sigmoid(logits.float()))
            prob=torch.stack(pp).mean(0).cpu().numpy()
            for i,start in enumerate(ss):n=min(core,len(times)-start);out[start:start+n]=prob[i,:n]
        # Cache round trip is identical on resumed evaluation.
        saved=out.astype('float16');np.savez_compressed(path,p=saved,key=key);result[row['chart_id']]=saved.astype('float32')
    return result

def pick_peaks(prob,times,threshold):
    candidates=(prob>=threshold).copy();candidates[1:]&=prob[1:]>=prob[:-1];candidates[:-1]&=prob[:-1]>=prob[1:]
    ix=np.flatnonzero(candidates);ix=ix[np.argsort(-prob[ix],kind='stable')];blocked=np.zeros(len(prob),bool);chosen=[]
    for i in ix:
        if blocked[i]:continue
        chosen.append(int(i));lo=np.searchsorted(times,times[i]-P['nms_seconds']);hi=np.searchsorted(times,times[i]+P['nms_seconds'],side='right');blocked[lo:hi]=True
    return np.array(sorted(chosen),dtype=int)

@torch.inference_mode()
def select_steps(features,rows,peaks,ensemble,hold_threshold,control='aligned',donors=None,probabilities=None,device='cuda',decoder='joint_map',cardinality_bias=0.0,patterns_override=None,max_contacts=None,repeat_penalty=0.0,cardinality_hard=False,cardinality_sample=False,none_bias=0.0):
    """Inputs are source features, requested difficulty and predicted times only."""
    result={r['chart_id']:[] for r in rows};donors=donors or {};stats=ensemble[0][1]
    sources={sid:altered(features,sid,control,donors) for sid in {row['song_id'] for row in rows}}
    for base in range(0,len(rows),48):
        batch=rows[base:base+48];maximum=max((len(peaks[r['chart_id']]) for r in batch),default=0)
        if maximum==0:continue
        aa=[];pp=[];rr=[];gg=[];info=[]
        for row in batch:
            f=sources[row['song_id']];ix=peaks[row['chart_id']];times=f['times'][ix];beats=f['beats'][ix]
            if len(ix):gaps=np.column_stack([np.log1p(np.r_[0,np.diff(times)]),np.log1p(np.r_[np.diff(times),0]),np.log1p(np.r_[0,np.diff(beats)]),np.log1p(np.r_[np.diff(beats),0])]).astype('float32')
            else:gaps=np.empty((0,4),dtype='float32')
            aa.append(pad_slice(f['audio'][ix],0,maximum));pp.append(pad_slice(f['pose'][ix],0,maximum));rr.append(pad_slice(f['rhythm'][ix],0,maximum));gg.append(pad_slice(gaps,0,maximum));info.append((f,ix))
        a,p,r=inputs([aa,pp,rr],stats,device,control);gaps=torch.as_tensor(np.asarray(gg),device=device);m,d,t=cond(batch,device)
        bases=[];hidden=[None]*len(ensemble)
        for net,_,_ in ensemble:
            an=a if net.condition!='rhythm_only' else torch.zeros_like(a);pn=p if net.condition=='multimodal' else torch.zeros_like(p)
            context=net.cond(m,d,t)[:,None,:].expand(-1,maximum,-1)
            fixed=torch.cat([net.audio(an),net.pose(pn)*torch.tanh(net.gate),r,gaps,context],-1)
            # Training order is audio, pose, rhythm, gaps, previous-token, condition.
            fixed_weight=torch.cat([net.project.weight[:,:144],net.project.weight[:,168:]],1)
            bases.append(F.linear(fixed,fixed_weight,net.project.bias))
        size=len(batch)
        from networks import PATTERNS as LEGACY_PATTERNS, PATTERN_BITS
        patterns=patterns_override or LEGACY_PATTERNS
        pad_token=len(patterns)
        # All constraint state remains on device; histories use the constrained token.
        pattern_bits=PATTERN_BITS if patterns_override is None else np.asarray([[int(i in p) for i in range(5)] for p in patterns],dtype='float32')
        bits=torch.as_tensor(pattern_bits,device=device,dtype=torch.bool)
        counts=bits.sum(1)
        none_weights=torch.ones_like(counts,dtype=torch.float32)
        if none_bias and any(len(pattern)==0 for pattern in patterns):
            empty_index=next(i for i,pattern in enumerate(patterns) if len(pattern)==0)
            none_weights[empty_index]=math.exp(-float(none_bias))
        cardinality_values=sorted(set(len(p) for p in patterns))
        cardinality_indices=[torch.as_tensor([i for i,p in enumerate(patterns) if len(p)==n],device=device,dtype=torch.long)
                             for n in cardinality_values]
        class_cardinality=torch.as_tensor([cardinality_values.index(len(p)) for p in patterns],device=device,dtype=torch.long)
        cardinality_sizes=torch.as_tensor(cardinality_values,device=device,dtype=torch.long)
        overlap=bits.float() @ bits.float().T
        denominator=counts[:,None]+counts[None,:]
        utility=torch.where(denominator>0,2*overlap/denominator.clamp_min(1),torch.ones_like(overlap))
        assert decoder in ['joint_map','expected_set_f1']
        maximum_contacts=int(max_contacts if max_contacts is not None else P['maximum_simultaneous_contacts'])
        active_end=torch.full((size,5),-float('inf'),device=device,dtype=torch.float64)
        last_tail=torch.full((size,5),-1.,device=device,dtype=torch.float64)
        grid_sizes=torch.tensor([len(f['times']) for f,ix in info],device=device)
        grids=np.empty((size,int(max(len(f['times']) for f,ix in info))),dtype=np.float64)
        now=np.zeros((size,maximum),dtype=np.float64)
        beat_now=np.zeros((size,maximum),dtype=np.float64)
        card_random=np.zeros((size,maximum),dtype=np.float32)
        sizes=torch.tensor([len(ix) for f,ix in info],device=device)
        for b,(f,ix) in enumerate(info):
            grids[b,:len(f['times'])]=f['times'];grids[b,len(f['times']):]=f['times'][-1]
            now[b,:len(ix)]=f['times'][ix]
            beat_now[b,:len(ix)]=f['beats'][ix]
            if cardinality_sample:
                seed=int(hashlib.sha256(batch[b]['chart_id'].encode('utf-8')).hexdigest()[:8],16)
                card_random[b,:len(ix)]=np.random.default_rng(seed).random(len(ix),dtype=np.float32)
        grids=torch.as_tensor(grids,device=device);now=torch.as_tensor(now,device=device);beat_now=torch.as_tensor(beat_now,device=device);card_draws=torch.as_tensor(card_random,device=device)
        history_slots=torch.arange(maximum,device=device)[None,:]
        history_hot=None
        previous=torch.full((size,),pad_token,device=device,dtype=torch.long)
        tokens=torch.full((size,maximum),pad_token,device=device,dtype=torch.long)
        output_hold=torch.zeros((size,maximum,5),device=device,dtype=torch.bool)
        output_end=torch.zeros((size,maximum,5),device=device,dtype=torch.float64)
        # Capture a single autoregressive step; replay preserves exactly the same
        # constrained history and arithmetic while avoiding Python kernel dispatch.
        hidden=[torch.zeros(2,size,160,device=device) for _ in ensemble]
        step_index=torch.zeros((1,1,1),device=device,dtype=torch.long)
        def recurrent_step():
            pattern=[];cardinality=[];hold=[];length=[]
            for j,(net,_,_) in enumerate(ensemble):
                local=bases[j].gather(1,step_index.expand(size,1,160)).squeeze(1)+F.linear(net.previous(previous),net.project.weight[:,144:168],None)
                output,next_hidden=net.gru(F.gelu(local)[:,None,:],hidden[j]);hidden[j].copy_(next_hidden);z=output[:,0]
                pattern.append(torch.softmax(net.pattern(z),-1))
                if hasattr(net,'cardinality'):cardinality.append(torch.softmax(net.cardinality(z),-1))
                hold.append(torch.sigmoid(net.hold(z)));length.append(F.softplus(net.length(z)))
            probs=torch.stack(pattern).mean(0)
            if cardinality:
                card_probs=torch.stack(cardinality).mean(0)
                group_mass=torch.stack([probs.index_select(1,idx).sum(1) for idx in cardinality_indices],1).clamp_min(1e-8)
                class_group=class_cardinality[None,:].expand(size,-1)
                class_mass=group_mass.gather(1,class_group)
                class_prior=card_probs.gather(1,class_group)
                probs=probs*class_prior/class_mass
            if cardinality_bias:
                # Log-prior adjustment: positive values favor one-panel steps,
                # negative values favor two-panel steps. Default 0 preserves v3.
                weights=torch.exp(float(cardinality_bias)*(2-counts.float())).to(probs.dtype)
                probs=probs*weights[None,:]
                probs=probs/probs.sum(1,keepdim=True).clamp_min(1e-8)
            if none_bias and any(len(pattern)==0 for pattern in patterns):
                # Positive values lower the abstain probability, calibrated on
                # inner validation only for candidate-aware models.
                probs=probs*none_weights.to(probs.dtype)[None,:]
                probs=probs/probs.sum(1,keepdim=True).clamp_min(1e-8)
            holds=torch.stack(hold).mean(0);lengths=torch.stack(length).mean(0)
            time=now.gather(1,step_index.reshape(1,1).expand(size,1));active=active_end>time+1e-6
            blocked=active | (time<=last_tail+1e-6)
            valid=(counts[None,:]+active.sum(1)[:,None]<=maximum_contacts) & (~(blocked[:,None,:]&bits[None,:,:]).any(-1))
            valid &= (step_index.reshape(())<sizes)[:,None]
            if cardinality and (cardinality_hard or cardinality_sample):
                if cardinality_sample:
                    u=card_draws.gather(1,step_index.reshape(1,1).expand(size,1)).squeeze(1)
                    card_index=(u[:,None]>card_probs.cumsum(1)).sum(1).clamp_max(card_probs.shape[1]-1)
                else:
                    card_index=card_probs.argmax(1)
                predicted_size=cardinality_sizes[card_index]
                cardinality_valid=valid & (counts[None,:]==predicted_size[:,None])
                valid=torch.where(cardinality_valid.any(1,keepdim=True),cardinality_valid,valid)
            decision=probs if decoder=='joint_map' else probs @ utility.T
            if repeat_penalty:
                beat=beat_now.gather(1,step_index.reshape(1,1).expand(size,1)).squeeze(1)
                phase=torch.round(torch.remainder(beat,4.0)*48).long()
                bar=torch.floor(beat/4.0).long()
                history_beats=torch.round(torch.remainder(beat_now,4.0)*48).long()
                history_bars=torch.floor(beat_now/4.0).long()
                bar_gap=bar[:,None]-history_bars
                prior=(history_slots<step_index.reshape(())).expand(size,-1) & (tokens!=pad_token)
                prior &= (history_beats==phase[:,None]) & (bar_gap>=1) & (bar_gap<=4)
                hot=F.one_hot(tokens.clamp_max(pad_token-1),num_classes=pad_token).bool()
                repeated=(hot & prior[:,:,None]).any(1)
                decision=decision-float(repeat_penalty)*repeated.to(decision.dtype)
            token=decision.masked_fill(~valid,-float('inf')).argmax(1)
            any_valid=valid.any(1)
            chosen_panels=bits[token] & any_valid[:,None]
            previous.copy_(torch.where(any_valid,token,pad_token));tokens.scatter_(1,step_index.reshape(1,1).expand(size,1),previous[:,None])
            duration=torch.expm1(lengths.clamp(0,4)).clamp_max(P['maximum_hold_seconds']).double()
            end=torch.minimum(time+duration,grids[:,-1,None])
            end_index=torch.searchsorted(grids,end.contiguous()).minimum(grid_sizes[:,None]-1)
            end=grids.gather(1,end_index)
            ishold=(holds>=hold_threshold) & chosen_panels & ((end-time)>=.08)
            active_end.copy_(torch.where(ishold,end,active_end));last_tail.copy_(torch.where(ishold,end,last_tail))
            output_hold.scatter_(1,step_index.expand(size,1,5),ishold[:,None,:]);output_end.scatter_(1,step_index.expand(size,1,5),end[:,None,:])
            step_index.add_(1)
        if str(device).startswith('cuda'):
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                recurrent_step()
            torch.cuda.current_stream().wait_stream(stream)
            previous.fill_(pad_token);active_end.fill_(-float('inf'));last_tail.fill_(-1);step_index.zero_()
            for h in hidden:h.zero_()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):recurrent_step()
            previous.fill_(pad_token);active_end.fill_(-float('inf'));last_tail.fill_(-1);step_index.zero_()
            for h in hidden:h.zero_()
            for k in range(maximum):graph.replay()
        else:
            for k in range(maximum):recurrent_step()
        tokens=tokens.cpu().numpy();output_hold=output_hold.cpu().numpy();output_end=output_end.cpu().numpy()
        for b,row in enumerate(batch):
            f,ix=info[b]
            for k,index in enumerate(ix):
                token=int(tokens[b,k])
                if token==pad_token:continue
                for lane in patterns[token]:
                    ishold=bool(output_hold[b,k,lane]);confidence=float(probabilities[row['chart_id']][index]) if probabilities is not None else 1.
                    result[row['chart_id']].append({'time':float(f['times'][index]),'index':int(index),'lane':int(lane),'hold':ishold,'end':float(output_end[b,k,lane]) if ishold else None,'confidence':confidence})
    return result
