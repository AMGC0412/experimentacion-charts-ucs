from collections import Counter
import numpy as np
import torch
from common import ROOT,read,write,sha
from networks import PATTERNS,PATTERN_BITS,MIRROR,MIRROR_PATTERN,DIFF,TYPES,category
P=read(ROOT/'protocol.json')
def pad_slice(x,start,length):
    out=np.zeros((length,*x.shape[1:]),dtype=x.dtype);lo=max(0,start);hi=min(len(x),start+length)
    if hi>lo:out[lo-start:hi-start]=x[lo:hi]
    return out
def ap(y,p):
    order=np.argsort(-p,kind='stable');y=y[order];p=p[order];ends=np.r_[np.flatnonzero(np.diff(p)),len(p)-1];tp=np.cumsum(y)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*(tp/(ends+1)))/max(1,y.sum()))
def mirror_pose(x):
    y=x.copy();perm=[1,0,3,2,5,4,7,6,9,8]
    for start,width in [(0,2),(20,2),(40,2),(60,1),(70,2),(90,1),(107,1),(117,1)]:
        b=y[:,start:start+width*10].reshape(len(y),10,width);b[:]=b[:,perm,:]
        if width==2 and start!=0:b[:,:,0]*=-1
    y[:,:20].reshape(len(y),10,2)[:,:,0]=y[:,107:117]-y[:,:20].reshape(len(y),10,2)[:,:,0]
    y[:,100]=y[:,106]-y[:,100];y[:,102]*=-1
    return y
class Corpus:
    def __init__(self):
        self.manifest=read(ROOT/'data/manifest.json');self.songs={s['song_id']:s for s in self.manifest['songs']};self.features={};self.charts=[]
        for sid,s in self.songs.items():
            with np.load(ROOT/s['feature_path'],allow_pickle=False) as z:self.features[sid]={k:z[k].astype('float32' if k in ['times','beats','rhythm'] else 'float16') for k in z.files}
        for row in self.manifest['charts']:
            with np.load(ROOT/row['label_path'],allow_pickle=False) as z:c={k:z[k] for k in z.files}
            c.update(row);c['difficulty_id']=category(c['difficulty'],DIFF);c['type_id']=category(c['song_type'],TYPES)
            n=len(c['mask']);c['refs']=list(range(0,n,P['core_window']));on=c['onset'].any(1);c['event']=on.astype('float32')
            tt=self.features[c['song_id']]['times'];ix=np.flatnonzero(on & c['mask']);near=np.searchsorted(tt[ix],tt)
            if len(ix):dist=np.minimum(abs(tt-tt[ix[np.clip(near,0,len(ix)-1)]]),abs(tt-tt[ix[np.clip(near-1,0,len(ix)-1)]]));c['soft']=np.exp(-.5*(dist/P['placement_target_sigma_seconds'])**2).astype('float32')
            else:c['soft']=np.zeros(n,dtype='float32')
            valid=ix[c['mask'][ix]&(c['onset'][ix].sum(1)<=2)];c['note_ix']=valid
            c['tokens']=np.array([PATTERNS.index(tuple(np.flatnonzero(c['onset'][j]))) for j in valid],dtype='int64')
            c['selector_refs']=list(range(0,len(valid),P['selector_sequence']));self.charts.append(c)
        self.truth_times=[np.array(sorted({e['time'] for e in read(ROOT/c['truth_path'])}),dtype=float) for c in self.charts]
        self.gpu=None
        print('Loaded',len(self.songs),'songs',len(self.charts),'charts',flush=True)
    def configure(self,split):
        self.gpu=None
        self.split=split
        self.train_refs=[(i,s) for i,c in enumerate(self.charts) if c['song_id'] in split['train'] for s in c['refs']]
        self.val_refs=[(i,s) for i,c in enumerate(self.charts) if c['song_id'] in split['validation'] for s in c['refs']]
        self.train_seq=[(i,s) for i,c in enumerate(self.charts) if c['song_id'] in split['train'] for s in c['selector_refs']]
        self.val_seq=[(i,s) for i,c in enumerate(self.charts) if c['song_id'] in split['validation'] for s in c['selector_refs']]
        result={}
        for k in ['audio','pose']:
            dim=self.features[split['train'][0]][k].shape[1];total=np.zeros(dim);sq=total.copy();n=0
            for sid in split['train']:
                a=self.features[sid][k].astype('float64');total+=a.sum(0);sq+=(a*a).sum(0);n+=len(a)
            result[k+'_mean']=(total/n).astype('float32');result[k+'_std']=np.sqrt(np.maximum(sq/n-(total/n)**2,1e-6)).astype('float32')
        self.stats=result;return result
    def tensor(self,x,device):return torch.from_numpy(np.asarray(x)).to(device)
    def normalize(self,arrays,stats,device):
        tensors=[self.tensor(a,device) for a in arrays]
        for i,k in enumerate(['audio','pose']):tensors[i]=((tensors[i].float()-torch.as_tensor(stats[k+'_mean'],device=device))/torch.as_tensor(stats[k+'_std'],device=device)).clamp(-8,8)
        return tensors
    def placement_batch(self,refs,stats,device):
        if self.gpu is not None:return self.fast_placement_batch(refs)
        aa=[];pp=[];rr=[];ys=[];masks=[];meters=[];diff=[];types=[];halo=P['context_halo'];win=P['core_window']+2*halo
        for ci,start in refs:
            c=self.charts[ci];f=self.features[c['song_id']]
            aa.append(pad_slice(f['audio'],start-halo,win));pp.append(pad_slice(f['pose'],start-halo,win));rr.append(pad_slice(f['rhythm'],start-halo,win));ys.append(pad_slice(c['soft'],start,P['core_window']));masks.append(pad_slice(c['mask'],start,P['core_window']));meters.append(c['meter']);diff.append(c['difficulty_id']);types.append(c['type_id'])
        x=self.normalize([aa,pp,rr],stats,device)+[torch.tensor(meters,device=device,dtype=torch.float32),torch.tensor(diff,device=device),torch.tensor(types,device=device)]
        return x,self.tensor(ys,device),self.tensor(masks,device)
    def selector_arrays(self,c):
        f=self.features[c['song_id']];ix=c['note_ix'];t=f['times'][ix];b=f['beats'][ix]
        gaps=np.column_stack([np.log1p(np.r_[0,np.diff(t)]),np.log1p(np.r_[np.diff(t),0]),np.log1p(np.r_[0,np.diff(b)]),np.log1p(np.r_[np.diff(b),0])]).astype('float32')
        return f,ix,gaps
    def selector_batch(self,refs,stats,device,rng=None):
        if self.gpu is not None:return self.fast_selector_batch(refs,rng)
        arrays=[[] for _ in range(10)];meters=[];diff=[];types=[];size=P['selector_sequence']
        for ci,start in refs:
            c=self.charts[ci];f,ix,gaps=self.selector_arrays(c);tok=c['tokens'];prev=np.r_[15,tok[:-1]];mask=np.ones(len(ix),bool)
            vals=[f['audio'][ix],f['pose'][ix],f['rhythm'][ix],gaps,prev,tok,c['hold'][ix],c['length'][ix],c['duration_mask'][ix],mask]
            vals=[pad_slice(v,start,size) for v in vals]
            if rng is not None and rng.random()<.5:
                vals[1]=mirror_pose(vals[1]);vals[4]=np.r_[MIRROR_PATTERN,15][vals[4]];vals[5]=MIRROR_PATTERN[vals[5]]
                for j in [6,7,8]:vals[j]=vals[j][:,MIRROR]
            for i,v in enumerate(vals):arrays[i].append(v)
            meters.append(c['meter']);diff.append(c['difficulty_id']);types.append(c['type_id'])
        ten=self.normalize(arrays[:3],stats,device)+[self.tensor(a,device) for a in arrays[3:]]
        x=ten[:5]+[torch.tensor(meters,device=device,dtype=torch.float32),torch.tensor(diff,device=device),torch.tensor(types,device=device)]
        return x,ten[5:]

    def enable_gpu_cache(self,device):
        """Cache normalized source arrays once per fold. No labels in feature arrays."""
        self.gpu=None;torch.cuda.empty_cache();halo=P['context_halo'];core=P['core_window'];offsets={};cursor=0
        for sid,f in self.features.items():offsets[sid]=cursor+halo;cursor+=len(f['times'])+2*halo+core
        g={'device':device};g['a']=torch.empty(cursor,244,device=device,dtype=torch.float16);g['p']=torch.empty(cursor,127,device=device,dtype=torch.float16);g['pm']=torch.empty_like(g['p']);g['r']=torch.zeros(cursor,12,device=device)
        for short,key in [('a','audio'),('p','pose'),('pm','pose')]:g[short][:]=torch.as_tensor(np.clip(-self.stats[key+'_mean']/self.stats[key+'_std'],-8,8),device=device).half()
        for sid,f in self.features.items():
            off=offsets[sid];n=len(f['times'])
            for short,key,raw in [('a','audio',f['audio']),('p','pose',f['pose']),('pm','pose',mirror_pose(f['pose']))]:
                v=torch.as_tensor(raw,device=device).float();v=((v-torch.as_tensor(self.stats[key+'_mean'],device=device))/torch.as_tensor(self.stats[key+'_std'],device=device)).clamp(-8,8);g[short][off:off+n]=v.half()
            g['r'][off:off+n]=torch.as_tensor(f['rhythm'],device=device)
        g['song_offsets']=torch.tensor([offsets[c['song_id']] for c in self.charts],device=device);g['meter']=torch.tensor([c['meter'] for c in self.charts],device=device,dtype=torch.float32);g['difficulty']=torch.tensor([c['difficulty_id'] for c in self.charts],device=device);g['type']=torch.tensor([c['type_id'] for c in self.charts],device=device)
        labels=[];masks=[];label_offsets=[];note_offsets=[];note_feature=[];previous=[];tokens=[];holds=[];lengths=[];dmasks=[];nmasks=[];gaps=[];lo=no=0;size=P['selector_sequence']
        for c in self.charts:
            label_offsets.append(lo);labels.extend([c['soft'],np.zeros(core,'float32')]);masks.extend([c['mask'],np.zeros(core,bool)]);lo+=len(c['mask'])+core
            f,ix,gp=self.selector_arrays(c);n=len(ix);note_offsets.append(no);no+=n+size
            note_feature.extend([offsets[c['song_id']]+ix,np.full(size,offsets[c['song_id']]-halo,dtype=np.int64)]);previous.extend([np.r_[15,c['tokens'][:-1]] if n else np.empty(0,dtype='int64'),np.zeros(size,dtype='int64')]);tokens.extend([c['tokens'],np.zeros(size,dtype='int64')]);holds.extend([c['hold'][ix],np.zeros((size,5),dtype='float32')]);lengths.extend([c['length'][ix],np.zeros((size,5),dtype='float32')]);dmasks.extend([c['duration_mask'][ix],np.zeros((size,5),bool)]);nmasks.extend([np.ones(n,bool),np.zeros(size,bool)]);gaps.extend([gp,np.zeros((size,4),dtype='float32')])
        for name,values in [('soft',labels),('mask',masks),('note_feature',note_feature),('previous',previous),('tokens',tokens),('holds',holds),('lengths',lengths),('dmask',dmasks),('nmask',nmasks),('gaps',gaps)]:g[name]=torch.as_tensor(np.concatenate(values),device=device)
        g['label_offsets']=torch.tensor(label_offsets,device=device);g['note_offsets']=torch.tensor(note_offsets,device=device);g['mirror_token']=torch.as_tensor(np.r_[MIRROR_PATTERN,15],device=device);g['mirror_lane']=torch.as_tensor(MIRROR,device=device);self.gpu=g
        print('GPU source cache MB',round(torch.cuda.memory_allocated()/2**20),flush=True)
    def fast_placement_batch(self,refs):
        g=self.gpu;rr=torch.as_tensor(refs,device=g['device']);ci=rr[:,0];starts=rr[:,1];core=P['core_window'];halo=P['context_halo'];ix=g['song_offsets'][ci,None]+starts[:,None]-halo+torch.arange(core+2*halo,device=g['device']);iy=g['label_offsets'][ci,None]+starts[:,None]+torch.arange(core,device=g['device'])
        x=[g['a'][ix],g['p'][ix],g['r'][ix],g['meter'][ci],g['difficulty'][ci],g['type'][ci]]
        return x,g['soft'][iy],g['mask'][iy]
    def fast_selector_batch(self,refs,rng):
        g=self.gpu;rr=torch.as_tensor(refs,device=g['device']);ci=rr[:,0];ix=g['note_offsets'][ci,None]+rr[:,1,None]+torch.arange(P['selector_sequence'],device=g['device']);fi=g['note_feature'][ix]
        a=g['a'][fi];p=g['p'][fi];r=g['r'][fi];prev=g['previous'][ix];token=g['tokens'][ix];hold=g['holds'][ix];length=g['lengths'][ix];dmask=g['dmask'][ix]
        if rng is not None:
            flip=torch.as_tensor(rng.random(len(refs))<.5,device=g['device']);p=torch.where(flip[:,None,None],g['pm'][fi],p);prev=torch.where(flip[:,None],g['mirror_token'][prev],prev);token=torch.where(flip[:,None],g['mirror_token'][token],token)
            hold=torch.where(flip[:,None,None],hold[:,:,g['mirror_lane']],hold);length=torch.where(flip[:,None,None],length[:,:,g['mirror_lane']],length);dmask=torch.where(flip[:,None,None],dmask[:,:,g['mirror_lane']],dmask)
        x=[a,p,r,g['gaps'][ix],prev,g['meter'][ci],g['difficulty'][ci],g['type'][ci]]
        return x,[token,hold,length,dmask,g['nmask'][ix]]
