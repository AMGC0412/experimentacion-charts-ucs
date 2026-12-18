import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
PATTERNS=[tuple([i]) for i in range(5)]+list(itertools.combinations(range(5),2))
PATTERN_BITS=np.array([[int(i in p) for i in range(5)] for p in PATTERNS],dtype='float32')
MIRROR=np.array([4,3,2,1,0])
MIRROR_PATTERN=np.array([PATTERNS.index(tuple(sorted(MIRROR[list(p)]))) for p in PATTERNS])
PATTERNS_V4=[p for n in (1,2,3) for p in itertools.combinations(range(5),n)]
PATTERN_BITS_V4=np.array([[int(i in p) for i in range(5)] for p in PATTERNS_V4],dtype='float32')
MIRROR_PATTERN_V4=np.array([PATTERNS_V4.index(tuple(sorted(MIRROR[list(p)]))) for p in PATTERNS_V4])
DIFF=['UNKNOWN','BEGINNER','EASY','MEDIUM','HARD','CHALLENGE','EDIT'];TYPES=['UNKNOWN','ARCADE','FULL SONG']
def category(x,values):
    s=str(x).upper();return values.index(s) if s in values else 0
class Condition(nn.Module):
    def __init__(self):
        super().__init__();self.diff=nn.Embedding(7,8);self.kind=nn.Embedding(3,8);self.net=nn.Linear(18,32)
    def forward(self,m,d,t):return self.net(torch.cat([m[:,None]/25,(m[:,None]/25)**2,self.diff(d),self.kind(t)],-1))
class Block(nn.Module):
    def __init__(self,c,dilation):
        super().__init__();self.norm=nn.GroupNorm(8,c);self.depth=nn.Conv1d(c,c,3,padding=dilation,dilation=dilation,groups=c);self.mix=nn.Conv1d(c,c*2,1);self.out=nn.Conv1d(c,c,1);self.drop=nn.Dropout(.15)
    def forward(self,x):
        y=self.depth(F.gelu(self.norm(x)));y=F.glu(self.mix(y),dim=1)
        return x+self.drop(self.out(y))
class PlacementNet(nn.Module):
    def __init__(self,condition):
        super().__init__();self.condition=condition;self.audio=nn.Sequential(nn.Conv1d(244,96,7,stride=6,padding=3),nn.GELU(),nn.Dropout(.1));self.pose=nn.Sequential(nn.Conv1d(127,32,7,stride=6,padding=3),nn.GELU());self.gate=nn.Parameter(torch.tensor(.05));self.cond=Condition();self.beat=nn.Linear((96+32+12)*8,192);self.fuse=nn.Conv1d(192+32,192,1);self.blocks=nn.Sequential(*[Block(192,d) for d in [1,2,4,8]]);self.head=nn.Conv1d(192,48,1)
    def forward(self,a,p,r,m,d,t):
        if self.condition=='rhythm_only':a=torch.zeros_like(a)
        if self.condition!='multimodal':p=torch.zeros_like(p)
        ca=self.audio(a.transpose(1,2));cp=self.pose(p.transpose(1,2))*torch.tanh(self.gate)
        # Eight ordered acoustic observations per beat-sized block. Decode all
        # 48 original grid positions; no downsampling of the output labels.
        rr=r[:,::6].transpose(1,2);local=torch.cat([ca,cp,rr],1);n=local.shape[-1]//8
        local=local.reshape(len(a),140,n,8).permute(0,2,1,3).reshape(len(a),n,140*8)
        encoded=F.gelu(self.beat(local)).transpose(1,2);c=self.cond(m,d,t)[:,:,None].expand(-1,-1,n)
        x=self.fuse(torch.cat([encoded,c],1))
        return self.head(self.blocks(x)).transpose(1,2).reshape(len(a),n*48)
class SelectorNet(nn.Module):
    def __init__(self,condition):
        super().__init__();self.condition=condition;self.audio=nn.Sequential(nn.Linear(244,96),nn.GELU());self.pose=nn.Sequential(nn.Linear(127,32),nn.GELU());self.gate=nn.Parameter(torch.tensor(.05));self.cond=Condition();self.previous=nn.Embedding(16,24);self.project=nn.Linear(96+32+12+4+32+24,160);self.gru=nn.GRU(160,160,num_layers=2,dropout=.2,batch_first=True);self.pattern=nn.Linear(160,15);self.hold=nn.Linear(160,5);self.length=nn.Linear(160,5)
    def forward(self,a,p,r,gaps,prev,m,d,t,hidden=None):
        if self.condition=='rhythm_only':a=torch.zeros_like(a)
        if self.condition!='multimodal':p=torch.zeros_like(p)
        c=self.cond(m,d,t)[:,None,:].expand(-1,a.shape[1],-1)
        x=torch.cat([self.audio(a),self.pose(p)*torch.tanh(self.gate),r,gaps,self.previous(prev),c],-1)
        x,h=self.gru(F.gelu(self.project(x)),hidden)
        return {'pattern':self.pattern(x),'hold':self.hold(x),'length':F.softplus(self.length(x))},h

class SelectorNetV4(nn.Module):
    """Cardinality-aware selector with support for one to three panels per step."""
    def __init__(self,condition):
        super().__init__();self.condition=condition;self.audio=nn.Sequential(nn.Linear(244,96),nn.GELU());self.pose=nn.Sequential(nn.Linear(127,32),nn.GELU());self.gate=nn.Parameter(torch.tensor(.05));self.cond=Condition();self.previous=nn.Embedding(len(PATTERNS_V4)+1,24);self.project=nn.Linear(96+32+12+4+32+24,160);self.gru=nn.GRU(160,160,num_layers=2,dropout=.2,batch_first=True);self.pattern=nn.Linear(160,len(PATTERNS_V4));self.cardinality=nn.Linear(160,3);self.hold=nn.Linear(160,5);self.length=nn.Linear(160,5)
    def forward(self,a,p,r,gaps,prev,m,d,t,hidden=None):
        if self.condition=='rhythm_only':a=torch.zeros_like(a)
        if self.condition!='multimodal':p=torch.zeros_like(p)
        c=self.cond(m,d,t)[:,None,:].expand(-1,a.shape[1],-1)
        x=torch.cat([self.audio(a),self.pose(p)*torch.tanh(self.gate),r,gaps,self.previous(prev),c],-1)
        x,h=self.gru(F.gelu(self.project(x)),hidden)
        return {'pattern':self.pattern(x),'cardinality':self.cardinality(x),'hold':self.hold(x),'length':F.softplus(self.length(x))},h
