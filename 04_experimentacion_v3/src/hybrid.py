"""Combine beat-scale context with a translation-equivariant acoustic onset path."""
import torch
from torch import nn
from networks import PlacementNet
class HybridPlacementNet(PlacementNet):
    def __init__(self,condition):
        super().__init__(condition)
        self.local=nn.Sequential(nn.Conv1d(244,48,1),nn.GELU(),nn.Dropout(.15),nn.Conv1d(48,48,5,padding=2),nn.GELU(),nn.Conv1d(48,32,5,padding=4,dilation=2),nn.GELU(),nn.Conv1d(32,1,1))
    def forward(self,a,p,r,m,d,t):
        context=super().forward(a,p,r,m,d,t)
        signal=a if self.condition!='rhythm_only' else torch.zeros_like(a)
        return context+self.local(signal.transpose(1,2)).squeeze(1)
