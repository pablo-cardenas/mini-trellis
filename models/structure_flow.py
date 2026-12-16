import torch
from torch import nn
from .attention import sinusoidal


class StructureFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,64))
        self.input = nn.Conv3d(4,64,3,padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GroupNorm(8,64),nn.SiLU(),nn.Conv3d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv3d(64,64,3,padding=1)) for _ in range(3)])
        self.output = nn.Conv3d(64,4,3,padding=1)

    def forward(self,x,t):
        h = self.input(x)
        time = self.time(sinusoidal(t*1000,64))[:,:,None,None,None]
        for block in self.blocks:
            h = h+block(h+time)
        return self.output(h)
