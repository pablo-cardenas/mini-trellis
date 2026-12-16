from torch import nn
from .attention import sinusoidal, position_encoding, transformer


class SLATFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(8,128)
        self.time = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128))
        self.transformer = transformer()
        self.output = nn.Linear(128,8)

    def forward(self,x,t,coords,valid):
        h = self.input(x)+position_encoding(coords)+self.time(sinusoidal(t*1000,128))[:,None,:]
        h = self.transformer(h,src_key_padding_mask=~valid)
        return self.output(h).masked_fill(~valid[...,None],0)
