import math
import torch
from torch import nn

def sinusoidal(x, dim):
    """x (...), output (...,dim), even dim."""
    freq = torch.exp(-math.log(10000) * torch.arange(dim//2, device=x.device, dtype=torch.float32) / max(dim//2-1,1))
    angles = x.float()[...,None] * freq
    return torch.cat([angles.sin(),angles.cos()], dim=-1)


def position_encoding(coords):
    # 42 channels per axis, 2 trailing zeros -> width 128.
    p = sinusoidal(coords,42).flatten(-2)
    return torch.nn.functional.pad(p,(0,2))


def transformer(layers=4):
    block = nn.TransformerEncoderLayer(128,4,256,dropout=0,batch_first=True,norm_first=True,activation='gelu')
    return nn.TransformerEncoder(block,layers, norm=nn.LayerNorm(128), enable_nested_tensor=False)


