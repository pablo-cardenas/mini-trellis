import torch
from torch import nn
from .structure_vae import sample
from .mesh_decoder import MeshDecoder


from .attention import position_encoding, transformer


class SLATVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(384,128)
        self.encoder = transformer()
        self.stats = nn.Linear(128,16)
        self.decoder = MeshDecoder()

    def encode(self, features, coords, valid):
        h = self.encoder(self.input(features)+position_encoding(coords), src_key_padding_mask=~valid)
        mu, logvar = self.stats(h).chunk(2,-1)
        return mu.masked_fill(~valid[...,None],0), logvar.clamp(-12,8).masked_fill(~valid[...,None],0)

    def decode(self, z, coords, valid, flexible=False):
        return self.decoder(z,coords,valid,flexible)

    def forward(self, features, coords, valid, flexible=False):
        mu, logvar = self.encode(features,coords,valid)
        z = sample(mu,logvar).masked_fill(~valid[...,None],0)
        return self.decode(z,coords,valid,flexible), mu, logvar
