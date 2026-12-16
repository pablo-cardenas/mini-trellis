import torch
from torch import nn


def sample(mu, logvar):
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


def kl_loss(mu, logvar, valid=None):
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    return kl.mean() if valid is None else kl[valid].mean()


class StructureVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(1,32,4,2,1), nn.SiLU(), nn.Conv3d(32,64,4,2,1), nn.SiLU(), nn.Conv3d(64,8,1))
        self.decoder = nn.Sequential(nn.Conv3d(4,64,3,padding=1), nn.SiLU(), nn.ConvTranspose3d(64,32,4,2,1), nn.SiLU(), nn.ConvTranspose3d(32,1,4,2,1))

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-12, 8)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(sample(mu, logvar)), mu, logvar


def dice_loss(logits, target):
    p, y = logits.sigmoid().flatten(1), target.flatten(1)
    return 1 - ((2*(p*y).sum(1)+1e-6)/(p.sum(1)+y.sum(1)+1e-6)).mean()


def occupancy_scores(logits, target):
    p, y = logits.flatten(1) >= 0, target.flatten(1).bool()
    inter = (p & y).sum(1).float()
    union = (p | y).sum(1)
    total = p.sum(1)+y.sum(1)
    return ((inter+1e-6)/(union+1e-6)).mean(), ((2*inter+1e-6)/(total+1e-6)).mean()
