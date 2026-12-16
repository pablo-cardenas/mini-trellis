from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class ChairDataset(Dataset):
    def __init__(self, root='output', slat=False, limit=0, mesh=False):
        required = ['geometry.npz'] + (['features.npy','sdf.npy'] if slat else []) + (['surface_points.npy'] if mesh else [])
        self.paths = [p for p in sorted(Path(root).glob('*')) if p.is_dir() and all((p/f).is_file() for f in required)]
        self.paths = self.paths[:limit or None]
        if not self.paths:
            raise ValueError(f'No complete caches in {root} for {required}')
        self.slat,self.mesh = slat,mesh

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        p = self.paths[i]
        with np.load(p/'geometry.npz') as g:
            occ = torch.from_numpy(g['occupancy']).float()[None]
            if not self.slat:
                return occ
            coords = torch.from_numpy(g['coords']).long()
        features = torch.from_numpy(np.load(p/'features.npy')).float()
        sdf = torch.from_numpy(np.load(p/'sdf.npy')).float()
        if not len(coords) or coords.shape != (len(coords),3) or features.shape != (len(coords),384) or sdf.shape != (65,65,65):
            raise ValueError(f'Invalid cache shapes in {p}')
        if not torch.isfinite(features).all() or not torch.isfinite(sdf).all() or ((coords<0)|(coords>=16)).any():
            raise ValueError(f'Invalid cache values in {p}')
        out = {'coords':coords,'features':features,'sdf':sdf}
        if self.mesh:
            out['points'] = torch.from_numpy(np.load(p/'surface_points.npy')).float()
        return out


def collate_slat(items):
    coords = pad_sequence([x['coords'] for x in items],batch_first=True)
    lengths = torch.tensor([len(x['coords']) for x in items])
    out = {'coords':coords,'features':pad_sequence([x['features'] for x in items],batch_first=True),
           'valid':torch.arange(coords.shape[1])[None,:]<lengths[:,None], 'sdf':torch.stack([x['sdf'] for x in items])}
    if 'points' in items[0]:
        out['points'] = torch.stack([x['points'] for x in items])
    return out
