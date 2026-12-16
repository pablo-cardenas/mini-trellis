"""Dense approximation of TRELLIS Eq. 4. All arrays use XYZ ordering."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
from .attention import position_encoding, transformer


def centers_to_vertices(x):
    # (B,C,R,R,R) -> (B,C,R+1,R+1,R+1), average incident cells.
    return F.avg_pool3d(F.pad(x,(1,1,1,1,1,1),mode='replicate'),2,stride=1)


class MeshDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(8,128)
        self.transformer = transformer(2)
        self.reduce = nn.Linear(128,32)
        self.up = nn.Sequential(nn.Conv3d(33,32,3,padding=1),nn.SiLU(),
                                nn.ConvTranspose3d(32,24,4,2,1),nn.SiLU(),
                                nn.ConvTranspose3d(24,16,4,2,1),nn.SiLU(),
                                nn.Conv3d(16,16,3,padding=1),nn.SiLU())
        self.sdf = nn.Conv3d(16,1,1)
        self.flex = nn.Conv3d(16,24,1) # 21 raw cell weights + 3 cell-centered displacement proposals
        nn.init.zeros_(self.flex.weight); nn.init.zeros_(self.flex.bias)
        boundary = torch.zeros((65,)*3,dtype=torch.bool)
        boundary[[0,-1],:,:] = True; boundary[:,[0,-1],:] = True; boundary[:,:,[0,-1]] = True
        self.register_buffer('boundary',boundary,persistent=False)

    def forward(self, z, coords, valid, flexible=False):
        h = self.transformer(self.input(z)+position_encoding(coords), src_key_padding_mask=~valid)
        h = self.reduce(h)
        B = z.shape[0]
        idx = valid.nonzero(as_tuple=True)
        xyz = coords[idx].long()
        dense = h.new_zeros(B,16,16,16,33)
        dense[idx[0],xyz[:,0],xyz[:,1],xyz[:,2]] = torch.cat([h[idx],torch.ones_like(h[idx][:,:1])],-1)
        dense = dense.permute(0,4,1,2,3)
        x = self.up(dense)
        # Predict everywhere, including inactive interiors. Do not force them outside.
        sdf = centers_to_vertices(self.sdf(x))[:,0]
        sdf = torch.where(self.boundary, sdf.abs()+1e-4, sdf)
        # Support for sign-change regularizer: one coarse-cell halo around occupied cells.
        support = F.interpolate(F.max_pool3d(dense[:,32:33],3,1,1),scale_factor=4,mode='nearest')
        support = F.max_pool3d(F.pad(support,(1,1,1,1,1,1)),2,stride=1)[:,0].bool()
        result = {'sdf': sdf, 'support':support}
        if flexible:
            p = self.flex(x)
            result['weights'] = p[:,:21].permute(0,2,3,4,1)
            result['deform'] = (0.45/64)*centers_to_vertices(p[:,21:].tanh()).permute(0,2,3,4,1)
            result['deform'] = result['deform'].masked_fill(self.boundary[...,None],0)
        return result


def inactive_crossing_loss(sdf, support):
    # Penalize opposite-sign lattice neighbors if both are outside surface support.
    loss = sdf.new_zeros(())
    for dim in (1,2,3):
        a,b = sdf.narrow(dim,0,64),sdf.narrow(dim,1,64)
        outside = ~(support.narrow(dim,0,64)|support.narrow(dim,1,64))
        loss = loss + (F.relu(-a*b)*outside).mean()
    return loss / 3


class MeshExtractor:
    """Thin adapter to the official FlexiCubes implementation, not a reimplementation."""
    def __init__(self, device, repo='third_party/FlexiCubes', resolution=64):
        path = Path(repo).resolve()
        if not (path/'flexicubes.py').is_file():
            raise FileNotFoundError(f'Clone official FlexiCubes to {path} (see README)')
        sys.path.insert(0,str(path))
        from flexicubes import FlexiCubes
        self.fc = FlexiCubes(device=str(device))
        self.res = resolution
        self.vertices,self.cubes = self.fc.construct_voxel_grid(resolution)
        # Explicit mapping: never assume the library's vertex ordering.
        xyz = ((self.vertices+.5)*resolution).round().long()
        self.vertex_index = xyz[:,0]*(resolution+1)**2+xyz[:,1]*(resolution+1)+xyz[:,2]
        # Official cube order is XYZ row-major; map explicitly and verify for its topology routine.
        cell = xyz[self.cubes].amin(1)
        self.cell_index = cell[:,0]*resolution**2+cell[:,1]*resolution+cell[:,2]
        if not torch.equal(self.cell_index,torch.arange(resolution**3,device=device)):
            raise RuntimeError('Unexpected FlexiCubes cube order')

    def __call__(self, result, i=0, training=False):
        sdf = result['sdf'][i].reshape(-1).float()[self.vertex_index]
        vertices = self.vertices
        kwargs = {}
        if 'weights' in result:
            w = result['weights'][i].reshape(-1,21).float()[self.cell_index]
            kwargs = dict(beta_fx12=w[:,:12],alpha_fx8=w[:,12:20],gamma_f=w[:,20])
            vertices = vertices + result['deform'][i].reshape(-1,3).float()[self.vertex_index]
        return self.fc(vertices,sdf,self.cubes,self.res,training=training,**kwargs)


def mesh_loss(vertices, faces, target, n=1024):
    """Symmetric sampled-surface Chamfer (squared distances); differentiable w.r.t. vertices."""
    if not len(faces):
        return vertices.new_zeros(()) # SDF supervision still supplies gradients.
    tri = vertices[faces]
    area = torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)
    if area.sum() <= 0:
        return vertices.new_zeros(())
    idx = torch.multinomial(area.detach(),n,replacement=True)
    u = torch.rand(n,2,device=vertices.device)
    u = torch.where(u.sum(-1,keepdim=True)>1,1-u,u)
    t = tri[idx]
    points = t[:,0]+u[:,:1]*(t[:,1]-t[:,0])+u[:,1:]*(t[:,2]-t[:,0])
    target = target[torch.randperm(len(target),device=target.device)[:n]]
    d = torch.cdist(points.float(),target.float()).square()
    return d.min(0).values.mean()+d.min(1).values.mean()
