"""Visualize geometry, verify FlexiCubes on a sphere or cached SDF, reconstruct VAEs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from models.mesh_decoder import MeshExtractor
from generate import export_mesh
from model_io import load_model
from models.structure_vae import occupancy_scores


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['geometry','sphere','sdf','structure','slat'])
    p.add_argument('--chair',type=Path,help='One output/<chair-id> cache directory')
    p.add_argument('--checkpoint')
    p.add_argument('--flexicubes',default='third_party/FlexiCubes')
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path,default=Path('diagnostics'))
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.mode!='sphere' and a.chair is None:
        p.error('--chair required')
    device = torch.device(a.device)
    if a.mode=='geometry':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        with np.load(a.chair/'geometry.npz') as g,np.load(a.chair/'cameras.npz') as cam:
            centers = g['centers']; K,E = cam['intrinsics'],cam['extrinsics']
            fig = plt.figure(figsize=(12,6))
            ax = fig.add_subplot(1,2,1,projection='3d'); ax.scatter(*centers.T,s=3); ax.set_box_aspect((1,1,1)); ax.set(xlim=(-.5,.5),ylim=(-.5,.5),zlim=(-.5,.5),title='Active voxel centers')
            ax = fig.add_subplot(1,2,2)
            with Image.open(a.chair/'renders/000.png') as im: ax.imshow(im)
            q = (centers@E[0,:3,:3].T+E[0,:3,3])@K[0].T
            uv = q[:,:2]/q[:,2:]
            ax.scatter(*uv.T,s=2,alpha=.45,c='red'); ax.set_title('Projection (occluded voxels included)'); ax.axis('off')
            fig.savefig(a.output/'geometry.png',dpi=150); plt.close(fig)
        return
    if a.mode=='structure':
        model,_ = load_model('structure_vae',a.checkpoint,device); model.eval()
        with np.load(a.chair/'geometry.npz') as g: x = torch.from_numpy(g['occupancy']).float()[None,None].to(device)
        logits = model.decode(model.encode(x)[0]); scores = occupancy_scores(logits,x)
        print('IoU, Dice:',[float(s) for s in scores]); np.save(a.output/'reconstructed_occupancy.npy',(logits[0,0]>=0).cpu().numpy())
        return
    fc = MeshExtractor(device,a.flexicubes)
    if a.mode=='sphere':
        axis = torch.linspace(-.5,.5,65,device=device)
        xyz = torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1)
        result = {'sdf':(xyz.norm(dim=-1)-.3)[None]}
    elif a.mode=='sdf':
        result = {'sdf':torch.from_numpy(np.load(a.chair/'sdf.npy'))[None].to(device)}
    else:
        model,ckpt = load_model('slat_vae',a.checkpoint,device); model.eval()
        with np.load(a.chair/'geometry.npz') as g: c = torch.from_numpy(g['coords']).long()[None].to(device)
        f = torch.from_numpy(np.load(a.chair/'features.npy')).float()[None].to(device)
        m = torch.ones(c.shape[:2],dtype=torch.bool,device=device)
        result = model.decode(model.encode(f,c,m)[0],c,m,ckpt.get('flexible',False))
        gt = torch.from_numpy(np.load(a.chair/'sdf.npy')).to(device).clamp(-.1,.1)
        print('SDF MAE:',float((result['sdf'][0]-gt).abs().mean()),'Sign accuracy:',float(((result['sdf'][0]<0)==(gt<0)).float().mean()))
    v,f,_ = fc(result)
    if a.mode=='sphere':
        assert len(f)>0 and torch.isfinite(v).all()
        error = (v.norm(dim=-1)-.3).abs().mean().item()
        print(f'Sphere radius MAE: {error:.6f}'); assert error<.01
    export_mesh(a.output/f'{a.mode}.obj',v,f)
    np.save(a.output/f'{a.mode}_sdf.npy',result['sdf'][0].cpu().numpy())
    print(f'{len(v)} vertices, {len(f)} faces')


if __name__=='__main__':
    main()
