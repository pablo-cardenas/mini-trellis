"""Generate unconditional chairs from the four trained checkpoints."""
import argparse
from pathlib import Path
import numpy as np
import torch
import trimesh
from model_io import load_model
from models.mesh_decoder import MeshExtractor
from flow_matching import euler_sample


def export_mesh(path,v,f):
    if len(f):
        trimesh.Trimesh(vertices=v.detach().cpu().numpy(),faces=f.detach().cpu().numpy(),process=False).export(path)
    else:
        # Explicit empty OBJ rather than silently fabricating geometry.
        path.write_text('# Empty isosurface: inspect predicted SDF\n')
        print(f'WARNING: empty mesh: {path}')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for kind in ('structure_vae','structure_flow','slat_vae','slat_flow'):
        p.add_argument('--'+kind.replace('_','-'),default=f'checkpoints/{kind}.pt')
    p.add_argument('--flexicubes',default='third_party/FlexiCubes')
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--num',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    a = p.parse_args()
    if not 0<a.threshold<1 or a.num<1 or a.steps<1:
        p.error('Invalid threshold/num/steps')
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    sv,_ = load_model('structure_vae',a.structure_vae,device)
    sf,_ = load_model('structure_flow',a.structure_flow,device)
    lv,ckpt = load_model('slat_vae',a.slat_vae,device)
    lf,_ = load_model('slat_flow',a.slat_flow,device)
    for model in (sv,sf,lv,lf):
        model.eval()
    extractor = MeshExtractor(device,a.flexicubes)
    for i in range(a.num):
        out = a.output/f'{i:04d}'; out.mkdir(parents=True,exist_ok=True)
        # Remove stale generated artifacts if a previous run used this output path.
        for name in ('coords.npy','slat.npy','sdf.npy','weights.npy','deform.npy','mesh.obj'):
            (out/name).unlink(missing_ok=True)
        z = euler_sample(sf,torch.randn(1,4,4,4,4,device=device),a.steps)
        prob = sv.decode(z)[0,0].sigmoid()
        occ = prob>=a.threshold
        coords = occ.nonzero()
        np.save(out/'structure_latent.npy',z[0].cpu().numpy())
        np.save(out/'occupancy_probability.npy',prob.cpu().numpy())
        np.save(out/'occupancy.npy',occ.cpu().numpy().astype(np.uint8))
        np.save(out/'coords.npy',coords.cpu().numpy())
        if not len(coords):
            print(f'WARNING {out}: empty occupancy, no mesh generated; try another seed')
            continue
        c = coords[None]; mask = torch.ones((1,len(coords)),device=device,dtype=torch.bool)
        z = euler_sample(lf,torch.randn(1,len(coords),8,device=device),a.steps,c,mask)
        result = lv.decode(z,c,mask,ckpt.get('flexible',False))
        np.save(out/'slat.npy',z[0].cpu().numpy())
        for key in ('sdf','weights','deform'):
            if key in result:
                np.save(out/f'{key}.npy',result[key][0].cpu().numpy())
        v,f,_ = extractor(result)
        export_mesh(out/'mesh.obj',v,f)
        print(f'{out}: {len(coords)} voxels, {len(v)} vertices, {len(f)} triangles')


if __name__=='__main__':
    main()
