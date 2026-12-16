"""Compute signed-distance grids for every preprocessed mesh."""
from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
import warnings

OUTPUT_DIR = Path('output')
FINE = 64
ALLOW_OPEN = False  # Approximate ray-parity signs for non-watertight meshes
SAMPLES = 4096

for output in sorted(path.parent for path in OUTPUT_DIR.glob('*/geometry.npz')):
    try:
        with np.load(output / 'geometry.npz') as geometry:
            mesh = trimesh.Trimesh(vertices=geometry['vertices'], faces=geometry['faces'], process=True)
        watertight = mesh.is_watertight and mesh.is_winding_consistent
        if not watertight and not ALLOW_OPEN:
            raise ValueError('non-watertight or inconsistent winding; inspect/repair mesh or explicitly enable ALLOW_OPEN')
        if not watertight:
            warnings.warn(f'{output}: using approximate ray-parity signs')

        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
        axis = np.linspace(-0.5, 0.5, FINE + 1, dtype=np.float32)
        points = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
        chunks = [scene.compute_signed_distance(o3d.core.Tensor(chunk), nsamples=3).numpy()
                  for chunk in np.array_split(points.reshape(-1, 3), 16)]
        values = np.concatenate(chunks).reshape((FINE + 1,) * 3)
        if not np.isfinite(values).all() or not values.min() < 0 < values.max():
            raise ValueError('invalid or empty signed-distance field')
        boundary = np.concatenate([values[0].ravel(), values[-1].ravel(),
                                   values[:, 0].ravel(), values[:, -1].ravel(),
                                   values[:, :, 0].ravel(), values[:, :, -1].ravel()])
        if np.any(boundary <= 0):
            if not ALLOW_OPEN:
                raise ValueError('nonpositive boundary SDF; inspect mesh/signs')
            warnings.warn(f'{output}: nonpositive boundary SDF')

        surface_points, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
        for filename, array in (('surface_points.npy', surface_points.astype(np.float32)),
                                ('sdf.npy', values.astype(np.float32))):
            temporary = output / filename.replace('.npy', '.tmp.npy')
            np.save(temporary, array)
            temporary.replace(output / filename)
        quality = ('watertight and winding-consistent\n' if watertight else
                   'approximate ray parity on open/inconsistent mesh\n')
        (output / 'sdf_quality.txt').write_text(quality)
        print(f'{output}: saved SDF {values.shape} and {SAMPLES} surface points')
    except Exception as error:
        print(f'FAILED {output}: {error}', flush=True)
