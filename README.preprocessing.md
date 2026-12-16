# Mini-TRELLIS — Stage 1

Minimal, unconditional mesh generation for ShapeNet chairs, inspired by [TRELLIS](https://arxiv.org/html/2412.01506). This archive is the initial repository, **not the complete trained or trainable pipeline**. The implementation stops at the first preprocessing stage, as requested in the incremental implementation plan. The mesh NPZ dataset is stored under `data/ShapeNet/objaverse_occ_v5_ids/`.

## Setup

Use Python 3.10 or 3.11 in a virtual environment. Rendering uses ModernGL and needs an available OpenGL 3.3 context; on headless systems, configure EGL or another supported standalone context backend. Blender is not required. PyTorch, DINOv2 and FlexiCubes are introduced in later stages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. Put the dataset in the project

The downloaded dataset is in `data/ShapeNet/objaverse_occ_v5_ids/`. Each `.npz` archive contains triangular mesh `vertices` and `faces`; preprocessing reads these directly. No conversion to OBJ is needed.

Configure options by editing the variables at the top of `preprocess.py`: `LIMIT` and `START_INDEX`. Then run:

```bash
python preprocess.py
```

Each NPZ archive must contain `vertices` with shape `(N,3)` and triangular `faces` with shape `(M,3)`. The script reads these archives directly.

## 2. Run geometry preprocessing on one real chair

Set `LIMIT = 1` and run:

```bash
python preprocess.py
```

Open `output/<mesh-id>/normalized.obj` and `geometry.npz`. If the source has inconsistent up axes, correct the dataset convention explicitly before proceeding. The implementation preserves the input XYZ axes, including the source orientation.

## 3. Render the mesh

ModernGL always renders 24 neutral-gray views through an EGL OpenGL context. Images are saved in `output/<mesh-id>/renders/`.

By default, one mesh is processed. Change `START_INDEX` to choose another mesh and set `LIMIT = 0` to process all meshes. Each run replaces prior output for selected meshes; there is no cache reuse.

## 4. Coordinate system

All arrays are in the same XYZ frame. For bounding box minimum a and maximum b,

```
c = (a + b) / 2
s = max(b - a)
v_normalized = 0.95 * (v - c) / s
v_original = v_normalized * s / 0.95 + c
```

Grid domain: `[-0.5, 0.5]^3`. Surface voxels are cells intersecting mesh triangles (Open3D), not filled interior voxels. Array order is `(x,y,z)`; for future PyTorch Conv3d treat D=x, H=y, W=z consistently. Index-to-center mapping: `p = (index + 0.5) / 16 - 0.5`.

Cameras lie on a deterministic Fibonacci sphere, radius 2, horizontal/vertical FOV 40 degrees (square image). World-to-camera E uses OpenCV axes (right, down, forward). For each point p,

```
p_camera = R @ p + t
q = K @ p_camera
u, v = q[:2] / q[2]
```

The intrinsic principal point is `(111.5,111.5)` using pixel-center coordinates. DINO aggregation is not implemented yet.

The ModernGL renderer uses the saved XYZ vertices, triangular faces, and camera matrices directly, avoiding implicit axis changes. OpenGL view coordinates flip camera Y and Z relative to the stored OpenCV camera convention.

## 5. Cache layout and shapes

```
output/<mesh-id>/
    normalized.obj
    geometry.npz
    cameras.npz
    renders/000.png ... 023.png
```

| NPZ key | Shape | Meaning |
|---|---|---|
| geometry/occupancy | (16,16,16) uint8 | surface indicator |
| geometry/coords | (L,3) int64 | active XYZ voxel indices |
| geometry/centers | (L,3) float32 | normalized XYZ centers |
| geometry/vertices | (V,3) float32 | normalized mesh |
| geometry/faces | (F,3) int64 | triangles |
| geometry/center | (3,) float64 | original bbox center |
| geometry/scale | scalar | original max side |
| geometry/normalization_factor | scalar | 0.95 |
| cameras/intrinsics | (24,3,3) float32 | K |
| cameras/extrinsics | (24,4,4) float32 | E |
| cameras/positions | (24,3) float32 | camera centers |

## 7. Next stages (not implemented)

1. Frozen official DINOv2 ViT-S/14: 24 RGB images, 224x224; 16x16 patch tokens per view, feature size 384; bilinear sampling and view aggregation -> `(L,384)`.
2. Official FlexiCubes sphere SDF check and ground-truth chair SDF. Fine lattice: 64^3 cells, 65^3 vertices. Decide SDF sign strategy after inspecting watertightness; do not silently treat open meshes as closed.
3. Structured latent VAE: four Transformer encoder blocks, width 128, four heads, FFN 256, 8-dimensional latent per active voxel. Padding masks. Discuss mesh decoder upsampling before implementing; default FlexiCubes weights and zero vertex deformations initially.
4. One-chair SLAT overfit, then multi-chair training.
5. Structure VAE: `(B,1,16,16,16)` -> `(B,4,4,4,4)` -> logits; Dice + KL.
6. Structure and SLAT rectified flow: `x_t=(1-t)*x_0+t*noise`, target `noise-x_0`, Euler integration from 1 to 0.
7. Complete inference and intermediate exports.

Training scripts and model modules are outside the scope of this preprocessing stage. No pretrained models or third-party code are bundled.

## References

- [TRELLIS paper](https://arxiv.org/html/2412.01506)
- [TRELLIS official voxelization](https://github.com/microsoft/TRELLIS/blob/main/dataset_toolkits/voxelize.py)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes)
