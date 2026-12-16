# Mini-TRELLIS

Minimal, unconditional mesh generation for ShapeNet chairs, inspired by [TRELLIS](https://arxiv.org/html/2412.01506). This repository implements all four trainable models and the complete inference pipeline, **not pretrained weights**. It starts from your NPZ/ModernGL repository (commit `a1e92f8091a366af7f2ff0cd2d84cb4bb5c73c1e`). No dataset is bundled or downloaded. The original renderer and XYZ/OpenCV conventions are retained; Blender is not needed.

Read [DESIGN.md](DESIGN.md) for equations, architecture, tensor dimensions and deviations from the paper. Read [TESTING.md](TESTING.md) for verified results and integration checks. No information from the chat is needed to run the code.

## 1. Installation

Linux, Python 3.10 or 3.11, an RTX 4090 with 24 GB VRAM recommended. Install mutually compatible PyTorch and torchvision CUDA wheels using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then:

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate CUDA PyTorch/torchvision wheels in this environment first.
pip install -r requirements.txt
mkdir -p third_party
git clone https://github.com/nv-tlabs/FlexiCubes.git third_party/FlexiCubes
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

FlexiCubes is used directly from its official checkout (not rewritten). The integration targets `flexicubes.py`/`tables.py` and the official `construct_voxel_grid` and `__call__` APIs. DINOv2 ViT-S/14 is loaded by `torch.hub` from the official repository, using pretrained weights. The first feature run may download the model code/weights, **not ShapeNet**. For a local checkout use `--dino-repo /path/to/dinov2` (weights must still be accessible or cached). For reproducible environments record `git -C third_party/FlexiCubes rev-parse HEAD`, the DINOv2 revision and `pip freeze`.

ModernGL requires EGL/OpenGL 3.3. If EGL fails, check your graphics driver/container access to EGL (and Mesa software EGL on CPU hosts). Open3D is used for exact triangle-cell surface intersection and raycasting SDF queries.

## 2. Preprocess one chair using your original script

`preprocess.py` is byte-for-byte identical to the file in your uploaded repository. It uses `data/ShapeNet/objaverse_occ_v5_ids/*.npz`, reads `vertices` and `faces`, and processes the first five sorted files (`SOURCES[:5]`). There is no argparse interface in this file. The actual data were not included in the uploaded ZIP. Confirm that the directory contains only chairs.

If you already have complete geometry/render caches, **skip `preprocess.py`**. Its original behavior deletes and recreates each selected `output/<id>/` folder, including any derived feature/SDF files. To process exactly one mesh, optionally change the slice in your own copy to `SOURCES[:1]`.

```bash
# Only if you need to create the geometry and rendered images:
python preprocess.py
# Substitute an actual cache folder name for <id>:
python diagnostics.py geometry --chair 'output/<id>' --device cpu
python extract_features.py --chair 'output/<id>'
python compute_sdf.py
```

`extract_features.py` and `compute_sdf.py` read the existing geometry and renders, and write derived files into each mesh folder. Run them from the repository root. Settings such as device and open-mesh handling are variables at the top of each script.

The original rendering settings (24 flat gray views, 224×224 pixels, EGL, back-face culling enabled, saved world-to-camera matrices) are unchanged. Inspect your renders: flat colors give limited shading information; inconsistent face winding can affect visibility. Feature aggregation includes occluded points, as in the simple multiview projection scheme.

SDF generation is strict by default: the mesh must be watertight and winding-consistent after duplicate vertex merging, have both SDF signs, and positive boundary values. This does not rule out intersecting or nested components. If a mesh fails, inspect/repair it externally or exclude it. Setting `ALLOW_OPEN = True` at the top of `compute_sdf.py` permits approximate ray-parity signs for open meshes; it is not a repair algorithm and may produce incorrect topology. Avoid mixing unreliable fields into training. See `sdf_quality.txt`. Derived preprocessing continues past individual errors and returns nonzero if any failed; only complete caches are used by the corresponding training scripts.

Cache layout:

```
output/<id>/
  normalized.obj
  geometry.npz        # occupancy, coords, centers, vertices, faces, center, scale
  cameras.npz         # intrinsics, extrinsics, positions
  renders/000.png ... 023.png
  features.npy        # (L,384), float16
  sdf.npy             # (65,65,65), float32, negative inside
  surface_points.npy  # (4096,3), float32, for optional mesh refinement
  sdf_quality.txt
```

## 3. Verify FlexiCubes before training

```bash
python diagnostics.py sphere
python diagnostics.py sdf --chair 'output/<id>'
```

The first command constructs an analytical sphere field of radius 0.3 and checks the extracted vertex radius error. The second extracts a mesh directly from the cached chair SDF. Open the `diagnostics/sphere.obj` and `diagnostics/sdf.obj` files in your preferred mesh viewer; compare the latter with the normalized original mesh. If the SDF reconstruction is poor, do not train the VAE yet.

## 4. Overfit the structured latent VAE on one chair

```bash
python train.py --model slat_vae --limit 1 --epochs 300 --batch-size 1 --val-fraction 0 --save checkpoints/slat_one.pt
python diagnostics.py slat --chair 'output/<id>' --checkpoint checkpoints/slat_one.pt
```

This jointly trains the encoder and SDF decoder. The SDF head predicts a dense shared vertex lattice. During this initial stage no FlexiCubes extraction runs in the optimizer; the objective is near-surface-weighted truncated SDF L1 + KL + inactive-region sign-change penalty. The diagnostic mesh uses official default FlexiCubes weights and zero deformation. Inspect `diagnostics/slat.obj`, SDF MAE and sign metrics. Epoch counts are starting suggestions, not verified convergence schedules. The 4090 batch-size default is 1 for SLAT models; increase only after measuring GPU memory.

## 5. Train all four models on the full dataset

Only after the preceding diagnostics are satisfactory:

```bash
# If you need all meshes, change SOURCES[:5] to SOURCES in your own
# preprocess.py, then run it once. This overwrites selected cache folders.
python preprocess.py
python extract_features.py
python compute_sdf.py
python train.py --model slat_vae --epochs 100 --batch-size 1
python train.py --model structure_vae --epochs 100 --batch-size 16
```

Optionally refine the SLAT VAE **before** training SLAT Flow. This turns on per-cell interpolation/splitting parameters and shared vertex deformation, then trains with differentiable sampled surface Chamfer loss and FlexiCubes regularization in addition to the original loss.

```bash
python train.py --model slat_vae --init checkpoints/slat_vae.pt --flexible --mesh-weight 1 \
    --epochs 20 --batch-size 1 --save checkpoints/slat_refined.pt
python diagnostics.py slat --chair 'output/<id>' --checkpoint checkpoints/slat_refined.pt
```

Use one SLAT VAE consistently. For the default fixed decoder:

```bash
python train.py --model structure_flow --vae checkpoints/structure_vae.pt --epochs 100
python train.py --model slat_flow --vae checkpoints/slat_vae.pt --epochs 100
```

For the optional refined decoder, substitute `--vae checkpoints/slat_refined.pt` when training SLAT Flow and pass the same VAE to `generate.py`. Flow training freezes the selected VAE and samples its posterior on each batch; it does not train the VAE or change its checkpoint. If a VAE changes, retrain its flow. Default flow sampling is uniform time, Euler integration from 1 to 0. No conditioning images or class labels are needed.

Choose the trainer architecture with `--model structure_vae`, `structure_flow`, `slat_vae`, or `slat_flow`. Options include `--data`, `--limit`, `--batch-size`, `--epochs`, `--lr`, `--kl-weight`, `--device`, `--workers`, `--seed`, `--val-fraction`, `--save`, and `--init`. `--init` loads weights with a fresh optimizer, not an exact resume. By default a deterministic 10% holdout is used when there are at least two items. Each epoch prints training/validation metrics and atomically saves the latest checkpoint. Structure VAE evaluates IoU/Dice using a 0.5 probability threshold and posterior means in validation. Flow validation draws fresh times/noise. Flow models can train on different complete-cache subsets from the corresponding VAEs if preprocessing is incomplete; use the same complete cache set for a controlled experiment.

## 6. Generate new meshes

```bash
python generate.py --num 4 --steps 50 --seed 42
# With the refined decoder (and flow trained using that decoder's VAE):
python generate.py --slat-vae checkpoints/slat_refined.pt --num 4
```

Pipeline: Gaussian noise `(1,4,4,4,4)` → structure flow → structure VAE decoder → binary occupancy `(16,16,16)` → active indices `(L,3)` → fresh Gaussian noise `(1,L,8)` → SLAT flow (fixed coordinates) → SLAT mesh decoder → official FlexiCubes → OBJ.

`outputs/0000/` etc. contain `structure_latent.npy`, `occupancy_probability.npy`, `occupancy.npy`, `coords.npy`, `slat.npy`, `sdf.npy`, and `mesh.obj`. Flexible decoding also saves `weights.npy` and `deform.npy`. Empty occupancy or empty isosurfaces are explicitly reported, not replaced by fabricated meshes. Change `--threshold` or seed only for diagnosis; poor occupancy/empty surfaces indicate insufficient model quality. `--output` changes the destination directory. Generation requires all four trained checkpoints; none are included.

```
mini_trellis/
  preprocess.py           # Your original NPZ -> geometry and renders
  extract_features.py     # Existing renders -> DINOv2 voxel features
  compute_sdf.py          # Existing normalized geometry -> signed distances
  dataset.py              # cached tensors and padded batches
  models/
    attention.py          # shared positional/time encoding + Transformer
    structure_vae.py
    structure_flow.py
    slat_vae.py
    slat_flow.py
    mesh_decoder.py       # dense upsampling + official FlexiCubes adapter
  flow_matching.py
  train.py                # common minimal optimizer loop
  train.py                # Shared trainer; choose architecture with --model
  generate.py
  diagnostics.py
  requirements.txt
  README.md
  DESIGN.md
  TESTING.md
```

References: [TRELLIS paper](https://arxiv.org/html/2412.01506), [official TRELLIS code](https://github.com/microsoft/TRELLIS), [DINOv2](https://github.com/facebookresearch/dinov2), [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes).
