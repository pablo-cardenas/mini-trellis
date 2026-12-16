# Mathematical design and implementation decisions

This is a small mesh-only analogue of TRELLIS, not a reproduction of the published pretrained model. The original uses sparse window attention, 64^3 structured latents, 256^3 mesh cells, high-resolution ViT-L features, and a Gaussian reconstruction stage. Here we use ordinary self-attention, 16^3 coarse cells, 64^3 fine cells, ViT-S features, and joint supervised SDF training. Gaussian Splatting and radiance fields are deliberately omitted. The full two-stage latent rectified-flow factorization is retained.

## Geometry and coordinate convention

For mesh bounding box a,b let c=(a+b)/2 and s=max(b-a). Normalize vertices as v'=0.95(v-c)/s, preserving XYZ axes and proportions. The domain is [-0.5,0.5]^3. In all arrays axis order is x,y,z; PyTorch Conv3d uses D=x, H=y, W=z. Coarse cell (i,j,k) has center p=((i,j,k)+0.5)/16-0.5. A cell is active iff it intersects a mesh triangle (Open3D); no interior filling. `coords = argwhere(occupancy)` is lexicographically ordered. Original normalization metadata supports the inverse v=v'*s/0.95+c.

24 deterministic Fibonacci-sphere cameras have radius 2, FOV 40 degrees, z-up, and look toward origin. Saved camera intrinsics K have focal 224/(2 tan(20 degrees)) and principal point (111.5,111.5). World-to-camera E=[R|t;0|1] uses OpenCV x-right,y-down,z-forward. ModernGL uses diag(1,-1,-1,1)E and a projection matrix consistent with pixel centers and image row flip. Your source renderer was retained instead of Blender, as in the uploaded revision; back-face culling is enabled, exactly as in your original script. Neutral flat images emphasize silhouettes and lose shading cues.

## DINOv2 and feature aggregation (extract_features.py)

Input images (24,3,224,224) normalized with ImageNet RGB mean/std. Official frozen ViT-S/14 outputs normalized patch tokens `(V,256,384)`, excluding class token; reshape to `(V,384,16,16)` in row-column order. For each center p and view v:

```
p_cam = R_v p + t_v
q = K_v p_cam
(u,v) = q[:2]/q[2]
grid = 2*((u,v)+0.5)/224 - 1
```

Bilinear `grid_sample` with `align_corners=False` aligns patch centers (pixel 6.5,20.5,...). Its grid shape is `(V,L,1,2)`; samples are `(V,384,L,1)`. Average across valid in-frame positive-depth views to give `(L,384)`. No depth/occlusion filtering; points that are occluded still contribute features. This follows the simple multiview projection/aggregation concept in TRELLIS. Border sampling is used for in-frame pixels near image boundaries. Save float16, load float32 for training.

## SDF and mesh decoder (TRELLIS Eq. 4 approximation)

64^3 cells require 65^3 global vertices, not 64^3 independent samples. Vertex (i,j,k) position is (i,j,k)/64-0.5. Open3D raycasting computes distances with negative sign inside, positive outside. This assumes closed meshes without problematic intersections. Strict checks and opt-in approximate open-mesh signs are documented in README. Ground-truth fields are cached untruncated. Training targets are clipped to [-0.1,0.1] (TSDF), an explicit simplification to emphasize the zero level set.

A structured latent is a set of (p_i,z_i) with p_i integer active indices and z_i in R^8. The decoder does:

| Operation | Shape |
|---|---|
| Input padded SLAT | (B,Lmax,8) |
| Linear, add sinusoidal XYZ, 2 transformer blocks | (B,Lmax,128) |
| Linear | (B,Lmax,32) |
| Scatter valid tokens to dense grid, plus occupancy channel | (B,33,16,16,16) |
| Conv3d + two ConvTranspose3d stride-2 blocks | (B,16,64,64,64) |
| 1x1 SDF head at cell centers | (B,1,64,64,64) |
| Average incident cells via padded average-pool | (B,65,65,65) |

The dense convolutional approach is chosen for readability and to propagate information to inactive regions. It approximates the paper's per-active-voxel prediction of 4^3 fine cells. Instead of independently predicting eight SDF values for each fine cell and reconciling duplicates, the decoder predicts cell-centered values then averages the up to eight incident cells at each vertex. This yields exactly one SDF value per global vertex, shared by every neighboring cell; it is a more restrictive parameterization and may smooth thin parts. Boundary averaging replicates the adjacent cell and the outer boundary is forced positive (abs+1e-4), appropriate for normalized meshes with a margin. All lattice vertices are supervised, including inactive areas: surface occupancy alone cannot distinguish exterior from enclosed interior, so setting all inactive SDFs positive would introduce false internal surfaces. A one-coarse-cell dilated occupancy halo identifies the plausible surface band. Penalize opposite-sign neighboring lattice vertices when both lie outside this support, discouraging spurious surfaces without forcing interior signs. This is a soft regularizer, not a guarantee against extraneous components.

Initial extraction: use official `FlexiCubes.construct_voxel_grid(64)`, map returned vertex coordinates explicitly to XYZ flattened indices, then call official `FlexiCubes(vertices, sdf, cubes, 64)` with default weights and unchanged positions. No custom isosurface implementation. Do not differentiate mesh extraction in the initial supervised SDF training.

Optional refinement: add 21 raw per-cell parameters (12 beta edge weights, 8 alpha corner weights, 1 gamma split weight) and 3 per-cell displacement proposals. Use tanh to bound proposals, average them at shared lattice vertices, multiply by 0.45/64, force boundary displacement zero. Flexible parameters are initialized to zero; the official library transforms raw weights to its valid ranges (zero gamma raw is neutral 0.5, not identical to the default fixed gamma=1). The paper's 45 parameters correspond to 21 weights + 8*3 corner displacements; the implementation stores shared displacements instead. Arrays: weights `(B,64,64,64,21)`, deformations `(B,65,65,65,3)`. Use official training-mode extraction for differentiable splitting. Sample points on predicted mesh faces proportional to triangle area with detached sampling probabilities, then compare to cached GT surface samples using symmetric squared Chamfer (1024 points per surface). Gradients flow through sampled vertex positions, not discrete topology changes. Empty meshes contribute no Chamfer term; supervised SDF still supplies gradients and logs the nonempty mesh fraction. A FlexiCubes deviation regularizer and small parameter penalties are included. This simplified surface loss is not the original TRELLIS depth/normal differentiable rendering objective.

## Structure VAE

Input O `(B,1,16,16,16)`. Conv3d 1->32 stride 2 yields `(B,32,8,8,8)`, Conv3d 32->64 stride 2 yields `(B,64,4,4,4)`. Pointwise Conv3d gives 8 channels split into mu/logvar, each `(B,4,4,4,4)`. Sample z=mu+exp(logvar/2)*epsilon with epsilon standard normal. Decoder Conv3d 4->64 and two ConvTranspose3d layers 64->32->1 produce occupancy logits `(B,1,16,16,16)`. Soft Dice loss = 1 - (2 sum(p*O)+eps)/(sum(p)+sum(O)+eps), p=sigmoid(logits). Mean elementwise KL=0.5*(mu^2+exp(logvar)-1-logvar). Default KL weight 1e-4. Validation uses mu and hard occupancy p>=0.5 for IoU and Dice.

## Structured latent VAE

Input F `(B,Lmax,384)` and integer coordinates P `(B,Lmax,3)` with mask valid `(B,Lmax)`. Pad per batch, not globally. Linear 384->128, additive 3D sinusoidal position encoding (42 channels per axis, 21 sin/21 cos frequencies, 2 trailing zero channels). Four pre-norm Transformer encoder layers: width 128, 4 heads, FFN 256, GELU. Final linear 128->16 gives mu/logvar each `(B,Lmax,8)`. Reparameterize per valid voxel; zero padded tokens. Decoder preserves P, as above. `src_key_padding_mask=~valid` excludes padded keys; masked KL uses only valid tokens. The loss is weighted mean abs(predicted SDF - clipped GT), weight 5 within 2/64 of surface, 1 elsewhere, plus 1e-4 KL and inactive crossing regularizer (mean relu(-s_i*s_j) outside halo, over three axes). Optional mesh losses described above. Full dense supervision makes the model trainable without an auxiliary Gaussian decoder. No latent scaling; both flows use samples from the same raw VAE posterior distribution.

## Flow matching (both models)

Draw x0 from frozen VAE posterior, noise epsilon ~ N(0,I), t ~ Uniform[0,1]. Set xt=(1-t)x0+t epsilon, target velocity epsilon-x0. Minimize mean square prediction error. Time convention is TRELLIS paper Eq. 5. Euler backward integration from Gaussian x(1): x <- x - v_theta(x,t)/N for t=1,1-1/N,...,1/N. Use fresh noise for each stage. `flow_matching.py` provides both objective and sampler. Unlike the original's logit-normal time distribution, this implementation uses uniform t as a simple baseline.

Structure flow: input `(B,4,4,4,4)`, Conv3d 4->64, three residual blocks (GroupNorm, SiLU, Conv3d twice), sinusoidal time embedding + MLP added to each block, output `(B,4,4,4,4)`. Structure VAE decode gives logits, threshold at 0.5, extract active indices. The second flow uses a linear 8->128, additive coordinate and time embeddings, four Transformer layers (same width/heads/FFN as SLAT encoder), output `(B,Lmax,8)`. Coordinates are fixed along the entire probability path. Padded keys are masked in attention, padded velocities zeroed, and padded tokens excluded from loss and sampling updates. Each stage is unconditional except SLAT flow conditions on generated active geometry.

## Practical limitations

- No actual chairs were available to verify normalization orientation, watertightness, DINO feature quality or model convergence. No pretrained weights/checkpoints are supplied.
- 16^3 coarse voxel grid and 64^3 mesh cells are deliberately small; legs and thin structures may disappear. Flat gray renders and simple view averaging can lose local shape detail.
- Dense 64^3 convolution and quadratic token attention are simple but not asymptotically efficient. Batch size 1 and modest widths are intended for a 4090; actual peak memory and speed have not been benchmarked. No mixed-precision or distributed infrastructure.
- No mesh repair, texture synthesis, RF, Gaussian decoder, or specialized sparse attention. Optional FlexiCubes refinement uses sampled surface losses, not rendering losses. No quality claims until real chair reconstruction and generation are tested.
