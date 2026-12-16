"""Extract frozen DINOv2 ViT-S/14 features for each rendered mesh."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

OUTPUT_DIR = Path('output')
DINO_REPO = 'facebookresearch/dinov2'  # or a local official DINOv2 checkout path
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
VIEW_BATCH = 8
VIEWS = 24
IMAGE_SIZE = 224
FEATURE_SIZE = 384

model = torch.hub.load(DINO_REPO, 'dinov2_vits14', trust_repo=True).eval().to(DEVICE)
model.requires_grad_(False)
mean = torch.tensor([.485, .456, .406], device=DEVICE)[None, :, None, None]
std = torch.tensor([.229, .224, .225], device=DEVICE)[None, :, None, None]

for output in sorted(path.parent for path in OUTPUT_DIR.glob('*/geometry.npz')):
    with np.load(output / 'geometry.npz') as geometry, np.load(output / 'cameras.npz') as cameras:
        centers = torch.from_numpy(geometry['centers']).to(DEVICE)
        K = torch.from_numpy(cameras['intrinsics']).to(DEVICE)
        E = torch.from_numpy(cameras['extrinsics']).to(DEVICE)

    patch_batches = []
    with torch.inference_mode():
        for start in range(0, VIEWS, VIEW_BATCH):
            images = []
            for view in range(start, min(start + VIEW_BATCH, VIEWS)):
                with Image.open(output / 'renders' / f'{view:03d}.png') as image:
                    images.append(np.asarray(image.convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255)
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(DEVICE)
            tokens = model.forward_features((x - mean) / std)['x_norm_patchtokens']
            if tokens.shape[1:] != (256, FEATURE_SIZE):
                raise RuntimeError(f'Expected ViT-S/14 patch features, got {tokens.shape}')
            patch_batches.append(tokens.float().transpose(1, 2).reshape(-1, FEATURE_SIZE, 16, 16))

        patches = torch.cat(patch_batches)
        camera_points = torch.einsum('vij,lj->vli', E[:, :3, :3], centers) + E[:, None, :3, 3]
        projected = torch.einsum('vij,vlj->vli', K, camera_points)
        uv = projected[..., :2] / projected[..., 2:].clamp_min(1e-8)
        visible = ((camera_points[..., 2] > 0) & (uv >= -0.5).all(-1) & (uv < IMAGE_SIZE - 0.5).all(-1))
        if (visible.sum(0) == 0).any():
            raise RuntimeError(f'A voxel is outside all camera views: {output}')
        grid = 2 * (uv + 0.5) / IMAGE_SIZE - 1
        grid = torch.where(visible[..., None], grid, torch.zeros_like(grid))
        sampled = F.grid_sample(patches, grid[:, :, None, :], mode='bilinear',
                                padding_mode='border', align_corners=False)
        sampled = sampled[..., 0].transpose(1, 2)
        features = (sampled * visible[..., None]).sum(0) / visible.sum(0)[:, None]

    temporary = output / 'features.tmp.npy'
    np.save(temporary, features.cpu().numpy().astype(np.float16))
    temporary.replace(output / 'features.npy')
    print(f'{output}: saved features {tuple(features.shape)}')
