"""Train a Mini-TRELLIS model by editing the settings below and running this file."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from dataset import ChairDataset, collate_slat
from flow_matching import flow_loss
from model_io import MODELS, load_model
from models.mesh_decoder import MeshExtractor, inactive_crossing_loss, mesh_loss
from models.structure_vae import dice_loss, kl_loss, occupancy_scores, sample


# Training configuration
MODEL = 'structure_vae'  # structure_vae, structure_flow, slat_vae, slat_flow
DATA_DIR = Path('output')
LIMIT = 0  # 0 means use all complete data
EPOCHS = 100
BATCH_SIZE = None  # Defaults to 1 for SLAT or 16 for structure models
LEARNING_RATE = 2e-4
KL_WEIGHT = 1e-4
DEVICE = 'cuda'
WORKERS = 0
SEED = 42
VALIDATION_FRACTION = 0.1
CHECKPOINT = None  # Defaults to checkpoints/<MODEL>.pt
INITIAL_WEIGHTS = None  # Optional checkpoint to initialize from
VAE_CHECKPOINT = None  # Required when MODEL is a flow model

# Optional SLAT decoder refinement
FLEXIBLE_DECODER = False
MESH_LOSS_WEIGHT = 0.0
FLEXICUBES_DIR = Path('third_party/FlexiCubes')


kind = MODEL
is_slat = kind.startswith('slat')
is_flow = kind.endswith('flow')
batch_size = BATCH_SIZE or (1 if is_slat else 16)
refine_mesh = kind == 'slat_vae' and MESH_LOSS_WEIGHT > 0
use_flexible_decoder = kind == 'slat_vae' and FLEXIBLE_DECODER

if EPOCHS < 1 or LIMIT < 0 or batch_size < 1:
    raise ValueError('EPOCHS, LIMIT, or BATCH_SIZE is invalid')
if not 0 <= VALIDATION_FRACTION < 1:
    raise ValueError('VALIDATION_FRACTION must be in [0, 1)')
if is_flow and not VAE_CHECKPOINT:
    raise ValueError('Set VAE_CHECKPOINT for flow training')
if kind == 'slat_vae' and MESH_LOSS_WEIGHT < 0:
    raise ValueError('MESH_LOSS_WEIGHT cannot be negative')
if use_flexible_decoder and MESH_LOSS_WEIGHT <= 0:
    raise ValueError('FLEXIBLE_DECODER requires a positive MESH_LOSS_WEIGHT')


torch.manual_seed(SEED)
device = torch.device(DEVICE)
dataset = ChairDataset(DATA_DIR, is_slat, LIMIT, mesh=refine_mesh)

validation_count = 0
if VALIDATION_FRACTION and len(dataset) > 1:
    validation_count = min(len(dataset) - 1,
                           max(1, round(len(dataset) * VALIDATION_FRACTION)))

if validation_count:
    train_set, validation_set = random_split(
        dataset,
        [len(dataset) - validation_count, validation_count],
        generator=torch.Generator().manual_seed(SEED),
    )
else:
    train_set, validation_set = dataset, None

loader_settings = {
    'batch_size': batch_size,
    'num_workers': WORKERS,
    'collate_fn': collate_slat if is_slat else None,
    'pin_memory': device.type == 'cuda',
}
train_loader = DataLoader(train_set, shuffle=True, **loader_settings)
validation_loader = (
    DataLoader(validation_set, **loader_settings) if validation_set is not None else None
)

if INITIAL_WEIGHTS:
    model, _ = load_model(kind, INITIAL_WEIGHTS, device)
else:
    model = MODELS[kind]().to(device)

vae = None
if is_flow:
    vae_kind = kind.replace('flow', 'vae')
    vae, _ = load_model(vae_kind, VAE_CHECKPOINT, device)
    vae.eval().requires_grad_(False)

mesh_extractor = MeshExtractor(device, FLEXICUBES_DIR) if refine_mesh else None
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
print(f'{kind}: {len(train_set)} train, {validation_count} validation, device={device}', flush=True)


def training_step(batch, training):
    """Compute one batch's loss and metrics for the selected architecture."""
    if is_slat:
        batch = {name: value.to(device) for name, value in batch.items()}
        features = batch['features']
        coords = batch['coords']
        valid = batch['valid']

        if is_flow:
            with torch.no_grad():
                mean, log_variance = vae.encode(features, coords, valid)
                latent = sample(mean, log_variance).masked_fill(~valid[..., None], 0)
            return {'loss': flow_loss(model, latent, coords, valid)}

        if training:
            decoded, mean, log_variance = model(features, coords, valid, use_flexible_decoder)
        else:
            mean, log_variance = model.encode(features, coords, valid)
            decoded = model.decode(mean, coords, valid, use_flexible_decoder)

        target_sdf = batch['sdf'].clamp(-0.1, 0.1)
        predicted_sdf = decoded['sdf']
        surface_weight = 1 + 4 * (target_sdf.abs() < 2 / 64).float()
        reconstruction_loss = (surface_weight * (predicted_sdf - target_sdf).abs()).mean()
        latent_loss = kl_loss(mean, log_variance, valid)
        crossing_loss = inactive_crossing_loss(predicted_sdf, decoded['support'])
        total_loss = reconstruction_loss + KL_WEIGHT * latent_loss + crossing_loss

        predicted_inside = predicted_sdf < 0
        target_inside = target_sdf < 0
        union = (predicted_inside | target_inside).sum().clamp_min(1)
        metrics = {
            'loss': total_loss,
            'weighted_sdf_l1': reconstruction_loss,
            'sdf_mae': (predicted_sdf - target_sdf).abs().mean(),
            'kl': latent_loss,
            'outside': crossing_loss,
            'sign_accuracy': (predicted_inside == target_inside).float().mean(),
            'inside_iou': (predicted_inside & target_inside).sum().float() / union,
        }

        if refine_mesh:
            chamfer_losses = []
            regularizers = []
            nonempty_meshes = 0
            for item in range(len(features)):
                vertices, faces, regularizer = mesh_extractor(decoded, item, training=training)
                nonempty_meshes += int(len(faces) > 0)
                chamfer_losses.append(mesh_loss(vertices, faces, batch['points'][item]))
                regularizers.append(
                    regularizer.mean() if regularizer.numel() else predicted_sdf.new_zeros(())
                )

            chamfer_loss = torch.stack(chamfer_losses).mean()
            total_loss = total_loss + MESH_LOSS_WEIGHT * chamfer_loss
            total_loss = total_loss + 0.01 * torch.stack(regularizers).mean()
            if use_flexible_decoder:
                total_loss = total_loss + 1e-5 * decoded['weights'].square().mean()
                total_loss = total_loss + 0.01 * decoded['deform'].square().mean()

            metrics.update({
                'loss': total_loss,
                'chamfer': chamfer_loss,
                'nonempty_mesh_fraction': predicted_sdf.new_tensor(
                    nonempty_meshes / len(features)
                ),
            })
        return metrics

    occupancy = batch.to(device)
    if is_flow:
        with torch.no_grad():
            mean, log_variance = vae.encode(occupancy)
            latent = sample(mean, log_variance)
        return {'loss': flow_loss(model, latent)}

    if training:
        logits, mean, log_variance = model(occupancy)
    else:
        mean, log_variance = model.encode(occupancy)
        logits = model.decode(mean)

    reconstruction_loss = dice_loss(logits, occupancy)
    latent_loss = kl_loss(mean, log_variance)
    iou, dice = occupancy_scores(logits, occupancy)
    return {
        'loss': reconstruction_loss + KL_WEIGHT * latent_loss,
        'recon': reconstruction_loss,
        'kl': latent_loss,
        'iou': iou,
        'dice': dice,
    }


def run_epoch(loader, training):
    """Run one training or validation epoch and return averaged metrics."""
    model.train(training)
    metric_totals = {}
    item_count = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch_items = len(batch['coords']) if is_slat else len(batch)
            if training:
                optimizer.zero_grad(set_to_none=True)

            metrics = training_step(batch, training)
            loss = metrics['loss']
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()

            for name, value in metrics.items():
                metric_totals[name] = metric_totals.get(name, 0) + float(value.detach()) * batch_items
            item_count += batch_items

    return {name: total / item_count for name, total in metric_totals.items()}


checkpoint_path = Path(CHECKPOINT or f'checkpoints/{kind}.pt')
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

for epoch_number in range(1, EPOCHS + 1):
    train_metrics = run_epoch(train_loader, training=True)
    validation_metrics = (
        run_epoch(validation_loader, training=False) if validation_loader is not None else None
    )
    print(
        f'Epoch {epoch_number}: train={train_metrics}'
        + (f' | validation={validation_metrics}' if validation_metrics is not None else ''),
        flush=True,
    )

    temporary_checkpoint = checkpoint_path.with_suffix('.tmp.pt')
    torch.save({
        'kind': kind,
        'model': model.state_dict(),
        'epoch': epoch_number,
        'flexible': use_flexible_decoder,
        'train_metrics': train_metrics,
        'val_metrics': validation_metrics,
    }, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)
