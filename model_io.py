"""Model constructors and checkpoint loading shared by training and inference."""
from models.structure_vae import StructureVAE
from models.structure_flow import StructureFlow
from models.slat_vae import SLATVAE
from models.slat_flow import SLATFlow

MODELS = {'structure_vae': StructureVAE, 'structure_flow': StructureFlow,
          'slat_vae': SLATVAE, 'slat_flow': SLATFlow}


def load_model(kind, path, device):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['kind'] != kind:
        raise ValueError(f'Expected {kind}, got {checkpoint["kind"]}')
    model = MODELS[kind]().to(device)
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint
