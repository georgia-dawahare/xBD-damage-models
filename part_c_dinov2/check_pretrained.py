"""Verify the actual pretrained interface on synthetic pixels, not xBD accuracy."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torch import nn

from .data import PairTransform, sha256_file
from .model import PairedDINO
from .run import choose_device, seed_all, source_identity, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Choose a new report path')
    seed_all(2271)
    torch.set_num_threads(2)
    device = choose_device(args.device)
    identity = json.loads((args.model_path / 'model_revision.json').read_text())
    for name, digest in identity['files'].items():
        if sha256_file(args.model_path / name) != digest:
            raise ValueError(f'Changed model file: {name}')
    config = json.loads((args.model_path / 'preprocessor_config.json').read_text())
    transform = PairTransform(config['image_mean'], config['image_std'])
    before, after = transform(Image.new('RGB', (224, 224), (70, 100, 130)),
                              Image.new('RGB', (224, 224), (120, 100, 70)))
    model = PairedDINO.from_local(args.model_path).to(device)
    logits = model(before[None].to(device), after[None].to(device))
    # The arbitrary toy target only tests autograd wiring; it has no damage meaning.
    nn.CrossEntropyLoss()(logits, torch.tensor([0], device=device)).backward()
    checks = {
        'logits_shape_1_by_4': list(logits.shape) == [1, 4],
        'finite_logits': bool(torch.isfinite(logits).all()),
        'head_has_nonzero_gradient': any(p.grad is not None and bool(p.grad.abs().sum() > 0)
                                         for p in model.head.parameters()),
        'frozen_backbone_has_no_gradients': all(p.grad is None for p in model.backbone.parameters()),
    }
    if not all(checks.values()):
        raise RuntimeError(checks)
    report = {
        'purpose': 'Pretrained model interface/autograd verification; synthetic pixels, no xBD evaluation.',
        'device': str(device), 'torch': str(torch.__version__), 'pretrained': identity,
        'source': source_identity(), 'checks': checks,
        'hidden_size': model.backbone.config.hidden_size,
        'fused_width': model.head[0].normalized_shape[0],
        'backbone_parameters': sum(p.numel() for p in model.backbone.parameters()),
        'head_parameters': sum(p.numel() for p in model.head.parameters()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
