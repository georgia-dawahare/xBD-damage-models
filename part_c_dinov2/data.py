"""Reuse Member A's eligibility and split rules; add paired preprocessing."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from nancy_part_a.data.config import LABELS
from nancy_part_a.data.dataset import XBDataset
from nancy_part_a.data.splits import roles


class PairTransform:
    def __init__(self, mean, std, augment=False):
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        if self.mean.shape != (3, 1, 1) or self.std.shape != (3, 1, 1) or (self.std <= 0).any():
            raise ValueError("Expected three channel means and positive standard deviations")
        self.augment = augment

    def __call__(self, before, after):
        if before.size != (224, 224) or after.size != (224, 224):
            raise ValueError("Expected the shared 224x224 crops")
        # Apply the SAME random spatial operations to both dates.
        if self.augment:
            for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if torch.rand(()).item() < 0.5:
                    before, after = before.transpose(operation), after.transpose(operation)
        tensors = []
        for image in (before, after):
            tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
            tensors.append((tensor - self.mean) / self.std)
        return tuple(tensors)


def make_dataset(root, split, preprocessing, held_out_peril=None, augment=False):
    return XBDataset(root, split=split, held_out_peril=held_out_peril,
                     transform=PairTransform(**preprocessing, augment=augment), with_meta=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_table(root, held_out_peril=None):
    """Metadata checks only; class weights and model selection never use test labels."""
    root = Path(root)
    table = pd.read_parquet(root / 'buildings_slim.parquet')
    if not table.building_id.is_unique or table.building_id.isna().any():
        raise ValueError("Building IDs must be unique and present")
    if not pd.api.types.is_bool_dtype(table.usable_for_training) or table.usable_for_training.isna().any():
        raise ValueError("usable_for_training must be Boolean without missing values")
    if not set(table.split).issubset({'train', 'validation', 'test'}):
        raise ValueError("Unexpected project split")
    usable = table.loc[table.usable_for_training].copy()
    if not usable.damage.isin(LABELS).all() or usable[['scene_id', 'peril_type', 'before_path', 'after_path']].isna().any().any():
        raise ValueError("Usable rows must have known labels, scene, peril and crop paths")
    usable['role'] = roles(usable, held_out_peril)
    if (usable.groupby('scene_id').role.nunique() > 1).any():
        raise ValueError("A scene occurs in multiple experiment splits")
    if held_out_peril and usable.loc[usable.role.isin(['train', 'validation']), 'peril_type'].eq(held_out_peril).any():
        raise ValueError("Held-out peril leaked into train or validation")
    counts = usable.groupby(['role', 'damage']).size().unstack(fill_value=0)
    return {
        'table_sha256': sha256_file(root / 'buildings_slim.parquet'),
        'preparation_sha256': sha256_file(root / 'preparation.json'),
        'retained_rows': len(table), 'usable_rows': len(usable),
        'held_out_peril': held_out_peril,
        'counts': {role: {label: int(n) for label, n in row.items()} for role, row in counts.iterrows()},
        'limits': 'Scene IDs checked; geographic overlap and all image contents are not audited.',
    }


def class_weights(frame, mode):
    if mode == 'none':
        return None
    labels = frame.damage.map(LABELS).to_numpy()
    counts = np.bincount(labels, minlength=4)
    if (counts == 0).any():
        raise ValueError("Inverse-square-root weighting needs all four classes in training")
    weights = torch.tensor(1 / np.sqrt(counts), dtype=torch.float32)
    return weights / weights.mean()
