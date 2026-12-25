"""All models read the same clean table; they receive two pictures and a label."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from .config import LABELS, SLIM_TABLE
from .splits import roles

class XBDataset(Dataset):
    def __init__(self, root, split='train', held_out_peril=None, sample_only=False, transform=None, with_meta=False):
        self.root = Path(root)
        table = pd.read_parquet(self.root/SLIM_TABLE)
        selected = (roles(table, held_out_peril) == split) & table.usable_for_training
        if sample_only: selected &= table.is_sample
        self.frame = table.loc[selected].reset_index(drop=True)
        if self.frame.empty: raise ValueError(f'No buildings for requested group: {split}')
        self.transform = transform
        self.with_meta = with_meta
        self.size = json.loads((self.root/'preparation.json').read_text())['crop_settings']['size']

    def __len__(self): return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        images = []
        for path in (row.before_path, row.after_path):
            with Image.open(self.root/path) as im: images.append(im.convert('RGB'))
        if any(im.size != (self.size,self.size) for im in images):
            raise ValueError(f'Wrong crop dimensions for {row.building_id}')
        if self.transform: before, after = self.transform(*images)
        else:
            before, after = [torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255 for im in images]
        result = (before, after, LABELS[row.damage])
        return (*result, {'building_id': row.building_id}) if self.with_meta else result
