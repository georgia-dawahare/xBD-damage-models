"""Run a saved Siamese CNN on the original test split without the HPC crops.

Kyle's wildfire-held-out run saved predictions for wildfire only; E2's `f1_gap`
also needs that model's predictions on the other perils' test buildings. This
downloads the original test scenes from the public mirror (fetch_scenes.py),
cuts each building with Nancy's crop code, and applies Kyle's model and transform.

Needs kyle_part_b/requirements.txt plus torch, shapely and huggingface_hub (not the demo venv).
Downloads about 2 GB of scenes on the first run.

1. Check the setup: the standard model must reproduce Kyle's saved predictions.
  python georgia_part_d/experiments/cnn_test_predictions.py --table georgia_part_d/data/buildings_slim.parquet \
      --scenes georgia_part_d/data/test_scenes --weights kyle_part_b/best_model.pt \
      --compare kyle_part_b/predictions.csv
2. The held-out model (best_model.pt from Kyle's holdout_wildfire run).
  python georgia_part_d/experiments/cnn_test_predictions.py --table georgia_part_d/data/buildings_slim.parquet \
      --scenes georgia_part_d/data/test_scenes --weights kyle_part_b/heldout_wildfire/best_model.pt \
      --compare kyle_part_b/heldout_wildfire/predictions.csv --held-out-peril wildfire \
      --out kyle_part_b/heldout_wildfire/in_domain_predictions.csv
Then score both files with e2_heldout.py and e2_gap_ci.py.
"""
import argparse
import hashlib
import http.client
import io
import json
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'nancy_part_a'), str(ROOT / 'georgia_part_d/demo'), str(ROOT)]
from data.build_buildings import features  # noqa: E402
from data.config import CROP_SIZE, LABELS  # noqa: E402
from data.crop_utils import cut_pair, open_image  # noqa: E402
from e3_selective import PROBS  # noqa: E402
from fetch_scenes import PARTS, REPO, HttpParts  # noqa: E402

REVISION = '06007a00011e2b47e3d22e250c81d94b54c5aed8'  # the mirror revision the demo scenes came from
TOLERANCE = 0.01  # largest probability difference allowed by --compare; GPU rounding gave at most 0.0015


def fetch(scenes, out, workers=12):
    """Download each scene's two images and the pre-disaster outlines; finished files are kept."""
    from huggingface_hub import HfApi
    out.mkdir(parents=True, exist_ok=True)
    names = [f'{s}_{end}' for s in scenes for end in
             ('pre_disaster.png', 'post_disaster.png', 'pre_disaster.json')]
    todo = [n for n in names if not (out / n).exists()]
    if not todo:
        return
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    sizes = {f.rfilename: f.size for f in info.siblings}
    urls = [f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{p}' for p in PARTS]
    lengths = [sizes[p] for p in PARTS]

    def retry(action):
        for attempt in range(6):
            try:
                return action()
            except (OSError, http.client.HTTPException):  # timeouts, resets, short reads
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)

    def read_index():
        stream = io.BufferedReader(HttpParts(urls, lengths), buffer_size=1 << 20)
        return {i.filename: i for i in zipfile.ZipFile(stream).infolist()}

    index = retry(read_index)
    print(f'Index read; {len(todo)} files to fetch', flush=True)

    def get(name):
        member = index[f"hold/{'images' if name.endswith('.png') else 'labels'}/{name}"]

        def read():
            # The buffer covers the whole member, so it takes one request instead of several.
            size = member.compress_size + len(member.filename) + 1024
            stream = io.BufferedReader(HttpParts(urls, lengths), buffer_size=size)
            stream.seek(member.header_offset)
            head = stream.read(30)
            stream.seek(member.header_offset + 30 + sum(struct.unpack('<HH', head[26:30])))
            data = stream.read(member.compress_size)
            if member.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            if zlib.crc32(data) != member.CRC:
                raise OSError(f'{name}: checksum mismatch')
            return data

        data = retry(read)
        temp = out / (name + '.partial')
        temp.write_bytes(data)
        temp.replace(out / name)

    with ThreadPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(get, todo), 1):
            if k % 200 == 0 or k == len(todo):
                print(f'Fetched {k}/{len(todo)} files', flush=True)


def scene_crops(scene, ids, folder):
    """uint8 array (buildings, 2, H, W, 3), in the order of `ids`."""
    doc = json.loads((folder / f'{scene}_pre_disaster.json').read_text())
    outlines = {hashlib.sha256(f'{scene}:{uid}'.encode()).hexdigest()[:24]: f['wkt']
                for uid, f in features(doc).items()}
    images = [open_image(folder / f'{scene}_{when}_disaster.png') for when in ('pre', 'post')]
    return np.stack([np.stack([np.asarray(c) for c in cut_pair(*images, outlines[i], CROP_SIZE)]) for i in ids])


def predict(rows, folder, weights, batch=64):
    import torch
    from kyle_part_b.training import CLASS_NAMES, SiameseDamageCNN
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    if list(saved['class_names']) != list(CLASS_NAMES):
        raise ValueError(f"{weights}: unexpected class order {saved['class_names']}")
    print(f"{weights}: epoch {saved['epoch']}, validation macro-F1 {saved['validation_macro_f1']:.4f}, {device}", flush=True)
    model = SiameseDamageCNN()
    model.load_state_dict(saved['model_state_dict'])
    model.to(device).eval()
    groups = [(s, g.building_id.tolist()) for s, g in rows.groupby('scene_id')]
    found = {}
    with torch.inference_mode(), ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(scene_crops, *groups[0], folder)
        for k, (_, ids) in enumerate(groups, 1):
            crops = ahead.result()
            if k < len(groups):
                ahead = pool.submit(scene_crops, *groups[k], folder)
            for i in range(0, len(ids), batch):
                # Same arithmetic as Kyle's PairedTransform(training=False).
                x = torch.from_numpy(crops[i:i + batch]).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
                x = (x - 0.5) / 0.5
                p = model(x[:, 0], x[:, 1]).softmax(dim=1).cpu().numpy()
                found.update(zip(ids[i:i + batch], p))
            if k % 100 == 0 or k == len(groups):
                print(f'Predicted {k}/{len(groups)} scenes', flush=True)
    p = np.stack([found[i] for i in rows.building_id])
    out = pd.DataFrame({'building_id': rows.building_id.to_numpy(), 'label': rows.damage.map(LABELS).to_numpy(),
                        'pred_label': p.argmax(axis=1)})
    out[PROBS] = p
    out[['disaster', 'peril_type']] = rows[['disaster', 'peril_type']].to_numpy()
    return out


def compare(ours, path):
    both = ours.merge(pd.read_csv(path), on='building_id', suffixes=('', '_ref'), validate='one_to_one')
    if both.empty:
        raise ValueError(f'{path} shares no buildings with these predictions')
    if not (both.label == both.label_ref).all():
        raise ValueError(f'{path}: labels differ')
    gap = np.abs(both[PROBS].to_numpy() - both[[c + '_ref' for c in PROBS]].to_numpy()).max(axis=1)
    changed = int((both.pred_label != both.pred_label_ref).sum())
    print(f'Compared with {path}: {len(both)} shared buildings, {changed} predicted classes differ, '
          f'largest probability difference {gap.max():.2g} (median {np.median(gap):.2g})')
    if gap.max() > TOLERANCE:
        raise ValueError(f'{path}: predictions do not match; wrong weights or different crops?')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True)
    ap.add_argument('--scenes', required=True, type=Path, help='folder for the downloaded scenes')
    ap.add_argument('--weights', help='omit to only download')
    ap.add_argument('--compare', help='existing predictions CSV from the same weights; stops if they disagree')
    ap.add_argument('--held-out-peril', help="leave this peril's buildings out of --out (they are still compared)")
    ap.add_argument('--out')
    ap.add_argument('--limit', type=int, help='only this many scenes, spread over the split (for a quick check)')
    args = ap.parse_args(argv)
    table = pd.read_parquet(args.table)
    rows = table[table.usable_for_training.eq(True) & table.split.eq('test')]
    scenes = sorted(rows.scene_id.unique())
    if args.limit:
        scenes = scenes[::max(1, len(scenes) // args.limit)][:args.limit]
        rows = rows[rows.scene_id.isin(scenes)]
    print(f'{len(rows)} buildings in {len(scenes)} scenes', flush=True)
    fetch(scenes, args.scenes)
    if args.weights:
        ours = predict(rows, args.scenes, args.weights)
        if args.out:  # saved first, so a failed comparison does not lose the run
            ours[ours.peril_type != args.held_out_peril].to_csv(args.out, index=False)
        if args.compare:
            compare(ours, args.compare)


if __name__ == '__main__':
    main()
