"""E2: 95% CIs for the wildfire f1_gap (in-domain minus held-out macro-F1) of the CNN and DINOv2, and their difference.

Scenes are resampled separately within the two building groups (2,000 draws). Both models use the same draws, so
their difference is paired. Uses only files in the repo plus the slim table; run with the demo venv:
  georgia_part_d/.venv/bin/python georgia_part_d/experiments/e2_gap_ci.py \
      --table georgia_part_d/data/buildings_slim.parquet --out georgia_part_d/results/e2_gap_ci.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from bootstrap import ci, f1_scores, scene_confusions  # noqa: E402
from e2_heldout import eligible, load_predictions, roles  # noqa: E402

KYLE = ROOT / 'kyle_part_b/heldout_wildfire'
HELDOUT = {'cnn': f"{KYLE / 'predictions.csv'},{KYLE / 'in_domain_predictions.csv'}",
           'dinov2': ROOT / 'georgia_part_d/DINOv2_E2/predictions/dinov2_heldout_wildfire.csv'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    table = eligible(pd.read_parquet(args.table))
    role = roles(table, 'wildfire')
    preds = {m: load_predictions(p, table).pred_label for m, p in HELDOUT.items()}
    rng = np.random.default_rng(2271)
    point, boot = dict.fromkeys(preds, 0), dict.fromkeys(preds, 0)
    for group, sign in (('in_domain_test', 1), ('test', -1)):
        ids = table.index[role == group]
        scene = pd.factorize(table.loc[ids, 'scene_id'])[0]
        n = scene.max() + 1
        draws = rng.multinomial(n, np.ones(n) / n, size=2000).astype(float)
        for m, p in preds.items():
            c = scene_confusions(scene, table.loc[ids, 'y'].to_numpy(), p.loc[ids].to_numpy())
            point[m] = point[m] + sign * np.nanmean(f1_scores(c.sum(0)))
            boot[m] = boot[m] + sign * np.nanmean(f1_scores(draws @ c), axis=-1)
    point['cnn_minus_dinov2'] = point['cnn'] - point['dinov2']
    boot['cnn_minus_dinov2'] = boot['cnn'] - boot['dinov2']
    out = pd.DataFrame([dict(peril='wildfire', model=m, f1_gap=point[m], **ci(boot[m])) for m in point])
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False, float_format='%.3f'))


if __name__ == '__main__':
    main()
