"""E1: architecture comparison. Per-class F1 and macro-F1 (4 classes) for several
models' predictions on the same buildings.

--pair A B adds a paired comparison of two of the models, written as three CSVs:
  PREFIX_classes.csv    per-class F1 and macro-F1 of A and B, and B - A with a 95% CI
  PREFIX_hazards.csv    macro-F1 of A and B on each hazard type, and B - A with a 95% CI
  PREFIX_agreement.csv  how often A and B agree, are both wrong, or wrong alone
CIs resample test scenes (2,000 draws, seed 2271), with both models scored on the same draws. Per
hazard, only that hazard's scenes are resampled. With 5 or fewer scenes the interval means little.

Example:
  python georgia_part_d/experiments/e1_compare.py --table /scratch/<netid>/xbd/buildings_slim.parquet \
      --predictions cnn=cnn/predictions.csv dinov2=dinov2/predictions.csv --out e1.csv \
      --pair cnn dinov2 --pair-out e1_cnn_dinov2
"""
import argparse

import numpy as np
import pandas as pd

from bootstrap import ci, f1_scores, scene_confusions, scene_weights
from e2_heldout import CLASSES, class_f1, eligible, load_predictions


def compare(table, predictions):
    """predictions: {name: path}. All files must cover the same buildings, so the scores are comparable."""
    table = eligible(table)
    loaded = {name: load_predictions(path, table) for name, path in predictions.items()}
    ids = {name: set(p.index) for name, p in loaded.items()}
    first = next(iter(ids.values()))
    if any(s != first for s in ids.values()):
        raise ValueError('prediction files cover different buildings: ' +
                         ', '.join(f'{n}={len(s)}' for n, s in ids.items()))
    rows = []
    for name, p in loaded.items():
        macro, f1, support = class_f1(table.loc[p.index, 'y'].to_numpy(), p.pred_label.to_numpy())
        rows.append(dict(model=name, n=len(p), macro_f1=macro, **{f'f1_{c}': f for c, f in zip(CLASSES, f1)},
                         **{f'n_{c}': s for c, s in zip(CLASSES, support)}))
    return pd.DataFrame(rows)


def pair(table, predictions, a, b):
    """Paired comparison of models a and b: (per-class frame, per-hazard frame, agreement dict). Differences are b - a."""
    table = eligible(table)
    pa, pb = (load_predictions(predictions[m], table).pred_label for m in (a, b))
    if set(pa.index) != set(pb.index):
        raise ValueError(f'{a} and {b} cover different buildings')
    ids = pa.index
    y, pa, pb = table.loc[ids, 'y'].to_numpy(), pa.to_numpy(), pb.loc[ids].to_numpy()

    def scores(mask):
        """Point and bootstrap per-class F1 of a and b on the buildings in mask."""
        scene, W = scene_weights(table, ids[mask])
        c = [scene_confusions(scene, y[mask], p[mask]) for p in (pa, pb)]
        return scene.max() + 1, [f1_scores(x.sum(0)) for x in c], [f1_scores(W @ x) for x in c]

    _, (fa, fb), (ba, bb) = scores(np.ones(len(ids), bool))
    classes = [dict(score=f'f1_{c}', **{a: fa[i], b: fb[i], 'diff': fb[i] - fa[i]}, **ci(bb[:, i] - ba[:, i]))
               for i, c in enumerate(CLASSES)]
    classes.append(dict(score='macro_f1', **{a: np.nanmean(fa), b: np.nanmean(fb), 'diff': np.nanmean(fb) - np.nanmean(fa)},
                        **ci(np.nanmean(bb, -1) - np.nanmean(ba, -1))))

    hazards = []
    peril = table.loc[ids, 'peril_type'].to_numpy()
    for h in pd.Series(peril).value_counts().index:
        mask = peril == h
        scenes, (fa, fb), (ba, bb) = scores(mask)
        hazards.append(dict(peril=h, n=int(mask.sum()), scenes=int(scenes), damaged_share=float(np.mean(y[mask] > 0)),
                            **{a: np.nanmean(fa), b: np.nanmean(fb), 'diff': np.nanmean(fb) - np.nanmean(fa)},
                            **ci(np.nanmean(bb, -1) - np.nanmean(ba, -1))))

    ra, rb = pa == y, pb == y
    agreement = dict(n=len(y), agree=int(np.sum(pa == pb)), both_right=int(np.sum(ra & rb)),
                     both_wrong=int(np.sum(~ra & ~rb)), both_wrong_same_class=int(np.sum(~ra & ~rb & (pa == pb))),
                     **{f'errors_{a}': int(np.sum(~ra)), f'errors_{b}': int(np.sum(~rb)),
                        f'only_{a}_wrong': int(np.sum(~ra & rb)), f'only_{b}_wrong': int(np.sum(ra & ~rb))},
                     oracle_accuracy=float(np.mean(ra | rb)))
    return pd.DataFrame(classes), pd.DataFrame(hazards), agreement


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='buildings_slim.parquet')
    ap.add_argument('--predictions', nargs='+', required=True, metavar='NAME=CSV')
    ap.add_argument('--out', help='write results CSV here')
    ap.add_argument('--pair', nargs=2, metavar=('A', 'B'), help='paired comparison of two of the models (B - A)')
    ap.add_argument('--pair-out', metavar='PREFIX', help='write PREFIX_classes/_hazards/_agreement.csv')
    args = ap.parse_args(argv)
    table = pd.read_parquet(args.table)
    predictions = dict(p.split('=', 1) for p in args.predictions)
    results = compare(table, predictions)
    if args.out:
        results.to_csv(args.out, index=False)
    print(results.to_string(index=False, float_format='%.3f'))
    if args.pair:
        classes, hazards, agreement = pair(table, predictions, *args.pair)
        if args.pair_out:
            classes.to_csv(f'{args.pair_out}_classes.csv', index=False)
            hazards.to_csv(f'{args.pair_out}_hazards.csv', index=False)
            pd.DataFrame([agreement]).to_csv(f'{args.pair_out}_agreement.csv', index=False)
        for frame in (classes, hazards, pd.DataFrame([agreement])):
            print('\n' + frame.to_string(index=False, float_format='%.3f'))


if __name__ == '__main__':
    main()
