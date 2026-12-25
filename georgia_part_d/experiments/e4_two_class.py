"""E4: two-class ablation. Collapse damage to undamaged (no-damage) vs damaged
(minor, major, destroyed) and measure how much of the 4-class error disappears.

The 4-class pred_label is collapsed, not re-thresholded, so both views score the
same predictions. Every 4-class error is exactly one of:
  boundary  undamaged <-> damaged. These remain as the 2-class errors.
  severity  damaged predicted as the wrong damaged level. These vanish in 2-class.
minor_major counts the severity errors between minor and major, the confusion
the xBD paper (Gupta et al. 2019, sec. 7.4) expects most models to make.
no_minor counts the boundary errors between no damage and minor. The boundary errors
split into missed_damage (damaged predicted undamaged) and false_alarm (undamaged
predicted damaged); destroyed_as_no_damage is the part of missed_damage that is
destroyed. Shares are fractions of all 4-class errors.

--ci adds scene-bootstrap 95% CIs (2,000 draws, seed 2271) for the misclassification
rate and its parts, each as a share of all buildings: rate_total, rate_boundary,
rate_minor_major and rate_other (the remaining severity errors).

Example:
  python georgia_part_d/experiments/e4_two_class.py --table /scratch/<netid>/xbd/buildings_slim.parquet \
      --predictions dinov2/predictions.csv --out e4_dinov2.csv
"""
import argparse

import numpy as np
import pandas as pd

from bootstrap import ci, scene_confusions, scene_weights
from e2_heldout import CLASSES, class_f1, eligible, load_predictions


def error_parts(m):
    """Errors in confusion matrices m (..., 4, 4; rows = true): all, damaged vs. not, and minor <-> major."""
    total = m.sum((-2, -1)) - np.trace(m, axis1=-2, axis2=-1)
    boundary = m[..., 0, 1:].sum(-1) + m[..., 1:, 0].sum(-1)
    return total, boundary, m[..., 1, 2] + m[..., 2, 1]


def ablation(y, p):
    """y, p: 4-class labels (0 = no damage). Returns (summary dict, 4x4 confusion matrix)."""
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(m, (y, p), 1)  # rows = true, columns = predicted
    errors, boundary, minor_major = map(int, error_parts(m))
    severity = errors - boundary  # errors among minor, major and destroyed
    yb, pb = (y > 0).astype(int), (p > 0).astype(int)
    macro4, _, _ = class_f1(y, p)
    macro2, f1_2, _ = class_f1(yb, pb)  # classes 2-3 have no support, so macro covers 0 and 1
    summary = dict(
        n=len(y),
        accuracy_4=float(np.mean(y == p)), macro_f1_4=macro4,
        accuracy_2=float(np.mean(yb == pb)), macro_f1_2=macro2, f1_damaged=f1_2[1],
        errors_4=errors, errors_boundary=boundary, errors_severity=severity,
        errors_minor_major=minor_major,
        errors_no_minor=int(m[0, 1] + m[1, 0]),
        missed_damage=int(m[1:, 0].sum()), false_alarm=int(m[0, 1:].sum()),
        destroyed_as_no_damage=int(m[3, 0]),
        share_severity=severity / errors if errors else np.nan,
        share_minor_major=minor_major / errors if errors else np.nan,
    )
    return summary, pd.DataFrame(m, index=[f'true_{c}' for c in CLASSES], columns=[f'pred_{c}' for c in CLASSES])


def rate_ci(table, ids, y, p):
    """95% CIs for the misclassification rate and its parts (shares of all buildings), split by error_parts as in
    ablation(): {'rate_total': (lo, hi), 'rate_boundary': ..., 'rate_minor_major': ..., 'rate_other': ...}."""
    scene, W = scene_weights(table, ids)
    b = (W @ scene_confusions(scene, y, p)).reshape(-1, 4, 4)  # B resampled confusion matrices
    n = b.sum((1, 2))
    total, boundary, minor_major = (v / n for v in error_parts(b))
    parts = dict(rate_total=total, rate_boundary=boundary, rate_minor_major=minor_major,
                 rate_other=total - boundary - minor_major)
    return {k: tuple(ci(v).values()) for k, v in parts.items()}


def evaluate(table, predictions):
    table = eligible(table)
    preds = load_predictions(predictions, table)
    return ablation(table.loc[preds.index, 'y'].to_numpy(), preds.pred_label.to_numpy())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='buildings_slim.parquet')
    ap.add_argument('--predictions', required=True, help='team-format predictions.csv')
    ap.add_argument('--out', help='write the one-row summary CSV here')
    ap.add_argument('--ci', action='store_true', help='add scene-bootstrap 95%% CIs for the error rates')
    args = ap.parse_args(argv)
    table = pd.read_parquet(args.table)
    summary, matrix = evaluate(table, args.predictions)
    if args.ci:
        rows = eligible(table)
        preds = load_predictions(args.predictions, rows)
        bands = rate_ci(rows, preds.index, rows.loc[preds.index, 'y'].to_numpy(), preds.pred_label.to_numpy())
        for k, (lo, hi) in bands.items():
            summary[f'{k}_lo'], summary[f'{k}_hi'] = lo, hi
    if args.out:
        pd.DataFrame([summary]).to_csv(args.out, index=False)
    print(matrix.to_string(), end='\n\n')
    for key, value in summary.items():
        print(f'{key:20s} {value:.3f}' if isinstance(value, float) else f'{key:20s} {value}')


if __name__ == '__main__':
    main()
