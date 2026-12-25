"""E2: score leave-one-peril-out runs against the standard run.

For each held-out peril P this reports macro-F1 on three building groups:
  original_test  P's buildings in the original test split. Scored by both the
                 standard model and the P-held-out model, so `f1_drop` compares
                 the same buildings and only training differs (controlled).
  heldout_all    Every eligible P building (data.splits.roles 'test').
  in_domain      Other perils' test buildings (roles 'in_domain_test').
`f1_gap` = in_domain - heldout_all, the proposal's version. It also reflects how
hard P is in itself, so read it alongside `f1_drop`. If a held-out file has no
in-domain predictions at all, that group is skipped and `f1_gap` is blank.

Prediction CSVs use the team format (building_id, label, pred_label, p_*, disaster,
peril_type); only building_id, label and pred_label are read. `label` must match
the table, which catches misaligned joins. One run's predictions may be split over
several files, joined with commas: wildfire=wf/predictions.csv,wf/in_domain_predictions.csv

Example:
  python georgia_part_d/experiments/e2_heldout.py --table /scratch/<netid>/xbd/buildings_slim.parquet \
      --standard std/predictions.csv --heldout wildfire=wf/predictions.csv \
      --out e2_results.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nancy_part_a'))
from data.config import LABELS  # noqa: E402
from data.splits import roles  # noqa: E402

CLASSES = ['no_damage', 'minor', 'major', 'destroyed']


def class_f1(y, p):
    """Per-class F1 and macro-F1 over the classes present in y (sklearn's labels=unique(y))."""
    f1, support = [], []
    for c in range(len(CLASSES)):
        tp = np.sum((y == c) & (p == c))
        denom = 2 * tp + np.sum((y != c) & (p == c)) + np.sum((y == c) & (p != c))
        f1.append(2 * tp / denom if denom else np.nan)
        support.append(int(np.sum(y == c)))
    present = [f for f, s in zip(f1, support) if s > 0]
    return float(np.mean(present)), f1, support


def eligible(table):
    """Usable buildings indexed by building_id, with numeric label `y`."""
    return (table.loc[table.usable_for_training.eq(True)]
            .set_index('building_id', drop=False)
            .assign(y=lambda t: t.damage.map(LABELS)))


def load_predictions(path, table):
    preds = pd.concat([pd.read_csv(p) for p in str(path).split(',')], ignore_index=True)
    missing_cols = {'building_id', 'label', 'pred_label'} - set(preds.columns)
    if missing_cols:
        raise ValueError(f'{path}: missing columns {sorted(missing_cols)}')
    if preds.building_id.duplicated().any():
        raise ValueError(f'{path}: duplicate building_id rows')
    if not preds.pred_label.isin(range(len(CLASSES))).all():
        raise ValueError(f'{path}: pred_label outside 0-{len(CLASSES) - 1}')
    preds = preds.set_index('building_id')
    known = preds.index.isin(table.index)
    if not known.all():
        raise ValueError(f'{path}: {int((~known).sum())} building_ids are not eligible buildings in the table')
    bad = preds.label != table.loc[preds.index, 'y']
    if bad.any():
        raise ValueError(f'{path}: {int(bad.sum())} rows have label != table damage (misaligned?)')
    return preds


def score(name, preds, ids, rows, **keys):
    absent = ids.difference(preds.index)
    if len(absent):
        raise ValueError(f'{name}: {len(absent)} required buildings have no prediction, e.g. {list(absent[:3])}')
    y = rows.loc[ids, 'y'].to_numpy()
    p = preds.loc[ids].to_numpy()
    macro, f1, support = class_f1(y, p)
    out = dict(keys, n=len(ids), macro_f1=macro)
    out.update({f'f1_{c}': f for c, f in zip(CLASSES, f1)})
    out.update({f'n_{c}': s for c, s in zip(CLASSES, support)})
    return out


def evaluate(table, standard, heldout):
    """table: slim table; standard: path; heldout: {peril: path}. Returns long results frame."""
    table = eligible(table)
    std = load_predictions(standard, table).pred_label
    results = []
    for peril, path in heldout.items():
        role = roles(table, peril)
        groups = {
            'original_test': table.index[(table.peril_type == peril) & (table.split == 'test')],
            'heldout_all': table.index[role == 'test'],
            'in_domain': table.index[role == 'in_domain_test'],
        }
        if groups['original_test'].empty:  # e.g. tornado: all tier3, so train-only
            raise ValueError(f'{peril} has no eligible buildings in the original test split; '
                             'the controlled f1_drop is undefined')
        held = load_predictions(path, table).pred_label
        if not groups['in_domain'].isin(held.index).any():  # partly covered still raises in score()
            print(f'{peril}: no in-domain predictions in {path}, so f1_gap is not computed', file=sys.stderr)
            del groups['in_domain']
        results.append(score(f'standard on {peril}', std, groups['original_test'], table,
                             peril=peril, group='original_test', model='standard'))
        for group, ids in groups.items():
            results.append(score(f'{peril}-held-out', held, ids, table,
                                 peril=peril, group=group, model='heldout'))
    return pd.DataFrame(results)


def summarize(results):
    f = results.set_index(['peril', 'group', 'model']).macro_f1
    rows = []
    for peril in results.peril.unique():
        r = dict(peril=peril,
                 n_original_test=int(results.query('peril == @peril and group == "original_test"').n.iloc[0]),
                 standard=f[peril, 'original_test', 'standard'],
                 heldout=f[peril, 'original_test', 'heldout'],
                 in_domain=f.get((peril, 'in_domain', 'heldout'), np.nan),
                 heldout_all=f[peril, 'heldout_all', 'heldout'])
        r['f1_drop'] = r['standard'] - r['heldout']
        r['f1_gap'] = r['in_domain'] - r['heldout_all']
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='buildings_slim.parquet')
    ap.add_argument('--standard', required=True, help='predictions CSV of the model trained on all perils')
    ap.add_argument('--heldout', action='append', required=True, metavar='PERIL=CSV',
                    help='predictions CSV (or CSV,CSV) of the model trained without PERIL; repeat per peril')
    ap.add_argument('--out', help='write per-group, per-class results CSV here')
    args = ap.parse_args(argv)
    heldout = dict(item.split('=', 1) for item in args.heldout)
    results = evaluate(pd.read_parquet(args.table), args.standard, heldout)
    if args.out:
        results.to_csv(args.out, index=False)
    print(summarize(results).to_string(index=False, float_format='%.3f'))


if __name__ == '__main__':
    main()
