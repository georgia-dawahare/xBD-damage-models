"""Toy-data checks for e4_two_class.py. Run: python georgia_part_d/tests/check_e4.py (no GPU, no real data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import e4_two_class as e4  # noqa: E402
from check_e2 import toy_table  # noqa: E402
from e2_heldout import LABELS  # noqa: E402

# (true, predicted, count) on 48 toy buildings, 12 per class.
ERRORS = [(1, 2, 3), (2, 1, 2),  # minor <-> major: severity
          (3, 2, 1),             # destroyed -> major: severity
          (0, 1, 4), (3, 0, 2)]  # crosses undamaged/damaged: boundary


def toy_predictions(table):
    usable = table[table.usable_for_training]
    y = usable.damage.map(LABELS).to_numpy()
    pred = y.copy()
    for true, wrong, count in ERRORS:
        idx = np.flatnonzero((y == true) & (pred == y))[:count]
        pred[idx] = wrong
    return pd.DataFrame(dict(building_id=usable.building_id, label=y, pred_label=pred))


def main():
    table = toy_table()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = tmp / 'preds.csv'
        toy_predictions(table).to_csv(path, index=False)

        s, m = e4.evaluate(table, path)
        assert (s['n'], s['errors_4'], s['errors_severity'], s['errors_boundary'], s['errors_minor_major']) == (48, 12, 6, 6, 5), s
        assert np.isclose(s['accuracy_4'], 36 / 48) and np.isclose(s['accuracy_2'], 42 / 48), s
        assert np.isclose(s['share_severity'], 6 / 12) and np.isclose(s['share_minor_major'], 5 / 12), s
        # Damaged: tp 34, fp 4, fn 2. Undamaged: tp 8, fp 2, fn 4.
        assert np.isclose(s['f1_damaged'], 68 / 74), s
        assert np.isclose(s['macro_f1_2'], (68 / 74 + 16 / 22) / 2), s
        assert m.to_numpy().sum() == 48 and m.loc['true_minor', 'pred_major'] == 3 and m.loc['true_destroyed', 'pred_no_damage'] == 2
        print('ok: error split, 2-class accuracy and F1 match hand counts')

        # Boundary errors: 4 no damage -> minor (false alarms) and 2 destroyed -> no damage (missed damage).
        assert (s['errors_no_minor'], s['missed_damage'], s['false_alarm'], s['destroyed_as_no_damage']) == (4, 2, 4, 2), s
        print('ok: no damage <-> minor, missed damage and false alarms match hand counts')

        # 12 toy scenes of 4 buildings each.
        df = toy_predictions(table)
        table['scene_id'] = table.building_id.str.rsplit('-', n=1).str[0] + table.building_id.str[-1:].map(
            lambda i: '' if not i.isdigit() else ('a' if int(i) < 4 else 'b'))
        rows = table.set_index('building_id')
        ids, y, p = pd.Index(df.building_id), df.label.to_numpy(), df.pred_label.to_numpy()
        bands = e4.rate_ci(rows, ids, y, p)
        points = dict(rate_total=12 / 48, rate_boundary=6 / 48, rate_minor_major=5 / 48, rate_other=1 / 48)
        for k, (lo, hi) in bands.items():
            assert lo <= points[k] <= hi, (k, lo, points[k], hi)
        assert all(v == (0, 0) for v in e4.rate_ci(rows, ids, y, y).values())
        print('ok: error-rate CIs contain the point rates and are [0, 0] with no errors')

        try:
            from sklearn.metrics import f1_score
            df = toy_predictions(table)
            yb, pb = (df.label > 0).astype(int), (df.pred_label > 0).astype(int)
            assert np.isclose(s['f1_damaged'], f1_score(yb, pb))
            assert np.isclose(s['macro_f1_2'], f1_score(yb, pb, average='macro'))
            print('ok: 2-class F1 matches sklearn')
        except ImportError:
            print('skip: sklearn not installed')

        perfect, _ = e4.ablation(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3]))
        assert perfect['errors_4'] == 0 and np.isnan(perfect['share_severity'])
        print('ok: no errors gives NaN shares, not a crash')

        table.to_parquet(tmp / 'slim.parquet')
        e4.main(['--table', str(tmp / 'slim.parquet'), '--predictions', str(path), '--out', str(tmp / 'out.csv'), '--ci'])
        out = pd.read_csv(tmp / 'out.csv')
        assert out.errors_minor_major.item() == 5 and out.rate_total_lo.item() <= 0.25 <= out.rate_total_hi.item()
        print('ok: CLI')


if __name__ == '__main__':
    main()
