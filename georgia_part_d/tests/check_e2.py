"""Toy-data checks for e2_heldout.py. Run: python georgia_part_d/tests/check_e2.py (no GPU, no real data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import e2_heldout as e2  # noqa: E402

DAMAGE = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']


def toy_table():
    rows = []
    for peril in ('fire', 'wind'):
        for split in ('train', 'validation', 'test'):
            for i, dmg in enumerate(DAMAGE * 2):
                rows.append(dict(building_id=f'{peril}-{split}-{i}', peril_type=peril, split=split,
                                 damage=dmg, usable_for_training=True))
    rows.append(dict(building_id='unusable', peril_type='fire', split='test',
                     damage='un-classified', usable_for_training=False))
    return pd.DataFrame(rows)


def write_preds(path, table, wrong=()):
    usable = table[table.usable_for_training]
    y = usable.damage.map(e2.LABELS)
    pred = np.where(usable.building_id.isin(wrong), (y + 1) % 4, y)
    probs = np.eye(4)[pred]
    pd.DataFrame(dict(building_id=usable.building_id, label=y, pred_label=pred,
                      p_no_damage=probs[:, 0], p_minor=probs[:, 1], p_major=probs[:, 2],
                      p_destroyed=probs[:, 3], disaster='toy', peril_type=usable.peril_type)
                 ).to_csv(path, index=False)  # team predictions.csv format


def expect_error(fn, text):
    try:
        fn()
    except ValueError as err:
        assert text in str(err), err
    else:
        raise AssertionError(f'expected ValueError containing {text!r}')


def main():
    # 1. F1 agrees with sklearn, including a class absent from y.
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 500), rng.integers(0, 4, 500)
    try:
        from sklearn.metrics import f1_score
        assert np.isclose(e2.class_f1(y, p)[0], f1_score(y, p, labels=np.unique(y), average='macro'))
        print('ok: macro-F1 matches sklearn')
    except ImportError:
        print('skip: sklearn not installed')

    table = toy_table()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        std, held = tmp / 'std.csv', tmp / 'held.csv'
        write_preds(std, table)
        # Held-out model gets every fire *test* building wrong, everything else right.
        fire_test = table.building_id[(table.peril_type == 'fire') & (table.split == 'test')]
        write_preds(held, table, wrong=set(fire_test) - {'unusable'})

        res = e2.evaluate(table, std, {'fire': held})
        s = e2.summarize(res).iloc[0]
        assert s.n_original_test == 8 and s.standard == 1 and s.heldout == 0 and s.f1_drop == 1, s
        assert s.in_domain == 1, s
        # heldout_all = 24 fire buildings (train+val+test), 8 wrong; each class 4 right / 2 wrong.
        n_all = res.query('group == "heldout_all"').n.item()
        assert n_all == 24, n_all
        assert np.isclose(s.heldout_all, 2 / 3) and np.isclose(s.f1_gap, 1 / 3), s
        assert res.query('group == "in_domain"').n.item() == 8  # wind test only
        print('ok: groups and drop/gap on toy data')

        # A file with only the held-out peril still gives the drop; the gap is blank. Partial coverage is an error.
        only_fire = pd.read_csv(held).query('peril_type == "fire"')
        only_fire.to_csv(tmp / 'only_fire.csv', index=False)
        res = e2.evaluate(table, std, {'fire': tmp / 'only_fire.csv'})
        s = e2.summarize(res).iloc[0]
        assert s.f1_drop == 1 and np.isclose(s.heldout_all, 2 / 3) and np.isnan(s.in_domain) and np.isnan(s.f1_gap), s
        assert 'in_domain' not in set(res.group)
        pd.read_csv(held).query('building_id != "wind-test-0"').to_csv(tmp / 'partial.csv', index=False)
        expect_error(lambda: e2.evaluate(table, std, {'fire': tmp / 'partial.csv'}), 'no prediction')
        pd.read_csv(held).query('peril_type != "fire"').to_csv(tmp / 'rest.csv', index=False)
        split = e2.evaluate(table, std, {'fire': f"{tmp / 'only_fire.csv'},{tmp / 'rest.csv'}"})
        pd.testing.assert_frame_equal(split, e2.evaluate(table, std, {'fire': held}))
        expect_error(lambda: e2.load_predictions(f'{held},{held}', e2.eligible(table)), 'duplicate')
        print('ok: held-out file without in-domain predictions, and one run split over two files')

        # 2. Validation catches bad inputs.
        bad = pd.read_csv(std)
        bad['label'] = bad['label'].mask(bad.index == 0, (bad['label'] + 1) % 4)  # corrupt row 0's label
        bad.to_csv(tmp / 'bad.csv', index=False)
        expect_error(lambda: e2.evaluate(table, tmp / 'bad.csv', {'fire': held}), 'misaligned')
        pd.read_csv(held).iloc[1:].to_csv(tmp / 'short.csv', index=False)
        expect_error(lambda: e2.evaluate(table, std, {'fire': tmp / 'short.csv'}), 'no prediction')
        extra = pd.concat([pd.read_csv(std), pd.DataFrame(dict(building_id=['unusable'], pred_label=[0]))])
        extra.to_csv(tmp / 'extra.csv', index=False)
        expect_error(lambda: e2.evaluate(table, tmp / 'extra.csv', {'fire': held}), 'not eligible')
        expect_error(lambda: e2.evaluate(table, std, {'quake': held}), 'Peril absent')
        train_only = pd.concat([table, pd.DataFrame([dict(building_id='twister-0', peril_type='twister',
                                                          split='train', damage='no-damage', usable_for_training=True)])])
        expect_error(lambda: e2.evaluate(train_only, std, {'twister': held}), 'no eligible buildings in the original test')
        pd.read_csv(std).drop(columns='label').to_csv(tmp / 'nolabel.csv', index=False)
        expect_error(lambda: e2.evaluate(table, tmp / 'nolabel.csv', {'fire': held}), "missing columns ['label']")
        print('ok: input validation')

        # 3. CLI end to end.
        table.to_parquet(tmp / 'slim.parquet')
        e2.main(['--table', str(tmp / 'slim.parquet'), '--standard', str(std),
                 '--heldout', f'fire={held}', '--out', str(tmp / 'out.csv')])
        assert len(pd.read_csv(tmp / 'out.csv')) == 4
        print('ok: CLI')


if __name__ == '__main__':
    main()
