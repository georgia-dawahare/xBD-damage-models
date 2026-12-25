"""Toy-data checks for e1_compare.py. Run: python georgia_part_d/tests/check_e1.py (no GPU, no real data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import e1_compare as e1  # noqa: E402
from check_e2 import expect_error, toy_table, write_preds  # noqa: E402


def main():
    table = toy_table()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_preds(tmp / 'perfect.csv', table)
        usable = table[table.usable_for_training]
        minor = set(usable.building_id[usable.damage == 'minor-damage'])  # 12 minor buildings, all predicted major
        write_preds(tmp / 'nominor.csv', table, wrong=minor)
        res = e1.compare(table, {'perfect': tmp / 'perfect.csv', 'nominor': tmp / 'nominor.csv'}).set_index('model')
        assert res.loc['perfect', 'macro_f1'] == 1.0 and res.loc['perfect', 'n'] == 48
        # nominor: minor F1 0; major has 12 right + 12 false positives -> 24/36; others 1.
        assert np.isclose(res.loc['nominor', 'f1_minor'], 0) and np.isclose(res.loc['nominor', 'f1_major'], 24 / 36)
        assert np.isclose(res.loc['nominor', 'macro_f1'], (1 + 0 + 24 / 36 + 1) / 4)
        assert res.loc['nominor', 'n_minor'] == 12
        print('ok: per-class and macro F1 match hand counts')

        write_preds(tmp / 'fewer.csv', table[table.building_id != 'fire-test-0'])
        expect_error(lambda: e1.compare(table, {'a': tmp / 'perfect.csv', 'b': tmp / 'fewer.csv'}), 'different buildings')
        print('ok: refuses to compare files that cover different buildings')

        # Paired comparison. 12 scenes of 4 buildings: scene = peril, split and half of the 8 buildings.
        table['scene_id'] = table.building_id.str.rsplit('-', n=1).str[0] + table.building_id.str[-1:].map(
            lambda i: '' if not i.isdigit() else ('a' if int(i) < 4 else 'b'))
        files = {'perfect': tmp / 'perfect.csv', 'nominor': tmp / 'nominor.csv'}
        classes, hazards, agree = e1.pair(table, files, 'perfect', 'nominor')
        classes = classes.set_index('score')
        assert np.isclose(classes.loc['f1_minor', 'diff'], -1) and np.isclose(classes.loc['f1_major', 'diff'], 24 / 36 - 1)
        assert np.isclose(classes.loc['macro_f1', 'nominor'], res.loc['nominor', 'macro_f1'])
        assert (classes.lo <= classes['diff'] + 1e-12).all() and (classes['diff'] <= classes.hi + 1e-12).all()
        # Every scene has its minor building predicted wrong, so each draw gives minor F1 0: the CI is exactly [-1, -1].
        assert classes.loc['f1_minor', 'lo'] == classes.loc['f1_minor', 'hi'] == -1
        print('ok: paired per-class differences match hand counts and lie inside their CIs')

        hazards = hazards.set_index('peril')
        assert list(hazards.n) == [24, 24] and list(hazards.scenes) == [6, 6]
        assert np.allclose(hazards.damaged_share, 0.75)  # 2 of every 8 toy buildings are undamaged
        assert np.allclose(hazards.nominor, (1 + 0 + 2 / 3 + 1) / 4)  # per peril: 6 minor -> major, 6 major right
        print('ok: per-hazard counts, damaged share and macro-F1 match hand counts')

        assert agree == dict(n=48, agree=36, both_right=36, both_wrong=0, both_wrong_same_class=0, errors_perfect=0,
                             errors_nominor=12, only_perfect_wrong=0, only_nominor_wrong=12, oracle_accuracy=1.0)
        _, _, same = e1.pair(table, files, 'nominor', 'nominor')
        assert same['both_wrong'] == same['both_wrong_same_class'] == 12 and same['oracle_accuracy'] == 0.75
        print('ok: agreement counts match hand counts')

        expect_error(lambda: e1.pair(table, {'a': tmp / 'perfect.csv', 'b': tmp / 'fewer.csv'}, 'a', 'b'),
                     'different buildings')
        print('ok: paired comparison refuses files that cover different buildings')


if __name__ == '__main__':
    main()
