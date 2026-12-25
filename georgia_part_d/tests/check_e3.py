"""Toy-data checks for e3_selective.py. Run: python georgia_part_d/tests/check_e3.py (no GPU, no real data)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import e3_selective as e3  # noqa: E402
from check_e2 import DAMAGE, expect_error, toy_table  # noqa: E402
from e2_heldout import LABELS  # noqa: E402

# 48 usable toy buildings; these 12 (all fire) are predicted wrong with low confidence.
WRONG = {f'fire-train-{i}' for i in range(8)} | {f'fire-validation-{i}' for i in range(4)}


def toy_predictions(table, flip_variance=False):
    usable = table[table.usable_for_training]
    y = usable.damage.map(LABELS).to_numpy()
    wrong = usable.building_id.isin(WRONG).to_numpy()
    pred = np.where(wrong, (y + 1) % 4, y)
    probs = np.full((len(y), 4), 0.05)
    probs[np.arange(len(y)), pred] = 0.85
    probs[wrong] = 0.125
    probs[wrong, pred[wrong]], probs[wrong, y[wrong]] = 0.40, 0.35  # margin 0.05 vs 0.80
    variance = np.where(wrong != flip_variance, 0.2, 0.01)
    return pd.DataFrame(dict(building_id=usable.building_id, label=y, pred_label=pred,
                             **dict(zip(e3.PROBS, probs.T)), disaster='toy',
                             peril_type=usable.peril_type, mc_variance=variance))


def big_table(n=1800):
    """n buildings: first 2/3 validation, rest test; damage cycles through the 4 classes."""
    return pd.DataFrame(dict(building_id=[f'b{i:05d}' for i in range(n)],
                             peril_type=['fire' if i % 2 else 'wind' for i in range(n)],
                             split=['validation' if i < 2 * n // 3 else 'test' for i in range(n)],
                             damage=[DAMAGE[i % 4] for i in range(n)], usable_for_training=True))


def make_preds(rows, wrong, top):
    """Team-format predictions: wrong rows predict (y+1)%4; top = probability of the predicted class."""
    y = rows.damage.map(LABELS).to_numpy()
    pred = np.where(wrong, (y + 1) % 4, y)
    probs = np.repeat(((1 - np.broadcast_to(top, len(y))) / 3)[:, None], 4, axis=1)
    probs[np.arange(len(y)), pred] = top
    return pd.DataFrame(dict(building_id=rows.building_id, label=y, pred_label=pred, **dict(zip(e3.PROBS, probs.T))))


def check_sgr(tmp):
    # Bound: the one-sided Clopper-Pearson upper limit equals Beta(1-delta; k+1, n-k).
    for k, n, d in [(0, 50, 0.05), (3, 100, 0.001), (40, 500, 0.01), (900, 10000, 0.0001)]:
        b = e3.binomial_upper_bound(k, n, d)
        try:
            from scipy.stats import beta
            assert np.isclose(b, beta.ppf(1 - d, k + 1, n - k), atol=1e-9), (k, n, d, b)
        except ImportError:
            pass
    assert np.isclose(e3.binomial_upper_bound(0, 50, 0.05), 1 - 0.05 ** (1 / 50))
    assert e3.binomial_upper_bound(7, 7, 0.05) == 1.0

    # Search: top 60% always right, bottom 40% half wrong. Empirical risk at coverage c is
    # 0.5(c-0.6)/c, so a 10% target allows c <= 0.75 before the bound's slack.
    m = 2000
    conf = np.linspace(0, 1, m)
    correct = np.where(conf >= conf[int(0.4 * m)], True, np.arange(m) % 2 == 0)
    threshold, bound = e3.sgr(conf, correct, 0.1, 0.001)
    keep = conf >= threshold
    assert bound < 0.1 and 1 - correct[keep].mean() <= bound and 0.6 <= keep.mean() < 0.75, (keep.mean(), bound)
    try:  # SGR splits delta over its k = ceil(log2 m) tests (Algorithm 1); recompute that bound independently
        from scipy.stats import beta
        n, errors = int(keep.sum()), int((~correct[keep]).sum())
        assert np.isclose(bound, beta.ppf(1 - 0.001 / np.ceil(np.log2(m)), errors + 1, n - errors), atol=1e-9)
    except ImportError:
        pass
    assert e3.sgr(np.linspace(0, 1, m), np.arange(m) % 2 == 0, 0.1, 0.001) is None  # 50% error everywhere
    allright, _ = e3.sgr(np.linspace(0, 1, 1000), np.ones(1000, bool), 0.1, 0.001)
    assert (np.linspace(0, 1, 1000) >= allright).mean() >= 0.99
    print('ok: SGR bound matches scipy; search respects the bound and finds the expected coverage')

    table = big_table()
    val, test = table[table.split == 'validation'], table[table.split == 'test']
    cal_path, held_path, shift_path = tmp / 'cal.csv', tmp / 'held.csv', tmp / 'shift.csv'
    make_preds(val, np.zeros(len(val), bool), 0.9).to_csv(cal_path, index=False)
    make_preds(test, np.zeros(len(test), bool), 0.9).to_csv(held_path, index=False)
    # Shift: same confidence as calibration, but half the predictions are wrong.
    make_preds(test, np.arange(len(test)) % 2 == 0, 0.9).to_csv(shift_path, index=False)
    same = e3.evaluate_promise(table, cal_path, held_path).query('method == "softmax_response"').iloc[0]
    assert same.achievable and same.promise_held and same.test_coverage == 1.0, same
    shift = e3.evaluate_promise(table, cal_path, shift_path).query('method == "softmax_response"').iloc[0]
    assert not shift.promise_held and np.isclose(shift.test_accuracy_kept, 0.5) and shift.test_coverage == 1.0, shift

    # Sampling noise is not a broken promise: 538/600 = 0.8967 kept accuracy against a 0.9 target
    # (upper 95% bound ~0.92) holds; 500/600 = 0.833 (upper bound ~0.86) is significantly below and breaks.
    for n_wrong, held in [(62, True), (100, False)]:
        wrong = np.zeros(len(test), bool)
        wrong[:n_wrong] = True
        make_preds(test, wrong, 0.9).to_csv(shift_path, index=False)
        make_preds(val, np.zeros(len(val), bool), 0.9).to_csv(cal_path, index=False)
        r = e3.evaluate_promise(table, cal_path, shift_path).query('method == "softmax_response"').iloc[0]
        assert r.promise_held == held and r.test_accuracy_kept < 0.9, (n_wrong, r.test_accuracy_kept, r.test_accuracy_upper95)

    # Class caveat: undamaged confident and right, damaged unsure and half wrong -> damage gets flagged.
    yv, yt = val.damage.map(LABELS).to_numpy(), test.damage.map(LABELS).to_numpy()
    make_preds(val, (yv > 0) & (np.arange(len(val)) % 2 == 0), np.where(yv > 0, 0.4, 0.9)).to_csv(cal_path, index=False)
    make_preds(test, (yt > 0) & (np.arange(len(test)) % 2 == 0), np.where(yt > 0, 0.4, 0.9)).to_csv(held_path, index=False)
    r = e3.evaluate_promise(table, cal_path, held_path).query('method == "softmax_response"').iloc[0]
    assert r.flagged_no_damage == 0 and r.flagged_destroyed == 1 and r.test_accuracy_kept == 1.0, r

    expect_error(lambda: e3.evaluate_promise(table, cal_path, cal_path), 'both calibration and test')
    expect_error(lambda: e3.evaluate_promise(table, cal_path, held_path, target_accuracy=1.0), 'target accuracy')
    # held.csv has test rows only, so asking for validation must fail rather than score them anyway
    expect_error(lambda: e3.evaluate_promise(table, cal_path, held_path, split='validation'), 'no predictions')
    table.to_parquet(tmp / 'big.parquet')
    e3.main(['--table', str(tmp / 'big.parquet'), '--predictions', str(held_path), '--calibration', str(cal_path),
             '--promise-out', str(tmp / 'promise.csv')])
    assert set(pd.read_csv(tmp / 'promise.csv').method) == {'softmax_response', 'margin'}
    print('ok: review promise holds without shift, breaks under shift, and reports flagged share by class')


def accuracy(res, method, frac):
    return res.query('method == @method and review_frac == @frac').accuracy.item()


def main():
    table = toy_table()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        good = tmp / 'preds.csv'
        toy_predictions(table).to_csv(good, index=False)

        # 1. Reviewing removes round(f*48) = 0, 5, 10, 14 least-confident rows; all 12 errors go first.
        res = e3.evaluate(table, good)
        expected = {0.0: 36 / 48, 0.1: 36 / 43, 0.2: 36 / 38, 0.3: 1.0}
        for method in ('softmax_response', 'margin', 'mc_variance'):
            for frac, acc in expected.items():
                assert np.isclose(accuracy(res, method, frac), acc), (method, frac, accuracy(res, method, frac))
        assert res.query('review_frac == 0.3').macro_f1.eq(1.0).all()
        assert res.query('review_frac == 0.3').n_reviewed.eq(14).all()
        print('ok: retained accuracy matches hand counts for all three methods')

        # The 12 errors are 3 per true class. At 0.1 the 5 reviewed are all errors; at 0.3 the 14 reviewed are
        # the 12 errors plus the first two confident rows by building_id, fire-test-0 (no damage) and -1 (minor).
        row = res.query('method == "softmax_response"').set_index('review_frac')
        assert np.isclose(row.errors_caught[0.1], 5 / 12) and row.errors_caught[0.3] == 1 and row.errors_caught[0.0] == 0
        assert np.allclose(row.loc[0.3, ['flagged_no_damage', 'flagged_minor', 'flagged_major', 'flagged_destroyed']],
                           [4 / 12, 4 / 12, 3 / 12, 3 / 12])
        print('ok: errors caught and per-class review shares match hand counts')

        # All errors rank last, so AURC is the discrete optimum: the c most confident have 0 errors up to
        # c = 36, then (c - 36) / c.
        c = np.arange(1, 49)
        best = np.mean(np.maximum(c - 36, 0) / c)
        curve = e3.evaluate_aurc(table, good).set_index('method')
        assert np.allclose(curve.aurc, best) and np.allclose(curve.error_rate, 0.25)
        assert np.isclose(curve.aurc_optimal.iloc[0], 0.25 + 0.75 * np.log(0.75))
        flipped = toy_predictions(table, flip_variance=True)  # mc_variance now ranks the errors most confident
        flipped.to_csv(tmp / 'flipped.csv', index=False)
        worst = e3.evaluate_aurc(table, tmp / 'flipped.csv').set_index('method').aurc['mc_variance']
        assert np.isclose(worst, np.mean(np.minimum(c, 12) / c))  # the first 12 are all errors
        assert e3.evaluate(table, good, split='test').n_retained.max() == 16  # 8 fire + 8 wind test rows
        print('ok: AURC matches hand counts for the best and worst rankings; --split filters rows')

        # softmax_response and margin must be different scores: A = [.5,.5,0,0] has max .50, margin 0;
        # B = [.45,.2,.2,.15] has max .45, margin .25. SR doubts B more, margin doubts A more.
        ab = pd.DataFrame([[.5, .5, 0, 0], [.45, .2, .2, .15]], columns=e3.PROBS)
        conf = e3.confidences(ab)
        assert conf['softmax_response'][1] < conf['softmax_response'][0]
        assert conf['margin'][0] < conf['margin'][1]
        print('ok: softmax_response is the top probability, distinct from margin')

        # 2. Direction: low-variance errors must NOT be reviewed first by mc_variance.
        toy_predictions(table, flip_variance=True).to_csv(tmp / 'flip.csv', index=False)
        flip = e3.evaluate(table, tmp / 'flip.csv')
        assert np.isclose(accuracy(flip, 'mc_variance', 0.1), 31 / 43)  # 5 correct rows reviewed
        assert np.isclose(accuracy(flip, 'margin', 0.1), 36 / 43)
        print('ok: high mc_variance is reviewed first')

        # 3. Peril filter.
        fire = e3.evaluate(table, good, peril='fire')
        assert np.isclose(accuracy(fire, 'margin', 0.0), 12 / 24)
        assert np.isclose(accuracy(fire, 'margin', 0.3), 12 / 17)  # round(7.2) = 7 reviewed
        assert e3.evaluate(table, good, peril='wind').accuracy.eq(1.0).all()
        print('ok: peril filter')

        # 4. Bad inputs.
        df = toy_predictions(table)
        df.loc[df.building_id == 'wind-test-0', ['p_no_damage', 'p_minor']] = [0.1, 0.75]
        df.to_csv(tmp / 'argmax.csv', index=False)
        expect_error(lambda: e3.evaluate(table, tmp / 'argmax.csv'), 'highest-probability')
        toy_predictions(table).assign(mc_variance=np.nan).to_csv(tmp / 'nan.csv', index=False)
        expect_error(lambda: e3.evaluate(table, tmp / 'nan.csv'), 'mc_variance')
        toy_predictions(table).drop(columns='p_major').to_csv(tmp / 'noprob.csv', index=False)
        expect_error(lambda: e3.evaluate(table, tmp / 'noprob.csv'), "['p_major']")
        expect_error(lambda: e3.evaluate(table, good, fractions=[1.0]), 'fractions')
        expect_error(lambda: e3.evaluate(table, good, peril='quake'), 'no predictions')
        print('ok: input validation')

        # 5. SGR review promise.
        check_sgr(tmp)

        # 6. Without mc_variance only the softmax scores are reported; CLI end to end.
        toy_predictions(table).drop(columns='mc_variance').to_csv(tmp / 'vlm.csv', index=False)
        table.to_parquet(tmp / 'slim.parquet')
        e3.main(['--table', str(tmp / 'slim.parquet'), '--predictions', str(tmp / 'vlm.csv'),
                 '--out', str(tmp / 'out.csv')])
        assert set(pd.read_csv(tmp / 'out.csv').method) == {'softmax_response', 'margin'}
        print('ok: CLI, no mc_variance rows without the column')


if __name__ == '__main__':
    main()
