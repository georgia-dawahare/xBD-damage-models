"""E3: selective prediction. Send the least-confident predictions to human review
and score what the model keeps.

Confidence scores (low = sent to review first):
  softmax_response  highest of p_no_damage..p_destroyed: the confidence score of
                    Geifman & El-Yaniv, "Selective Classification for Deep Neural
                    Networks" (NeurIPS 2017), the standard precedent.
  margin            top-1 minus top-2 of the same columns.
  Both work for any model, including the zero-shot VLM.
  mc_variance       the `mc_variance` column (DINOv2 `predict --mc-passes N`), negated
                    so that high variance is reviewed first. Skipped if absent.
Ties break by building_id, so runs are repeatable. Reviewing fraction f removes
round(f * n) buildings. The 0.0 row is the no-review baseline. Each row also gives
errors_caught (share of all errors that are among the reviewed buildings; random review
catches about f) and flagged_<class> (share of each true class that is reviewed).

AURC (--aurc-out): area under the risk-coverage curve, the mean error rate of the c most
confident buildings over c = 1..n (Geifman et al., ICLR 2019). Lower is better. A random
ranking scores about the error rate; aurc_optimal = r + (1 - r) ln(1 - r) ranks every
error last, and e_aurc = aurc - aurc_optimal. To draw a
risk-coverage curve, pass many fractions (e.g. --fractions $(seq 0 0.05 0.95)).

Review promise (--calibration VAL_CSV): Geifman & El-Yaniv's Selection with
Guaranteed Risk (SGR, Algorithm 1). On the calibration predictions it picks, per
method, the lowest confidence threshold whose selective risk (1 - accuracy on
kept buildings) has a binomial upper bound below 1 - target accuracy with
probability 1 - delta. It then applies that threshold to --predictions and
reports whether the promised accuracy held: it is broken only when the 95% upper
confidence bound on kept test accuracy is below the target, so test-set sampling
noise is not counted as a failure. The guarantee assumes the new
buildings look like the calibration ones; an unseen peril breaks that, which is
what E2/E3 test. Calibration and test buildings must not overlap.

`--peril P` restricts scoring to one peril and `--split S` to one project split. With a P-held-out model's predictions
this asks whether confidence still flags errors on a disaster type never seen in training.

Example:
  python georgia_part_d/experiments/e3_selective.py --table /scratch/<netid>/xbd/buildings_slim.parquet \
      --predictions dinov2/predictions.csv --out e3_dinov2.csv
"""
import argparse

import numpy as np
import pandas as pd

from bootstrap import ci, scene_weights
from e2_heldout import CLASSES, class_f1, eligible, load_predictions

PROBS = ['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']


def confidences(preds):
    """{method: confidence per row}; higher = more confident."""
    probs = preds[PROBS].to_numpy(dtype=float)
    top2 = np.sort(probs, axis=1)[:, -2:]
    scores = {'softmax_response': top2[:, 1], 'margin': top2[:, 1] - top2[:, 0]}
    if 'mc_variance' in preds:
        if preds.mc_variance.isna().any():
            raise ValueError('mc_variance has missing values')
        scores['mc_variance'] = -preds.mc_variance.to_numpy(dtype=float)
    return scores


def check_probs(preds):
    missing = [c for c in PROBS if c not in preds]
    if missing:
        raise ValueError(f'missing probability columns {missing}')
    probs = preds[PROBS].to_numpy(dtype=float)
    if np.isnan(probs).any() or (probs < 0).any() or (probs > 1).any():
        raise ValueError('probability columns must be in [0, 1] with no missing values')
    # Both scores only describe the prediction made if pred_label is the top class.
    picked = probs[np.arange(len(probs)), preds.pred_label.to_numpy()]
    if (picked < probs.max(axis=1)).any():
        raise ValueError('pred_label is not the highest-probability class for some rows')


def selective(preds, table, fractions):
    """preds: validated, indexed by building_id. Returns one row per (method, fraction)."""
    preds = preds.sort_index()  # stable sort below then breaks ties by building_id
    y = table.loc[preds.index, 'y'].to_numpy()
    p = preds.pred_label.to_numpy()
    rows = []
    for method, conf in confidences(preds).items():
        order = np.argsort(conf, kind='stable')  # least confident first
        for f in fractions:
            k = int(round(f * len(order)))
            keep, reviewed = order[k:], order[:k]
            macro, _, _ = class_f1(y[keep], p[keep])
            wrong = np.sum(y != p)
            rows.append(dict(method=method, review_frac=f, n_reviewed=len(reviewed),
                             n_retained=len(keep), accuracy=float(np.mean(y[keep] == p[keep])),
                             macro_f1=macro,
                             errors_caught=float(np.sum(y[reviewed] != p[reviewed]) / wrong) if wrong else np.nan,
                             **{f'flagged_{c}': float(np.mean(np.isin(np.flatnonzero(y == i), reviewed)))
                                if (y == i).any() else np.nan for i, c in enumerate(CLASSES)}))
    return pd.DataFrame(rows)


def accuracy_ci(preds, table, fractions, method='softmax_response', chunk=100):
    """Scene-bootstrap 95% CIs (2,000 draws, seed 2271) for selective accuracy at each fraction: [(lo, hi), ...].
    Each resampled test set is re-ranked on its own: the least-confident fraction of its (weighted) buildings
    is set aside, as selective() does."""
    scene, W = scene_weights(table, preds.index)
    scene = pd.Series(scene, index=preds.index)
    preds = preds.sort_index()  # same ranking as selective(): stable, ties by building_id
    order = np.argsort(confidences(preds)[method], kind='stable')
    right = (preds.pred_label.to_numpy() == table.loc[preds.index, 'y'].to_numpy())[order]
    s = scene.loc[preds.index].to_numpy()[order]
    acc = np.empty((len(W), len(fractions)))
    for i in range(0, len(W), chunk):
        w = W[i:i + chunk][:, s]  # building weights, least confident first
        cum = np.cumsum(w, 1)
        for j, f in enumerate(fractions):
            kept = w * (cum > f * cum[:, -1:])  # shortcut: a building straddling the cut is wholly set aside; at most one per draw
            acc[i:i + chunk, j] = (kept * right).sum(1) / kept.sum(1)
    # self-check: unweighted, this reproduces selective()'s accuracy (to the rounding of the cut)
    one = np.arange(len(right)) >= np.round(np.array(fractions)[:, None] * len(right))
    assert np.allclose((one * right).sum(1) / one.sum(1),
                       selective(preds, table, fractions).query('method == @method').accuracy)
    return [tuple(ci(acc[:, j]).values()) for j in range(len(fractions))]


def risk_coverage(preds, table):
    """preds: validated. One row per method: error rate, AURC, its optimum and E-AURC."""
    preds = preds.sort_index()
    wrong = (preds.pred_label.to_numpy() != table.loc[preds.index, 'y'].to_numpy())
    r = float(wrong.mean())
    optimal = r + (1 - r) * np.log(1 - r) if r < 1 else 1.0
    rows = []
    for method, conf in confidences(preds).items():
        ranked = wrong[np.argsort(conf, kind='stable')[::-1]]  # most confident first
        aurc = float(np.mean(np.cumsum(ranked) / np.arange(1, len(ranked) + 1)))
        rows.append(dict(method=method, n=len(ranked), error_rate=r, aurc=aurc, aurc_optimal=optimal,
                         e_aurc=aurc - optimal))
    return pd.DataFrame(rows)


def binomial_upper_bound(errors, n, delta):
    """Largest b with P(Binomial(n, b) <= errors) >= delta: the one-sided Clopper-Pearson
    bound B* used by SGR. Bisection on the CDF, so no scipy is needed."""
    if errors >= n:
        return 1.0
    j = np.arange(errors + 1)
    log_comb = np.concatenate([[0.0], np.cumsum(np.log((n - j[1:] + 1) / j[1:]))])

    def cdf(b):
        logp = log_comb + j * np.log(b) + (n - j) * np.log1p(-b)
        top = logp.max()
        return np.exp(top) * np.exp(logp - top).sum()

    lo, hi = errors / n, 1.0
    for _ in range(60):  # CDF falls as b rises; 60 halvings reach float precision
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > delta else (lo, mid)
    return hi


def sgr(conf, correct, target_risk, delta):
    """SGR binary search. Returns (threshold, risk bound), or None if no threshold meets
    the target. Returns the last threshold that met the bound, not the last one tried,
    so the output always satisfies it."""
    order = np.argsort(conf, kind='stable')
    conf, correct = conf[order], correct[order]
    m = len(conf)
    k = int(np.ceil(np.log2(m))) if m > 1 else 0
    z_min, z_max, best = 0, m - 1, None
    for _ in range(k):
        z = int(np.ceil((z_min + z_max) / 2))
        keep = conf >= conf[z]
        n = int(keep.sum())
        bound = binomial_upper_bound(n - int(correct[keep].sum()), n, delta / k)
        if bound < target_risk:
            z_max, best = z, (float(conf[z]), bound)
        else:
            z_min = z
    return best


def kept_stats(conf, threshold, y, p):
    keep = conf >= threshold
    acc = float(np.mean(y[keep] == p[keep])) if keep.any() else np.nan
    return float(keep.mean()), acc, keep


def promise(cal, preds, table, target_accuracy=0.9, delta=0.001):
    """cal, preds: validated frames. One row per method present in both."""
    overlap = cal.index.intersection(preds.index)
    if len(overlap):
        raise ValueError(f'{len(overlap)} buildings are in both calibration and test predictions')
    cal_conf, test_conf = confidences(cal), confidences(preds)
    y_cal, p_cal = table.loc[cal.index, 'y'].to_numpy(), cal.pred_label.to_numpy()
    y, p = table.loc[preds.index, 'y'].to_numpy(), preds.pred_label.to_numpy()
    rows = []
    for method in [m for m in cal_conf if m in test_conf]:
        row = dict(method=method, target_accuracy=target_accuracy, delta=delta)
        found = sgr(cal_conf[method], y_cal == p_cal, 1 - target_accuracy, delta)
        if found is None:
            rows.append(dict(row, achievable=False))
            continue
        threshold, bound = found
        cal_cov, cal_acc, _ = kept_stats(cal_conf[method], threshold, y_cal, p_cal)
        cov, acc, keep = kept_stats(test_conf[method], threshold, y, p)
        # Broken = significantly below target: even the 95% upper bound on test accuracy falls short.
        # A strict acc >= target would call sampling noise (e.g. 0.8997 vs 0.90) a broken promise.
        n_kept, n_right = int(keep.sum()), int((y[keep] == p[keep]).sum())
        upper = binomial_upper_bound(n_right, n_kept, 0.05) if n_kept else np.nan
        row.update(achievable=True, threshold=threshold, risk_bound=bound,
                   cal_coverage=cal_cov, cal_accuracy_kept=cal_acc, test_coverage=cov, test_accuracy_kept=acc,
                   test_accuracy_upper95=upper, promise_held=bool(n_kept and upper >= target_accuracy))
        # Share of each true class sent to review: high accuracy targets tend to flag damage.
        row.update({f'flagged_{c}': float(np.mean(~keep[y == i])) if (y == i).any() else np.nan
                    for i, c in enumerate(CLASSES)})
        rows.append(row)
    return pd.DataFrame(rows)


def load(table, path, peril=None, split=None):
    preds = load_predictions(path, table)
    check_probs(preds)
    for column, value in (('peril_type', peril), ('split', split)):
        if value:
            preds = preds[table.loc[preds.index, column].eq(value).to_numpy()]
            if preds.empty:
                raise ValueError(f'no predictions for {column} {value!r}')
    return preds


def evaluate(table, predictions, fractions=(0.0, 0.1, 0.2, 0.3), peril=None, split=None):
    if not all(0 <= f < 1 for f in fractions):
        raise ValueError('review fractions must be in [0, 1)')
    table = eligible(table)
    return selective(load(table, predictions, peril, split), table, fractions)


def evaluate_aurc(table, predictions, peril=None, split=None):
    table = eligible(table)
    return risk_coverage(load(table, predictions, peril, split), table)


def evaluate_promise(table, calibration, predictions, target_accuracy=0.9, delta=0.001, peril=None, split=None):
    if not (0 < target_accuracy < 1 and 0 < delta < 1):
        raise ValueError('target accuracy and delta must be in (0, 1)')
    table = eligible(table)
    return promise(load(table, calibration), load(table, predictions, peril, split), table, target_accuracy, delta)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='buildings_slim.parquet')
    ap.add_argument('--predictions', required=True, help='team-format predictions.csv')
    ap.add_argument('--fractions', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3],
                    help='fractions of least-confident predictions sent to review')
    ap.add_argument('--peril', help='score only buildings of this peril_type')
    ap.add_argument('--split', choices=['train', 'validation', 'test'], help='score only buildings of this split')
    ap.add_argument('--out', help='write results CSV here')
    ap.add_argument('--aurc-out', help='write the AURC CSV here')
    ap.add_argument('--ci', action='store_true',
                    help='add scene-bootstrap 95%% CIs (accuracy_lo/_hi) for softmax_response accuracy; slower')
    ap.add_argument('--calibration', help='validation predictions.csv for the SGR review promise')
    ap.add_argument('--target-accuracy', type=float, default=0.9, help='promised accuracy on kept buildings')
    ap.add_argument('--delta', type=float, default=0.001,
                    help='SGR failure probability (Geifman & El-Yaniv use 0.001)')
    ap.add_argument('--promise-out', help='write the review-promise CSV here')
    args = ap.parse_args(argv)
    table = pd.read_parquet(args.table)
    results = evaluate(table, args.predictions, args.fractions, args.peril, args.split)
    if args.ci:
        rows = eligible(table)
        bands = accuracy_ci(load(rows, args.predictions, args.peril, args.split), rows, args.fractions)
        sr = results.method.eq('softmax_response')
        results.loc[sr, 'accuracy_lo'], results.loc[sr, 'accuracy_hi'] = zip(*bands)
    if args.out:
        results.to_csv(args.out, index=False)
    print(results.to_string(index=False, float_format='%.3f'))
    curve = evaluate_aurc(table, args.predictions, args.peril, args.split)
    if args.aurc_out:
        curve.to_csv(args.aurc_out, index=False)
    print('\nRisk-coverage (AURC):')
    print(curve.to_string(index=False, float_format='%.4f'))
    if args.calibration:
        kept = evaluate_promise(table, args.calibration, args.predictions, args.target_accuracy, args.delta,
                                args.peril, args.split)
        if args.promise_out:
            kept.to_csv(args.promise_out, index=False)
        print('\nReview promise (SGR):')
        print(kept.to_string(index=False, float_format='%.3f'))


if __name__ == '__main__':
    main()
