"""CPU-only analysis of saved summaries and predictions; never runs a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import CLASS_NAMES, classification_metrics

PROB_COLUMNS = ['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']


def risk_coverage(scores, errors):
    """Keep higher scores first, accepting an entire tied group at a time.

    Risk is the error fraction among retained buildings, not 1 - macro-F1.
    There is no artificial point at zero coverage (risk is undefined there).
    """
    scores, errors = np.asarray(scores, dtype=float), np.asarray(errors)
    if (scores.ndim != 1 or not len(scores) or errors.shape != scores.shape
            or not np.isfinite(scores).all() or not np.isin(errors, [0, 1]).all()):
        raise ValueError('Expected finite scores and matching binary errors')
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(scores) - 1]
    cumulative = np.cumsum(errors[order])
    return [{'threshold': float(ordered[i]), 'retained': int(i + 1),
             'coverage': float((i + 1) / len(scores)),
             'risk': float(cumulative[i] / (i + 1))} for i in ends]


def read_json(path):
    return json.loads(path.read_text())


def load_history(directory):
    record = read_json(directory / 'run.json')
    history = read_json(directory / 'history.json')
    development = record['settings']['development']
    if not isinstance(development, bool):
        raise ValueError('run.json must identify development status')
    if not history or [r['epoch'] for r in history] != list(range(1, len(history) + 1)):
        raise ValueError('Need consecutive completed epochs starting at 1')
    for row in history:
        for split in ['train', 'validation']:
            m = row[split]
            if m['class_order'] != CLASS_NAMES or m['n'] <= 0:
                raise ValueError('Unexpected classes or empty epoch')
            values = [m['macro_f1'], m['accuracy'], m['mean_batch_loss_by_examples']]
            if not np.isfinite(values).all() or not 0 <= values[0] <= 1 or not 0 <= values[1] <= 1:
                raise ValueError('Invalid epoch metrics')
    best = max(history, key=lambda r: r['validation']['macro_f1'])
    return record, history, best


def load_predictions(directory):
    info = read_json(directory / 'evaluation.json')
    if (info['class_order'] != CLASS_NAMES or not isinstance(info['development'], bool)
            or info['split'] not in ['validation', 'test', 'in_domain_test']):
        raise ValueError('Unsupported evaluation provenance')
    with (directory / 'predictions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) != info['n_predictions']:
        raise ValueError('Prediction count differs from evaluation.json')
    ids = [r['building_id'] for r in rows]
    if any(not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError('Building IDs must be nonempty and unique')
    probabilities = np.array([[float(r[k]) for k in PROB_COLUMNS] for r in rows])
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Invalid class probabilities')
    labels = np.array([int(r['label']) for r in rows])
    predicted = np.array([int(r['pred_label']) for r in rows])
    if not np.array_equal(predicted, probabilities.argmax(1)):
        raise ValueError('Predicted label disagrees with exported scores')
    overall = classification_metrics(labels, predicted)
    perils = np.array([r['peril_type'].strip() for r in rows])
    if (perils == '').any():
        raise ValueError('Missing peril labels')
    by_peril = {p: classification_metrics(labels[perils == p], predicted[perils == p])
                for p in sorted(set(perils))}
    top = np.sort(probabilities, axis=1)
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1))).sum(1)
    curves = {name: risk_coverage(score, labels != predicted) for name, score in
              [('max_probability', top[:, -1]), ('margin', top[:, -1] - top[:, -2]),
               ('negative_entropy', -entropy)]}
    return info, overall, by_peril, curves


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_outputs(out, history_data, evaluation_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + '.png'), dpi=180)
        fig.savefig(out / (name + '.pdf'))
        plt.close(fig)

    def metric_plots(metrics, title, prefix):
        matrix = np.array(metrics['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(matrix, cmap='Blues')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASS_NAMES,
               yticklabels=CLASS_NAMES, xlabel='Predicted class', ylabel='True class',
               title=f'{title}\nConfusion counts (n={metrics["n"]})')
        ax.tick_params(axis='x', labelrotation=25)
        save(fig, prefix + '_confusion')
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(CLASS_NAMES, [metrics['per_class'][k]['f1'] for k in CLASS_NAMES])
        ax.set(ylim=(0, 1), ylabel='F1', title=title)
        ax.tick_params(axis='x', labelrotation=15)
        save(fig, prefix + '_class_f1')

    if history_data:
        record, history, best = history_data
        label = 'DEVELOPMENT SAMPLE' if record['settings']['development'] else 'FULL-DATA RUN'
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for split in ['train', 'validation']:
            for ax, key in zip(axes, ['mean_batch_loss_by_examples', 'macro_f1']):
                ax.plot([r['epoch'] for r in history], [r[split][key] for r in history],
                        marker='o', label=split)
                ax.set(xlabel='Completed epoch',
                       ylabel='Macro-F1' if key == 'macro_f1' else 'Mean loss (example-weighted batches)')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.legend()
        axes[1].set_ylim(0, 1)
        fig.suptitle(label + ' | Training loss may be class-weighted; validation loss is unweighted')
        save(fig, 'learning_curves')
        metric_plots(best['validation'], f'{label} | validation, selected epoch {best["epoch"]}', 'validation')
    if evaluation_data:
        info, overall, by_peril, curves = evaluation_data
        label = 'DEVELOPMENT SAMPLE' if info['development'] else 'FULL-DATA EVALUATION'
        title = f'{label} | {info["split"]}'
        metric_plots(overall, title, 'evaluation')
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([f'{p}\nn={m["n"]}' for p, m in by_peril.items()],
               [m['macro_f1'] for m in by_peril.values()])
        ax.set(ylim=(0, 1), ylabel='Fixed four-class macro-F1', title=title)
        save(fig, 'peril_f1')
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, curve in curves.items():
            ax.plot([r['coverage'] for r in curve], [r['risk'] for r in curve],
                    marker='.', label=name)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Retained fraction (coverage)',
               ylabel='Error fraction among retained predictions (risk)', title=title)
        ax.legend()
        save(fig, 'risk_coverage')


def analyze(run_dir, evaluation_dir, out, plots=True):
    if run_dir is None and evaluation_dir is None:
        raise ValueError('Provide a run directory or an evaluation directory')
    if out.exists():
        raise FileExistsError('Choose a new output directory')
    history_data = load_history(run_dir) if run_dir else None
    evaluation_data = load_predictions(evaluation_dir) if evaluation_dir else None
    if history_data and evaluation_data:
        raise ValueError('Analyze each input separately; do not imply unmatched artifacts belong to one run')
    paths = ([run_dir / 'run.json', run_dir / 'history.json'] if run_dir else
             [evaluation_dir / 'evaluation.json', evaluation_dir / 'predictions.csv'])
    summary = {'inputs': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               'limitations': ['Risk curves are descriptive, not calibrated probabilities.',
                               'Do not select thresholds or training settings on test results.',
                               'Tied scores are retained together; no zero-coverage risk is defined.',
                               'Per-peril class composition differs; compare matched IDs across models.']}
    if history_data:
        record, history, best = history_data
        summary.update(development=record['settings']['development'], split='validation',
                       selected_epoch=best['epoch'], selection='Highest validation macro-F1; earliest tie',
                       metrics=best['validation'], run_status=record.get('status', 'unknown'))
    if evaluation_data:
        info, overall, by_peril, curves = evaluation_data
        summary.update(development=info['development'], split=info['split'],
                       checkpoint_sha256=info['checkpoint_sha256'], metrics=overall, by_peril=by_peril)
    out.mkdir(parents=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    if history_data:
        write_csv(out / 'epochs.csv', [{'epoch': r['epoch'],
                  **{f'{s}_{k}': r[s][k] for s in ['train', 'validation']
                     for k in ['macro_f1', 'accuracy', 'mean_batch_loss_by_examples']}} for r in history])
    if evaluation_data:
        for name, curve in curves.items():
            write_csv(out / f'risk_coverage_{name}.csv', curve)
        write_csv(out / 'peril_metrics.csv', [{'peril': p, 'n': m['n'],
                  'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'],
                  **{f'{k}_support': m['per_class'][k]['support'] for k in CLASS_NAMES}}
                 for p, m in by_peril.items()])
    if plots:
        plot_outputs(out, history_data, evaluation_data)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run-dir', type=Path)
    group.add_argument('--evaluation-dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    summary = analyze(args.run_dir, args.evaluation_dir, args.out, not args.no_plots)
    print(json.dumps({k: summary[k] for k in ['development', 'split', 'metrics']}))


if __name__ == '__main__':
    main()
