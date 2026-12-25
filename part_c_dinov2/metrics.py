"""Four fixed classes, including zero F1 for classes without support."""
import numpy as np

CLASS_NAMES = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']


def classification_metrics(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if labels.ndim != 1 or predictions.shape != labels.shape or not len(labels):
        raise ValueError("Expected nonempty matching one-dimensional label arrays")
    if not np.isin(labels, range(4)).all() or not np.isin(predictions, range(4)).all():
        raise ValueError("Labels must be integers from 0 to 3")
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (labels.astype(int), predictions.astype(int)), 1)
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(4), where=actual != 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(4), where=(actual + predicted) != 0)
    return {
        'n': len(labels), 'accuracy': float(tp.sum() / len(labels)),
        'macro_f1': float(f1.mean()), 'class_order': CLASS_NAMES,
        'confusion_matrix': matrix.tolist(),  # Rows=true, columns=predicted.
        'per_class': {name: {'support': int(actual[i]), 'precision': float(precision[i]),
                             'recall': float(recall[i]), 'f1': float(f1[i])}
                      for i, name in enumerate(CLASS_NAMES)},
    }
