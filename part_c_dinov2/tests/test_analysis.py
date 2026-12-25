"""Synthetic checks only; these results are not model performance evidence."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from part_c_dinov2.analyze import PROB_COLUMNS, analyze, load_history, load_predictions, risk_coverage
from part_c_dinov2.metrics import CLASS_NAMES, classification_metrics


class AnalysisTests(unittest.TestCase):
    def fixture(self, root):
        rows = []
        for i, predicted in enumerate([0, 1, 2, 0]):
            scores = [0.1] * 4
            scores[predicted] = 0.7
            rows.append(dict(building_id=f'synthetic-{i}', label=i, pred_label=predicted,
                             peril_type='flood' if i < 2 else 'wildfire',
                             **dict(zip(PROB_COLUMNS, scores))))
        with (root / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (root / 'evaluation.json').write_text(json.dumps(dict(
            development=True, split='validation', class_order=CLASS_NAMES,
            n_predictions=4, checkpoint_sha256='synthetic-test-only')))
        return rows

    def test_ties_cannot_select_arbitrary_buildings(self):
        curve = risk_coverage([0.8, 0.8, 0.2], [0, 1, 1])
        self.assertEqual([r['retained'] for r in curve], [2, 3])
        self.assertAlmostEqual(curve[0]['risk'], 0.5)
        self.assertAlmostEqual(curve[-1]['risk'], 2 / 3)
        self.assertEqual(curve, risk_coverage([0.8, 0.2, 0.8], [1, 1, 0]))
        with self.assertRaises(ValueError):
            risk_coverage([float('nan')], [0])

    def test_recomputed_metrics_and_support(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            info, metrics, perils, curves = load_predictions(root)
            self.assertTrue(info['development'])
            self.assertEqual(metrics['accuracy'], 0.75)
            self.assertEqual(metrics['confusion_matrix'][3][0], 1)
            self.assertAlmostEqual(metrics['macro_f1'], (2 / 3 + 1 + 1 + 0) / 4)
            self.assertEqual(perils['flood']['per_class']['destroyed']['support'], 0)
            self.assertEqual(len(curves['margin']), 1)
            self.assertEqual(curves['margin'][0]['risk'], 0.25)

    def test_duplicate_ids_and_invalid_probability_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            path = root / 'predictions.csv'
            original = path.read_text()
            path.write_text(original.replace('synthetic-1', 'synthetic-0'))
            with self.assertRaisesRegex(ValueError, 'unique'):
                load_predictions(root)
            path.write_text(original.replace('0.7', 'nan', 1))
            with self.assertRaisesRegex(ValueError, 'probabilities'):
                load_predictions(root)

    def test_best_epoch_earliest_tie_and_empty_history(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'run.json').write_text(json.dumps({'settings': {'development': True}}))
            metric = classification_metrics([0, 1, 2, 3], [0, 1, 2, 3])
            metric['mean_batch_loss_by_examples'] = 0.5
            history = [{'epoch': i, 'train': metric, 'validation': metric} for i in [1, 2]]
            (root / 'history.json').write_text(json.dumps(history))
            self.assertEqual(load_history(root)[2]['epoch'], 1)
            (root / 'history.json').write_text('[]')
            with self.assertRaises(ValueError):
                load_history(root)

    def test_report_provenance_plots_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.fixture(root)
            out = root / 'report'
            summary = analyze(None, root, out)
            self.assertTrue(summary['development'])
            self.assertEqual(summary['split'], 'validation')
            self.assertEqual(len(summary['inputs']), 2)
            self.assertTrue((out / 'risk_coverage.png').is_file())
            self.assertTrue((out / 'evaluation_confusion.pdf').is_file())
            with self.assertRaises(FileExistsError):
                analyze(None, root, out)


if __name__ == '__main__':
    unittest.main()
