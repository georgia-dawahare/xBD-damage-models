import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from transformers import Dinov2Config, Dinov2Model

from part_c_dinov2.data import PairTransform, audit_table, make_dataset, sha256_file
from part_c_dinov2.metrics import CLASS_NAMES, classification_metrics
from part_c_dinov2.model import PairedDINO
from part_c_dinov2.run import parser, predict, train

PREPROCESSING = {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}


def tiny_backbone():
    # Real Transformers implementation, tiny random configuration, no downloaded weights.
    return Dinov2Model(Dinov2Config(hidden_size=24, num_hidden_layers=2,
                                   num_attention_heads=3, mlp_ratio=2, image_size=224, patch_size=14))


def make_fixture(base):
    root, model_path = base / 'data', base / 'tiny_model'
    (root / 'crops').mkdir(parents=True)
    rows = []
    for split in ['train', 'validation', 'test']:
        for peril in ['flood', 'wildfire']:
            for label, damage in enumerate(CLASS_NAMES):
                building_id = f'{split}_{peril}_{label}'
                pre, post = f'crops/{building_id}_pre.png', f'crops/{building_id}_post.png'
                image = np.full((224, 224, 3), 30 + label * 50, dtype=np.uint8)
                # Asymmetry makes paired random flips observable in resume tests.
                image[12:39, 46:83] = (10 if peril == 'flood' else 170, 80, 210)
                Image.fromarray(image).save(root / pre)
                image[70:150, 70:150] = 240 - label * 50
                Image.fromarray(image).save(root / post)
                rows.append(dict(building_id=building_id, scene_id=building_id, split=split,
                                 source_split=split, disaster=f'toy-{peril}', peril_type=peril,
                                 before_path=pre, after_path=post, damage=damage,
                                 usable_for_training=True, quality_issues='', is_sample=False))
    pd.DataFrame(rows).to_parquet(root / 'buildings_slim.parquet', index=False)
    (root / 'preparation.json').write_text(json.dumps({'crop_settings': {'size': 224}}))
    tiny_backbone().save_pretrained(model_path)
    (model_path / 'preprocessor_config.json').write_text(json.dumps({
        'image_mean': PREPROCESSING['mean'], 'image_std': PREPROCESSING['std']}))
    names = ['config.json', 'model.safetensors', 'preprocessor_config.json']
    (model_path / 'model_revision.json').write_text(json.dumps({
        'repo': 'synthetic-test-only', 'revision': 'random-initialization',
        'files': {name: sha256_file(model_path / name) for name in names}}))
    return root, model_path


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mismatched_pairs_are_rejected(self):
        model = PairedDINO(tiny_backbone(), head_width=16)
        before = torch.zeros(2, 3, 224, 224)
        invalid_after_batches = [
            torch.zeros(4, 3, 224, 224),  # Previously returned 3 silently mismatched predictions.
            torch.zeros(2, 3, 224, 210),
            torch.zeros(3, 224, 224),
        ]
        for after in invalid_after_batches:
            with self.subTest(shape=tuple(after.shape)):
                with self.assertRaisesRegex(ValueError, 'same.*shape'):
                    model(before, after)
        for shape in [(0, 3, 224, 224), (2, 1, 224, 224)]:
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, 'nonempty.*RGB'):
                    model(torch.zeros(shape), torch.zeros(shape))

    def test_frozen_and_partial_gradients(self):
        torch.manual_seed(7)
        before, after = torch.randn(2, 3, 224, 224), torch.randn(2, 3, 224, 224)
        for unfreeze in [0, 1]:
            with self.subTest(unfreeze=unfreeze):
                model = PairedDINO(tiny_backbone(), unfreeze_last_n=unfreeze, head_width=16, dropout=0)
                model.train()
                original = {name: p.detach().clone() for name, p in model.named_parameters()}
                optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
                logits = model(before, after)
                self.assertEqual(tuple(logits.shape), (2, 4))
                nn.CrossEntropyLoss()(logits, torch.tensor([0, 3])).backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters()))
                self.assertTrue(all(p.grad is None for p in model.backbone.encoder.layer[0].parameters()))
                optimizer.step()
                changed = [name for name, p in model.named_parameters() if not torch.equal(original[name], p)]
                self.assertTrue(any(name.startswith('head.') for name in changed))
                if unfreeze:
                    self.assertTrue(any(name.startswith('backbone.encoder.layer.1.') for name in changed))
                else:
                    self.assertFalse(any(name.startswith('backbone.') for name in changed))
                self.assertFalse(model.backbone.encoder.layer[0].training)

    def test_paired_augmentation_and_single_rescaling(self):
        image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (224, 224, 3), dtype=np.uint8))
        transform = PairTransform(**PREPROCESSING, augment=True)
        for _ in range(6):
            before, after = transform(image, image.copy())
            self.assertTrue(torch.equal(before, after))
        white = Image.new('RGB', (224, 224), 'white')
        tensor, _ = PairTransform(**PREPROCESSING)(white, white)
        expected = (torch.ones(3) - torch.tensor(PREPROCESSING['mean'])) / torch.tensor(PREPROCESSING['std'])
        torch.testing.assert_close(tensor[:, 0, 0], expected)

    def test_metrics_against_hand_calculation(self):
        result = classification_metrics([0, 0, 1, 2], [0, 1, 1, 3])
        self.assertAlmostEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['macro_f1'], 1 / 3)
        self.assertEqual(result['confusion_matrix'], [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])

    def test_head_can_overfit_tiny_feature_set(self):
        torch.manual_seed(10)
        model = PairedDINO(tiny_backbone(), head_width=16, dropout=0)
        features = torch.randn(4, 72)
        target = torch.arange(4)
        optimizer = torch.optim.Adam(model.head.parameters(), lr=0.03)
        for _ in range(100):
            optimizer.zero_grad()
            loss = nn.CrossEntropyLoss()(model.head(features), target)
            loss.backward()
            optimizer.step()
        self.assertLess(float(loss.detach()), 0.01)
        self.assertTrue(torch.equal(model.head(features).argmax(1), target))

    def test_shared_loader_holdout_and_leakage_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = make_fixture(Path(directory))
            audit = audit_table(root, 'wildfire')
            self.assertEqual(audit['usable_rows'], 24)
            for split in ['train', 'validation']:
                data = make_dataset(root, split, PREPROCESSING, 'wildfire')
                self.assertFalse(data.frame.peril_type.eq('wildfire').any())
            test = make_dataset(root, 'test', PREPROCESSING, 'wildfire')
            self.assertEqual(len(test), 12)
            self.assertTrue(test.frame.peril_type.eq('wildfire').all())
            table = pd.read_parquet(root / 'buildings_slim.parquet')
            excluded_id = table.iloc[0].building_id
            table.loc[0, ['usable_for_training', 'damage', 'before_path']] = [False, 'un-classified', None]
            table.to_parquet(root / 'buildings_slim.parquet', index=False)
            self.assertEqual(audit_table(root)['usable_rows'], 23)
            eligible_train = make_dataset(root, 'train', PREPROCESSING)
            self.assertNotIn(excluded_id, set(eligible_train.frame.building_id))
            table.loc[table.split.eq('test'), 'scene_id'] = table.iloc[1].scene_id
            table.to_parquet(root / 'buildings_slim.parquet', index=False)
            with self.assertRaisesRegex(ValueError, 'scene'):
                audit_table(root)

    def test_train_resume_export_and_data_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, model_path = make_fixture(base)
            def arguments(out, epochs, resume=False):
                values = ['train', '--root', str(root), '--out', str(out), '--model-path', str(model_path),
                          '--epochs', str(epochs), '--patience', '5', '--head-width', '16',
                          '--batch-size', '4', '--development', '--device', 'cpu', '--no-augment']
                return parser().parse_args(values + (['--resume'] if resume else []))
            uninterrupted, resumed = base / 'uninterrupted', base / 'resumed'
            train(arguments(uninterrupted, 2))
            train(arguments(resumed, 1))
            train(arguments(resumed, 2, True))
            full = torch.load(uninterrupted / 'last.pt', weights_only=True)
            continued = torch.load(resumed / 'last.pt', weights_only=True)
            self.assertEqual(full['history'], continued['history'])
            for name in full['model']:
                torch.testing.assert_close(full['model'][name], continued['model'][name], rtol=0, atol=0)
            self.assertEqual(continued['epoch'], 2)
            args = parser().parse_args(['predict', '--root', str(root), '--checkpoint', str(resumed / 'best.pt'),
                                       '--out', str(base / 'validation'), '--device', 'cpu', '--mc-passes', '4'])
            predict(args)
            predictions = pd.read_csv(base / 'validation' / 'predictions.csv')
            self.assertEqual(len(predictions), 8)
            self.assertTrue(predictions.building_id.is_unique)
            np.testing.assert_allclose(predictions[['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']].sum(1), 1, atol=1e-6)
            self.assertTrue((predictions.mc_variance >= 0).all())
            self.assertTrue((predictions.mc_variance > 0).any())
            table = pd.read_parquet(root / 'buildings_slim.parquet')
            table.loc[0, 'is_sample'] = True
            table.to_parquet(root / 'buildings_slim.parquet', index=False)
            args.out = base / 'changed_data'
            with self.assertRaisesRegex(ValueError, 'data identity'):
                predict(args)


if __name__ == '__main__':
    unittest.main()
