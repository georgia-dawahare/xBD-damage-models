"""Run from the project folder: python -m unittest kyle_part_b.test_training_resume."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from kyle_part_b import training


class ToyPairs(Dataset):
    def __init__(self):
        self.read_indices = []

    def __len__(self):
        return 13  # Includes a partial last batch.

    def __getitem__(self, index):
        self.read_indices.append(index)
        before = torch.tensor([index / 13, 1.0])
        after = torch.tensor([1.0, index / 13])
        return before, after, index % 4, {"building_id": str(index)}


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Dropout(0.25), nn.Linear(4, 4))

    def forward(self, before, after):
        return self.layers(torch.cat([before, after], dim=1))


class SimulatedTimeout(Exception):
    pass


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)
        torch.set_num_threads(1)

    def fit(self, name, learning_rate=1e-3, patience=8, epochs=2, batch_size=3):
        training.set_seed()
        model = ToyModel()
        train_data = ToyPairs()
        train = DataLoader(
            train_data, batch_size=batch_size,
            sampler=training.EpochSampler(train_data),
            generator=torch.Generator().manual_seed(1),
        )
        validation = DataLoader(
            ToyPairs(), batch_size=3,
            generator=torch.Generator().manual_seed(2),
        )
        folder = self.root / name
        history = training.fit(
            model, train, validation, torch.ones(4), torch.device("cpu"),
            epochs=epochs, learning_rate=learning_rate, patience=patience,
            output_dir=folder, checkpoint_path=folder / "best_model.pt",
            resume_path=folder / "latest_checkpoint.pt", checkpoint_every=2,
        )
        return model, history, train_data

    def assert_same_run(self, expected, actual):
        first_model, first_history, _ = expected
        second_model, second_history, _ = actual
        for key, value in first_model.state_dict().items():
            torch.testing.assert_close(value, second_model.state_dict()[key], rtol=0, atol=0)
        pd.testing.assert_frame_equal(
            first_history.drop(columns="epoch_seconds"),
            second_history.drop(columns="epoch_seconds"),
        )

    def test_resume_within_epoch_restores_optimizer_rng_and_remaining_samples(self):
        expected = self.fit("baseline")
        original_save = training.atomic_torch_save

        def save_then_interrupt(state, path):
            original_save(state, path)
            progress = state.get("train_progress")
            if progress and progress["completed_batches"] == 2:
                raise SimulatedTimeout

        with patch.object(training, "atomic_torch_save", side_effect=save_then_interrupt):
            with self.assertRaises(SimulatedTimeout):
                self.fit("interrupted")
        self.assertFalse((self.root / "interrupted" / "best_model.pt").exists())
        actual = self.fit("interrupted")
        self.assert_same_run(expected, actual)
        order = list(training.EpochSampler(ToyPairs()))
        self.assertEqual(actual[2].read_indices[:7], order[6:])
        self.assertEqual(len(actual[2].read_indices), 7 + 13)
        checkpoint = torch.load(
            self.root / "interrupted" / "latest_checkpoint.pt", weights_only=False,
        )
        self.assertEqual(checkpoint["epoch"], 3)
        self.assertIn("optimizer_state_dict", checkpoint)
        self.assertIn("scheduler_state_dict", checkpoint)
        self.assertTrue((self.root / "interrupted" / "training_curves.png").is_file())

    def test_interrupted_validation_does_not_repeat_training(self):
        expected = self.fit("baseline")
        original_epoch = training.run_epoch

        def interrupt_validation(*args, **kwargs):
            if kwargs.get("optimizer") is None:
                raise SimulatedTimeout
            return original_epoch(*args, **kwargs)

        with patch.object(training, "run_epoch", side_effect=interrupt_validation):
            with self.assertRaises(SimulatedTimeout):
                self.fit("interrupted")
        actual = self.fit("interrupted")
        self.assert_same_run(expected, actual)
        self.assertEqual(len(actual[2].read_indices), 13)  # Only epoch 2.

    def test_completed_and_early_stopped_runs_do_not_retrain(self):
        expected = self.fit("completed")
        actual = self.fit("completed")
        self.assert_same_run(expected, actual)
        self.assertEqual(actual[2].read_indices, [])
        stopped = self.fit("stopped", learning_rate=0, patience=1, epochs=6)
        resumed = self.fit("stopped", learning_rate=0, patience=1, epochs=6)
        self.assertEqual(len(stopped[1]), 2)
        self.assert_same_run(stopped, resumed)
        self.assertEqual(resumed[2].read_indices, [])

    def test_resume_rejects_changed_batch_size(self):
        self.fit("run")
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.fit("run", batch_size=4)

    def test_spawned_workers_can_read_real_image_pairs(self):
        # Exercise XBDataset and PairedTransform without requiring a local copy
        # of the HPC parquet table or installing another parquet engine.
        Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8)).save(self.root / "before.png")
        Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(self.root / "after.png")
        (self.root / "preparation.json").write_text(json.dumps({"crop_settings": {"size": 8}}))
        frame = pd.DataFrame({
            "building_id": [str(i) for i in range(4)],
            "before_path": ["before.png"] * 4,
            "after_path": ["after.png"] * 4,
            "damage": training.CLASS_NAMES,
            "split": ["train"] * 4,
            "usable_for_training": [True] * 4,
        })
        with patch.object(pd, "read_parquet", return_value=frame):
            dataset = training.XBDataset(
                self.root, transform=training.PairedTransform(), with_meta=True,
            )
        loader = DataLoader(
            dataset, batch_size=2, num_workers=2, persistent_workers=True,
            prefetch_factor=2, multiprocessing_context="spawn",
        )
        try:
            for _ in range(2):
                batches = list(loader)
                self.assertEqual(len(batches), 2)
                before, after, labels, metadata = batches[0]
                self.assertEqual(before.shape, (2, 3, 8, 8))
                torch.testing.assert_close(before, torch.full_like(before, 100 / 255 * 2 - 1))
                torch.testing.assert_close(after, torch.full_like(after, 200 / 255 * 2 - 1))
                self.assertEqual(labels.tolist(), [0, 1])
                self.assertEqual(metadata["building_id"], ["0", "1"])
        finally:
            # Explicit shutdown keeps Windows temporary PNGs removable on failure.
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()


if __name__ == "__main__":
    unittest.main()
