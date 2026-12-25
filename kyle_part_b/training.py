from pathlib import Path
from itertools import combinations
import hashlib
import os
import random
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader, Sampler
from copy import copy
import matplotlib.pyplot as plt
from nancy_part_a.data.dataset import XBDataset
from nancy_part_a.data.config import LABELS


# Labels:
# 0 = no-damage
# 1 = minor-damage
# 2 = major-damage
# 3 = destroyed
CLASS_NAMES = list(LABELS)
PROB_COLUMNS = ["p_no_damage", "p_minor", "p_major", "p_destroyed"]
SEED = 2271


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PairedTransform:
    """Convert two PIL images to tensors and apply identical geometry."""

    def __init__(self, training=False):
        self.training = training

    def __call__(self, before, after):
        images = []

        for image in (before, after):
            array = np.array(image.convert("RGB"), copy=True)
            image_tensor = torch.from_numpy(array).permute(2, 0, 1).float()
            images.append(image_tensor / 255.0)

        pair = torch.stack(images)  # (2, 3, H, W)

        if self.training:
            if torch.rand(()).item() < 0.5:
                pair = torch.flip(pair, dims=[3])

            if torch.rand(()).item() < 0.5:
                pair = torch.flip(pair, dims=[2])

            turns = int(torch.randint(0, 4, ()).item())
            pair = torch.rot90(pair, turns, dims=[2, 3])

        # Fixed normalization for this model trained from scratch.
        pair = (pair - 0.5) / 0.5

        return pair[0], pair[1]


def check_separate_scenes(*datasets):
    """Catch repeated buildings or scenes across the selected splits."""
    for first, second in combinations(datasets, 2):
        for column in ("building_id", "scene_id"):
            overlap = set(first.frame[column]) & set(second.frame[column])

            if overlap:
                raise ValueError(
                    f"Splits share {len(overlap)} {column} values."
                )


def get_class_weights(dataset):
    """Calculate class weights using training labels only."""
    labels = dataset.frame["damage"].map(LABELS).to_numpy(dtype=np.int64)
    counts = np.bincount(labels, minlength=4)

    if np.any(counts == 0):
        raise ValueError(
            f"Training must contain all four classes; counts={counts}"
        )

    # Inverse square-root frequency gives rare classes more influence.
    weights = torch.tensor(counts, dtype=torch.float32).rsqrt()
    weights = weights / weights.mean()

    print("Training counts:", dict(zip(CLASS_NAMES, counts.tolist())))
    return weights


class ConvBlock(nn.Module):
    """Two convolution blocks followed by 2x2 pooling."""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                input_channels, output_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),

            nn.Conv2d(
                output_channels, output_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),

            nn.MaxPool2d(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class SiameseDamageCNN(nn.Module):
    """One shared image encoder and a four-class damage classifier."""

    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBlock(3, 32),       # (N, 32, 112, 112)
            ConvBlock(32, 64),      # (N, 64, 56, 56)
            ConvBlock(64, 128),     # (N, 128, 28, 28)
            ConvBlock(128, 256),    # (N, 256, 14, 14)

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),          # (N, 256)
        )

        self.classifier = nn.Sequential(
            nn.Linear(3 * 256, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, before: Tensor, after: Tensor) -> Tensor:
        """
        args:
            before: normalized tensor of shape (N, 3, 224, 224)
            after: normalized tensor of shape (N, 3, 224, 224)

        returns:
            scores: unnormalized class scores of shape (N, 4)
        """
        if before.shape != after.shape:
            raise ValueError(
                "Before and after batches must have matching shapes."
            )

        batch_size = before.shape[0]

        # Both dates pass through the same encoder.
        features = self.encoder(torch.cat([before, after], dim=0))

        before_features = features[:batch_size]  # (N, 256)
        after_features = features[batch_size:]   # (N, 256)

        difference = torch.abs(after_features - before_features)

        combined = torch.cat(
            [before_features, after_features, difference],
            dim=1,
        )  # (N, 768)

        scores = self.classifier(combined)  # (N, 4)
        return scores


def classification_metrics(confusion):
    """Rows are true classes; columns are predicted classes."""
    matrix = confusion.float()

    true_positive = matrix.diag()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)

    precision = true_positive / predicted.clamp(min=1)
    recall = true_positive / support.clamp(min=1)
    f1 = 2 * true_positive / (support + predicted).clamp(min=1)

    # Classes 1, 2 and 3 all count as damage for binary detection.
    damage_tp = matrix[1:, 1:].sum()
    damage_fp = matrix[0, 1:].sum()
    damage_fn = matrix[1:, 0].sum()

    damage_f1 = 2 * damage_tp / (
        2 * damage_tp + damage_fp + damage_fn
    ).clamp(min=1)

    return {
        "accuracy": (
            true_positive.sum() / matrix.sum().clamp(min=1)
        ).item(),
        "macro_f1": f1.mean().item(),
        "damage_f1": damage_f1.item(),
        "precision": precision.cpu().tolist(),
        "recall": recall.cpu().tolist(),
        "f1": f1.cpu().tolist(),
        "support": support.cpu().tolist(),
        "confusion": confusion.cpu().numpy(),
    }


class EpochSampler(Sampler):
    """Shuffle reproducibly, resuming without rereading completed batches."""

    def __init__(self, dataset, seed=SEED):
        self.size = len(dataset)
        self.seed = seed
        self.epoch = 1
        self.start_index = 0

    def set_epoch(self, epoch, start_index=0):
        if not 0 <= start_index <= self.size:
            raise ValueError("Checkpoint position is outside the dataset.")
        self.epoch = epoch
        self.start_index = start_index

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        return iter(order[self.start_index:])

    def __len__(self):
        return self.size - self.start_index


def atomic_torch_save(state, path):
    """Keep the previous checkpoint intact until its replacement is written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_epoch(
    model, loader, criterion, device,
    optimizer=None, collect_predictions=False,
    description=None, log_every=100, initial_progress=None,
    checkpoint_callback=None, checkpoint_every=100,
):
    """Train when an optimizer is supplied; otherwise evaluate."""
    training = optimizer is not None
    model.train(training)

    progress = initial_progress or {}
    confusion = progress.get("confusion", torch.zeros(4, 4, dtype=torch.long))
    confusion = confusion.to(device).clone()
    total_loss = progress.get("total_loss", 0.0)
    total_weight = progress.get("total_weight", 0.0)
    batch_offset = progress.get("completed_batches", 0)
    total_batches = batch_offset + len(loader)
    data_seconds = progress.get("data_seconds", 0.0)
    step_seconds = progress.get("step_seconds", 0.0)
    previous_seconds = progress.get("elapsed_seconds", 0.0)
    rows = []

    if len(loader) == 0 and total_weight > 0:
        if description:
            print(f"{description}: all {batch_offset} batches already checkpointed", flush=True)
        metrics = classification_metrics(confusion)
        metrics["loss"] = total_loss / total_weight
        return metrics, pd.DataFrame(rows)
    if description:
        print(f"{description}: starting at batch {batch_offset + 1}/{total_batches}", flush=True)
    started = perf_counter()
    waiting_since = started
    for batch_number, (before, after, labels, metadata) in enumerate(
        loader, start=batch_offset + 1
    ):
        data_seconds += perf_counter() - waiting_since
        step_started = perf_counter()
        before = before.to(device, non_blocking=True)
        after = after.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            scores = model(before, after)

            # The criterion uses reduction="sum".
            # Normalize by the sum of the observed target-class weights.
            loss_sum = criterion(scores, labels)
            weight_sum = criterion.weight[labels].sum()
            loss = loss_sum / weight_sum

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss_sum.detach().item()
        total_weight += weight_sum.item()

        predicted = scores.detach().argmax(dim=1)

        indices = labels * 4 + predicted
        confusion += torch.bincount(
            indices, minlength=16
        ).reshape(4, 4)

        if collect_predictions:
            probabilities = scores.detach().softmax(dim=1).cpu().tolist()

            for building_id, label, prediction, probability in zip(
                metadata["building_id"],
                labels.cpu().tolist(),
                predicted.cpu().tolist(),
                probabilities,
            ):
                row = {
                    "building_id": building_id,
                    "label": label,
                    "pred_label": prediction,
                }
                row.update(dict(zip(PROB_COLUMNS, probability)))
                rows.append(row)

        # The loss .item() above waits for GPU computation. These timings measure
        # loader wait and training step wall time, not a separate GPU profiler.
        step_seconds += perf_counter() - step_started
        elapsed = previous_seconds + perf_counter() - started
        if description and (
            batch_number == batch_offset + 1
            or batch_number % log_every == 0
            or batch_number == total_batches
        ):
            eta = elapsed / batch_number * (total_batches - batch_number)
            print(
                f"{description} | batch {batch_number}/{total_batches} | "
                f"loss {total_loss / total_weight:.4f} | "
                f"elapsed {elapsed / 60:.1f} min | ETA {eta / 60:.1f} min | "
                f"loader wait {data_seconds / batch_number:.3f}s/batch | "
                f"step {step_seconds / batch_number:.3f}s/batch",
                flush=True,
            )
        if checkpoint_callback is not None and (
            batch_number % checkpoint_every == 0
            or batch_number == total_batches
        ):
            checkpoint_callback({
                "completed_batches": batch_number,
                "confusion": confusion.detach().cpu().clone(),
                "total_loss": total_loss,
                "total_weight": total_weight,
                "data_seconds": data_seconds,
                "step_seconds": step_seconds,
                "elapsed_seconds": elapsed,
            })
        waiting_since = perf_counter()

    metrics = classification_metrics(confusion)
    metrics["loss"] = total_loss / total_weight

    return metrics, pd.DataFrame(rows)


def save_training_progress(history, output_dir):
    """Save full-training measurements and loss/accuracy plots each epoch."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Replace completed files so an interrupted write leaves the last good copy.
    history_temporary = output_dir / "history.csv.tmp"
    history.to_csv(history_temporary, index=False)
    history_temporary.replace(output_dir / "history.csv")

    curves, axes = plt.subplots(1, 2, figsize=(10, 4))

    for split, label in (("train", "Training"), ("validation", "Validation")):
        axes[0].plot(
            history["epoch"],
            history[f"{split}_loss"].clip(lower=1e-8),
            label=label,
        )
        axes[1].plot(
            history["epoch"],
            history[f"{split}_accuracy"],
            label=label,
        )

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(-0.05, 1.05)

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()

    curves.suptitle("Training and validation")
    curves.tight_layout()

    try:
        curves_temporary = output_dir / "training_curves.tmp.png"
        curves.savefig(curves_temporary, dpi=150)
        curves_temporary.replace(output_dir / "training_curves.png")
    finally:
        plt.close(curves)


def fit(
    model, train_loader, validation_loader, class_weights, device,
    epochs=40, learning_rate=1e-3, patience=8, checkpoint_path=None,
    output_dir=None, resume_path=None, checkpoint_every=100,
    run_config=None,
):
    """Select by validation F1; resume model, optimizer and batch position.

    Worker augmentation RNG may differ after restarting; continuation is not
    guaranteed to be bit-for-bit identical to an uninterrupted run.
    """
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive.")
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        reduction="sum",
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_score = -1.0
    best_state = None
    stale_epochs = 0
    history = []
    start_epoch = 1
    train_progress = None
    early_stopped = False

    def dataset_signature(dataset):
        if not hasattr(dataset, "frame"):
            return None
        columns = [
            name for name in (
                "building_id", "scene_id", "before_path", "after_path", "damage"
            ) if name in dataset.frame.columns
        ]
        hashes = pd.util.hash_pandas_object(dataset.frame[columns], index=False)
        return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()

    config = {
        "seed": SEED,
        "batch_size": train_loader.batch_size,
        "train_size": len(train_loader.dataset),
        "validation_size": len(validation_loader.dataset),
        "train_signature": dataset_signature(train_loader.dataset),
        "validation_signature": dataset_signature(validation_loader.dataset),
        "class_weights": class_weights.cpu().tolist(),
        "learning_rate": learning_rate,
        "patience": patience,
        "run_config": run_config,
    }
    if resume_path is not None:
        resume_path = Path(resume_path)
        if not isinstance(train_loader.sampler, EpochSampler):
            raise ValueError("Batch resumption requires EpochSampler.")
        if resume_path.is_file():
            # This file is produced by this script and includes Python/NumPy RNG
            # state as well as tensors. Only load your own trusted checkpoints.
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            if saved.get("format_version") != 1 or saved["config"] != config:
                raise ValueError(
                    "Checkpoint configuration differs. Restore the original "
                    "settings or use a new SIAMESE_OUTPUT_DIR for a fresh run."
                )
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            scheduler.load_state_dict(saved["scheduler_state_dict"])
            best_state = saved["best_state"]
            best_score = saved["best_score"]
            stale_epochs = saved["stale_epochs"]
            history = saved["history"]
            start_epoch = saved["epoch"]
            train_progress = saved["train_progress"]
            early_stopped = saved["early_stopped"]
            random.setstate(saved["python_rng"])
            np.random.set_state(saved["numpy_rng"])
            torch.set_rng_state(saved["torch_rng"])
            if device.type == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            completed = (train_progress or {}).get("completed_batches", 0)
            print(
                f"Resumed {resume_path}: epoch {start_epoch}, "
                f"{completed} training batches already completed",
                flush=True,
            )

    def save_latest(epoch, progress=None, stopped=False):
        if resume_path is None:
            return
        atomic_torch_save({
            "format_version": 1,
            "config": config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_state": best_state,
            "best_score": best_score,
            "stale_epochs": stale_epochs,
            "history": history,
            "epoch": epoch,
            "train_progress": progress,
            "early_stopped": stopped,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, resume_path)
        position = f"batch {progress['completed_batches']}" if progress else "epoch boundary"
        print(f"Checkpoint saved: epoch {epoch}, {position} -> {resume_path}", flush=True)

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # A resumed finished run can proceed straight to the final evaluation.
    if early_stopped:
        start_epoch = epochs + 1
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = perf_counter()
        previous_seconds = (train_progress or {}).get("elapsed_seconds", 0.0)
        completed = (train_progress or {}).get("completed_batches", 0)
        if isinstance(train_loader.sampler, EpochSampler):
            train_loader.sampler.set_epoch(
                epoch,
                start_index=min(completed * train_loader.batch_size, len(train_loader.dataset)),
            )
        train, _ = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer,
            description=f"Epoch {epoch:02d} train",
            initial_progress=train_progress,
            checkpoint_callback=(lambda progress: save_latest(epoch, progress))
            if resume_path is not None else None,
            checkpoint_every=checkpoint_every,
        )
        validation, _ = run_epoch(
            model, validation_loader, criterion, device,
            description=f"Epoch {epoch:02d} validation",
        )
        epoch_seconds = previous_seconds + perf_counter() - epoch_started

        history.append({
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train["loss"],
            "validation_loss": validation["loss"],
            "train_macro_f1": train["macro_f1"],
            "validation_macro_f1": validation["macro_f1"],
            "train_accuracy": train["accuracy"],
            "validation_accuracy": validation["accuracy"],
            "epoch_seconds": epoch_seconds,
        })

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {train['loss']:.4f} | "
            f"val loss {validation['loss']:.4f} | "
            f"val macro F1 {validation['macro_f1']:.4f} | "
            f"time {epoch_seconds:.1f}s",
            flush=True,
        )

        if validation["macro_f1"] > best_score:
            best_score = validation["macro_f1"]
            stale_epochs = 0

            # Clone tensors so subsequent training cannot change the snapshot.
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

            if checkpoint_path is not None:
                atomic_torch_save({
                    "model_state_dict": best_state,
                    "class_names": CLASS_NAMES,
                    "class_weights": class_weights.cpu(),
                    "epoch": epoch,
                    "validation_macro_f1": best_score,
                    "seed": SEED,
                    "normalization_mean": 0.5,
                    "normalization_std": 0.5,
                }, checkpoint_path)
                print(f"Saved best model: {checkpoint_path}", flush=True)

        else:
            stale_epochs += 1

        scheduler.step(validation["macro_f1"])

        if output_dir is not None:
            save_training_progress(pd.DataFrame(history), output_dir)

        train_progress = None
        save_latest(epoch + 1, stopped=stale_epochs >= patience)
        if stale_epochs >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)




@torch.no_grad()
def predict_damage(model, before_path, after_path, device):
    """
    args:
        before_path: path to a 224x224 before-event building crop
        after_path: path to the matching after-event crop

    returns:
        predicted severity, damage flag, and model scores
    """
    transform = PairedTransform(training=False)

    with Image.open(before_path) as before_image:
        with Image.open(after_path) as after_image:
            before, after = transform(before_image, after_image)

    model.eval()

    scores = model(
        before.unsqueeze(0).to(device),
        after.unsqueeze(0).to(device),
    )
    probabilities = scores.softmax(dim=1)[0].cpu()
    prediction = int(probabilities.argmax().item())

    return {
        "damage_class": CLASS_NAMES[prediction],
        "damage_detected": prediction != 0,
        "damage_score": float(1.0 - probabilities[0].item()),
        "class_scores": dict(zip(CLASS_NAMES, probabilities.tolist())),
    }



def overfit_small_set(train_data, device, per_class=2, max_steps=300):
    """Intentionally memorize a fixed, balanced subset of training buildings."""
    set_seed()
    rng = np.random.default_rng(SEED)
    selected = []

    for name in CLASS_NAMES:
        candidates = np.flatnonzero(
            train_data.frame["damage"].to_numpy() == name
        )

        if len(candidates) < per_class:
            raise ValueError(
                f"Need at least {per_class} training examples of {name}."
            )

        chosen = rng.choice(candidates, per_class, replace=False)
        selected.extend(chosen.tolist())

    # Create a separate view so normal training keeps its augmentation.
    small_data = copy(train_data)
    small_data.frame = (
        train_data.frame.iloc[selected].copy().reset_index(drop=True)
    )
    small_data.transform = PairedTransform(training=False)

    # Cache the exact images used throughout the diagnostic.
    examples = [small_data[index] for index in range(len(small_data))]

    loader = DataLoader(
        examples,
        batch_size=len(examples),
        shuffle=False,
        num_workers=0,
    )

    # Use a disposable model with regularization disabled.
    model = SiameseDamageCNN(dropout=0.0).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.0,
    )

    # Explicit weights are required by the existing run_epoch function.
    # All weights are equal because this subset is balanced.
    criterion = nn.CrossEntropyLoss(
        weight=torch.ones(4, device=device),
        reduction="sum",
    )

    initial, _ = run_epoch(model, loader, criterion, device)

    records = [{
        "step": 0,
        "loss": initial["loss"],
        "accuracy": initial["accuracy"],
    }]

    consecutive_passes = 0
    passed = False

    for step in range(1, max_steps + 1):
        run_epoch(
            model, loader, criterion, device,
            optimizer=optimizer,
        )

        # Check predictions AFTER the update on the same training examples.
        # run_epoch switches the model into evaluation mode here.
        metrics, _ = run_epoch(model, loader, criterion, device)

        records.append({
            "step": step,
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
        })

        if step == 1 or step % 25 == 0:
            print(
                f"Overfit step {step:03d} | "
                f"loss {metrics['loss']:.4f} | "
                f"accuracy {metrics['accuracy']:.1%}",
                flush=True,
            )

        reached_target = (
            metrics["accuracy"] == 1.0
            and metrics["loss"] <= 0.05
        )

        consecutive_passes = (
            consecutive_passes + 1 if reached_target else 0
        )

        if consecutive_passes >= 3:
            passed = True
            break

    final_metrics, _ = run_epoch(model, loader, criterion, device)
    final_metrics["overfit_passed"] = passed

    history = pd.DataFrame(records)

    print(
        f"Overfit check {'PASSED' if passed else 'FAILED'} | "
        f"{len(examples)} training pairs | "
        f"loss {final_metrics['loss']:.4f} | "
        f"accuracy {final_metrics['accuracy']:.1%}"
    )

    return model, loader, history, final_metrics


def plot_overfit_results(
    model, loader, history, device, output_dir=None
):
    """Show learning curves and predictions on the small training subset."""
    criterion = nn.CrossEntropyLoss(
        weight=torch.ones(4, device=device),
        reduction="sum",
    )

    _, predictions = run_epoch(
        model, loader, criterion, device,
        collect_predictions=True,
    )
    predictions = predictions.set_index("building_id")

    # Plot loss and accuracy measured after each optimizer update.
    curves, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(
        history["step"],
        history["loss"].clip(lower=1e-8),
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_xlabel("Optimizer updates")

    axes[1].plot(history["step"], history["accuracy"])
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xlabel("Optimizer updates")

    curves.suptitle("Overfit check: the same small training subset")
    curves.tight_layout()

    # Display every before/after pair with its true and predicted class.
    examples, image_axes = plt.subplots(
        len(loader.dataset),
        2,
        figsize=(9, 2.2 * len(loader.dataset)),
        squeeze=False,
    )

    for row, (before, after, label, metadata) in enumerate(loader.dataset):
        prediction = int(
            predictions.loc[metadata["building_id"], "pred_label"]
        )

        for column, image in enumerate((before, after)):
            # Undo the normalization before displaying the image.
            image = (image * 0.5 + 0.5).clamp(0, 1)

            image_axes[row, column].imshow(
                image.permute(1, 2, 0).numpy()
            )
            image_axes[row, column].axis("off")

        image_axes[row, 0].set_title(
            f"Before | true: {CLASS_NAMES[label]}"
        )
        image_axes[row, 1].set_title(
            f"After | predicted: {CLASS_NAMES[prediction]}",
            color="green" if prediction == label else "red",
        )

    examples.suptitle("Predictions on the memorized training examples")
    examples.tight_layout()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        curves.savefig(output_dir / "overfit_curves.png", dpi=150)
        examples.savefig(output_dir / "overfit_predictions.png", dpi=150)
        history.to_csv(output_dir / "overfit_history.csv", index=False)

    plt.show()
    return curves, examples



def main():
    # Run from the project folder.
    DATA_ROOT = Path("/scratch/<netid>/xbd")
    OUTPUT_DIR = Path(os.environ.get(
        "SIAMESE_OUTPUT_DIR", "/scratch/<netid>/siamese_damage/full_run"
    ))
    RUN_FULL_TRAINING = True
    # Tune workers before changing the batch size. Both can be set in the shell.
    BATCH_SIZE = int(os.environ.get("SIAMESE_BATCH_SIZE", "16"))

    # Keep None for the standard experiment.
    # Use the same setting across all splits for a held-out-peril experiment.
    HELD_OUT_PERIL = None

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    NUM_WORKERS = int(os.environ.get(
        "SIAMESE_NUM_WORKERS", "4" if device.type == "cuda" else "0"
    ))
    if BATCH_SIZE < 1 or NUM_WORKERS < 0:
        raise ValueError("Batch size must be positive and workers nonnegative.")

    for filename in ("buildings_slim.parquet", "preparation.json"):
        if not (DATA_ROOT / filename).is_file():
            raise FileNotFoundError(
                f"Missing {DATA_ROOT / filename}; "
                "set DATA_ROOT to prepared data."
            )

    print("Reading dataset tables...", flush=True)
    train_data = XBDataset(
        DATA_ROOT,
        split="train",
        held_out_peril=HELD_OUT_PERIL,
        transform=PairedTransform(training=True),
        with_meta=True,
    )
    validation_data = XBDataset(
        DATA_ROOT,
        split="validation",
        held_out_peril=HELD_OUT_PERIL,
        transform=PairedTransform(training=False),
        with_meta=True,
    )

    check_separate_scenes(train_data, validation_data)
    class_weights = get_class_weights(train_data)

    # Preserve the dataset's existing scene splits.
    loader_settings = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
    }
    if NUM_WORKERS > 0:
        loader_settings.update(
            persistent_workers=True,
            prefetch_factor=2,
            # Workers load CPU tensors; spawning avoids inheriting CUDA state.
            multiprocessing_context="spawn",
        )

    train_loader = DataLoader(
        train_data,
        sampler=EpochSampler(train_data),
        generator=torch.Generator().manual_seed(SEED),
        **loader_settings,
    )
    validation_loader = DataLoader(
        validation_data,
        shuffle=False,
        generator=torch.Generator().manual_seed(SEED + 1),
        **loader_settings,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Output directory:", OUTPUT_DIR, flush=True)
    print(
        f"Loader: batch size {BATCH_SIZE}, workers {NUM_WORKERS} | "
        f"train {len(train_data)} pairs / {len(train_loader)} batches | "
        f"validation {len(validation_data)} pairs / {len(validation_loader)} batches",
        flush=True,
    )
    resume_path = OUTPUT_DIR / "latest_checkpoint.pt"

    if RUN_FULL_TRAINING and resume_path.is_file():
        print("Existing training checkpoint found; skipping the overfit diagnostic.", flush=True)
    else:
        tiny_model, tiny_loader, tiny_history, tiny_metrics = overfit_small_set(
            train_data,
            device,
            per_class=2,
            max_steps=300,
        )

        plot_overfit_results(
            tiny_model,
            tiny_loader,
            tiny_history,
            device,
            output_dir=OUTPUT_DIR / "overfit_check",
        )
        plt.close("all")

        if not tiny_metrics["overfit_passed"]:
            raise RuntimeError(
                "Small-set overfit target was not reached. "
                "Inspect the plots before starting full training."
            )

        if not RUN_FULL_TRAINING:
            print("Review the plots, then set RUN_FULL_TRAINING = True.")
            return tiny_model, tiny_history, None
        del tiny_model, tiny_loader

    # fit restores a checkpoint when present; otherwise use fresh weights.
    set_seed()
    model = SiameseDamageCNN().to(device)

    print("Starting full training (or restoring its latest checkpoint)...", flush=True)
    history = fit(
        model,
        train_loader,
        validation_loader,
        class_weights,
        device,
        epochs=40,
        learning_rate=1e-3,
        patience=8,
        checkpoint_path=OUTPUT_DIR / "best_model.pt",
        output_dir=OUTPUT_DIR,
        resume_path=resume_path,
        run_config={
            "data_root": str(DATA_ROOT),
            "held_out_peril": HELD_OUT_PERIL,
            "class_names": CLASS_NAMES,
            "normalization_mean": 0.5,
            "normalization_std": 0.5,
        },
    )

    # fit has restored the best validation weights.
    # Evaluate the test split after model selection.
    # Stop persistent loader workers before creating the test loader.
    del train_loader, validation_loader
    test_data = XBDataset(
        DATA_ROOT,
        split="test",
        held_out_peril=HELD_OUT_PERIL,
        transform=PairedTransform(training=False),
        with_meta=True,
    )

    check_separate_scenes(train_data, validation_data, test_data)

    test_loader = DataLoader(
        test_data,
        shuffle=False,
        generator=torch.Generator().manual_seed(SEED + 2),
        **loader_settings,
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        reduction="sum",
    )

    test_metrics, predictions = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        collect_predictions=True,
        description="Test",
    )

    predictions = predictions.merge(
        test_data.frame[["building_id", "disaster", "peril_type"]],
        on="building_id",
        how="left",
        validate="one_to_one",
    )
    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    per_class = pd.DataFrame({
        "damage_class": CLASS_NAMES,
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "support": test_metrics["support"],
    })
    per_class.to_csv(
        OUTPUT_DIR / "per_class_metrics.csv",
        index=False,
    )

    confusion = pd.DataFrame(
        test_metrics["confusion"],
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )
    confusion.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    print(f"Test accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1:  {test_metrics['macro_f1']:.4f}")
    print(f"Damage F1:      {test_metrics['damage_f1']:.4f}")
    print(per_class.to_string(index=False))
    print("Confusion matrix: rows=true, columns=predicted")
    print(confusion)

    return model, history, test_metrics


if __name__ == "__main__":
    model, history, test_metrics = main()
