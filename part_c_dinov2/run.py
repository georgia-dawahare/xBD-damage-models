"""Train using validation only; explicitly export predictions in a separate step."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import audit_table, class_weights, make_dataset, sha256_file
from .metrics import CLASS_NAMES, classification_metrics
from .model import PairedDINO
from .resume import (CHECKPOINT_VERSION, EpochSeededDataset, RemainingBatches,
                     StopRequest, TrainingInterrupted, fresh_epoch_state, validate_progress)

PROB_COLUMNS = ['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix('.partial.pt')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_identity():
    root = Path(__file__).resolve().parent.parent
    names = [f'part_c_dinov2/{name}' for name in ['model.py', 'data.py', 'metrics.py', 'run.py', 'resume.py']]
    names += [f'nancy_part_a/data/{name}' for name in ['dataset.py', 'config.py', 'splits.py']]
    return {name: sha256_file(root / name) for name in names}


def git_state():
    root = Path(__file__).resolve().parent.parent
    def git(*args):
        result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else 'unavailable'
    return {'commit': git('rev-parse', 'HEAD'), 'status': git('status', '--porcelain')}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def loader(dataset, batch_size, workers, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, worker_init_fn=seed_worker, generator=generator,
                      pin_memory=False, drop_last=False)


def choose_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but not available')
    return torch.device(name)


def rng_state(generator):
    np_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [np_state[0], np_state[1].tolist(), *np_state[2:]],
            'torch': torch.get_rng_state(), 'shuffle': generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'])
    generator.set_state(state['shuffle'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def epoch(model, batches, device, optimizer=None, criterion=None, scaler=None, *,
          state=None, on_batch=None, stop=None):
    training = optimizer is not None
    model.train(training)
    state = fresh_epoch_state() if state is None else state
    if stop is not None:
        stop.check()
    with torch.set_grad_enabled(training):
        for before, after, label, _ in batches:
            before, after, label = before.to(device), after.to(device), label.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            # AMP is limited to CUDA. CPU verification uses full precision.
            with torch.autocast(device_type=device.type, enabled=training and device.type == 'cuda', dtype=torch.float16):
                logits = model(before, after)
                loss = criterion(logits, label)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; stop and inspect inputs/gradients')
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                        error_if_nonfinite=not scaler.is_enabled())
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                state['skipped_steps'] += int(scaler.get_scale() < old_scale)
            state['total_loss'] += loss.item() * len(label)
            state['n'] += len(label)
            state['batches'] += 1
            state['labels'].extend(label.detach().cpu().tolist())
            state['predictions'].extend(logits.detach().argmax(1).cpu().tolist())
            if on_batch is not None:
                on_batch()
            if stop is not None:
                stop.check()
    if state['n'] == 0:
        raise ValueError('Cannot score an empty epoch')
    result = classification_metrics(state['labels'], state['predictions'])
    # For weighted CE this is a mean of batch losses, not a dataset-weighted CE.
    result['mean_batch_loss_by_examples'] = state['total_loss'] / state['n']
    if training:
        result['amp_skipped_steps'] = state['skipped_steps']
    return result


def train(args):
    with StopRequest() as stop:
        return _train(args, stop)


def _train(args, stop):
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError('Outputs must be outside the shared dataset')
    if root.name == 'sample' and not args.development:
        raise ValueError('Use --development for the nonrepresentative sample package')
    seed_all(args.seed)
    device = choose_device(args.device)
    audit = audit_table(root, args.held_out_peril)
    model_path = args.model_path.resolve()
    identity = json.loads((model_path / 'model_revision.json').read_text())
    if not args.development and identity['repo'] != 'facebook/dinov2-base':
        raise ValueError('Production experiments require the planned facebook/dinov2-base backbone')
    for name, expected in identity['files'].items():
        if sha256_file(model_path / name) != expected:
            raise ValueError(f'Changed pretrained model file: {name}')
    processor = json.loads((model_path / 'preprocessor_config.json').read_text())
    preprocessing = {'mean': processor['image_mean'], 'std': processor['image_std']}
    train_data = make_dataset(root, 'train', preprocessing, args.held_out_peril, augment=not args.no_augment)
    val_data = make_dataset(root, 'validation', preprocessing, args.held_out_peril)
    generator = torch.Generator().manual_seed(args.seed)
    model = PairedDINO.from_local(model_path, unfreeze_last_n=args.unfreeze_last_n,
                                 head_width=args.head_width, dropout=args.dropout).to(device)
    weights = class_weights(train_data.frame, args.class_weights)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    groups = [{'params': model.head.parameters(), 'lr': args.head_lr}]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if backbone_params:
        groups.append({'params': backbone_params, 'lr': args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    model_config = {'backbone_config': model.backbone.config.to_dict(),
                    'unfreeze_last_n': args.unfreeze_last_n, 'head_width': args.head_width, 'dropout': args.dropout}
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    # Save frequency and worker count do not change sample order or augmentations.
    invariant = {key: value for key, value in settings.items()
                 if key not in ['resume', 'resume_if_exists', 'epochs', 'device', 'workers',
                                'checkpoint_every_steps', 'checkpoint_every_seconds']}
    contract = {'settings': invariant, 'data': audit, 'pretrained': identity,
                'source': source_identity(), 'device_type': device.type}
    history, best, bad_epochs, completed_epoch, global_step = [], -1.0, 0, 0, 0
    progress = None
    resuming = args.resume or (args.resume_if_exists and (out / 'last.pt').is_file())
    if resuming:
        checkpoint = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        if checkpoint.get('format_version') != CHECKPOINT_VERSION:
            raise ValueError('Unsupported checkpoint format; use the original code or a new run')
        if checkpoint['contract'] != contract:
            raise ValueError('Resume refused: settings, data, pretrained files, code or device type have changed')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, best, bad_epochs = checkpoint['history'], checkpoint['best_macro_f1'], checkpoint['bad_epochs']
        completed_epoch, global_step = checkpoint['epoch'], checkpoint['global_step']
        progress = checkpoint['progress']
        validate_progress(progress, len(train_data), args.batch_size, completed_epoch)
        if [row['epoch'] for row in history] != list(range(1, completed_epoch + 1)):
            raise ValueError('Checkpoint history and completed epoch disagree')
        expected_steps = completed_epoch * ((len(train_data) + args.batch_size - 1) // args.batch_size)
        if global_step != expected_steps + (progress['train_state']['batches'] if progress else 0):
            raise ValueError('Checkpoint step count and batch cursor disagree')
        if args.epochs < completed_epoch + int(progress is not None):
            raise ValueError('Requested epochs precede the saved training progress')
        restore_rng(checkpoint['rng'], generator)
        record = json.loads((out / 'run.json').read_text())
        record.setdefault('resume_events', []).append({
            'utc': datetime.now(timezone.utc).isoformat(), 'from_epoch': checkpoint['epoch'],
            'from_batch': progress['train_state']['batches'] if progress else 0,
            'requested_epochs': args.epochs, 'device': str(device), 'workers': args.workers})
        write_json(out / 'run.json', record)
    else:
        out.mkdir(parents=True, exist_ok=False)
        record = {
            'created_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv,
            'settings': settings, 'contract': contract, 'git': git_state(),
            'environment': {name: importlib.metadata.version(name) for name in
                            ['torch', 'transformers', 'numpy', 'pandas', 'pyarrow', 'Pillow', 'huggingface_hub']},
            'python': sys.version, 'device': str(device), 'class_order': CLASS_NAMES,
            'precision': 'CUDA training uses fp16 AMP; validation and prediction use fp32.',
            'preprocessing': {**preprocessing, 'size': 224, 'resize': False, 'center_crop': False,
                              'rescale_once': 'uint8 / 255; then (x - mean) / std'},
            'class_weights_from_train_only': weights.tolist() if weights is not None else None,
            'trainable_parameters': {name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                                     for name, module in [('backbone', model.backbone), ('head', model.head)]},
            'limitations': 'Seeds reduce variability; bitwise reproducibility across devices is not guaranteed.',
            'checkpoint_policy': 'Atomic batch-boundary snapshots; stateless per-row Torch augmentation. '
                                 'Interrupted validation is rerun before model selection.',
        }
    record['status'] = 'running'
    write_json(out / 'run.json', record)
    write_json(out / 'history.json', history)
    last_marker, last_save_step, last_save_time = None, global_step, time.monotonic()

    def snapshot():
        return {'format_version': CHECKPOINT_VERSION,
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(), 'epoch': completed_epoch, 'history': history,
                'progress': progress, 'global_step': global_step,
                'best_macro_f1': best, 'bad_epochs': bad_epochs, 'rng': rng_state(generator),
                'model_config': model_config, 'preprocessing': preprocessing, 'contract': contract}

    def save_last():
        nonlocal last_marker, last_save_step, last_save_time
        marker = (completed_epoch, progress['epoch'] if progress else None, global_step)
        if marker != last_marker:
            save_checkpoint(out / 'last.pt', snapshot())
            last_marker, last_save_step, last_save_time = marker, global_step, time.monotonic()

    def after_batch():
        nonlocal global_step
        global_step += 1
        if (global_step - last_save_step >= args.checkpoint_every_steps
                or time.monotonic() - last_save_time >= args.checkpoint_every_seconds
                or stop.signum is not None):
            save_last()

    # Establish a recoverable starting point before performing any updates.
    save_last()
    if bad_epochs >= args.patience:
        print('Already stopped by validation patience. Use a new run for a new training policy.')
        record['status'] = 'completed'
        write_json(out / 'run.json', record)
        return out
    try:
        for number in range(completed_epoch + 1, args.epochs + 1):
            if progress is None:
                progress = {'epoch': number, 'order': torch.randperm(len(train_data), generator=generator),
                            'train_state': fresh_epoch_state()}
            sampler = RemainingBatches(progress['order'], args.batch_size, progress['train_state']['batches'])
            # Worker startup must never consume the model or shuffle RNG streams.
            train_batches = DataLoader(EpochSeededDataset(train_data, args.seed, number),
                                       batch_sampler=sampler, num_workers=args.workers, worker_init_fn=seed_worker,
                                       generator=torch.Generator().manual_seed((args.seed + number) % (2 ** 63)))
            training = epoch(model, train_batches, device, optimizer, criterion, scaler,
                             state=progress['train_state'], on_batch=after_batch, stop=stop)
            save_last()  # Preserve completed training even if validation is interrupted.
            val_batches = loader(val_data, args.batch_size, args.workers,
                                 generator=torch.Generator().manual_seed((args.seed + number) % (2 ** 63)))
            validation = epoch(model, val_batches, device, criterion=nn.CrossEntropyLoss(), stop=stop)
            improved = validation['macro_f1'] > best
            best = max(best, validation['macro_f1'])
            bad_epochs = 0 if improved else bad_epochs + 1
            history.append({'epoch': number, 'train': training, 'validation': validation})
            completed_epoch, progress = number, None
            if improved:
                save_checkpoint(out / 'best.pt', snapshot())
            save_last()
            write_json(out / 'history.json', history)
            print(json.dumps({'epoch': number, 'train_loss': training['mean_batch_loss_by_examples'],
                              'val_macro_f1': validation['macro_f1'], 'best': best}), flush=True)
            if bad_epochs >= args.patience:
                break
    except TrainingInterrupted as interrupted:
        save_last()
        record['status'] = 'interrupted'
        record.setdefault('interruptions', []).append({
            'utc': datetime.now(timezone.utc).isoformat(), 'signal': interrupted.signum,
            'completed_epoch': completed_epoch, 'global_step': global_step,
            'epoch_batch': progress['train_state']['batches'] if progress else 0})
        write_json(out / 'run.json', record)
        raise
    record['status'] = 'completed'
    write_json(out / 'run.json', record)
    return out


def predict(args):
    device = choose_device(args.device)
    seed_all(args.seed)
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError('Outputs must be outside the shared dataset')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('progress') is not None:
        raise ValueError('Use a completed-epoch checkpoint such as best.pt for evaluation')
    if checkpoint['contract']['source'] != source_identity():
        raise ValueError('Code changed since training; use the recorded version for evaluation')
    held_out = checkpoint['contract']['settings']['held_out_peril']
    audit = audit_table(root, held_out)
    if audit != checkpoint['contract']['data']:
        raise ValueError('Evaluation data identity differs from training')
    if args.split == 'in_domain_test' and not held_out:
        raise ValueError('in_domain_test exists only in held-out-peril experiments')
    dataset = make_dataset(root, args.split, checkpoint['preprocessing'], held_out)
    model = PairedDINO.from_checkpoint_config(checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    batches = loader(dataset, args.batch_size, args.workers)
    if args.mc_passes == 1 or args.mc_passes < 0:
        raise ValueError('Use mc-passes=0 (disabled) or at least 2')
    out.mkdir(parents=True, exist_ok=False)
    fields = ['building_id', *PROB_COLUMNS, 'logit_0', 'logit_1', 'logit_2', 'logit_3',
              'pred_label', 'label', 'disaster', 'peril_type', 'confidence_margin', 'entropy']
    if args.mc_passes:
        fields += ['mc_variance', 'mc_predictive_entropy']
    lookup = dataset.frame.set_index('building_id')
    rows = []
    with torch.no_grad():
        for before, after, label, meta in batches:
            before, after = before.to(device), after.to(device)
            features = model.pair_features(before, after)
            logits = model.head(features).float()
            scores = logits.softmax(1)
            top = scores.topk(2, dim=1).values
            entropy = -(scores * scores.clamp_min(1e-12).log()).sum(1)
            mc_var = mc_entropy = None
            if args.mc_passes:
                # Only the classifier dropout is stochastic; the backbone stays in eval.
                for module in model.head.modules():
                    if isinstance(module, nn.Dropout):
                        module.train()
                samples = torch.stack([model.head(features).float().softmax(1) for _ in range(args.mc_passes)])
                mean = samples.mean(0)
                mc_var = samples.var(0, unbiased=False).mean(1).cpu().tolist()
                mc_entropy = (-(mean * mean.clamp_min(1e-12).log()).sum(1)).cpu().tolist()
                model.eval()
            score_rows, logit_rows = scores.cpu().tolist(), logits.cpu().tolist()
            predicted = scores.argmax(1).cpu().tolist()
            margins = (top[:, 0] - top[:, 1]).cpu().tolist()
            entropies = entropy.cpu().tolist()
            for i, building_id in enumerate(meta['building_id']):
                item = lookup.loc[building_id]
                row = dict(zip(PROB_COLUMNS, score_rows[i]))
                row.update({f'logit_{j}': value for j, value in enumerate(logit_rows[i])})
                row.update(building_id=building_id, label=int(label[i]),
                           pred_label=predicted[i], disaster=item.disaster, peril_type=item.peril_type,
                           confidence_margin=margins[i], entropy=entropies[i])
                if args.mc_passes:
                    row.update(mc_variance=mc_var[i], mc_predictive_entropy=mc_entropy[i])
                rows.append(row)
    ids = [row['building_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(dataset.frame.building_id):
        raise RuntimeError('Prediction coverage or uniqueness check failed')
    if not np.isfinite([[row[name] for name in fields if name not in
                          ['building_id', 'disaster', 'peril_type']] for row in rows]).all():
        raise RuntimeError('Nonfinite prediction scores')
    temporary = out / 'predictions.partial.csv'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / 'predictions.csv')
    metrics = classification_metrics([r['label'] for r in rows], [r['pred_label'] for r in rows])
    by_peril = {}
    for peril in sorted({r['peril_type'] for r in rows}):
        group = [r for r in rows if r['peril_type'] == peril]
        by_peril[peril] = classification_metrics([r['label'] for r in group], [r['pred_label'] for r in group])
    write_json(out / 'metrics.json', {'overall': metrics, 'by_peril': by_peril})
    write_json(out / 'evaluation.json', {
        'checkpoint_sha256': sha256_file(args.checkpoint), 'checkpoint_epoch': checkpoint['epoch'],
        'data': audit, 'split': args.split, 'n_predictions': len(rows), 'class_order': CLASS_NAMES,
        'mc_passes': args.mc_passes, 'seed': args.seed, 'device': str(device),
        'development': checkpoint['contract']['settings']['development'],
        'score_note': 'Softmax scores are not calibrated probabilities. MC variance is head-dropout only.',
    })
    print(json.dumps(metrics), flush=True)
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    audit = subs.add_parser('audit', help='Check table eligibility and experiment splits')
    audit.add_argument('--root', type=Path, required=True)
    audit.add_argument('--held-out-peril')
    t = subs.add_parser('train')
    e = subs.add_parser('predict')
    for sub in (t, e):
        sub.add_argument('--root', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True, help='A new output directory')
        sub.add_argument('--batch-size', type=int, default=16)
        sub.add_argument('--workers', type=int, default=0)
        sub.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
        sub.add_argument('--seed', type=int, default=2271)
    t.add_argument('--model-path', type=Path, required=True)
    t.add_argument('--held-out-peril')
    t.add_argument('--unfreeze-last-n', type=int, default=0)
    t.add_argument('--head-width', type=int, default=256)
    t.add_argument('--dropout', type=float, default=0.1)
    t.add_argument('--epochs', type=int, default=10)
    t.add_argument('--patience', type=int, default=3)
    t.add_argument('--head-lr', type=float, default=1e-3)
    t.add_argument('--backbone-lr', type=float, default=1e-5)
    t.add_argument('--weight-decay', type=float, default=1e-4)
    t.add_argument('--class-weights', choices=['none', 'inverse-sqrt'], default='inverse-sqrt')
    t.add_argument('--no-augment', action='store_true')
    t.add_argument('--development', action='store_true', help='Mark toy/sample experiments explicitly')
    t.add_argument('--resume', action='store_true', help='Require and continue last.pt, including a partial epoch')
    t.add_argument('--resume-if-exists', action='store_true', help='Resume last.pt automatically on Slurm restart')
    t.add_argument('--checkpoint-every-steps', type=int, default=100,
                   help='Save after this many processed training batches')
    t.add_argument('--checkpoint-every-seconds', type=float, default=300,
                   help='Also save at the first batch boundary after this interval')
    e.add_argument('--checkpoint', type=Path, required=True)
    e.add_argument('--split', choices=['validation', 'test', 'in_domain_test'], default='validation')
    e.add_argument('--mc-passes', type=int, default=0)
    return p


def main():
    args = parser().parse_args()
    if args.command == 'audit':
        print(json.dumps(audit_table(args.root, args.held_out_peril), indent=2))
    else:
        if args.batch_size <= 0 or args.workers < 0:
            raise ValueError('Batch size must be positive and workers nonnegative')
        if args.command == 'train':
            if min(args.epochs, args.patience, args.head_lr, args.backbone_lr) <= 0 or args.weight_decay < 0:
                raise ValueError('Invalid training hyperparameters')
            if args.checkpoint_every_steps <= 0 or not np.isfinite(args.checkpoint_every_seconds) or args.checkpoint_every_seconds <= 0:
                raise ValueError('Checkpoint intervals must be positive and finite')
            try:
                train(args)
            except TrainingInterrupted as interrupted:
                print(str(interrupted), flush=True)
                raise SystemExit(interrupted.exit_code)
        else:
            predict(args)


if __name__ == '__main__':
    main()
