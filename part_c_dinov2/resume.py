"""Batch-boundary recovery without depending on DataLoader prefetch progress."""
import signal

import torch
from torch.utils.data import Dataset, Sampler

CHECKPOINT_VERSION = 2
REQUEUE_EXIT_CODE = 75


class TrainingInterrupted(Exception):
    """Raised at a safe boundary, never from inside a signal handler."""

    def __init__(self, signum):
        self.signum = signum
        self.exit_code = REQUEUE_EXIT_CODE if signum == signal.SIGUSR1 else 128 + signum
        super().__init__(f'Training stopped after checkpoint: {signal.Signals(signum).name}')


class StopRequest:
    """Signals request a save; the training loop finishes the current batch first."""

    def __init__(self):
        self.signum = None
        self.previous = {}

    def __enter__(self):
        for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            self.previous[signum] = signal.signal(signum, self.request)
        return self

    def request(self, signum, _frame):
        # An explicit termination/cancellation takes precedence over a requeue notice.
        if self.signum is None or signum != signal.SIGUSR1:
            self.signum = signum

    def check(self):
        if self.signum is not None:
            raise TrainingInterrupted(self.signum)

    def __exit__(self, *_):
        for signum, handler in self.previous.items():
            signal.signal(signum, handler)


class EpochSeededDataset(Dataset):
    """The current paired flips use Torch RNG, seeded by epoch and row index.

    Restoring a worker's mutable RNG is insufficient when it has prefetched items.
    Each row instead gets its own reproducible augmentation. fork_rng preserves
    the caller's CPU RNG, so workers=0 does not consume classifier dropout RNG.
    No CUDA state is accessed in data-loading workers.
    """

    def __init__(self, dataset, seed, epoch):
        self.dataset, self.seed, self.epoch = dataset, seed, epoch

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        seed = (self.seed + self.epoch * len(self) + int(index)) % (2 ** 63)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            return self.dataset[index]


class RemainingBatches(Sampler):
    """Yield only unprocessed batches from a checkpoint's fixed epoch order."""

    def __init__(self, order, batch_size, completed_batches):
        self.order, self.batch_size, self.completed = order, batch_size, completed_batches

    def __iter__(self):
        for start in range(self.completed * self.batch_size, len(self.order), self.batch_size):
            yield self.order[start:start + self.batch_size].tolist()

    def __len__(self):
        return (len(self.order) + self.batch_size - 1) // self.batch_size - self.completed


def fresh_epoch_state():
    return {'total_loss': 0.0, 'n': 0, 'batches': 0, 'skipped_steps': 0,
            'labels': [], 'predictions': []}


def validate_progress(progress, size, batch_size, completed_epoch):
    if progress is None:
        return
    order, state = progress['order'], progress['train_state']
    if (progress['epoch'] != completed_epoch + 1 or order.dtype != torch.int64
            or order.shape != (size,) or not torch.equal(order.sort().values, torch.arange(size))):
        raise ValueError('Invalid checkpoint epoch or sample order')
    total_batches = (size + batch_size - 1) // batch_size
    if (not 0 <= state['batches'] <= total_batches
            or state['n'] != min(state['batches'] * batch_size, size)
            or len(state['labels']) != state['n'] or len(state['predictions']) != state['n']):
        raise ValueError('Invalid checkpoint batch cursor or training statistics')
