"""Exercise real process signals, worker prefetch, and interrupted checkpoint writes."""
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

import torch

from part_c_dinov2.run import parser, predict, train
from part_c_dinov2.tests.test_pipeline import make_fixture

REPO = Path(__file__).resolve().parents[2]


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def assert_same_state(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_same_state(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for first, second in zip(left, right):
                self.assert_same_state(first, second)
        else:
            self.assertEqual(left, right)

    def test_signals_and_torn_writes_resume_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, model_path = make_fixture(base)

            def arguments(out):
                # Keep both stochastic paired flips and classifier dropout enabled.
                return ['train', '--root', str(root), '--out', str(out), '--model-path', str(model_path),
                        '--epochs', '2', '--patience', '5', '--head-width', '16', '--batch-size', '2',
                        '--development', '--device', 'cpu', '--checkpoint-every-steps', '1']

            full_out = base / 'continuous'
            train(parser().parse_args(arguments(full_out)))
            full = torch.load(full_out / 'last.pt', weights_only=True)
            code = textwrap.dedent('''
                import os, signal
                from pathlib import Path
                import torch
                from part_c_dinov2 import run
                torch.set_num_threads(2)
                mode = os.environ['INTERRUPTION_CASE']
                original_save = run.save_checkpoint
                def save_and_signal(path, value):
                    original_save(path, value)
                    progress = value.get('progress')
                    if Path(path).name == 'last.pt' and progress and progress['train_state']['batches'] == 1:
                        if mode in ('term', 'usr1'):
                            os.kill(os.getpid(), signal.SIGTERM if mode == 'term' else signal.SIGUSR1)
                run.save_checkpoint = save_and_signal
                if mode == 'kill':
                    original_torch_save = torch.save
                    def torn_write(value, stream):
                        progress = value.get('progress')
                        if progress and progress['train_state']['batches'] == 2 and str(stream.name).endswith('last.partial.pt'):
                            stream.write(b'incomplete checkpoint')
                            stream.flush()
                            os.kill(os.getpid(), signal.SIGKILL)
                        original_torch_save(value, stream)
                    torch.save = torn_write
                if mode == 'validation':
                    original_epoch = run.epoch
                    def validation_signal(*args, **kwargs):
                        if len(args) == 3:  # Validation receives no optimizer.
                            kwargs['on_batch'] = lambda: os.kill(os.getpid(), signal.SIGTERM)
                        return original_epoch(*args, **kwargs)
                    run.epoch = validation_signal
                if __name__ == '__main__':
                    run.main()
            ''')
            for mode, expected_status in [('term', 143), ('usr1', 75), ('validation', 143), ('kill', -signal.SIGKILL)]:
                with self.subTest(mode=mode):
                    out = base / mode
                    values = arguments(out)
                    if mode == 'usr1':
                        # Exercise the time threshold independently of the step threshold.
                        values[values.index('--checkpoint-every-steps') + 1] = '1000'
                        values += ['--checkpoint-every-seconds', '0.000000001']
                    env = {**os.environ, 'INTERRUPTION_CASE': mode, 'OMP_NUM_THREADS': '2',
                           'MKL_NUM_THREADS': '2', 'PYTHONDONTWRITEBYTECODE': '1'}
                    result = subprocess.run([sys.executable, '-c', code, *values], cwd=REPO, env=env,
                                            capture_output=True, text=True, timeout=40)
                    self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)
                    checkpoint = torch.load(out / 'last.pt', weights_only=True)
                    self.assertEqual(checkpoint['epoch'], 0)
                    self.assertEqual(checkpoint['progress']['train_state']['batches'], 4 if mode == 'validation' else 1)
                    self.assertEqual(checkpoint['history'], [])
                    if mode == 'kill':
                        self.assertEqual((out / 'last.partial.pt').read_bytes(), b'incomplete checkpoint')
                    evaluation = parser().parse_args(['predict', '--root', str(root), '--out', str(base / 'invalid-eval'),
                                                      '--checkpoint', str(out / 'last.pt'), '--device', 'cpu'])
                    with self.assertRaisesRegex(ValueError, 'completed-epoch'):
                        predict(evaluation)
                    # TERM recovery also changes worker count, exercising prefetch-safe augmentation.
                    resumed = parser().parse_args(values + ['--resume-if-exists', '--workers', '2' if mode == 'term' else '0'])
                    train(resumed)
                    actual = torch.load(out / 'last.pt', weights_only=True)
                    for key in ['model', 'optimizer', 'scaler', 'history', 'rng', 'epoch', 'global_step', 'progress']:
                        self.assert_same_state(full[key], actual[key])
                    self.assertEqual(actual['global_step'], 8)
                    self.assertEqual(json.loads((out / 'run.json').read_text())['status'], 'completed')
                    # A restarted already-completed job must exit without another update.
                    if mode == 'term':
                        train(resumed)
                        self.assertEqual(torch.load(out / 'last.pt', weights_only=True)['global_step'], 8)

    def test_batch_shell_forwards_signals_and_requeues_only_usr1(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            binaries = base / 'venv' / 'bin'
            binaries.mkdir(parents=True)
            (binaries / 'activate').write_text(f'export PATH={shlex.quote(str(binaries))}:"$PATH"\n')
            child = binaries / 'python'
            child.write_text(f'#!{sys.executable}\n' + textwrap.dedent('''
                import json, os, signal, sys
                from pathlib import Path
                signal.signal(signal.SIGUSR1, lambda *_: sys.exit(75))
                signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
                Path(os.environ['READY_FILE']).write_text(json.dumps(sys.argv[1:]))
                if os.environ['CHILD_MODE'] == 'error':
                    sys.exit(1)
                if os.environ['CHILD_MODE'] == 'success':
                    sys.exit(0)
                signal.pause()
            '''))
            child.chmod(0o755)
            control = binaries / 'scontrol'
            control.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$REQUEUE_LOG"\n')
            control.chmod(0o755)
            for mode, signum, status in [('usr1', signal.SIGUSR1, 0), ('term', signal.SIGTERM, 143),
                                         ('error', None, 1), ('success', None, 0)]:
                with self.subTest(mode=mode):
                    ready, requeues = base / f'{mode}.ready', base / f'{mode}.requeues'
                    env = {**os.environ, 'XBD_DINO_ENV': str(base / 'venv'), 'SLURM_SUBMIT_DIR': str(base),
                           'SLURM_JOB_ID': '77', 'READY_FILE': str(ready), 'REQUEUE_LOG': str(requeues),
                           'CHILD_MODE': mode}
                    process = subprocess.Popen(['bash', str(REPO / 'part_c_dinov2/hpc/dinov2.sbatch'), 'train'],
                                               env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        deadline = time.monotonic() + 8
                        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertTrue(ready.exists())
                        if signum is not None:
                            process.send_signal(signum)
                        stdout, stderr = process.communicate(timeout=8)
                        self.assertEqual(process.returncode, status, stdout + stderr)
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.communicate()
                    self.assertEqual(json.loads(ready.read_text()), ['-m', 'part_c_dinov2.run', 'train', '--resume-if-exists'])
                    if mode == 'usr1':
                        self.assertEqual(requeues.read_text(), 'requeue 77\n')
                    else:
                        self.assertFalse(requeues.exists())


if __name__ == '__main__':
    unittest.main()
