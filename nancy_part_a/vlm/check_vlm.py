"""Check VLM planning, chunking, per-building checkpoints, resume and merge.

Builds its own tiny slim table (same 12 columns as buildings_slim.parquet) and uses a
fake scorer instead of the model, so it needs no GPU, PyTorch, transformers or real
data. From the nancy_part_a folder:  python -m vlm.check_vlm
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

from data.config import SLIM_COLUMNS, SLIM_TABLE
from vlm.chunks import chunk_count, chunk_rows, eval_buildings
import vlm.run as run

LABELS = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']


def make_slim_table(root, rng):
    """40 test, 12 validation, 12 train buildings; every 10th test one is un-classified."""
    rows = []
    for split, n in (('test', 40), ('validation', 12), ('train', 12)):
        for i in range(n):
            bid = hashlib.sha256(f'{split}:{i}'.encode()).hexdigest()[:24]
            unclassified = split == 'test' and i % 10 == 9
            before, after = f'crops/{bid[:2]}/{bid}_pre.png', f'crops/{bid[:2]}/{bid}_post.png'
            for path in (before, after):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(root / path)
            rows.append(dict(building_id=bid, scene_id=f'socal-fire_{split}_{i // 5:08d}',
                             disaster='socal-fire' if i % 2 else 'hurricane-michael',
                             peril_type='wildfire' if i % 2 else 'hurricane',
                             before_path=before, after_path=after,
                             damage='un-classified' if unclassified else LABELS[i % 4],
                             split=split, source_split={'test': 'hold', 'validation': 'test'}.get(split, 'train'),
                             is_sample=False, usable_for_training=not unclassified,
                             quality_issues='missing_or_unusable_damage' if unclassified else ''))
    frame = pd.DataFrame(rows)[SLIM_COLUMNS]
    frame.to_parquet(root / SLIM_TABLE, index=False)
    return frame


def fake_scorer(images):
    """Deterministic, valid probabilities from the picture contents."""
    m = float(np.asarray(images[1]).mean()) / 255
    raw = np.array([1 + m, 1 + m * 2, 1 + m * 3, 1 + m * 4])
    return (raw / raw.sum()).tolist()


def expect(call, text):
    try:
        call()
    except (RuntimeError, ValueError) as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f'expected an error containing: {text}')


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(prefix='xbd-vlm-check-') as temp:
        root = Path(temp) / 'xbd'
        root.mkdir()
        slim = make_slim_table(root, rng)

        # Which buildings: every usable test building, nothing else.
        test = eval_buildings(slim, 'test')
        assert len(test) == 36 and set(test.split) == {'test'} and test.usable_for_training.all()
        assert 'un-classified' not in set(test.damage)
        assert test.building_id.tolist() == sorted(test.building_id)

        # Chunks: 36 buildings in chunks of 10 -> 4 chunks (10, 10, 10, 6), no overlap, nothing lost.
        size = 10
        assert chunk_count(len(test), size) == 4
        parts = [chunk_rows(test, k, size).building_id.tolist() for k in range(4)]
        assert [len(p) for p in parts] == [10, 10, 10, 6]
        assert sorted(sum(parts, [])) == sorted(test.building_id) and len(set(sum(parts, []))) == 36
        expect(lambda: chunk_rows(test, 4, size), 'valid chunks are 0..3')

        # Plan: fixed once; the same plan again is fine; another chunk size in the same folder is refused.
        model = Path(temp) / 'model'
        out = run.out_dir(Path(temp) / 'vlm', 'test')
        assert out.name == f'prompt_{run.prompt_sha256()[:8]}'
        ident, buildings = run.identity(root, 'test', size, model)
        run.make_plan(out, ident)
        run.make_plan(out, ident)
        other, _ = run.identity(root, 'test', 12, model)
        expect(lambda: run.make_plan(out, other), "['chunk_size', 'n_chunks']")
        # A changed prompt gets its own folder instead of mixing with this run.
        assert run.out_dir(Path(temp) / 'vlm', 'test', run.PROMPT + ' ') != out

        # Chunk 0: smoke test on 3 buildings, then the rest; one saved row per building.
        calls = []
        def factory():
            calls.append(1)
            return fake_scorer
        assert run.score_chunk(root, buildings, 0, size, out, factory, limit=3) == (3, 0)
        assert len(run.read_chunk(run.chunk_file(out, 0))) == 3
        assert run.score_chunk(root, buildings, 0, size, out, factory) == (7, 3)
        assert run.score_chunk(root, buildings, 0, size, out, factory) == (0, 10)
        assert len(calls) == 2, 'a finished chunk must not load the model'

        # A job killed mid-write leaves a half row: the rerun stops instead of trusting it.
        path = run.chunk_file(out, 1)
        run.score_chunk(root, buildings, 1, size, out, lambda: fake_scorer, limit=2)
        good = path.read_text()
        path.write_text(good + chunk_rows(buildings, 1, size).building_id.iloc[2] + ',0.25,\n')
        expect(lambda: run.score_chunk(root, buildings, 1, size, out, lambda: fake_scorer), 'Partial row')
        path.write_text(good)   # what you would do: remove the half line, rerun

        # Rows from another chunk in this file are refused.
        foreign = run.chunk_file(out, 2)
        foreign.write_text(run.chunk_file(out, 0).read_text())
        expect(lambda: run.score_chunk(root, buildings, 2, size, out, lambda: fake_scorer), 'not in chunk 2')
        foreign.unlink()

        # An invalid scorer output is refused, not saved.
        expect(lambda: run.score_chunk(root, buildings, 2, size, out,
                                       lambda: (lambda im: [0.5, 0.5, 0.5, 0.5])), 'Bad scores')

        # Merge: incomplete is refused; --allow-missing gives a partial file.
        expect(lambda: run.merge(root, out), 'Incomplete')
        _, summary = run.merge(root, out, allow_missing=True)
        assert summary['chunks_not_started'] == [2, 3] and summary['chunks_unfinished'] == [1]
        assert (out / 'predictions_partial.csv').exists()

        # Finish every chunk (as the array job would), then merge for real.
        for k in range(4):
            run.score_chunk(root, buildings, k, size, out, lambda: fake_scorer)
        merged, summary = run.merge(root, out)
        assert summary['complete'] and len(merged) == 36
        assert sorted(merged.building_id) == sorted(test.building_id)
        assert np.allclose(merged[run.PROB_COLUMNS].sum(axis=1), 1, atol=1e-6)
        truth = test.set_index('building_id').damage.map({l: i for i, l in enumerate(LABELS)})
        assert (merged.set_index('building_id').label == truth.loc[merged.building_id]).all()
        assert {'disaster', 'peril_type'} <= set(merged.columns)

        # Command line: plan and merge without a GPU; rerunning a finished chunk exits
        # without loading the model (so it works even where PyTorch is not installed).
        base = [sys.executable, '-m', 'vlm.run']
        common = ['--root', str(root), '--out-root', str(Path(temp) / 'vlm'),
                  '--model-path', str(model), '--chunk-size', str(size)]
        plan = subprocess.run(base + ['plan'] + common, check=True, capture_output=True, text=True).stdout
        assert 'PLAN_OK' in plan and '"n_chunks": 4' in plan
        done = subprocess.run(base + ['chunk', '--chunk', '3'] + common, check=True,
                              capture_output=True, text=True).stdout
        assert 'nothing left to score' in done and 'VLM_CHUNK_OK' in done
        subprocess.run(base + ['merge'] + common, check=True, capture_output=True)

        # A rebuilt table no longer matches the plan: chunk and merge both refuse.
        slim.iloc[:-1].to_parquet(root / SLIM_TABLE, index=False)
        changed, _ = run.identity(root, 'test', size, model)
        expect(lambda: run.load_plan(out, changed), 'differ from the plan')
        expect(lambda: run.merge(root, out), 'changed since the plan')
        print('VLM_CHECK_OK: full test split, chunks cover every building once, plan fixed, '
              'per-building checkpoints and resume, finished chunks skip the model, '
              'half rows and foreign rows refused, merge complete/partial, table changes refused.')


if __name__ == '__main__':
    main()
