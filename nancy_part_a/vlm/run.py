"""Zero-shot VLM scores for every usable building of one split, one chunk per job.

Three steps (see scripts/run_vlm.sh and vlm/README.md):
  plan   (CPU) Fixes the building list, chunk size, prompt and table fingerprint in
               <out>/run.json and prints how many chunks there are.
  chunk  (GPU) Scores chunk K -> <out>/chunk_KKK.csv. One row is saved after every
               building, so a stopped job loses at most one building and a rerun of
               the same chunk continues where it stopped.
  merge  (CPU) Joins all chunk files into <out>/predictions.csv after checking that
               every planned building appears exactly once.

<out> is <out-root>/<split>/prompt_<first 8 characters of the prompt's SHA-256>, so
each prompt version gets its own folder: prompt development on validation never mixes
with the frozen-prompt test run. Chunk k holds rows k*chunk_size ... (k+1)*chunk_size-1
of the split sorted by building_id (a hash, so every chunk mixes disasters and damage).

Probabilities are softmax over the next-token logits restricted to A/B/C/D.
They are model scores, not calibrated damage probabilities.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import pandas as pd
from PIL import Image

from data.config import LABELS, SLIM_TABLE
from data.tables import file_sha256
from vlm.chunks import chunk_count, chunk_rows, eval_buildings

PROMPT = '''Compare the same central building in two satellite image crops.
The first image is BEFORE the disaster. The second image is AFTER the disaster.
Assess the central building, not neighboring buildings.

Compare the building's roof, walls, shape, and visible structural condition.
Differences in brightness, colour, shadows, vegetation, or image sharpness alone
are not evidence of structural damage.
A blurry or dark building is not necessarily destroyed.
Use the visible evidence to distinguish the four levels below.

A: no damage - the building appears intact, without visible disaster damage.
B: minor damage - limited damage, such as damage to a small part of the roof,
while most of the building remains intact.
C: major damage - substantial damage or partial collapse, with significant
parts of the building still standing.
D: destroyed - complete or near-complete collapse, disappearance, or overwhelming
destruction of the building.

Choose the closest category based on the visible evidence.
Answer with exactly one letter: A, B, C, or D. Answer:'''

CLASS_ORDER = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']
PROB_COLUMNS = ['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']
FIELDS = ['building_id', *PROB_COLUMNS, 'pred_label', 'seconds']
RUN_FILE = 'run.json'


def prompt_sha256(prompt=PROMPT):
    return hashlib.sha256(prompt.encode()).hexdigest()


def out_dir(out_root, split, prompt=PROMPT):
    return Path(out_root) / split / f'prompt_{prompt_sha256(prompt)[:8]}'


def chunk_file(out, index):
    return Path(out) / f'chunk_{index:03d}.csv'


def identity(root, split, chunk_size, model_path, prompt=PROMPT):
    """Everything that must stay the same across all chunks of one run."""
    table = Path(root) / SLIM_TABLE
    buildings = eval_buildings(pd.read_parquet(table), split)
    ids = buildings.building_id.tolist()
    model_path = Path(model_path).resolve()
    record = model_path / 'model_revision.json'
    return {
        'split': split, 'chunk_size': chunk_size,
        'n_buildings': len(ids), 'n_chunks': chunk_count(len(ids), chunk_size),
        'building_ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        'table': SLIM_TABLE, 'table_sha256': file_sha256(table),
        'prompt': prompt, 'prompt_sha256': prompt_sha256(prompt),
        'model_path': str(model_path),
        'model_revision': json.loads(record.read_text()) if record.exists() else None,
        'method': 'next-token A/B/C/D restricted softmax', 'class_order': CLASS_ORDER,
    }, buildings


def make_plan(out, ident):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / RUN_FILE
    if path.exists():
        old = json.loads(path.read_text())
        if old != ident:
            changed = sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k))
            raise RuntimeError(f'{path} was planned with different {changed}. Results would mix; '
                               'use a new --out-root (or delete that folder to start over).')
    else:
        temporary = path.with_suffix('.partial.json')
        temporary.write_text(json.dumps(ident, indent=2) + '\n')
        temporary.replace(path)
    return ident


def load_plan(out, ident):
    path = Path(out) / RUN_FILE
    if not path.exists():
        raise RuntimeError(f'No {path}. Run the plan step first.')
    old = json.loads(path.read_text())
    if old != ident:
        changed = sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k))
        raise RuntimeError(f'Current {changed} differ from the plan in {path}. '
                           'Do not mix results; plan a new run instead.')
    return old


def read_chunk(path):
    """Finished rows of a chunk file; stop on a half-written or foreign row."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=FIELDS)
    rows = pd.read_csv(path)
    if rows.columns.tolist() != FIELDS:
        raise RuntimeError(f'{path} has unexpected columns {rows.columns.tolist()}.')
    if rows[PROB_COLUMNS + ['pred_label']].isna().any().any():
        raise RuntimeError(f'Partial row in {path}. Inspect or delete its last line, then rerun.')
    if not rows.building_id.is_unique:
        raise RuntimeError(f'Duplicate building rows in {path}.')
    return rows


def score_chunk(root, buildings, index, chunk_size, out, make_scorer, limit=None):
    """Score one chunk. make_scorer() returns scorer([before_image, after_image]) -> 4
    probabilities; it is called only if something is left, so a finished chunk never
    loads the model. Returns (scored now, already done)."""
    rows = chunk_rows(buildings, index, chunk_size)
    path = chunk_file(out, index)
    done = read_chunk(path)
    foreign = set(done.building_id) - set(rows.building_id)
    if foreign:
        raise RuntimeError(f'{path} holds {len(foreign)} buildings that are not in chunk {index}.')
    if limit: rows = rows.head(limit)
    remaining = rows[~rows.building_id.isin(set(done.building_id))]
    if remaining.empty:
        print(f'Chunk {index}: nothing left to score ({len(done)} done).', flush=True)
        return 0, len(done)
    scorer = make_scorer()
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file: writer.writeheader()
        for k, row in enumerate(remaining.itertuples(), 1):
            start = time.time()
            images = []
            for p in (row.before_path, row.after_path):
                with Image.open(Path(root) / p) as im: images.append(im.convert('RGB'))
            probs = [float(x) for x in scorer(images)]
            if len(probs) != 4 or not all(math.isfinite(x) for x in probs) or abs(sum(probs) - 1) > 1e-3:
                raise RuntimeError(f'Bad scores for {row.building_id}: {probs}')
            writer.writerow(dict(zip(FIELDS, [row.building_id, *probs,
                                               max(range(4), key=lambda i: probs[i]),
                                               round(time.time() - start, 4)])))
            f.flush()          # the saved checkpoint: this building is on disk now
            if k % 50 == 0 or k == len(remaining):
                print(f'Chunk {index}: {k}/{len(remaining)} scored, '
                      f'{time.time() - start:.2f} s for the last building', flush=True)
    return len(remaining), len(done)


def merge(root, out, allow_missing=False):
    """Check all chunk files against the plan; write predictions.csv for Part D."""
    out = Path(out)
    plan = json.loads((out / RUN_FILE).read_text())
    table = Path(root) / SLIM_TABLE
    if file_sha256(table) != plan['table_sha256']:
        raise RuntimeError(f'{table} changed since the plan; predictions would not match.')
    buildings = eval_buildings(pd.read_parquet(table), plan['split'])
    parts, missing, partial = [], [], []
    for index in range(plan['n_chunks']):
        expected = chunk_rows(buildings, index, plan['chunk_size'])
        rows = read_chunk(chunk_file(out, index))
        foreign = set(rows.building_id) - set(expected.building_id)
        if foreign:
            raise RuntimeError(f'Chunk {index} holds buildings that belong elsewhere.')
        if rows.empty:
            missing.append(index)
            continue
        if len(rows) < len(expected): partial.append(index)
        parts.append(rows)
    scored = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)
    if not scored.building_id.is_unique:
        raise RuntimeError('A building was scored in two chunk files.')
    complete = not missing and not partial and len(scored) == len(buildings)
    if not complete and not allow_missing:
        raise RuntimeError(f'Incomplete: chunks not started {missing}, unfinished {partial}. '
                           'Rerun them, or use --allow-missing for a partial look.')
    labels = buildings[['building_id', 'damage', 'disaster', 'peril_type']].copy()
    labels['label'] = labels.damage.map(LABELS)
    merged = scored.merge(labels.drop(columns='damage'), on='building_id', how='left', validate='one_to_one')
    target = out / ('predictions.csv' if complete else 'predictions_partial.csv')
    merged.sort_values('building_id').to_csv(target, index=False)
    summary = {'planned_buildings': len(buildings), 'scored_buildings': len(scored),
               'chunks': plan['n_chunks'], 'chunks_not_started': missing, 'chunks_unfinished': partial,
               'complete': complete, 'prompt_sha256': plan['prompt_sha256'], 'output': str(target),
               'mean_seconds_per_building': round(float(scored.seconds.mean()), 4) if len(scored) else None}
    (out / 'merge_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return merged, summary


def load_qwen(model_path):
    """GPU scorer; heavy imports happen only here, so plan/merge run without a GPU."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if not torch.cuda.is_available(): raise RuntimeError('No CUDA GPU: launch an L4/A100 Cloud Bursting job.')
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                              min_pixels=224*224, max_pixels=224*224)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda').eval()
    tokens = [processor.tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
    if any(len(t) != 1 for t in tokens): raise RuntimeError('A/B/C/D are not single tokens in this tokenizer; revise scoring.')
    token_ids = torch.tensor([t[0] for t in tokens], device='cuda')
    messages = [{'role': 'user', 'content': [
        {'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def scorer(images):
        inputs = processor(text=[text], images=images, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            scores = model(**inputs).logits[0, -1, token_ids].float()
        return scores.softmax(dim=0).cpu().tolist()
    return scorer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('plan', 'chunk', 'merge'))
    p.add_argument('--root', required=True, type=Path, help='prepared data folder with the slim table')
    p.add_argument('--out-root', required=True, type=Path)
    p.add_argument('--split', default='test', choices=('train', 'validation', 'test'),
                   help='test for the frozen-prompt run; validation for prompt development')
    p.add_argument('--model-path', required=True, type=Path)
    p.add_argument('--chunk-size', type=int, default=500)
    p.add_argument('--chunk', type=int, help='chunk index; default: SLURM_ARRAY_TASK_ID')
    p.add_argument('--limit', type=int, help='score only the first N buildings of the chunk (smoke test)')
    p.add_argument('--allow-missing', action='store_true', help='merge: write a partial file')
    a = p.parse_args()
    root = a.root.resolve()
    out = out_dir(a.out_root, a.split)
    if a.step == 'merge':
        merge(root, out, a.allow_missing)
        return
    ident, buildings = identity(root, a.split, a.chunk_size, a.model_path)
    if a.step == 'plan':
        make_plan(out, ident)
        print(json.dumps({k: ident[k] for k in ('split', 'n_buildings', 'chunk_size', 'n_chunks',
                                                'prompt_sha256')}, indent=2))
        print(f'PLAN_OK: {out}\nChunks 0..{ident["n_chunks"] - 1}; submit them with '
              f'bash scripts/run_vlm.sh submit {a.split}', flush=True)
        return
    load_plan(out, ident)
    index = a.chunk if a.chunk is not None else os.environ.get('SLURM_ARRAY_TASK_ID')
    if index is None: raise SystemExit('Give --chunk K, or run as a Slurm array job.')
    index = int(index)
    chunk_rows(buildings, index, a.chunk_size)        # fail fast on a bad index, before loading the model
    scored, before = score_chunk(root, buildings, index, a.chunk_size, out,
                                 lambda: load_qwen(a.model_path), a.limit)
    print(f'VLM_CHUNK_OK chunk={index}: {scored} scored now, {before} done before.', flush=True)


if __name__ == '__main__': main()
