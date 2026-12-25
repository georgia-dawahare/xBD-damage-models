"""Write MOCK prediction files so the demo can be built before real results exist.

Uses the real slim table (real buildings and labels) and invents predictions.
Output layout, which real results must follow so they can be dropped in:

  <out>/MOCK                        marker: the demo shows a "MOCK DATA" banner
  <out>/<model>/standard.csv        trained on all perils; eligible test split
  <out>/<model>/validation.csv      same model; eligible validation split (SGR calibration)
  <out>/<model>/heldout_<peril>.csv trained without <peril>; roles 'test' + 'in_domain_test'
  <out>/<model>/heldout_<peril>_validation.csv   same model; its validation buildings

The zero-shot VLM has no training, so it only has standard.csv and validation.csv.
All files use the team predictions.csv format. Numbers mean nothing.

Example:
  georgia_part_d/.venv/bin/python georgia_part_d/demo/make_mock.py \
      --table georgia_part_d/data/buildings_slim.parquet --out georgia_part_d/data/mock
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from e2_heldout import LABELS, eligible, roles  # noqa: E402

PROBS = ['p_no_damage', 'p_minor', 'p_major', 'p_destroyed']
PERILS = ['wildfire', 'flood', 'hurricane', 'earthquake']
# Invented chance of a correct prediction per true class (no, minor, major, destroyed).
SKILL = {'cnn': [0.85, 0.35, 0.40, 0.75], 'dinov2': [0.90, 0.45, 0.50, 0.85], 'vlm': [0.70, 0.20, 0.20, 0.55]}
UNSEEN_PENALTY = {'cnn': 0.30, 'dinov2': 0.15}  # skill multiplied by (1 - penalty) on a held-out peril


def predict(rows, skill, rng, mc=False):
    y = rows.damage.map(LABELS).to_numpy()
    correct = rng.random(len(y)) < np.asarray(skill)[y]
    # Wrong answers lean toward neighbouring damage levels.
    step = rng.choice([-1, 1], len(y)) * np.where(rng.random(len(y)) < 0.7, 1, 2)
    pred = np.where(correct, y, np.clip(y + step, 0, 3))
    pred = np.where(~correct & (pred == y), (y + 1) % 4, pred)
    conf = np.where(correct, rng.uniform(0.55, 0.99, len(y)), rng.uniform(0.40, 0.80, len(y)))
    rest = rng.dirichlet(np.ones(3), len(y)) * (1 - conf)[:, None]
    rest = np.where(rest.max(axis=1, keepdims=True) >= conf[:, None], ((1 - conf) / 3)[:, None], rest)
    probs = np.empty((len(y), 4))
    for i in range(len(y)):
        probs[i, pred[i]] = conf[i]
        probs[i, [c for c in range(4) if c != pred[i]]] = rest[i]
    out = pd.DataFrame(dict(building_id=rows.building_id.to_numpy(), label=y, pred_label=pred,
                            **dict(zip(PROBS, probs.T)), disaster=rows.disaster.to_numpy(),
                            peril_type=rows.peril_type.to_numpy()))
    if mc:
        out['mc_variance'] = (1 - conf) * rng.uniform(0.01, 0.05, len(y))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args(argv)
    table = eligible(pd.read_parquet(args.table))
    rng = np.random.default_rng(2271)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'MOCK').write_text('Invented predictions from make_mock.py. Not results.\n')
    for model, skill in SKILL.items():
        d = args.out / model
        d.mkdir(exist_ok=True)
        mc = model == 'dinov2'
        predict(table[table.split == 'test'], skill, rng, mc).to_csv(d / 'standard.csv', index=False)
        predict(table[table.split == 'validation'], skill, rng, mc).to_csv(d / 'validation.csv', index=False)
        if model not in UNSEEN_PENALTY:
            continue
        for peril in PERILS:
            role = roles(table, peril)
            held = table[role == 'test']
            unseen = [s * (1 - UNSEEN_PENALTY[model]) for s in skill]
            parts = [predict(held, unseen, rng, mc), predict(table[role == 'in_domain_test'], skill, rng, mc)]
            pd.concat(parts).to_csv(d / f'heldout_{peril}.csv', index=False)
            predict(table[role == 'validation'], skill, rng, mc).to_csv(d / f'heldout_{peril}_validation.csv', index=False)
        print(f'{model}: done', flush=True)
    print(f'MOCK predictions written to {args.out}')


if __name__ == '__main__':
    main()
