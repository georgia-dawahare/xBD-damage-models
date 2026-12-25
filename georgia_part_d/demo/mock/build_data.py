"""Write data.js for the static demo mock (overview.html) from the real predictions.

Run with the demo venv:
  georgia_part_d/.venv/bin/python georgia_part_d/demo/mock/build_data.py
then open georgia_part_d/demo/mock/overview.html in a browser.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PART = HERE.parents[1]
sys.path.insert(0, str(PART / 'experiments'))
sys.path.insert(0, str(PART / 'demo'))
from e2_heldout import CLASSES, eligible, load_predictions  # noqa: E402
import e3_selective as e3  # noqa: E402
from bootstrap import ci, f1_scores, scene_confusions, scene_weights  # noqa: E402
from app import image_uri, scene_buildings  # noqa: E402

MODELS = {'cnn': 'Siamese CNN', 'dinov2': 'DINOv2', 'vlm': 'VLM (zero-shot)'}
SCENES = {'Wildfire': 'santa-rosa-wildfire_00000029', 'Hurricane': 'hurricane-harvey_00000475',
          'Flood': 'midwest-flooding_00000241', 'Earthquake': 'mexico-earthquake_00000091'}
HELDOUT = {  # E2: each model's predictions when trained without one disaster type
    'cnn': {'wildfire': PART.parent / 'kyle_part_b' / 'heldout_wildfire' / 'predictions.csv'},
    'dinov2': {p: PART / 'DINOv2_E2' / 'predictions' / f'dinov2_heldout_{p}.csv'
               for p in ('hurricane', 'flood', 'wildfire', 'earthquake')},
}
REVIEW = 0.2  # share of each model's test predictions sent to review, as in E3


class Dirs:  # the attributes scene_buildings/image_uri need from app.Data
    scene_dir = PART / 'data' / 'scenes'


def flagged(preds):
    """Building IDs in the least-confident REVIEW share, ranked exactly as e3_selective.selective ranks them."""
    preds = preds.sort_index()
    order = np.argsort(e3.confidences(preds)['softmax_response'], kind='stable')
    return set(preds.index[order[:int(round(REVIEW * len(preds)))]])


def bootstrap_ci(table, preds):
    """Paired scene-level bootstrap 95% CIs for macro-F1 (each model, plus always-no-damage, plus DINOv2-CNN)."""
    ids = next(iter(preds.values())).index
    scene, W = scene_weights(table, ids)
    y = table.loc[ids, 'y'].to_numpy()

    def macro(c):
        return np.nanmean(f1_scores(c), axis=-1)

    C = {m: scene_confusions(scene, y, p.loc[ids, 'pred_label'].to_numpy()) for m, p in preds.items()}
    C['baseline'] = scene_confusions(scene, y, np.zeros(len(ids), int))
    boot = {m: macro(W @ c) for m, c in C.items()}
    out = {m: dict(point=float(macro(c.sum(0))), lo=float(np.percentile(boot[m], 2.5)),
                   hi=float(np.percentile(boot[m], 97.5))) for m, c in C.items()}
    d = boot['dinov2'] - boot['cnn']
    out['dinov2_minus_cnn'] = dict(point=out['dinov2']['point'] - out['cnn']['point'],
                                   lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    return out


def e2_ci(table, model, standard, heldout, peril):
    """E2's controlled comparison: the standard and peril-held-out versions of model on the same original-test
    buildings of peril. 95% CIs, and the paired CI of each change, from the scene bootstrap. Classes with no true
    examples here (destroyed, for earthquake) are left out."""
    ids = table.index[(table.peril_type == peril) & (table.split == 'test')]
    scene, W = scene_weights(table, ids)
    y = table.loc[ids, 'y'].to_numpy()
    support = np.bincount(y, minlength=4)
    saved = (pd.read_csv(PART / 'results' / f'e2_{model}.csv')
             .query('peril == @peril and group == "original_test"').set_index('model'))

    def metrics(c):
        f1 = f1_scores(c)
        return dict(macro_f1=np.nanmean(f1, axis=-1), accuracy=c[..., ::5].sum(-1) / c.sum(-1),
                    **{f'f1_{k}': f1[..., i] for i, k in enumerate(CLASSES) if support[i]})

    out, point, boot = dict(n=len(ids), support=support.tolist()), {}, {}
    for run, p in {'standard': standard, 'heldout': heldout}.items():
        c = scene_confusions(scene, y, p.loc[ids, 'pred_label'].to_numpy())
        point[run], boot[run] = metrics(c.sum(0)), metrics(W @ c)
        assert all(np.isclose(v, saved.loc[run, k]) for k, v in point[run].items() if k != 'accuracy'), f'results/e2_{model}.csv is stale'
        out[run] = {k: dict(point=float(v), **ci(boot[run][k])) for k, v in point[run].items()}
    out['change'] = {k: dict(point=float(point['heldout'][k] - v), **ci(boot['heldout'][k] - boot['standard'][k]))
                     for k, v in point['standard'].items()}
    return out


def confusions(table, preds, e4):
    """4x4 test confusion counts per model (rows = truth), checked against the counts e4_two_class saved."""
    out = {}
    for m, p in preds.items():
        c = np.bincount(table.loc[p.index, 'y'].to_numpy() * 4 + p.pred_label.to_numpy(), minlength=16).reshape(4, 4)
        assert c.sum() - np.trace(c) == e4[m]['errors_4'] and c[0, 1] + c[1, 0] == e4[m]['errors_no_minor'] \
            and c[3, 0] == e4[m]['destroyed_as_no_damage'], f'results/e4_{m}.csv is stale'
        out[m] = c.tolist()
    return out


def saved_results(results):
    """The saved results the Analysis tab shows beyond the overview charts, as the experiment scripts wrote them."""
    def read(name):
        return pd.read_csv(results / f'{name}.csv').round(4)

    def softmax(name):
        return read(name).query('method == "softmax_response"').drop(columns='method').to_dict('records')

    e3_runs = [*MODELS, 'cnn_wildfire_standard', 'cnn_wildfire_heldout']  # the last two: 8,831 wildfire test buildings
    return dict(
        e1_classes=read('e1_cnn_dinov2_classes').to_dict('records'),
        e1_hazards=read('e1_cnn_dinov2_hazards').to_dict('records'),
        e1_agreement=read('e1_cnn_dinov2_agreement').to_dict('records')[0],
        e2_gap=read('e2_gap_ci').set_index('model').to_dict('index'),  # wildfire: in-domain minus all-wildfire macro-F1
        e2_wildfire={m: read(f'e2_{m}').query('peril == "wildfire" and group != "original_test"')
                     .set_index('group')[['n', 'macro_f1']].to_dict('index') for m in HELDOUT},
        e3={k: softmax(f'e3_{k}') for k in e3_runs},
        e3_aurc={k: softmax(f'e3_{k}_aurc')[0] for k in e3_runs})


def main():
    table = eligible(pd.read_parquet(PART / 'data' / 'buildings_slim.parquet'))
    preds = {m: load_predictions(PART / 'data' / 'predictions' / f'{m}_predictions.csv', table) for m in MODELS}
    flags = {m: flagged(p) for m, p in preds.items()}
    conf = {m: pd.Series(e3.confidences(p)['softmax_response'], index=p.index) for m, p in preds.items()}

    scenes = {}
    for label, scene in SCENES.items():
        buildings = []
        for bid, truth, rings in scene_buildings(Dirs, scene):
            b = dict(rings=[[[round(x), round(y)] for x, y in r] for r in rings], truth=truth)
            for m, p in preds.items():
                if bid in p.index:
                    b[m] = [int(p.pred_label[bid]), round(float(conf[m][bid]), 2), bid in flags[m]]
            buildings.append(b)
        scenes[label] = dict(id=scene, buildings=buildings,
                             pre=image_uri(str(Dirs.scene_dir / f'{scene}_pre_disaster.png')),
                             post=image_uri(str(Dirs.scene_dir / f'{scene}_post_disaster.png')))

    results = PART / 'results'
    # E3 bands and E4 intervals are the scene-bootstrap CIs the scripts saved (e3_selective --ci, e4_two_class --ci)
    e3_rows = {m: pd.read_csv(results / f'e3_{m}.csv').query('method == "softmax_response"') for m in MODELS}
    e3_curves = {m: r[['review_frac', 'accuracy']].round(4).values.tolist() for m, r in e3_rows.items()}
    e3_band = {m: r[['review_frac', 'accuracy_lo', 'accuracy_hi']].round(4).values.tolist() for m, r in e3_rows.items()}
    e4 = {m: pd.read_csv(results / f'e4_{m}.csv').iloc[0].to_dict() for m in MODELS}
    for e in e4.values():
        e['ci'] = {k: dict(lo=e[f'rate_{k}_lo'], hi=e[f'rate_{k}_hi'])
                   for k in ('total', 'boundary', 'minor_major', 'other')}
    e2 = {m: {peril: e2_ci(table, m, preds[m], load_predictions(path, table), peril) for peril, path in runs.items()}
          for m, runs in HELDOUT.items()}
    data = dict(models=MODELS, review=REVIEW, scenes=scenes, e1=bootstrap_ci(table, preds),
                e2=e2, e3=e3_curves, e3_band=e3_band, e4=e4, confusion=confusions(table, preds, e4),
                saved=saved_results(results), n_test=len(next(iter(preds.values()))),
                n_pairs=int(table.loc[next(iter(preds.values())).index, 'scene_id'].nunique()))  # image pairs behind the test buildings
    (HERE / 'data.js').write_text('window.DEMO = ' + json.dumps(data, separators=(',', ':')) + ';\n')
    print(f"wrote {HERE / 'data.js'} ({(HERE / 'data.js').stat().st_size / 1e6:.1f} MB)")
    for label, s in scenes.items():
        for m in MODELS:
            have = [b for b in s['buildings'] if m in b and b['truth'] is not None]
            wrong = [b for b in have if b[m][0] != b['truth']]
            print(f'  {label:10s} {m:6s} buildings {len(have):3d}  wrong {len(wrong):3d}  flagged '
                  f'{sum(b[m][2] for b in have):3d}  wrong & flagged {sum(b[m][2] for b in wrong):3d}')


if __name__ == '__main__':
    main()
