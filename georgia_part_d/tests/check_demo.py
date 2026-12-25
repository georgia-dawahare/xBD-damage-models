"""Toy-data checks for the demo's data logic. Needs the demo venv (gradio):
  georgia_part_d/.venv/bin/python georgia_part_d/tests/check_demo.py
"""
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'demo'))
import app  # noqa: E402

SCENE = 'toy-wildfire_00000001'
DAMAGE = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']


def bid(uid):
    return sha256(f'{SCENE}:{uid}'.encode()).hexdigest()[:24]


def make_world(tmp):
    """8 wildfire test buildings in one scene (+ 8 flood test, 8 wildfire train); two models."""
    rows = []
    for i in range(8):
        rows.append(dict(building_id=bid(f'u{i}'), scene_id=SCENE, disaster='toy-wildfire', peril_type='wildfire',
                         split='test', damage=DAMAGE[3 if i < 4 else 0], usable_for_training=True))
        rows.append(dict(building_id=f'flood{i}', scene_id='toy-flood_1', disaster='toy-flood', peril_type='flood',
                         split='test', damage=DAMAGE[i % 4], usable_for_training=True))
        rows.append(dict(building_id=f'train{i}', scene_id='toy-wildfire_2', disaster='toy-wildfire',
                         peril_type='wildfire', split='train', damage=DAMAGE[i % 4], usable_for_training=True))
    table = pd.DataFrame(rows)
    table.to_parquet(tmp / 'slim.parquet')

    def write(model, name, rows, pred):
        y = rows.damage.map(app.LABELS).to_numpy()
        probs = np.full((len(y), 4), 0.1)
        probs[np.arange(len(y)), pred] = 0.7
        (tmp / 'preds' / model).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(building_id=rows.building_id, label=y, pred_label=pred,
                          **dict(zip(['p_no_damage', 'p_minor', 'p_major', 'p_destroyed'], probs.T)))
                     ).to_csv(tmp / 'preds' / model / f'{name}.csv', index=False)

    test = table[table.split == 'test']
    truth = test.damage.map(app.LABELS).to_numpy()
    held = table[table.peril_type.eq('wildfire') | table.split.eq('test')]  # roles 'test' + 'in_domain_test'
    write('dinov2', 'standard', test, truth)                                   # perfect when trained on it
    write('dinov2', 'heldout_wildfire', held, np.zeros(len(held), int))        # all "no damage" when unseen
    write('vlm', 'standard', test, np.where(truth > 0, 2, 0))                  # damaged-or-not always right
    (tmp / 'preds' / 'MOCK').write_text('toy')

    scenes = tmp / 'scenes'
    scenes.mkdir()
    for when in ('pre', 'post'):
        Image.new('RGB', (1024, 1024), (40, 90, 40)).save(scenes / f'{SCENE}_{when}_disaster.png')
    features = [dict(properties=dict(feature_type='building', uid=f'u{i}', subtype=DAMAGE[3 if i < 4 else 0]),
                     wkt=f'POLYGON (({i * 100} 10, {i * 100 + 50} 10, {i * 100 + 50} 60, {i * 100} 10))')
                for i in range(7)]
    features.append(dict(properties=dict(feature_type='building', uid='u7', subtype='no-damage'),
                         wkt='MULTIPOLYGON (((900 900, 950 900, 950 950, 900 900)), ((960 960, 990 960, 990 990, 960 960)))'))
    features.append(dict(properties=dict(feature_type='fire', uid='smoke'), wkt='POLYGON ((0 0, 1 0, 1 1, 0 0))'))
    features.append(dict(properties=dict(feature_type='building', uid='unscored', subtype='un-classified'),
                         wkt='POLYGON ((500 500, 520 500, 520 520, 500 500))'))
    (scenes / f'{SCENE}_post_disaster.json').write_text(json.dumps(dict(features=dict(xy=features))))
    (scenes / f'{SCENE}_pre_disaster.json').write_text(json.dumps(dict(features=dict(xy=features))))
    return app.Data(tmp / 'preds', tmp / 'slim.parquet', scenes)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data = make_world(Path(tmp))
        assert data.mock and data.models == ['dinov2', 'vlm'] and data.perils == ['wildfire'], (data.models, data.perils)
        assert data.scenes == {'wildfire': [SCENE]}, data.scenes
        print('ok: discovers models, held-out perils, scenes and the MOCK marker')

        buildings = app.scene_buildings(data, SCENE)
        assert [b for b, _, _ in buildings[:8]] == [bid(f'u{i}') for i in range(8)]
        assert len(buildings) == 9  # the fire polygon is skipped
        assert len(buildings[7][2]) == 2 and buildings[7][2][1][0] == (960.0, 960.0)  # both MULTIPOLYGON parts
        assert buildings[8][1] is None  # un-classified has no true class
        print('ok: label parsing rebuilds building IDs, keeps every polygon part, skips non-buildings')

        scores = app.overview_scores(data, 'wildfire')
        assert scores['dinov2'] == (1.0, 0.0), scores  # perfect when trained on it, finds nothing when unseen
        assert scores['vlm'][0] is None and scores['vlm'][1] == 1.0, scores
        text = app.winner_text(scores, 'wildfire')
        assert 'VLM (zero-shot)' in text.split('\n')[0] and 'by **1.00**' in text and '(-1.00)' in text, text
        print('ok: seen/unseen F1 use the right prediction files; winner and margin are right')

        html = app.scene_html(data, 'wildfire', SCENE)
        panels = 3  # truth + dinov2 + vlm
        assert html.count('<polygon') == panels * 10, html.count('<polygon')  # 8 + 1 extra part + 1 unscored
        assert html.count('class="unscored"') == panels  # un-classified: no true class and no prediction
        figs = {f.split('<b>')[1].split('</b>')[0]: f for f in html.split('<figure class="panel ')[1:]}
        dino, vlm, truth = figs['DINOv2'], figs['VLM (zero-shot)'], figs['Ground truth']
        # Destroyed u0-u3: right when trained on wildfire (c3), all "no damage" when not (c0).
        for i in range(4):
            g = dino.split('<g ')[i + 1]
            assert 'data-a="c3" data-b="c0"' in g and 'data-w="miss"' in g and 'data-flip="1"' in g, g[:200]
        assert dino.count('data-w="miss"') == 4 and dino.count('data-flip="1"') == 4 and dino.count('data-w="fa"') == 0
        assert '<em class="miss">4</em>' in dino and '<em class="fa">0</em>' in dino  # counters start at the never-saw state
        assert dino.count('✕') == 4  # markers only on mistakes
        assert all(g.split('data-a="')[1].split('"')[0] == g.split('data-b="')[1].split('"')[0]
                   for g in vlm.split('<g ')[1:]), 'VLM never trains: both states identical'
        assert 'data-w="miss"' not in truth and 'data-w="fa"' not in truth
        assert html.count('<figure class="panel model"') == 1 and html.count('<figure class="panel fixed"') == 1
        # Explorer. 8 labelled buildings in the table (the un-classified one is excluded).
        never, trained = app.explorer_frame(data, 'never saw it'), app.explorer_frame(data, 'trained on it')
        assert len(never) == 8 and never.loc[bid('u0'), 'cls_dinov2'] == 0 and trained.loc[bid('u0'), 'cls_dinov2'] == 3
        assert never.loc[bid('u0'), 'cls_vlm'] == trained.loc[bid('u0'), 'cls_vlm'] == 2  # VLM: same in both
        sel = lambda f, w: set(app.explorer_select(f, data.models, 'wildfire', w).index)
        destroyed = {bid(f'u{i}') for i in range(4)}
        assert sel(never, 'any model wrong') == destroyed and sel(trained, 'any model wrong') == destroyed  # VLM says major
        assert sel(never, 'models disagree') == destroyed and sel(trained, 'models disagree') == destroyed
        assert sel(never, 'minor ↔ major mix-up') == set() and len(sel(never, 'all')) == 8
        assert sel(never, 'flagged for review') == set()  # toy world has no validation files: nothing flagged
        html = app.explorer_html(data, 'wildfire', 'never saw it', 'any model wrong', 1)
        assert html.count('class="card"') == 4 and html.count('data:image/jpeg') == 8 and '<b>4</b> buildings match' in html
        print('ok: scene panels carry both states, the right mistakes, flips and starting counts')
        print('ok: explorer versions, filters, missing calibration, and card rendering with crops')


if __name__ == '__main__':
    main()
