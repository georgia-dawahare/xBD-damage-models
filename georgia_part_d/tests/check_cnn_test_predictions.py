"""Toy checks for cnn_test_predictions.py. Run: python georgia_part_d/tests/check_cnn_test_predictions.py (no GPU, torch or download)."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import cnn_test_predictions as c  # noqa: E402

SCENE = 'toy_1'


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Building a sits in the top half, b in the bottom half; each half and date has its own grey level.
        for when, top, bottom in (('pre', 10, 50), ('post', 110, 150)):
            image = np.full((1024, 1024, 3), top, np.uint8)
            image[512:] = bottom
            Image.fromarray(image).save(tmp / f'{SCENE}_{when}_disaster.png')
        shapes = [dict(properties=dict(feature_type='building', uid=uid),
                       wkt=f'POLYGON ((100 {y}, 150 {y}, 150 {y + 50}, 100 {y + 50}, 100 {y}))')
                  for uid, y in (('a', 100), ('b', 800))]
        (tmp / f'{SCENE}_pre_disaster.json').write_text(json.dumps(dict(features=dict(xy=shapes))))
        ids = [hashlib.sha256(f'{SCENE}:{uid}'.encode()).hexdigest()[:24] for uid in 'ba']
        crops = c.scene_crops(SCENE, ids, tmp)
        assert crops.shape == (2, 2, 224, 224, 3), crops.shape
        assert crops[:, :, 0, 0, 0].tolist() == [[50, 150], [10, 110]], crops[:, :, 0, 0, 0]
        print('ok: crops follow the requested building order, before then after')

        ours = pd.DataFrame(dict(building_id=['a', 'b'], label=[0, 3], pred_label=[0, 3]))
        ours[c.PROBS] = [[.9, .1, 0, 0], [0, 0, .2, .8]]
        ours.assign(p_minor=ours.p_minor + .001).to_csv(tmp / 'close.csv', index=False)
        c.compare(ours, tmp / 'close.csv')
        for name, wrong, words in (('far', ours.assign(p_minor=ours.p_minor + .5), 'do not match'),
                                   ('labels', ours.assign(label=[1, 3]), 'labels differ'),
                                   ('other', ours.assign(building_id=['x', 'y']), 'shares no buildings')):
            wrong.to_csv(tmp / f'{name}.csv', index=False)
            try:
                c.compare(ours, tmp / f'{name}.csv')
            except ValueError as error:
                assert words in str(error), error
            else:
                raise AssertionError(f'{name}: compare() should have stopped')
        print('ok: compare() accepts rounding and stops on real differences')


if __name__ == '__main__':
    main()
