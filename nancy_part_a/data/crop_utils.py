"""Cut both dates with the same box and verify crops before reusing them.

Crops are cut one scene (before/after picture pair) per task, so each 1024 x 1024
picture is opened once. With workers > 1, scenes run in parallel processes.
"""
from functools import lru_cache
import json
import math
import multiprocessing
from pathlib import Path

from PIL import Image
from shapely import wkt
from .config import CROP_MIN_BUILDING_SIDE, CROP_PADDING, CROP_SIZE

SETTINGS_FILE = 'crop_settings.json'


@lru_cache(maxsize=4)
def open_image(path):
    with Image.open(path) as im: return im.convert('RGB')


def crop_box(outline):
    x0, y0, x1, y1 = wkt.loads(outline).bounds
    side = max(x1 - x0, y1 - y0, CROP_MIN_BUILDING_SIDE) * CROP_PADDING
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (math.floor(cx-side/2), math.floor(cy-side/2), math.ceil(cx+side/2), math.ceil(cy+side/2))


def cut_pair(before_image, after_image, outline, size):
    box = crop_box(outline)
    return tuple(im.crop(box).resize((size, size), Image.Resampling.BICUBIC)
                 for im in (before_image, after_image))


def pair_crops(row, root, size=CROP_SIZE):
    return cut_pair(*(open_image(str(Path(root)/p)) for p in (row.before_scene_path, row.after_scene_path)),
                    row.outline_wkt, size)


def crop_ok(path, size):
    """True if a finished crop file exists, has the right size and mode, and reads cleanly."""
    try:
        with Image.open(path) as im:
            if im.size != (size, size) or im.mode != 'RGB': return False
            im.verify()
        return True
    except Exception:   # PIL can raise OSError, ValueError or SyntaxError for broken files
        return False


def check_crop_settings(output_root, settings):
    """Record the crop settings BEFORE the first crop is cut, and refuse to mix settings.

    Without this, a run that stopped early leaves crops but no record of how they
    were cut; a rerun with new settings would keep the old crops (same size, valid
    PNGs) and only cut the missing ones with the new settings.
    """
    crops = Path(output_root) / 'crops'
    crops.mkdir(parents=True, exist_ok=True)
    record = crops / SETTINGS_FILE
    if record.exists():
        old = json.loads(record.read_text())
        if old != settings:
            raise RuntimeError(f'{record} says crops were cut with {old}, not {settings}. '
                               'Use a new output folder (or delete crops/ to recut everything).')
        return
    if next(crops.rglob('*.png'), None) is not None:
        raise RuntimeError(f'{crops} has crops but no {SETTINGS_FILE}, so their settings are unknown. '
                           'Use a new output folder (or delete crops/ to recut everything).')
    temporary = record.with_suffix('.partial.json')
    temporary.write_text(json.dumps(settings, indent=2, sort_keys=True) + '\n')
    temporary.replace(record)


def crop_scene(task):
    """One scene: reuse every valid crop, cut the rest. Returns (cut, reused)."""
    source_root, output_root, before_scene, after_scene, buildings, size = task
    images, cut, reused = None, 0, 0
    for outline, before_path, after_path in buildings:
        paths = [Path(output_root)/p for p in (before_path, after_path)]
        if all(crop_ok(p, size) for p in paths):
            reused += 1
            continue
        if images is None:
            images = []
            for p in (before_scene, after_scene):
                with Image.open(Path(source_root)/p) as im: images.append(im.convert('RGB'))
        for image, path in zip(cut_pair(*images, outline, size), paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix('.partial.png')
            image.save(temp)
            temp.replace(path)
        cut += 1
    return cut, reused


def save_crops(frame, source_root, output_root, size, workers=1):
    todo = frame[frame.before_path.map(lambda p: isinstance(p, str)) &
                 frame.after_path.map(lambda p: isinstance(p, str))]
    tasks = [(str(source_root), str(output_root), before_scene, after_scene,
              list(zip(group.outline_wkt, group.before_path, group.after_path)), size)
             for (before_scene, after_scene), group
             in todo.sort_values(['scene_id', 'building_id']).groupby(
                 ['before_scene_path', 'after_scene_path'], sort=True)]
    total_cut = total_reused = 0
    if workers > 1 and len(tasks) > 1:
        # 'spawn' starts clean worker processes. With the default 'fork' on Linux,
        # each worker would inherit (and slowly copy) the ~7 GB building table.
        with multiprocessing.get_context('spawn').Pool(workers) as pool:
            results = pool.imap_unordered(crop_scene, tasks, chunksize=4)
            for k, (cut, reused) in enumerate(results, 1):
                total_cut += cut; total_reused += reused
                if k % 500 == 0: print(f'Prepared {k}/{len(tasks)} scenes', flush=True)
    else:
        for k, task in enumerate(tasks, 1):
            cut, reused = crop_scene(task)
            total_cut += cut; total_reused += reused
            if k % 500 == 0: print(f'Prepared {k}/{len(tasks)} scenes', flush=True)
    print(f'Crops: {total_cut} building pairs cut, {total_reused} reused, '
          f'{len(tasks)} scenes, {workers} worker(s)', flush=True)
    return total_cut, total_reused
