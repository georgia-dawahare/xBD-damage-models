"""Read original labels and build the full per-building table in memory."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image
from shapely import make_valid, wkt

from .config import FULL_CORE_COLUMNS as COLUMNS, LABELS, SAMPLE_PER_GROUP, SEED, SPLITS
from .source_fields import extra_record_columns, source_columns, normalize_source_columns


def check_outline(outline, width, height, missing_image):
    """Return (blocking issues, informational issues, bounds or None).

    A self-crossing outline (common where xBD clipped a polygon at the image edge)
    still has a correct bounding box, which is all the crop needs. It is repaired
    only for the area check and flagged 'repaired_outline' instead of being dropped.
    """
    try:
        poly = wkt.loads(outline)
    except Exception:
        return ['unusable_outline'], [], None
    if poly.is_empty or poly.geom_type not in ('Polygon', 'MultiPolygon'):
        return ['unusable_outline'], [], None
    info = []
    shape = poly
    if not poly.is_valid:
        shape = make_valid(poly)
        info.append('repaired_outline')
    bounds = poly.bounds
    if shape.is_empty or shape.area <= 0 or not all(math.isfinite(x) for x in bounds):
        return ['unusable_outline'], [], None
    x0, y0, x1, y1 = bounds
    if not missing_image and (x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height):
        return ['outline_outside_picture'], [], None
    if shape.area < 16 or min(x1 - x0, y1 - y0) < 4: info.append('very_small')
    if not missing_image and (x0 <= 0 or y0 <= 0 or x1 >= width - 1 or y1 >= height - 1):
        info.append('touches_image_edge')
    return [], info, bounds


def crop_paths(bid):
    """256 subfolders (first two characters of the ID), ~1,700 buildings each,
    instead of ~850,000 files in one folder."""
    return f'crops/{bid[:2]}/{bid}_pre.png', f'crops/{bid[:2]}/{bid}_post.png'

def event_type(event, metadata):
    if event.startswith('hurricane-'): return 'hurricane'
    if 'tornado' in event: return 'tornado'
    if any(s in event for s in ('wildfire', 'socal-fire', 'pinery-bushfire')): return 'wildfire'
    if any(s in event for s in ('flood', 'dam-collapse')): return 'flood'
    if 'tsunami' in event: return 'tsunami'
    if 'earthquake' in event: return 'earthquake'
    raw = str(metadata.get('disaster_type', '')).lower()
    return {'fire': 'wildfire', 'flooding': 'flood', 'flood': 'flood',
            'earthquake': 'earthquake', 'tsunami': 'tsunami',
            'volcano': 'volcano', 'wind': 'other_wind'}.get(raw, 'unknown')

def features(doc):
    result = {}
    for f in doc.get('features', {}).get('xy', []):
        if f.get('properties',{}).get('feature_type') not in (None,'building'):
            continue  # Context polygons are retained in source fields, not building rows.
        uid = f.get('properties', {}).get('uid')
        if uid is None or not str(uid):
            raise RuntimeError('A label feature has no building UID. Inspect source labels before continuing.')
        uid = str(uid)
        if uid in result: raise RuntimeError(f'Duplicate UID in a source label file: {uid}')
        result[uid] = f
    return result

def build(root, per_group=SAMPLE_PER_GROUP):
    """Retain building rows and source fields; mark which rows can train a model."""
    root = Path(root).resolve()
    raw = root / 'raw' / 'extracted'
    files = sorted(p for p in raw.rglob('*_post_disaster.json') if p.parent.name == 'labels')
    if not files: raise RuntimeError('No post-disaster building JSON files found.')
    rows, seen, rejected, noted = [], {}, Counter(), Counter()
    source_buildings = 0
    for k, path in enumerate(files):
        scene = path.name.removesuffix('_post_disaster.json')
        official = {p for p in path.relative_to(raw).parts if p in SPLITS}
        if len(official) != 1: raise RuntimeError(f'Cannot identify original split: {path}')
        official = official.pop()
        if scene in seen: raise RuntimeError(f'Duplicate scene across source folders: {scene}')
        seen[scene] = official
        pre_json = path.with_name(scene + '_pre_disaster.json')
        post = json.loads(path.read_text())
        pre = json.loads(pre_json.read_text()) if pre_json.exists() else {}
        before, after = features(pre), features(post)
        metadata = post.get('metadata', {})
        event = str(metadata.get('disaster') or scene.rsplit('_', 1)[0])
        peril = event_type(event, metadata)
        if peril == 'unknown': raise RuntimeError(f'Unknown peril for {event}; review its source metadata.')
        image_dir = path.parent.parent / 'images'
        images = [image_dir / f'{scene}_{when}_disaster.png' for when in ('pre', 'post')]
        missing_image = not all(p.is_file() for p in images)
        width, height = 0, 0
        if not missing_image:
            sizes = []
            for image in images:
                with Image.open(image) as im:
                    im.verify()
                with Image.open(image) as im: sizes.append(im.size)
            if sizes[0] != sizes[1]: raise RuntimeError(f'Before/after dimensions differ: {scene}')
            width, height = sizes[0]
        for uid in sorted(set(before) | set(after)):
            source_buildings += 1
            issues = []
            damage = (after.get(uid) or {}).get('properties', {}).get('subtype')
            outline = (before.get(uid) or {}).get('wkt', '')
            if damage not in LABELS: issues.append('missing_or_unusable_damage')
            if uid not in before: issues.append('missing_matching_before_building')
            if missing_image: issues.append('missing_picture_pair')
            valid_outline, info = False, []
            if uid in before:
                blocking, info, bounds = check_outline(outline, width, height, missing_image)
                issues += blocking
                valid_outline = bounds is not None
            can_crop = valid_outline and not missing_image
            eligible = can_crop and damage in LABELS and uid in before
            for reason in issues: rejected[reason] += 1
            for note in info: noted[note] += 1
            issues += info
            bid = hashlib.sha256(f'{scene}:{uid}'.encode()).hexdigest()[:24]
            before_crop, after_crop = crop_paths(bid)
            row = dict(building_id=bid, scene_id=scene, disaster=event, peril_type=peril,
                             before_path=before_crop if can_crop else None,
                             after_path=after_crop if can_crop else None,
                             damage=damage, split=SPLITS[official], is_sample=False,
                             before_scene_path=images[0].relative_to(root).as_posix(),
                             after_scene_path=images[1].relative_to(root).as_posix(), outline_wkt=outline,
                             source_split=official, source_uid=uid, usable_for_training=eligible,
                             quality_issues=';'.join(issues))
            row.update(source_columns(pre,post,uid))
            rows.append(row)
        if k % 200 == 0: print(f'Checked {k}/{len(files)} picture pairs', flush=True)
    if not rows: raise RuntimeError('No usable buildings remain. Inspect source schema and pairing.')
    frame = pd.DataFrame(rows).sort_values('building_id').reset_index(drop=True)
    source_encodings = normalize_source_columns(frame)
    # Union of source fields across buildings: never select away unexpected fields.
    frame = frame[COLUMNS + sorted(set(frame.columns)-set(COLUMNS))]
    if not frame.building_id.is_unique: raise RuntimeError('Duplicate generated building IDs.')
    assert frame.groupby('scene_id').split.nunique().max() == 1
    chosen = []
    for _, group in frame[frame.usable_for_training].groupby(['split', 'peril_type', 'damage'], sort=True):
        chosen.extend(group.sample(min(per_group, len(group)), random_state=SEED).index)
    frame.loc[chosen, 'is_sample'] = True
    record = dict(source_picture_pairs=len(files), source_building_records=source_buildings,
                  retained_buildings=len(frame), usable_buildings=int(frame.usable_for_training.sum()),
                  flagged_unusable_buildings=int((~frame.usable_for_training).sum()),
                  issue_counts=dict(rejected),
                  informational_flag_counts=dict(noted),
                  # Should be empty for xBD. If not, some scenes hold extra (non-building
                  # or no-UID) records; their fields sit in these position-1+ columns.
                  extra_record_columns=extra_record_columns(frame.columns),
                  cleaning='Retain original rows and fields. Mark unusable training rows; retain small/edge buildings and repaired self-crossing outlines with informational flags. Crop all usable outlines with a picture pair, including unclassified buildings.',
                  split_policy=SPLITS, sample_per_split_peril_damage=per_group, seed=SEED,
                  source_field_encodings=source_encodings,
                  source_field_policy='Keep every original scene field and each included building annotation, separately before/after as columns. Original JSON files retain exact source structure. Missing fields remain null.',
                  label_order=LABELS,
                  cross_peril_policy='Withheld peril is excluded from training and validation. Its scenes become test; other-peril original test scenes remain in_domain_test.')
    if record['extra_record_columns']:
        print(f"WARNING: {len(record['extra_record_columns'])} columns come from non-building or "
              f"no-UID records, e.g. {record['extra_record_columns'][:3]}", flush=True)
    print(f'Retained: {len(frame)}; usable for training: {int(frame.usable_for_training.sum())}', flush=True)
    return frame, record

