"""Small local integration check. Does not download or replace the real dataset."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import pandas as pd
from PIL import Image
from data.extract import PartsReader, wanted
from data.build_buildings import build
from data.prepare import write_package
from data.crop_utils import pair_crops
from data.config import FULL_CORE_COLUMNS as COLUMNS, FULL_TABLE, SLIM_TABLE, SLIM_COLUMNS
from data.tables import check_tables
from data.splits import roles, select_test
from data.source_fields import normalize_source_columns

def square(x, y, side):
    return f'POLYGON (({x} {y}, {x+side} {y}, {x+side} {y+side}, {x} {y+side}, {x} {y}))'

def feature(uid, polygon, label=None):
    props = {'uid': uid}
    if label: props['subtype'] = label
    return {'properties': props, 'wkt': polygon}

def expect_error(call, text):
    try:
        call()
    except RuntimeError as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f'Expected an error containing: {text}')


def check_fixes(root, full, audit):
    """Checks for the review fixes (Oct 2026)."""
    import data.crop_utils as crop_utils
    import data.prepare as prepare
    from data.build_buildings import check_outline
    from data.extract import finished
    from data.source_fields import extra_record_columns, source_columns
    usable = full[full.usable_for_training]

    # 1. Crops are spread over subfolders: crops/<first two ID characters>/<ID>_pre.png
    row = usable.iloc[0]
    assert row.before_path == f'crops/{row.building_id[:2]}/{row.building_id}_pre.png'

    # 2. Crop settings are recorded before cutting, and mixing settings is refused.
    out = root / 'settings_check'
    prepare.write_package(usable.iloc[:2], out, root, audit, 224)
    assert json.loads((out/'crops'/crop_utils.SETTINGS_FILE).read_text())['padding'] == prepare.CROP_PADDING
    old_padding = prepare.CROP_PADDING
    try:
        prepare.CROP_PADDING = crop_utils.CROP_PADDING = 3.0
        (out/'preparation.json').unlink()   # as if the first run stopped before the end
        expect_error(lambda: prepare.write_package(usable.iloc[:2], out, root, audit, 224),
                     'crops were cut with')
    finally:
        prepare.CROP_PADDING = crop_utils.CROP_PADDING = old_padding
    # Crops from an older run with no settings record are refused too.
    old_run = root / 'old_run'
    crop_utils.save_crops(usable.iloc[:1], root, old_run, 224)
    expect_error(lambda: prepare.write_package(usable.iloc[:1], old_run, root, audit, 224),
                 'settings are unknown')

    # 3. Parallel crops are byte-identical to one-process crops.
    one, two = root / 'one_worker', root / 'two_workers'
    prepare.write_package(usable, one, root, audit, 224, workers=1)
    prepare.write_package(usable, two, root, audit, 224, workers=2)
    for path in usable.before_path.tolist() + usable.after_path.tolist():
        assert (one/path).read_bytes() == (two/path).read_bytes(), path
    assert crop_utils.save_crops(usable, root, two, 224, workers=2) == (0, len(usable))  # rerun reuses all

    # 4. Self-crossing outline (clipped at the edge) is kept and flagged; broken text is not.
    bowtie = 'POLYGON ((10 10, 30 30, 30 10, 10 30, 10 10))'
    blocking, info, bounds = check_outline(bowtie, 128, 128, False)
    assert not blocking and 'repaired_outline' in info and bounds == (10.0, 10.0, 30.0, 30.0)
    assert check_outline('NOT A POLYGON', 128, 128, False)[0] == ['unusable_outline']
    assert check_outline('LINESTRING (0 0, 5 5)', 128, 128, False)[0] == ['unusable_outline']

    # 5. A building's own record is always at position 0, even after a context record.
    building = {'properties': {'feature_type': 'building', 'uid': 'A', 'subtype': 'destroyed'},
                'wkt': square(0, 0, 4)}
    context = {'properties': {'feature_type': 'smoke'}, 'wkt': square(9, 9, 2)}
    columns = source_columns({'features': {'xy': [context, building]}},
                             {'features': {'xy': [context, building]}}, 'A')
    assert columns['source_after/features/xy/0/properties/subtype'] == 'destroyed'
    assert columns['source_after/features/xy/1/properties/feature_type'] == 'smoke'
    assert 'source_after/features/xy/1/wkt' in extra_record_columns(columns)
    assert audit['extra_record_columns'] == []

    # 6. Extraction: a rerun only extracts missing files; a finished extraction is
    #    confirmed from its record even after the pieces are deleted.
    victim = next((root/'raw'/'extracted').rglob('*_post_disaster.json'))
    content = victim.read_bytes()
    victim.unlink()
    assert not finished(root)
    out = subprocess.run([sys.executable, '-m', 'data.extract', '--root', str(root)],
                         check=True, capture_output=True, text=True).stdout
    assert '"additional_GiB"' in out and 'Extracted 0/1 remaining files' in out, out
    assert victim.read_bytes() == content and finished(root)
    subprocess.run([sys.executable, '-m', 'data.extract', '--root', str(root), '--delete-parts'],
                   check=True, capture_output=True)
    assert not any((root/'raw'/'parts').glob('images_part_*')) and finished(root)
    print('FIX_CHECKS_OK: crop subfolders, settings recorded before cutting, mixed settings refused, '
          'parallel = serial crops, repaired outlines kept, own record at position 0, '
          'resumable extraction, optional piece deletion.', flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix='xbd-check-') as temp:
        root = Path(temp)
        archive_buffer = io.BytesIO()
        labels = ['no-damage', 'minor-damage', 'major-damage', 'destroyed']
        events = [('socal-fire', 'fire'), ('midwest-flooding', 'flooding'),
                  ('hurricane-harvey', 'wind'), ('mexico-earthquake', 'earthquake')]
        with zipfile.ZipFile(archive_buffer, 'w', zipfile.ZIP_DEFLATED) as z:
            for split in ['train', 'tier3', 'test', 'hold']:
                for k, (event, typ) in enumerate(events):
                    pair = f'{event}_{split}_{k:08d}'
                    before = [feature(str(i), square(20 + i*20, 20, 12)) for i in range(4)]
                    after = [feature(str(i), square(20 + i*20, 20, 12), label) for i, label in enumerate(labels)]
                    specials = [feature('tiny', square(100, 100, 2), 'minor-damage'),
                                feature('edge', square(0, 50, 12), 'major-damage'),
                                feature('unknown', square(30, 50, 12), 'un-classified'),
                                feature('broken', 'NOT A POLYGON', 'destroyed')]
                    before += specials
                    after += specials
                    before += [feature('before-only', square(50, 70, 10))]
                    after += [feature('after-only', square(70, 70, 10), 'destroyed')]
                    for when, feats, color in [('pre', before, (20, 40, 60)), ('post', after, (80, 100, 120))]:
                        # Invented extra fields test retention, not real xBD metadata claims.
                        feats[0]['properties']['synthetic_custom_value'] = 7 if when=='pre' else 9
                        metadata = {'width':128,'height':128,'disaster_type':typ,
                                    'synthetic_date':when+'-date','synthetic_sensor':'fake-sensor',
                                    'synthetic_optional':None,'synthetic_empty':[]}
                        if split=='test':metadata['only_in_test_source']='keep this too'
                        geographic = [feature(f['properties']['uid'], f['wkt']) for f in feats]
                        doc = {'metadata':metadata,'features':{'xy':feats,'lng_lat':geographic},
                               'synthetic_extra_root':{'key/with~symbols':[1,2]}}
                        z.writestr(f'{split}/labels/{pair}_{when}_disaster.json', json.dumps(doc))
                        image_buffer = io.BytesIO()
                        Image.new('RGB', (128, 128), color).save(image_buffer, format='PNG')
                        z.writestr(f'{split}/images/{pair}_{when}_disaster.png', image_buffer.getvalue())
        raw_bytes = archive_buffer.getvalue()
        parts = root / 'raw' / 'parts'; parts.mkdir(parents=True)
        width = (len(raw_bytes)+15)//16
        paths = []
        for i in range(16):
            path = parts / f'images_part_{i:02d}'
            path.write_bytes(raw_bytes[i*width:(i+1)*width]); paths.append(path)
        with PartsReader(paths) as stream:
            stream.seek(width-7)
            assert stream.read(29) == raw_bytes[width-7:width+22]
            stream.seek(-20, 2)
            assert stream.read() == raw_bytes[-20:]
            stream.seek(0)
            with zipfile.ZipFile(stream) as z: assert z.testzip() is None
        try:
            wanted(zipfile.ZipInfo('../escape.json'))
            raise AssertionError('Unsafe path accepted')
        except RuntimeError: pass
        subprocess.run([sys.executable, '-m', 'data.extract', '--root', str(root)], check=True)
        subprocess.run([sys.executable, '-m', 'data.extract', '--root', str(root)], check=True)
        frame, audit = build(root, per_group=1)
        assert set(COLUMNS).issubset(frame.columns)
        assert 'source_before/metadata/synthetic_date' in frame
        assert 'source_after/features/lng_lat/0/wkt' in frame
        assert 'source_before/synthetic_extra_root/key~1with~0symbols/1' in frame
        original = frame[frame.source_uid=='0'].iloc[0]
        assert 'source_before_json' not in frame and 'source_after_json' not in frame
        assert original['source_before/metadata/synthetic_date'] == 'pre-date'
        assert original['source_after/metadata/synthetic_date'] == 'post-date'
        assert original['source_before/features/xy/0/properties/synthetic_custom_value'] == 7
        assert original['source_after/features/xy/0/properties/synthetic_custom_value'] == 9
        assert original['source_before/metadata/synthetic_empty'] == '[]'
        assert original['source_before/metadata/synthetic_optional'] is None
        assert original['source_before/features/lng_lat/0/properties/uid'] == '0'
        optional = 'source_after/metadata/only_in_test_source'
        assert frame.loc[frame.source_split!='test',optional].isna().all()
        mixed = pd.DataFrame([{'source_before/example':1},{'source_before/example':'one'}])
        assert normalize_source_columns(mixed)
        assert [json.loads(v) for v in mixed['source_before/example']]==[1,'one']
        assert len(frame) == 160 and audit['source_building_records'] == 160
        assert frame.usable_for_training.sum() == 96
        assert audit['flagged_unusable_buildings'] == 64
        assert audit['issue_counts'] == {'missing_or_unusable_damage':32,
                'unusable_outline':16, 'missing_matching_before_building':16}
        assert frame.split.value_counts().to_dict() == {'train':80, 'validation':40, 'test':40}
        assert frame.loc[frame.source_split=='test','split'].eq('validation').all()
        assert frame.loc[frame.source_split=='hold','split'].eq('test').all()
        assert frame.is_sample.sum() == 48
        # Small/edge buildings with valid answers and usable crops remain available.
        assert len(frame[frame.damage=='minor-damage']) == 32
        for typ in ['wildfire', 'flood', 'hurricane', 'earthquake']:
            assignments = roles(frame,typ)
            assert (assignments[frame.peril_type == typ] == 'test').all()
            assert not frame.loc[assignments.isin(['train','validation']),'peril_type'].eq(typ).any()
            assert (assignments[(frame.peril_type != typ) & frame.split.eq('test')] == 'in_domain_test').all()
        assert select_test(frame,5).building_id.tolist() == select_test(frame,5).building_id.tolist()
        sample_row = frame[frame.usable_for_training].iloc[0]
        pre, post = pair_crops(sample_row, root)
        assert pre.size == post.size == (224,224)
        assert pre.getpixel((112,112)) == (20,40,60)
        assert post.getpixel((112,112)) == (80,100,120)
        write_package(frame[frame.is_sample], root/'sample', root, audit, 224)
        sample = pd.read_parquet(root/'sample'/FULL_TABLE)
        assert len(sample) == 48
        assert sample.columns.tolist() == frame.columns.tolist()
        expected = frame[frame.is_sample].reset_index(drop=True)
        # Empty values may be represented as None or NaN after a Parquet round-trip.
        pd.testing.assert_frame_equal(sample.astype(object).where(sample.notna(),None),
                                      expected.astype(object).where(expected.notna(),None))
        sample_full, sample_slim = check_tables(root/'sample')
        assert sample_slim.columns.tolist() == SLIM_COLUMNS
        assert len(sample_full) == len(sample_slim) == 48
        assert all((root/'sample'/path).is_file() for path in sample.before_path)
        write_package(frame, root, root, audit, 224)
        assert all((root/path).is_file() for path in frame.after_path if isinstance(path,str))
        assert frame.before_path.notna().sum() == 128
        full, slim = check_tables(root)
        assert len(full) == len(slim) == 160
        assert set(root.glob('*.parquet')) == {root/FULL_TABLE, root/SLIM_TABLE}
        assert not any(c.startswith('source_before/') for c in slim.columns)
        assert slim.building_id.tolist() == full.building_id.tolist()
        assert slim.usable_for_training.tolist() == full.usable_for_training.tolist()
        for peril in full.peril_type.unique():
            assert roles(full, peril).equals(roles(slim, peril))
        assert select_test(full,5).building_id.tolist() == select_test(slim,5).building_id.tolist()
        report = json.loads((root/'preparation.json').read_text())
        from data.tables import file_sha256
        for name in (FULL_TABLE, SLIM_TABLE):
            assert report['tables'][name]['sha256'] == file_sha256(root/name)
        assert 'columns' not in report
        for name in ['counts.csv','event_types.csv','image_inventory.csv','sample/sample_counts.csv']:
            assert not (root/name).exists()
        # A new requested crop must be created even when other crops already exist.
        first = full[full.usable_for_training].iloc[:1]
        second = full[full.usable_for_training].iloc[:2]
        write_package(first, root/'resume', root, audit, 224)
        write_package(second, root/'resume', root, audit, 224)
        assert all((root/'resume'/path).is_file() for path in second.before_path)
        assert len(check_tables(root/'resume')[1]) == 2
        check_fixes(root, full, audit)
        original_ids = sample.building_id.tolist()
        frame2, _ = build(root, per_group=1)
        assert frame.building_id.tolist() == frame2.building_id.tolist()
        write_package(frame2[frame2.is_sample], root/'sample', root, audit, 224)
        assert original_ids == pd.read_parquet(root/'sample'/FULL_TABLE).building_id.tolist()
        # Duplicate scene names in a second official split must fail before a new manifest is written.
        scene = next((root/'raw'/'extracted'/'test'/'labels').glob('*_post_disaster.json'))
        duplicate = root/'raw'/'extracted'/'train'/'labels'/scene.name
        duplicate.write_bytes(scene.read_bytes())
        try:
            build(root)
            raise AssertionError('Duplicate scene was accepted')
        except RuntimeError as exc: assert 'Duplicate scene' in str(exc)
        print('SYNTHETIC_CHECK_OK: full/slim identity, all source fields without duplicate JSON, retained problem rows, shared splits, crop restart, sample round-trip, table checksums, split-ZIP and duplicate-scene checks, plus the review-fix checks.')

if __name__ == '__main__': main()
