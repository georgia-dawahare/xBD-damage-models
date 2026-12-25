"""Pin the dataset revision, download the actual 16 pieces, verify file sizes."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path)
    a = p.parse_args()
    from .extract import finished
    if finished(a.root.resolve()):
        # The pieces may have been deleted after extraction (extract --delete-parts).
        print('DOWNLOAD_SKIPPED: extraction already complete and verified.', flush=True)
        return
    dest = a.root / 'raw' / 'parts'
    dest.mkdir(parents=True, exist_ok=True)
    record = a.root / 'raw' / 'download_manifest.json'
    repo = 'Dhruv-18123/xView2'
    old = json.loads(record.read_text()) if record.exists() else {}
    info = HfApi().dataset_info(repo, revision=old.get('revision'), files_metadata=True)
    expected_names = [f'images_part_{i:02d}' for i in range(16)]
    actual = {f.rfilename: f.size for f in info.siblings if f.rfilename.startswith('images_part_')}
    if set(actual) != set(expected_names):
        raise RuntimeError(f'Archive layout changed. Expected 00..15, got {sorted(actual)}. Inspect before downloading.')
    manifest = {'repo': repo, 'revision': info.sha, 'files': actual}
    record.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)
    snapshot_download(repo, repo_type='dataset', revision=info.sha,
                      allow_patterns=expected_names + ['README.md'], local_dir=dest, max_workers=2)
    for name, size in actual.items():
        if (dest / name).stat().st_size != size:
            raise RuntimeError(f'Wrong file size: {name}; rerun download.')
    print('DOWNLOAD_OK: 16 pieces match the pinned repository file sizes.', flush=True)

if __name__ == '__main__':
    main()
