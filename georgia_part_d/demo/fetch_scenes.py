"""Download a few full xBD scenes (pre/post images + label JSONs) for the demo's
scene map, straight from the public Hugging Face mirror Nancy's pipeline uses
(Dhruv-18123/xView2), without the 32.6 GB download.

The mirror is one ZIP split into 16 parts. A ZIP's index sits at its end, and
Hugging Face serves byte ranges, so we read the index over HTTP and then fetch
only the wanted members (a few MB). zipfile checks each member's CRC on read.

Each scene's building IDs are rebuilt the way nancy_part_a/data/build_buildings.py
does (sha256("<scene>:<uid>")[:24]) and checked against the slim table, so the
outlines join to predictions exactly.

Example:
  python georgia_part_d/demo/fetch_scenes.py --table georgia_part_d/data/buildings_slim.parquet \
      --out georgia_part_d/data/scenes
"""
import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

REPO = 'Dhruv-18123/xView2'
PARTS = [f'images_part_{i:02d}' for i in range(16)]
DEFAULT_SCENES = ['santa-rosa-wildfire_00000029', 'santa-rosa-wildfire_00000077', 'socal-fire_00000667']


class HttpParts(io.RawIOBase):
    """Read-only, seekable view of the 16 remote parts as one file, using HTTP range requests."""

    def __init__(self, urls, sizes):
        self.urls, self.pos, self.ends = urls, 0, []
        for size in sizes:
            self.ends.append((self.ends[-1] if self.ends else 0) + size)
        self.requests = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.ends[-1]}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.ends[-1] or not len(buffer):
            return 0
        i = next(i for i, end in enumerate(self.ends) if self.pos < end)
        start = self.ends[i - 1] if i else 0
        n = min(len(buffer), self.ends[i] - self.pos)
        first = self.pos - start
        request = urllib.request.Request(self.urls[i], headers={'Range': f'bytes={first}-{first + n - 1}'})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError(f'Server ignored the byte range for {self.urls[i]} (HTTP {response.status})')
            data = response.read()
        if len(data) != n:
            raise RuntimeError(f'Expected {n} bytes, got {len(data)}')
        buffer[:n] = data
        self.pos += n
        self.requests += 1
        return n


def building_ids(scene, label_json):
    xy = json.loads(label_json).get('features', {}).get('xy', [])
    uids = [f['properties']['uid'] for f in xy if f.get('properties', {}).get('feature_type') in (None, 'building')]
    return {hashlib.sha256(f'{scene}:{uid}'.encode()).hexdigest()[:24] for uid in uids}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', required=True, help='buildings_slim.parquet, to check building IDs')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--scenes', nargs='+', default=DEFAULT_SCENES)
    args = ap.parse_args(argv)

    info = HfApi().dataset_info(REPO, files_metadata=True)
    sizes = {f.rfilename: f.size for f in info.siblings}
    if not set(PARTS) <= set(sizes):
        raise RuntimeError('Mirror layout changed; expected images_part_00..15.')
    urls = [f'https://huggingface.co/datasets/{REPO}/resolve/{info.sha}/{p}' for p in PARTS]
    stream = io.BufferedReader(HttpParts(urls, [sizes[p] for p in PARTS]), buffer_size=1 << 20)
    archive = zipfile.ZipFile(stream)

    table = pd.read_parquet(args.table, columns=['building_id', 'scene_id'])
    args.out.mkdir(parents=True, exist_ok=True)
    record_path = args.out / 'fetch_record.json'
    record = json.loads(record_path.read_text()) if record_path.exists() else {'repo': REPO, 'scenes': {}}
    if record.get('revision', info.sha) != info.sha:
        raise RuntimeError(f"{record_path} came from revision {record['revision']}; use a new --out for {info.sha}")
    record['revision'] = info.sha  # earlier runs' scenes are kept, so the record lists every scene on disk
    for scene in args.scenes:
        files = {}
        for kind, suffix in [('images', 'png'), ('labels', 'json')]:
            for when in ('pre', 'post'):
                name = f'{scene}_{when}_disaster.{suffix}'
                matches = [m for m in archive.namelist() if Path(m).name == name and kind in Path(m).parts
                           and '__MACOSX' not in m]
                if len(matches) != 1:
                    raise RuntimeError(f'Expected one archive member for {name}, found {matches}')
                data = archive.read(matches[0])  # raises BadZipFile on CRC mismatch
                (args.out / name).write_bytes(data)
                files[name] = dict(member=matches[0], bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        ids = building_ids(scene, (args.out / f'{scene}_post_disaster.json').read_text())
        expected = set(table.building_id[table.scene_id == scene])
        if ids != expected:
            raise RuntimeError(f'{scene}: {len(ids ^ expected)} building IDs differ between labels and table')
        record['scenes'][scene] = dict(files=files, buildings=len(ids))
        print(f'{scene}: {len(ids)} buildings, IDs match the slim table', flush=True)
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    print(f'Done with {stream.raw.requests} range requests; revision {info.sha}')


if __name__ == '__main__':
    main()
