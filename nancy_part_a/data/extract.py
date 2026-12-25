"""Read split ZIP as one seekable stream, avoiding a second 32.6 GB ZIP copy.

Extract only PNG imagery and JSON labels; ZIP CRCs are checked during copying.
This handles byte-split ZIP files, not independent ZIP volumes or TAR archives.

Restarting: each file is written as <name>.partial and renamed only after it was
fully copied and its CRC checked, so a file with its final name and the expected
size is complete and is skipped on a rerun. The completion record lists every
extracted member and its size, so a finished extraction can be confirmed later
even after the downloaded pieces were deleted (--delete-parts).
"""
import argparse
import bisect
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

class PartsReader(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.paths = paths
        self.ends = []
        total = 0
        for path in paths:
            total += path.stat().st_size
            self.ends.append(total)
        self.total = total
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.total + offset
        if pos < 0: raise ValueError('Negative seek')
        self.pos = pos
        return pos

    def read(self, size=-1):
        remain = max(0, self.total - self.pos)
        if size >= 0: remain = min(remain, size)
        chunks = []
        while remain:
            i = bisect.bisect_right(self.ends, self.pos)
            start = self.ends[i - 1] if i else 0
            n = min(remain, self.ends[i] - self.pos)
            with self.paths[i].open('rb') as f:
                f.seek(self.pos - start)
                part = f.read(n)
            if len(part) != n: raise IOError('Unexpected end of archive piece')
            chunks.append(part)
            self.pos += n
            remain -= n
        return b''.join(chunks)

def wanted(info):
    path = PurePosixPath(info.filename)
    if path.is_absolute() or '..' in path.parts:
        raise RuntimeError(f'Unsafe archive member: {path}')
    # Skip segmentation target PNGs: this project uses building polygons instead.
    return (('images' in path.parts and path.suffix.lower() == '.png') or
            ('labels' in path.parts and path.suffix.lower() == '.json')) and '__MACOSX' not in path.parts

def part_paths(root):
    return [root / 'raw' / 'parts' / f'images_part_{i:02d}' for i in range(16)]


def finished(root):
    """True if a completion record exists and every member it lists is on disk."""
    done = root / 'raw' / 'extraction_complete.json'
    if not done.exists(): return False
    members = json.loads(done.read_text()).get('members')
    if not members: return False      # record from an older version: re-check against the archive
    dest = root / 'raw' / 'extracted'
    return all((dest / name).is_file() and (dest / name).stat().st_size == size
               for name, size in members.items())


def delete_parts(root):
    freed = 0
    for part in part_paths(root):
        if part.exists():
            freed += part.stat().st_size
            part.unlink()
    print(f'Deleted downloaded pieces: {freed / 2**30:.1f} GiB freed.', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--inspect-only', action='store_true')
    p.add_argument('--delete-parts', action='store_true',
                   help='after a verified extraction, delete the 16 downloaded pieces (~32.6 GB)')
    a = p.parse_args()
    root = a.root.resolve()
    done = root / 'raw' / 'extraction_complete.json'
    if not a.inspect_only and finished(root):
        print('EXTRACTION_OK: prior completed extraction has all expected member sizes.', flush=True)
        if a.delete_parts: delete_parts(root)
        return
    parts = part_paths(root)
    for part in parts:
        if not part.is_file(): raise RuntimeError(f'Missing {part}; finish download first.')
    dest = root / 'raw' / 'extracted'
    dest.mkdir(parents=True, exist_ok=True)
    with PartsReader(parts) as stream:
        if not zipfile.is_zipfile(stream):
            raise RuntimeError('Not a supported byte-split ZIP. Inspect dataset README; do not blindly concatenate/extract.')
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            entries = [i for i in archive.infolist() if not i.is_dir() and wanted(i)]
            if len({i.filename for i in entries}) != len(entries):
                raise RuntimeError('Duplicate archive member names; inspect archive.')
            labels = [i for i in entries if i.filename.endswith('_post_disaster.json')]
            images = [i for i in entries if '/images/' in '/' + i.filename]
            if not labels or not images:
                raise RuntimeError('Archive lacks usable post-disaster JSON labels or images. Use official xView2 source.')
            size = sum(i.file_size for i in entries)

            def complete(info):
                target = dest / info.filename
                return target.is_file() and target.stat().st_size == info.file_size

            todo = [i for i in entries if not complete(i)]
            missing_size = sum(i.file_size for i in todo)
            summary = {'selected_members': len(entries), 'post_label_files': len(labels),
                       'uncompressed_GiB': round(size / 2**30, 2),
                       'additional_GiB': round(missing_size / 2**30, 2),
                       'already_extracted': len(entries) - len(todo),
                       'first_members': [i.filename for i in entries[:10]]}
            print(json.dumps(summary, indent=2), flush=True)
            if a.inspect_only: return
            if shutil.disk_usage(dest).free < missing_size + 5 * 2**30:
                raise RuntimeError('Insufficient free disk space: need remaining uncompressed data plus 5 GiB. Also check quota.')
            for k, info in enumerate(todo):
                target = dest / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(target.suffix + '.partial')
                with archive.open(info) as source, temp.open('wb') as out:
                    shutil.copyfileobj(source, out, 1024 * 1024)
                temp.replace(target)
                if k % 500 == 0: print(f'Extracted {k}/{len(todo)} remaining files', flush=True)
            if not all(complete(i) for i in entries):
                raise RuntimeError('Some extracted files are missing or have the wrong size; rerun extract.')
            record = dict(summary, members={i.filename: i.file_size for i in entries})
    temporary = done.with_suffix('.partial.json')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(done)
    print('EXTRACTION_OK: selected members extracted with ZIP CRC verification.', flush=True)
    if a.delete_parts: delete_parts(root)

if __name__ == '__main__':
    main()
