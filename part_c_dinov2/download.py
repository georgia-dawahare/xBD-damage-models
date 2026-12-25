"""Download one immutable public model revision before an offline GPU job."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .data import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--revision', default='main', help='Resolved to a commit SHA and recorded')
    args = parser.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        raise ValueError('Choose a new empty model directory; existing downloads are not overwritten')
    repo = 'facebook/dinov2-base'
    revision = HfApi().model_info(repo, revision=args.revision).sha
    snapshot_download(repo, revision=revision, local_dir=args.dest,
                      allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'])
    files = ['config.json', 'preprocessor_config.json', 'model.safetensors']
    record = {'repo': repo, 'revision': revision,
              'files': {name: sha256_file(args.dest / name) for name in files}}
    (args.dest / 'model_revision.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
