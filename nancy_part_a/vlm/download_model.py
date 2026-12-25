import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

def main():
    p = argparse.ArgumentParser(); p.add_argument('--dest', type=Path, required=True); a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    record = a.dest / 'model_revision.json'
    old = json.loads(record.read_text()) if record.exists() else {}
    repo = 'Qwen/Qwen2.5-VL-3B-Instruct'
    info = HfApi().model_info(repo, revision=old.get('revision'))
    snapshot_download(repo, revision=info.sha, local_dir=a.dest,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'LICENSE*', 'README.md'], max_workers=2)
    record.write_text(json.dumps({'repo': repo, 'revision': info.sha}, indent=2) + '\n')
    print('MODEL_DOWNLOAD_OK')

if __name__ == '__main__': main()
