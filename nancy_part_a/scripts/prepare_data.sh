#!/bin/bash
# Python logic is in data/; this script controls stage order and environment.
set -euo pipefail
cd "$(dirname "$0")/.."
data_root=${XBD_ROOT:-/scratch/$USER/xbd}
data_env=${XBD_DATA_ENV:-/scratch/$USER/venvs/xbd-data}
source "$data_env/bin/activate"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf-cache}
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
export PYTHONUNBUFFERED=1
# XBD_DELETE_PARTS=1 deletes the 16 downloaded pieces (~32.6 GB) after a verified
# extraction. Default 0 keeps them.
extract_flags=()
if [ "${XBD_DELETE_PARTS:-0}" = "1" ]; then extract_flags+=(--delete-parts); fi
stage=${1:-all}
case "$stage" in
  all)
    python -m data.download --root "$data_root"
    python -m data.extract --root "$data_root" ${extract_flags[@]+"${extract_flags[@]}"}
    python -m data.prepare --root "$data_root"
    ;;
  download) python -m data.download --root "$data_root" ;;
  inspect) python -m data.extract --root "$data_root" --inspect-only ;;
  extract) python -m data.extract --root "$data_root" ${extract_flags[@]+"${extract_flags[@]}"} ;;
  prepare) python -m data.prepare --root "$data_root" --mode full ;;
  sample) python -m data.prepare --root "$data_root" --mode sample ;;
  *) echo 'Use all, download, inspect, extract, prepare, or sample.' >&2; exit 2 ;;
esac
echo "DATA_JOB_OK stage=$stage"
