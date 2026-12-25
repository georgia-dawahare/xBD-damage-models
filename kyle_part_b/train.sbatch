#!/bin/bash
#SBATCH --job-name=siamese-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=siamese-%j.out
#SBATCH --error=siamese-%j.err
#SBATCH --account=csci_ga_3033_025-2026fa
#SBATCH --partition=c12m85-a100-1

# Submit on Burst, outside Singularity:
#   cd /scratch/<netid>/project
#   sbatch kyle_part_b/train.sbatch
# The account above is copied from the course example. Use your authorized account.
# The 12-hour limit is a starting request, not a measured training duration.
set -euo pipefail

cd /scratch/<netid>/project
source /scratch/<netid>/venvs/siamese/bin/activate
export MPLBACKEND=Agg
# Four loader workers prepare images while the GPU trains. Keep CPU thread
# pools small so each worker does not compete for all four allocated CPUs.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SIAMESE_NUM_WORKERS="${SIAMESE_NUM_WORKERS:-4}"

nvidia-smi
python -u - <<'PY'
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise SystemExit("GPU unavailable: check the allocation and CUDA-enabled PyTorch environment.")
print("GPU:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)
print("GPU computation check:", torch.ones(1, device="cuda").item())

# Keep this directory consistent with DATA_ROOT in training.py.
data_root = Path("/scratch/<netid>/xbd")
for filename in ("buildings_slim.parquet", "preparation.json"):
    path = data_root / filename
    try:
        with path.open("rb") as stream:
            stream.read(1)
    except OSError as error:
        raise SystemExit(f"Cannot read {path}: {error}. Resolve dataset access before training.")
print("Dataset metadata is readable:", data_root)
PY

exec python -u -m kyle_part_b.training
