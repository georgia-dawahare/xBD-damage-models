#!/bin/bash
#SBATCH --job-name=xbd-data
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
# Crop workers = the CPUs above (data.prepare reads SLURM_CPUS_PER_TASK).
# Memory: ~7 GB for the full building table (measured ~16 KB per row) plus
# ~0.2 GB per crop worker. Long runs: use scripts/submit_data_jobs.sh, which
# gives each stage its own job and time limit.
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/prepare_data.sh "${1:-all}"
