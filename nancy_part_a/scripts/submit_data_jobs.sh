#!/bin/bash
# Submit the data stages as three chained Slurm jobs, each with its own time limit.
# A stage starts only if the one before it finished without an error (afterok).
# Run from the project folder on HPC:  bash scripts/submit_data_jobs.sh
#
# Change a limit for one run, e.g.:  PREPARE_TIME=1-00:00:00 bash scripts/submit_data_jobs.sh
# The longest time the CPU partition allows:  sinfo -p n2c48m24 -o "%P %l"
# Rerunning is safe: download skips finished files, extract skips extracted files,
# prepare reuses valid crops cut with the same settings.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs   # Slurm cannot start a job whose log folder is missing

download_time=${DOWNLOAD_TIME:-04:00:00}
extract_time=${EXTRACT_TIME:-04:00:00}
prepare_time=${PREPARE_TIME:-12:00:00}

j1=$(sbatch --parsable --time="$download_time" hpc/data.sbatch download)
j2=$(sbatch --parsable --time="$extract_time" --dependency=afterok:"$j1" hpc/data.sbatch extract)
j3=$(sbatch --parsable --time="$prepare_time" --dependency=afterok:"$j2" hpc/data.sbatch prepare)

echo "download: job $j1 ($download_time)"
echo "extract:  job $j2 ($extract_time), starts after $j1 succeeds"
echo "prepare:  job $j3 ($prepare_time), starts after $j2 succeeds (sample first, then full)"
echo "Watch:  squeue -u \$USER     Logs: logs/xbd-data-<job>.out"
echo "If a stage fails, the later jobs are cancelled or stay pending (reason DependencyNeverSatisfied);"
echo "cancel them (scancel $j2 $j3), fix the problem and run this script again."
