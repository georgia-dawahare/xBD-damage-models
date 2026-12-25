#!/bin/bash
# Zero-shot VLM steps (python -m vlm.run); see vlm/README.md. Uses the separate VLM
# environment, which also needs the data packages (requirements-data.txt).
#
#   bash scripts/run_vlm.sh plan   [SPLIT]                   CPU, seconds: fix building list, prompt, chunks
#   bash scripts/run_vlm.sh chunk  [SPLIT] [K] [--limit N]   GPU: score chunk K (default: SLURM_ARRAY_TASK_ID)
#   bash scripts/run_vlm.sh submit [SPLIT]                   plan, then one Slurm array job, one chunk per task
#   bash scripts/run_vlm.sh merge  [SPLIT] [--allow-missing] CPU: check all chunks, write predictions.csv
#
# SPLIT is test (default) or validation (prompt development). Results go to
# $XBD_VLM_OUT/SPLIT/prompt_<hash of the prompt>/.
# submit settings: PARALLEL=2 (chunks at once), CHUNK_TIME=01:00:00 (per chunk), CHUNKS=0-9 (subset).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/scratch/$USER/hf-cache}
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
model_env=${XBD_VLM_ENV:-/scratch/$USER/venvs/xbd-vlm}
source "$model_env/bin/activate"

step=${1:?Use plan, chunk, submit or merge}
split=${2:-test}
shift $(( $# >= 2 ? 2 : $# ))
args=(--root "${XBD_ROOT:-/scratch/$USER/xbd}"
      --out-root "${XBD_VLM_OUT:-/scratch/$USER/xbd_vlm}"
      --split "$split"
      --model-path "${XBD_MODEL_PATH:-/scratch/$USER/models/Qwen2.5-VL-3B-Instruct}"
      --chunk-size "${XBD_VLM_CHUNK_SIZE:-500}")
case "$step" in
  plan|merge) python -m vlm.run "$step" "${args[@]}" "$@" ;;
  chunk)
    if [[ "${1:-}" =~ ^[0-9]+$ ]]; then args+=(--chunk "$1"); shift; fi
    python -m vlm.run chunk "${args[@]}" "$@" ;;
  submit)
    mkdir -p logs
    plan_output=$(python -m vlm.run plan "${args[@]}")
    echo "$plan_output"
    out=$(sed -n 's/^PLAN_OK: //p' <<<"$plan_output")
    n=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['n_chunks'])" "$out/run.json")
    chunks=${CHUNKS:-0-$((n - 1))}
    job=$(sbatch --parsable --array="$chunks%${PARALLEL:-2}" --time="${CHUNK_TIME:-01:00:00}" \
           hpc/vlm.sbatch chunk "$split")
    echo "Submitted array job $job: chunks $chunks of 0-$((n - 1)), at most ${PARALLEL:-2} at a time."
    echo "Watch: squeue -u \$USER   GPU time: sacct -j $job --format=JobID,Elapsed,State"
    echo "When all chunks are done: bash scripts/run_vlm.sh merge $split"
    echo "Rerun one failed chunk K: sbatch --array=K hpc/vlm.sbatch chunk $split" ;;
  *) echo 'Use plan, chunk, submit or merge.' >&2; exit 2 ;;
esac
