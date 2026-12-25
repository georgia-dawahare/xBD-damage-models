#!/bin/bash
# Submit from the repository root. Resource names follow the existing team script;
# your own account must have access. Override resources with sbatch flags as needed.
#SBATCH --job-name=xbd-dinov2
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=part_c_dinov2/logs/%x-%j.out
#SBATCH --error=part_c_dinov2/logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${XBD_DINO_ENV:-/scratch/$USER/venvs/xbd-dinov2}/bin/activate"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

if [[ "${1:-}" == train ]]; then
    set -- "$@" --resume-if-exists
fi

child_pid=''
signal_generation=0
forward_signal() {
    signal_generation=$((signal_generation + 1))
    if [[ -n "$child_pid" ]]; then
        kill -s "$1" "$child_pid" 2>/dev/null || true
    fi
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

python -m part_c_dinov2.run "$@" &
child_pid=$!
# A trapped signal interrupts wait before Python finishes saving. Keep waiting
# for the child's actual exit status rather than exiting on the shell's signal.
while true; do
    generation_before_wait=$signal_generation
    if wait "$child_pid"; then
        child_status=0
    else
        child_status=$?
    fi
    if [[ "$signal_generation" == "$generation_before_wait" ]]; then
        break
    fi
done

# Only the explicit pre-time-limit save request requeues. Cancellation (TERM)
# and real training errors exit normally and must not create a restart loop.
if [[ "$child_status" == 75 ]]; then
    scontrol requeue "${SLURM_JOB_ID:?Requeue requires a Slurm job}"
    exit 0
fi
exit "$child_status"
