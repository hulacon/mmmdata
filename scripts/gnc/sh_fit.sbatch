#!/bin/bash
#SBATCH --job-name=gnc_shfit
#SBATCH --account=hulacon
#SBATCH --partition=compute
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/gnc_shfit_%A_%a.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/gnc_shfit_%A_%a.err

#==============================================================================
# Per-placement inputs for the spherical-harmonic GNC fit (scripts/gnc/sh_fit.py):
# the EPI field of view from the source SBRef, then the training / scoring /
# cross-check samples and the frame check. One array task per placement
# directory under ROOT (a twin_field.py output root):
#
#   sbatch --array=0-<n-1> --export=ALL,ROOT=<dir>,PLACEMENTS="sub-##_ses-## ..."[,REPO=<frozen copy>] sh_fit.sbatch
#
# The fit itself (`sh_fit.py fit`) reads only the cached samples and runs in seconds.
# Modules load BEFORE the venv: a later `module load` replaces `python`.
#==============================================================================
set -euo pipefail
: "${ROOT:?set ROOT (twin_field.py output root) via --export}"
: "${PLACEMENTS:?set PLACEMENTS (space-separated sub-##_ses-## dirs) via --export}"
read -r -a _P <<< "${PLACEMENTS}"
ONE="${_P[${SLURM_ARRAY_TASK_ID:-0}]:?no placement for task ${SLURM_ARRAY_TASK_ID:-0}}"
REPO="${REPO:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}"
echo "Job ${SLURM_JOB_ID} on ${SLURMD_NODENAME}: ${ONE} under ${ROOT}  ($(date))"

export REPO_ROOT="${REPO}"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/scripts/load_config.sh"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/.venv/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=1
if git -C "${REPO}" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "${REPO}" log -1 --format='mmmdata %h %d'
else
    echo "mmmdata frozen copy at ${REPO} (CODE_VERSION=${CODE_VERSION:-unset})"
fi
python "${REPO}/scripts/gnc/sh_fit.py" fov --root "${ROOT}" --placements "${ONE}"
python "${REPO}/scripts/gnc/sh_fit.py" samples --root "${ROOT}" --placements "${ONE}"
echo "Done $(date)"
