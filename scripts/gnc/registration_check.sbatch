#!/bin/bash
#SBATCH --job-name=gnc_regcheck
#SBATCH --account=hulacon
#SBATCH --partition=compute
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/gnc_regcheck_%A_%a.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/gnc_regcheck_%A_%a.err

#==============================================================================
# Registration-chain checks on one placement (scripts/gnc/registration_check.py).
# Array task 0 = synthetic known-truth recovery; tasks 1.. = the real pair at
# each mesh spacing in MESHES. Score afterwards with `registration_check.py score`.
#
#   sbatch --array=0-<n> --export=ALL,PDIR=<d2_twins/sub-##_ses-##>,PAIR=<name>,COEFS=<coefs_all.json>,\
#          OUT=<dir>,MESHES="13 52"[,REPO=<frozen copy>] registration_check.sbatch
# Modules load BEFORE the venv: a later `module load` replaces `python`.
#==============================================================================
set -euo pipefail
: "${PDIR:?}"; : "${PAIR:?}"; : "${OUT:?}"
REPO="${REPO:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}"
T="${SLURM_ARRAY_TASK_ID:-0}"
echo "Job ${SLURM_JOB_ID} task ${T} on ${SLURMD_NODENAME} ($(date)); code ${CODE_VERSION:-$(git -C "${REPO}" log -1 --format=%h 2>/dev/null || echo unknown)}"
module load ants/2.5.2
export REPO_ROOT="${REPO}"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/scripts/load_config.sh"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/.venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S="${REPO}/scripts/gnc/registration_check.py"
if [ "${T}" = 0 ]; then
    python "${S}" synth --placement-dir "${PDIR}" --pair "${PAIR}" --coefs "${COEFS:?}" --out "${OUT}/synth"
else
    read -r -a _M <<< "${MESHES:?}"
    M="${_M[$((T - 1))]:?no mesh for task ${T}}"
    python "${S}" mesh --placement-dir "${PDIR}" --pair "${PAIR}" --mesh "${M}" --out "${OUT}/mesh${M}"
fi
echo "Done $(date)"
