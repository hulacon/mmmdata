#!/bin/bash
#SBATCH --job-name=glmsingle_export_betas
#SBATCH --account=hulacon
#SBATCH --partition=compute
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --array=0-8
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/glmsingle_export_betas_%A_%a.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/glmsingle_export_betas_%A_%a.err

#==============================================================================
# Export the final TB GLMsingle fits' betas per run, under BIDS names, so
# the catalog lists them and mmmget.betas() can read them. One unit = one
# subject x arm. Writes into <output_dir>/glmsingle_tb/sub-##/ses-##/func/;
# rebuild the catalog afterwards.
#
# Sizing (an enc test export, 42 runs, both spaces): 12 GB peak RSS, 8 min,
# 11.3 GB written (the pickle is 11.8 GB: the unmasked grid barely compresses).
#
# Usage:
#   sbatch scripts/glmsingle_export_betas.sbatch
#   sbatch --array=3 scripts/glmsingle_export_betas.sbatch   # one unit
#   sbatch --export=ALL,BETA_TYPE=TYPEB scripts/glmsingle_export_betas.sbatch
#                                  # TYPEB or TYPEC; default TYPED, what betas() reads
#==============================================================================

set -euo pipefail

SUBJECTS=(sub-03 sub-04 sub-05)
ARMS=(enc ret-image ret-word)
SUBJECT=${SUBJECTS[$((SLURM_ARRAY_TASK_ID / 3))]}
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID % 3))]}

BETA_TYPE="${BETA_TYPE:-TYPED}"
echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on ${SLURMD_NODENAME}: ${SUBJECT} ${ARM} ${BETA_TYPE}; start $(date)"

# REPO_ROOT=<worktree> runs unmerged code; the venv is always the shared checkout's
export REPO_ROOT="${REPO_ROOT:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}"
source "${REPO_ROOT}/scripts/load_config.sh"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/.venv/bin/activate"
export PYTHONPATH="${REPO_ROOT}/src/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

python "${REPO_ROOT}/scripts/glmsingle_export_betas.py" --subject "${SUBJECT}" --arm "${ARM}" --type "${BETA_TYPE}"

echo "End Time: $(date)"
