#!/bin/bash
#SBATCH --job-name=share_tree
#SBATCH --account=hulacon
#SBATCH --partition=compute
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/share_tree_%j.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/share_tree_%j.err

#==============================================================================
# Collaborator share tree: sync, then the transcript + audio/video check
#==============================================================================
# Writes only under [share] share_dir (hard links into the BIDS root). The sync
# report (every path linked, relinked, pruned, excluded, refused) goes to
#   <source_dir>/share_tree/reports/<jobid>/sync.json
# outside both trees. Exit: 0 clean, 1 check findings, 2 refused or failed.
#
# A refresh is this job, then the face audit on the share root once it passes:
#   j=$(sbatch --parsable share_tree.sbatch)
#   sbatch --dependency=afterok:$j --array=1-6 \
#       --export=ALL,AUDIT_ROOT=/gpfs/projects/hulacon/shared/mmmdata-share face_audit.sbatch
# Share only when both exit 0. REPO_ROOT=<worktree> runs unmerged code.
#==============================================================================

export REPO_ROOT="${REPO_ROOT:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}"
source "/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/scripts/load_config.sh"
PY="/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/.venv/bin/python"
export PYTHONPATH="${REPO_ROOT}/src/python${PYTHONPATH:+:$PYTHONPATH}"

OUT="${SOURCE_DIR}/share_tree/reports/${SLURM_JOB_ID}"
mkdir -p "$(dirname "$OUT")"

echo "share tree: code=${REPO_ROOT} ($(git -C "$REPO_ROOT" rev-parse --short HEAD))"
echo "Node: ${SLURMD_NODENAME}  Start: $(date)"

"$PY" -u "${REPO_ROOT}/scripts/share_tree.py" sync --report "${OUT}/sync.json"
SYNC=$?
echo "sync exit ${SYNC}  $(date)"
if [ "$SYNC" -ne 0 ]; then
    echo "sync did not finish clean; skipping the check (see FAILED/REFUSED lines above, or 'refused:' in the .err file)"
    exit "$SYNC"
fi

"$PY" -u "${REPO_ROOT}/scripts/share_tree.py" check
CHECK=$?
echo "End: $(date)  check exit ${CHECK}  (0 clean, 1 findings, 2 refused)"
exit ${CHECK}
