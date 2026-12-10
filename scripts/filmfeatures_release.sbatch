#!/bin/bash
#SBATCH --job-name=filmfeatures_release
#SBATCH --account=hulacon
#SBATCH --partition=compute
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/filmfeatures_release_%j.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/filmfeatures_release_%j.err
# Release one staged film-feature set into derivatives/stimuli_features/movies
# (python -m filmfeatures.release; Contract B 4.1, sets from producers outside
# the *2psy suite). It writes into the BIDS root, which is why it is a job.
#
# Usage (arguments go straight to filmfeatures.release):
#   sbatch filmfeatures_release.sbatch <set> <version> [--record TEXT] [--metric M --value V ...]
#   sbatch filmfeatures_release.sbatch <set> <version> --dry-run    # check and print the plan only
#   sbatch filmfeatures_release.sbatch <set> <version> --withdraw   # take a released set out (staging kept)
#   REPO_ROOT=<worktree> to run unmerged code.
set -u
export REPO_ROOT="${REPO_ROOT:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}"
PY="/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/.venv/bin/python"
export PYTHONPATH="${REPO_ROOT}/src/python${PYTHONPATH:+:$PYTHONPATH}"
umask 002
echo "filmfeatures release $* code=${REPO_ROOT} ($(git -C "$REPO_ROOT" rev-parse --short HEAD))"
echo "Node: ${SLURMD_NODENAME:-}  Start: $(date)"
"$PY" -u -m filmfeatures.release "$@"
EXIT_STATUS=$?
echo "End: $(date)  Exit: ${EXIT_STATUS}"
exit ${EXIT_STATUS}
