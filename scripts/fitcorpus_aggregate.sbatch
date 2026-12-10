#!/bin/bash
#SBATCH --account=hulacon
#SBATCH --job-name=fc_aggregate
#SBATCH --partition=compute
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/fitcorpus_%x_%j.out
#SBATCH --error=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/fitcorpus_%x_%j.err

#==============================================================================
# psytwill-space fit-corpus aggregation — Talapas wrapper
#==============================================================================
# Runs psytwill's portable driver `scripts/fitcorpus/extract.py aggregate`,
# which builds one Contract B `features` parquet per (corpus, source, table)
# group under <durable>/<corpus>/groups/. CPU-only; arguments pass through:
#
#   sbatch fitcorpus_aggregate.sbatch --corpus nsd
#   sbatch fitcorpus_aggregate.sbatch --corpus movie10 --source audio
#
# Refuses partial groups unless --allow-partial. No email flags by standing
# preference.
#==============================================================================

set -uo pipefail
echo "Job ${SLURM_JOB_ID} on $(hostname), started $(date -Is)"
echo "Args: $*"

REPO_ROOT=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata
export REPO_ROOT
source "${REPO_ROOT}/scripts/load_config.sh"
set -e

STIMFEAT=/gpfs/projects/hulacon/shared/envs/stimfeat
export CONDA_PREFIX="${STIMFEAT}"
for hook in "${STIMFEAT}"/etc/conda/activate.d/*.sh; do source "${hook}"; done
PY="${STIMFEAT}/bin/python"

# Site roots for the portable driver, from config/base.toml [paths] via
# load_config.sh, as fitcorpus_extract.sbatch sets them; an exported PSYTWILL_*
# wins. aggregate needs the same roots as extraction: a corpus that lists its
# units from the media root (the video corpora) finds none without it, and its
# video cells are done only against the framing table. Missing roots used to
# aggregate nothing and exit 0.
export PSYTWILL_FITCORPUS_DURABLE="${PSYTWILL_FITCORPUS_DURABLE:-${FIT_CORPORA_DIR}}"
export PSYTWILL_FITCORPUS_SCRATCH="${PSYTWILL_FITCORPUS_SCRATCH:-/gpfs/scratch/hulacon/bhutch/psytwill-fitcorpus}"
export PSYTWILL_FITCORPUS_MEDIA="${PSYTWILL_FITCORPUS_MEDIA:-${FIT_CORPUS_MEDIA_DIR}}"
export PSYTWILL_FRAMING_TABLE="${PSYTWILL_FRAMING_TABLE:-${FRAMING_TABLE}}"
# `aggregate --model <candidate>` takes its units from the pass manifest.
export PSYTWILL_PASS_MANIFEST="${PSYTWILL_PASS_MANIFEST-${PASS_MANIFEST:-}}"
export PSYTWILL_NSD_HDF5="${PSYTWILL_NSD_HDF5:-${NSD_DIR}/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5}"
for var in PSYTWILL_FITCORPUS_DURABLE PSYTWILL_FITCORPUS_MEDIA PSYTWILL_FRAMING_TABLE; do
    if [[ ! -e "${!var}" ]]; then
        echo "ERROR: ${var}=${!var} does not exist; check config/base.toml [paths] (or local.toml)" >&2
        exit 1
    fi
done
echo "durable: ${PSYTWILL_FITCORPUS_DURABLE}"
echo "media: ${PSYTWILL_FITCORPUS_MEDIA}"
echo "framing table: ${PSYTWILL_FRAMING_TABLE}"
echo "pass manifest: ${PSYTWILL_PASS_MANIFEST:-none}"

DRIVER=/gpfs/projects/hulacon/shared/mmmdata/code/psytwill/scripts/fitcorpus/extract.py

echo "=== versions ==="
"${PY}" -c 'import psytwill; print("psytwill", psytwill.__version__)'

echo "=== aggregate ==="
rc=0
"${PY}" "${DRIVER}" aggregate "$@" || rc=$?

echo "Finished $(date -Is) rc=${rc}"
exit ${rc}
