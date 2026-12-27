#!/bin/bash
#SBATCH --job-name=yado_t1w
#SBATCH --account=hulacon
#SBATCH --partition=gpu,preempt
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie_3g.40gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/logs/yado_t1w_%j.out
#==============================================================================
# YADO denoising of every T1w of one subject, as a BIDS derivative tree.
#==============================================================================
# The tree is what duckbrain's recon stage reads with
#   [freesurfer] t1w_dir = "yado"
# (each raw T1w paired with <name>_desc-yado_T1w on the name minus desc-).
#
# Usage:
#   sbatch --export=ALL,SUBJECT=sub-## scripts/yado_t1w.sbatch
#   optional: DERIV_ROOT=<dir> (default: the dataset's derivatives/),
#             YADO_MODEL=<weights dir name> (default: the unguided 1.0 mm T1w model;
#             another one also needs YADO_WEIGHTS_SHA256=<sha256 of its ckpt/last.pth>)
#             ALLOW_MODIFIED=1: run edited code while developing; the record says so
#
# What is ours and what is theirs: YADO (code, weights, container) is the
# authors' release, unmodified and pinned below. The brain mask it is given and
# the paste back into the full field of view are this script's.
#
# Per T1w: SynthStrip brain mask, dilated 2 voxels, so the crop is set by the
# brain rather than YADO's axis-order-dependent dummy mask (YADO adds its own
# 10-voxel margin and asserts every in-plane extent fits 224 voxels; a
# 10-voxel dilation overflowed on a real subject). YADO denoises the crop;
# yado_paste.py puts it back into the full field of view, so that recon-all
# gets the whole head on the scan's own grid: the output is the input rescaled
# to uint8 exactly as YADO rescales it, with the crop replaced by the
# prediction.
#
# Provenance: the job stops unless YADO's commit, weights and container are the
# pinned ones and this script and yado_paste.py are as committed. Every image's
# sidecar and the tree's dataset_description.json name all of them.
#
# One GPU type for everyone (--gres above): another one can move some voxels by
# one grey level. The sidecar says which GPU ran.
#
# Methods, for people using the images: docs/repo/t1w-denoising.md
#
# Idempotent: an image already written is skipped, so a requeued (preempted)
# job resumes. One written by another YADO, other weights or another version of
# our code stops the job. Each image is written to a .part file and renamed.
#==============================================================================
umask 0002
set -eo pipefail
# load_config.sh reads unset variables, so -u comes after it
source "${REPO_ROOT:-/gpfs/projects/hulacon/shared/mmmdata/code/mmmdata}/scripts/load_config.sh" >/dev/null
set -u

: "${SUBJECT:?set SUBJECT=sub-## (sbatch --export=ALL,SUBJECT=sub-##)}"
case "$SUBJECT" in sub-*) ;; *) SUBJECT="sub-$SUBJECT" ;; esac
DERIV_ROOT="${DERIV_ROOT:-$BIDS_DIR/derivatives}"
OUT_ROOT="$DERIV_ROOT/yado"
YADO_DIR="$SINGULARITY_DIR/yado"
YADO_MODEL="${YADO_MODEL:-oasis_t1w_1p0_u-ReN2N}"
FS_BIN=/usr/local/freesurfer/8.2.0-1/bin   # inside $FREESURFER_SIF
HERE="${REPO_ROOT:-$CODE_ROOT}/scripts"   # REPO_ROOT: run from a worktree before merge
export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+${APPTAINER_BINDPATH},}/gpfs"
# FreeSurfer's tools inside its image look for the licence at the module's
# default path unless told; the shared copy sits beside the images.
export FS_LICENSE="$SINGULARITY_DIR/license.txt" APPTAINERENV_FS_LICENSE="$SINGULARITY_DIR/license.txt"

for f in "$FS_LICENSE" "$FREESURFER_SIF" "$YADO_DIR/dagobah.sif" "$YADO_DIR/repo/wrapper.py"; do
    [ -e "$f" ] || { echo "ERROR: missing $f (check [paths] freesurfer_sif / singularity_dir)"; exit 1; }
done
RUN="$(dirname "$(find "$YADO_DIR/weights/$YADO_MODEL" -name config.yml | head -1)")"
[ -f "$RUN/config.yml" ] || { echo "ERROR: no config.yml under $YADO_DIR/weights/$YADO_MODEL"; exit 1; }

#---- What this job runs, checked before anything is written --------------------
YADO_URL=https://github.com/Deep-MI/YADO
YADO_PIN=86f9d1a0baf3b3a130f25d5ae8cfbfcff526917c        # upstream tag publication-version
WEIGHTS_DOI=10.5281/zenodo.21065203                      # every released YADO model
CONTAINER_DOI=10.5281/zenodo.19088324                    # dagobah.sif
CONTAINER_PIN=a22dd5482e52e320c383e45887d7b67e56e25621bc115b160726f727272cb36a
if [ "$YADO_MODEL" = oasis_t1w_1p0_u-ReN2N ]; then
    WEIGHTS_PIN=511083acb46dbc7c34c1a2ce0dfd661969b749b32856e833c0a5f719d271e896
else
    WEIGHTS_PIN="${YADO_WEIGHTS_SHA256:?set YADO_WEIGHTS_SHA256 for a model other than the default}"
fi

die() { echo "ERROR: $*"; exit 1; }
# Git refuses to read a checkout another user owns, so without this the commit
# would be recorded for the checkouts' owner and for nobody else.
git_at() { local d="$1"; shift; git -c 'safe.directory=*' -C "$d" "$@"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

YADO_COMMIT=$(git_at "$YADO_DIR/repo" rev-parse HEAD) || die "cannot read YADO's commit"
[ "$YADO_COMMIT" = "$YADO_PIN" ] || die "YADO is at $YADO_COMMIT, not the pinned $YADO_PIN"
git_at "$YADO_DIR/repo" diff --quiet HEAD -- || die "YADO's checkout has local edits"
WEIGHTS_SHA=$(sha "$RUN/ckpt/last.pth")
[ "$WEIGHTS_SHA" = "$WEIGHTS_PIN" ] || die "$RUN/ckpt/last.pth is not the released file (sha256 $WEIGHTS_SHA)"
CONTAINER_SHA=$(sha "$YADO_DIR/dagobah.sif")
[ "$CONTAINER_SHA" = "$CONTAINER_PIN" ] || die "dagobah.sif is not the released file (sha256 $CONTAINER_SHA)"

# $0 is the copy SLURM took at submission; yado_paste.py is read from the
# checkout as it is now. Both must be the commit that gets recorded.
OUR_URL=https://github.com/hulacon/mmmdata
OUR_COMMIT=$(git_at "$HERE" rev-parse HEAD) || die "cannot read this script's commit"
MODIFIED=false
for pair in "yado_t1w.sbatch:$0" "yado_paste.py:$HERE/yado_paste.py"; do
    git_at "$HERE" show "$OUR_COMMIT:scripts/${pair%%:*}" | cmp -s - "${pair#*:}" || MODIFIED=true
done
if [ "$MODIFIED" = true ] && [ "${ALLOW_MODIFIED:-0}" != 1 ]; then
    die "yado_t1w.sbatch or yado_paste.py is not as committed at $OUR_COMMIT. Commit the edit, or submit again if the checkout moved on while this job waited."
fi
# The two files' own content hashes: the commit moves with every unrelated change
# to the repo, and a subject added later must still match on what it was made with.
JOB_BLOB=$(git_at "$HERE" hash-object --stdin < "$0")
PASTE_BLOB=$(git_at "$HERE" hash-object --stdin < "$HERE/yado_paste.py")
FS_VERSION=$(apptainer exec "$FREESURFER_SIF" cat "${FS_BIN%/bin}/build-stamp.txt") || die "cannot read FreeSurfer's version"

mapfile -t T1WS < <(find "$BIDS_DIR/$SUBJECT" -path '*/anat/*' -name "${SUBJECT}_*_T1w.nii.gz" | sort)
[ "${#T1WS[@]}" -gt 0 ] || { echo "ERROR: no T1w under $BIDS_DIR/$SUBJECT"; exit 1; }
echo "=== YADO $YADO_MODEL (repo ${YADO_COMMIT:0:7}, mmmdata ${OUR_COMMIT:0:7}, modified=$MODIFIED): $SUBJECT, ${#T1WS[@]} T1w  ($(hostname), $(date))"
# -L, because the other forms name the card and not the slice of it this job got.
GPU=$(nvidia-smi -L | sed -e 's/ (UUID.*//' -e 's/ *Device .*//' | tr -s ' \n' ' ' | sed 's/ $//') || GPU=""
echo "GPU: ${GPU:-unknown}"

mkdir -p "$OUT_ROOT"
if [ ! -e "$OUT_ROOT/dataset_description.json" ]; then
    cat > "$OUT_ROOT/dataset_description.json.part" <<JSON
{
  "Name": "YADO-denoised T1w",
  "BIDSVersion": "1.9.0",
  "DatasetType": "derivative",
  "GeneratedBy": [
    {"Name": "YADO", "Version": "$YADO_COMMIT", "CodeURL": "$YADO_URL/tree/$YADO_COMMIT",
     "Description": "Denoiser, run unmodified. Model $YADO_MODEL, https://doi.org/$WEIGHTS_DOI",
     "Container": {"Type": "apptainer", "Tag": "dagobah.sif", "URI": "https://doi.org/$CONTAINER_DOI"}},
    {"Name": "yado_t1w.sbatch, yado_paste.py", "Version": "$OUR_COMMIT", "CodeURL": "$OUR_URL/tree/$OUR_COMMIT/scripts",
     "Description": "Makes the brain mask YADO is given and pastes its crop back into the full field of view"},
    {"Name": "FreeSurfer", "Version": "$FS_VERSION", "Description": "mri_synthstrip and mri_binarize, for the mask"}
  ]
}
JSON
    mv "$OUT_ROOT/dataset_description.json.part" "$OUT_ROOT/dataset_description.json"
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/yado_${SUBJECT}_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
n_done=0
for IN in "${T1WS[@]}"; do
    rel="${IN#"$BIDS_DIR"/}"
    name=$(basename "$IN" _T1w.nii.gz)
    OUT="$OUT_ROOT/$(dirname "$rel")/${name}_desc-yado_T1w.nii.gz"
    if [ -s "$OUT" ] && [ -s "${OUT%.nii.gz}.json" ]; then
        for want in "$YADO_COMMIT" "$WEIGHTS_SHA" "$CONTAINER_SHA" "$FS_VERSION" "$JOB_BLOB" "$PASTE_BLOB"; do
            grep -qF -- "$want" "${OUT%.nii.gz}.json" ||
                die "$OUT was made another way (its sidecar lacks $want). Move the tree away to redo it."
        done
        echo "done already: $OUT"; n_done=$((n_done + 1)); continue
    fi
    mkdir -p "$(dirname "$OUT")"
    W="$WORK/$name"; mkdir -p "$W"
    echo "--- $rel"
    apptainer exec "$FREESURFER_SIF" "$FS_BIN/mri_synthstrip" -i "$IN" -m "$W/brainmask.nii.gz" -t 2
    apptainer exec "$FREESURFER_SIF" "$FS_BIN/mri_binarize" --i "$W/brainmask.nii.gz" --min 0.5 \
        --dilate 2 --o "$W/brainmask_dil2.nii.gz"
    t0=$(date +%s)
    (cd "$YADO_DIR/repo" && apptainer exec --nv "$YADO_DIR/dagobah.sif" python wrapper.py -r "$RUN" \
        -o "$W/pred.nii.gz" --mask "$W/brainmask_dil2.nii.gz" "$IN")
    echo "YADO wall: $(( $(date +%s) - t0 )) s"
    apptainer exec "$YADO_DIR/dagobah.sif" env PYTHONPATH="$YADO_DIR/repo" python "$HERE/yado_paste.py" \
        "$IN" "$W/pred.nii.gz" "$W/brainmask_dil2.nii.gz" "$W/out.nii.gz" "$W/paste_qc.json"
    cat > "$W/sidecar.json" <<JSON
{
  "Sources": ["bids::$rel"],
  "Description": "YADO-denoised T1w, uint8, input grid. Inside the crop: the model's prediction; outside: the input rescaled as YADO rescales it.",
  "YADOModel": "$YADO_MODEL",
  "YADORepo": "$YADO_URL",
  "YADORepoCommit": "$YADO_COMMIT",
  "YADOWeights": {"DOI": "$WEIGHTS_DOI", "Checkpoint": "ckpt/last.pth", "SHA256": "$WEIGHTS_SHA"},
  "YADOContainer": {"DOI": "$CONTAINER_DOI", "File": "dagobah.sif", "SHA256": "$CONTAINER_SHA"},
  "Mask": "mri_synthstrip -t 2, mri_binarize --min 0.5 --dilate 2",
  "FreeSurferVersion": "$FS_VERSION",
  "MaskAndPasteCode": {"Repo": "$OUR_URL", "Commit": "$OUR_COMMIT", "Modified": $MODIFIED,
                "Files": {"scripts/yado_t1w.sbatch": "$JOB_BLOB", "scripts/yado_paste.py": "$PASTE_BLOB"}},
  "GPU": "$GPU",
  "SLURMJobID": "${SLURM_JOB_ID:-}",
  "PasteQC": $(cat "$W/paste_qc.json")
}
JSON
    cp "$W/out.nii.gz" "$OUT.part" && mv "$OUT.part" "$OUT"
    cp "$W/sidecar.json" "${OUT%.nii.gz}.json.part" && mv "${OUT%.nii.gz}.json.part" "${OUT%.nii.gz}.json"
    echo "wrote $OUT"
    n_done=$((n_done + 1))
done
[ "$n_done" -eq "${#T1WS[@]}" ] || { echo "ERROR: $n_done of ${#T1WS[@]} written"; exit 1; }
echo "=== $SUBJECT: ${#T1WS[@]} of ${#T1WS[@]} T1w in $OUT_ROOT  ($(date))"
