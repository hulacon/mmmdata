#!/bin/bash
#SBATCH --job-name=yado_t1w
#SBATCH --account=hulacon
#SBATCH --partition=gpu,preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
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
#             YADO_MODEL=<weights dir name> (default: the unguided 1.0 mm T1w model)
#
# Per T1w: SynthStrip brain mask, dilated 2 voxels, so the crop is set by the
# brain rather than YADO's axis-order-dependent dummy mask (YADO adds its own
# 10-voxel margin and asserts every in-plane extent fits 224 voxels; a
# 10-voxel dilation overflowed on a real subject). YADO denoises the crop;
# yado_paste.py puts it back into the full field of view, because recon-all
# needs the whole head: the output is the input rescaled to uint8 exactly as
# YADO rescales it, with the crop replaced by the prediction. Same grid as
# the input.
#
# Idempotent: an image already written is skipped, so a requeued (preempted)
# job resumes. Each image is written to a .part file and renamed.
#==============================================================================
umask 0002
set -eo pipefail
# load_config.sh reads unset variables, so -u comes after it
source /gpfs/projects/hulacon/shared/mmmdata/code/mmmdata/scripts/load_config.sh >/dev/null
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
YADO_COMMIT=$(git -C "$YADO_DIR/repo" rev-parse --short HEAD 2>/dev/null || echo unknown)

mapfile -t T1WS < <(find "$BIDS_DIR/$SUBJECT" -path '*/anat/*' -name "${SUBJECT}_*_T1w.nii.gz" | sort)
[ "${#T1WS[@]}" -gt 0 ] || { echo "ERROR: no T1w under $BIDS_DIR/$SUBJECT"; exit 1; }
echo "=== YADO $YADO_MODEL (repo $YADO_COMMIT): $SUBJECT, ${#T1WS[@]} T1w  ($(hostname), $(date))"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "$OUT_ROOT"
if [ ! -e "$OUT_ROOT/dataset_description.json" ]; then
    cat > "$OUT_ROOT/dataset_description.json.part" <<JSON
{
  "Name": "YADO-denoised T1w",
  "BIDSVersion": "1.9.0",
  "DatasetType": "derivative",
  "GeneratedBy": [{"Name": "YADO", "Version": "$YADO_COMMIT",
                   "Description": "model $YADO_MODEL; SynthStrip mask dilated 2 voxels; pasted into the full FOV by mmmdata scripts/yado_paste.py"}]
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
  "YADORepoCommit": "$YADO_COMMIT",
  "Mask": "mri_synthstrip -t 2, mri_binarize --min 0.5 --dilate 2",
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
