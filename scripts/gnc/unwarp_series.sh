#!/bin/bash
#==============================================================================
# Unwarp gradient nonlinearity in one EPI image (3D or 4D), as the HCP
# pipelines do (global/scripts/GradientDistortionUnwarp.sh):
#   1. gradunwarp computes the warp from one volume and the vendor coefficients.
#      The field is fixed to the scanner, so one warp serves every volume.
#   2. FSL applywarp resamples the whole series with spline interpolation.
#      gradunwarp's own resampling handles one 3D volume and defaults to linear.
#   3. The warp's Jacobian rescales the intensities (--no-jacobian skips it).
# Differences from HCP: output is float (applywarp otherwise rounds to the
# input's integer type), and the Jacobian is applied here.
#
# The output is for estimating motion, distortion and alignment. Resampling it
# again blurs the data a second time, so keep the work files (--keep-work), turn
# the warp into fMRIPrep's inputs with warp_to_voxels.py, and let the patched
# fMRIPrep (patch_fmriprep.sh) resample the original once.
# applywarp sets points outside the imaged slab to zero, so the outermost slices
# lose signal in this output.
#
# Run it on data that have not been interpolated (after thermal-noise denoising,
# before motion or distortion correction), and on every image that must share
# the geometry: BOLD, SBRef and fieldmap EPIs.
#
#   module load fsl
#   unwarp_series.sh --in <nii.gz> --grad <coeff.grad> --out <nii.gz> \
#       --workdir <empty dir> [--no-jacobian] [--keep-work]
#
# GRADUNWARP: path to gradient_unwarp.py. Its package must include commit
# 89bf8e8 (grid off by one); PyPI 1.2.3 does not, and master reports the same
# version number, so this script tests the installed code and refuses without it.
# The coefficient file is the vendor's: keep it out of repos and shares.
#==============================================================================
set -euo pipefail

GRADUNWARP="${GRADUNWARP:-/gpfs/projects/hulacon/shared/envs/gradunwarp/bin/gradient_unwarp.py}"
die() { echo "ERROR: $*" >&2; exit 1; }

IN= GRAD= OUT= WD= JAC=1 KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --in) IN=$(readlink -f "$2"); shift 2 ;;
        --grad) GRAD=$(readlink -f "$2"); shift 2 ;;
        --out) OUT=$(readlink -m "$2"); shift 2 ;;
        --workdir) WD=$(readlink -m "$2"); shift 2 ;;
        --no-jacobian) JAC=0; shift ;;
        --keep-work) KEEP=1; shift ;;
        *) die "unknown argument: $1" ;;
    esac
done
[ -n "${IN}" ] && [ -n "${GRAD}" ] && [ -n "${OUT}" ] && [ -n "${WD}" ] || die "need --in, --grad, --out and --workdir"
[ -f "${IN}" ] || die "no input image: ${IN}"
[ -f "${GRAD}" ] || die "no coefficient file: ${GRAD}"
[ "${IN}" != "${OUT}" ] || die "--out would overwrite --in"
[ ! -e "${OUT}" ] || die "output exists: ${OUT}"
command -v applywarp >/dev/null || die "FSL is not loaded (module load fsl)"
[ -x "${GRADUNWARP}" ] || die "no gradient_unwarp.py at ${GRADUNWARP} (set GRADUNWARP)"
PY="$(dirname "${GRADUNWARP}")/python"
"${PY}" -c '
import inspect, sys
from gradunwarp.core.unwarp_resample import Unwarper
sys.exit("(numpoints - 1)" not in inspect.getsource(Unwarper.eval_spharm_grid))' \
    || die "this gradunwarp lacks the grid fix (commit 89bf8e8)"

mkdir -p "${WD}" "$(dirname "${OUT}")"
[ -z "$(ls -A "${WD}")" ] || die "workdir is not empty: ${WD}"
export FSLOUTPUTTYPE=NIFTI_GZ
cd "${WD}"   # gradunwarp writes fullWarp_abs.nii.gz to the current directory

fslroi "${IN}" vol1 0 1
"${GRADUNWARP}" vol1.nii.gz linear.nii.gz siemens -g "${GRAD}" -n > gradunwarp.log 2>&1 \
    || { tail -20 gradunwarp.log >&2; die "gradunwarp failed"; }
convertwarp --abs --ref=linear.nii.gz --warp1=fullWarp_abs.nii.gz --relout --out=warp --jacobian=jac8
fslmaths jac8 -Tmean jacobian     # convertwarp writes 8 one-sided estimates
applywarp --rel --interp=spline --datatype=float -i "${IN}" -r vol1 -w warp -o unwarped
if [ "${JAC}" = 1 ]; then
    fslmaths unwarped -mul jacobian unwarped -odt float
fi
mv unwarped.nii.gz "${OUT}"
[ "${KEEP}" = 1 ] || rm -f vol1.nii.gz linear.nii.gz fullWarp_abs.nii.gz warp.nii.gz jac8.nii.gz jacobian.nii.gz gradunwarp.log
echo "wrote ${OUT} (jacobian=${JAC})"
