#!/bin/bash
#==============================================================================
# Make fMRIPrep fold the gradient-nonlinearity (GNC) warp into its one BOLD
# resampling, as the HCP pipelines do, instead of interpolating twice.
#
#   patch_fmriprep.sh <fmriprep.sif> <outdir>
#
# Copies the five files out of the container, applies fmriprep_gnc.patch, and
# writes <outdir>/binds.txt: one bind argument per line. The container itself is
# not changed. Use it like this:
#
#   mapfile -t BINDS < <outdir>/binds.txt
#   singularity run ... "${BINDS[@]}" --env FMRIPREP_GNC_MAP=<map.json> <fmriprep.sif> ...
#
# Inputs to fMRIPrep: a BIDS tree whose BOLD, SBRef and fieldmap EPIs were
# unwarped with unwarp_series.sh. It estimates motion, distortion and alignment on
# those. For the resampling it reads the series from before unwarping and adds the
# warp and its Jacobian. The map is keyed on the BOLD path relative to the BIDS root:
#
#   {"sub-##/ses-##/func/<name>_bold.nii.gz":
#      {"source": "<series before unwarping>", "warp": "<..>_warp.nii.gz", "jacobian": "<..>_jacobian.nii.gz"}}
#
# warp_to_voxels.py writes the last two. Without FMRIPREP_GNC_MAP the patched code
# is stock fMRIPrep. With it, a run missing from the map is an error.
# Single-echo BOLD with static fieldmaps only.
#
# Written against fMRIPrep 26.0.0 (nipost 0.4.0). A version whose code differs
# fails to patch rather than patching approximately.
# With --omp-nthreads above 1, fMRIPrep's registrations are not exactly repeatable.
#==============================================================================
set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }
[ $# = 2 ] || die "usage: patch_fmriprep.sh <fmriprep.sif> <outdir>"
SIF=$(readlink -f "$1"); OUT=$(readlink -m "$2"); PATCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fmriprep_gnc.patch"
[ -f "${SIF}" ] || die "no container: $1"
[ ! -e "${OUT}" ] || die "output exists: ${OUT}"
RUN=$(command -v singularity || command -v apptainer) || die "no singularity or apptainer"

LIB=$("${RUN}" exec "${SIF}" python -c 'import nipost, pathlib; print(pathlib.Path(nipost.__file__).parents[1])' | tail -1)
[ -n "${LIB}" ] || die "no nipost in ${SIF}"
mapfile -t FILES < <(sed -n 's#^+++ b/##p' "${PATCH}")
mkdir -p "${OUT}"
for f in "${FILES[@]}"; do
    mkdir -p "${OUT}/$(dirname "$f")"
    "${RUN}" exec "${SIF}" cat "${LIB}/$f" > "${OUT}/$f"
done
patch --quiet --fuzz=0 -p1 -d "${OUT}" < "${PATCH}" || die "the patch does not fit this fMRIPrep; nothing to use in ${OUT}"
for f in "${FILES[@]}"; do printf -- '-B\n%s\n' "${OUT}/$f:${LIB}/$f"; done > "${OUT}/binds.txt"
echo "wrote ${OUT}/binds.txt"
