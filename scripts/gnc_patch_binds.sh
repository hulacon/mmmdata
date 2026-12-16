#!/bin/bash
# The bind specs that put duckbrain's gradient-warp patch over an fMRIPrep image.
#
#   gnc_patch_binds.sh <duckbrain>/patches/fmriprep/<version> <fmriprep image>
#
# Prints one "host:container:ro" per patched file, for singularity's -B. The
# SHA256SUMS in that directory names each file the patch replaces by its path in
# the image, with the checksum of the original. An image that holds anything else
# is another release, and is refused: five of its modules would be swapped for
# those of the patched release.
set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }
[ $# = 2 ] || die "usage: gnc_patch_binds.sh <duckbrain>/patches/fmriprep/<version> <fmriprep image>"
[ -d "$1" ] || die "no patch directory: $1"
[ -f "$2" ] || die "no container: $2"
DIR=$(cd "$1" && pwd); SUMS="${DIR}/SHA256SUMS"
[ -s "${SUMS}" ] || die "${DIR} has no SHA256SUMS"
RUN=$(command -v singularity || command -v apptainer) || die "no singularity or apptainer"
"${RUN}" exec "$2" sha256sum --quiet -c - < "${SUMS}" >&2 \
    || die "$2 does not hold the fMRIPrep files that ${DIR} patches"
while read -r _ target; do
    file="${DIR}/${target##*/site-packages/}"
    [ -f "${file}" ] || die "${DIR} is incomplete: no ${file}"
    echo "${file}:${target}:ro"
done < "${SUMS}"
