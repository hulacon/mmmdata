#!/usr/bin/env python
"""Turn unwarp_series.sh's kept work files into the two inputs of the fMRIPrep gradient-warp patch.

Reads ``fullWarp_abs.nii.gz`` (FSL absolute mm: where each unwarped voxel was imaged) and
``jacobian.nii.gz`` from a ``--keep-work`` directory. Writes, on the image's own grid:

- ``<prefix>_warp.nii.gz``: displacement in voxels (array axes i, j, k), unwarped voxel to source voxel;
- ``<prefix>_jacobian.nii.gz``: the Jacobian determinant that unwarp_series.sh applied.

    python warp_to_voxels.py <workdir> <image that was unwarped> <output prefix>
"""
import sys
from pathlib import Path

import nibabel as nb
import numpy as np


def voxel_displacement(warp_abs_mm: np.ndarray, affine: np.ndarray, zooms) -> np.ndarray:
    """FSL mm are voxels times zooms, with the first axis flipped when the affine is neurological."""
    vox = warp_abs_mm / np.asarray(zooms, dtype="f4")
    if np.linalg.det(affine[:3, :3]) > 0:
        vox[..., 0] = vox.shape[0] - 1 - vox[..., 0]
    grid = np.stack(np.meshgrid(*map(np.arange, vox.shape[:3]), indexing="ij"), -1)
    return (vox - grid).astype("f4")


def main(workdir: str, image: str, prefix: str) -> None:
    img = nb.load(image)
    warp = nb.load(Path(workdir) / "fullWarp_abs.nii.gz")
    jac = nb.load(Path(workdir) / "jacobian.nii.gz")
    for name, im in (("warp", warp), ("jacobian", jac)):
        if im.shape[:3] != img.shape[:3] or not np.allclose(im.affine, img.affine, atol=1e-3):
            raise SystemExit(f"{name} is not on the grid of {image}")
    disp = voxel_displacement(warp.get_fdata(dtype="f4"), img.affine, img.header.get_zooms()[:3])
    nb.save(nb.Nifti1Image(disp, img.affine), f"{prefix}_warp.nii.gz")
    nb.save(nb.Nifti1Image(jac.get_fdata(dtype="f4"), img.affine), f"{prefix}_jacobian.nii.gz")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
