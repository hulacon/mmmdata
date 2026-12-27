"""Paste YADO's cropped prediction back into the full field of view.

YADO rescales its input to uint8 (FastSurfer's robust 0-99.9 % rescale, no
resampling), crops to the mask's bounding box, and writes the denoised crop as
uint8 with the crop's affine.  recon-all is given the whole head on the scan's
own grid, so the output here is the rescaled original with the crop region
replaced by the prediction: same scale on both sides of the seam, same grid as the input.

Run inside YADO's image with the repo on sys.path (for its rescale).

usage: yado_paste.py <orig.nii.gz> <pred.nii.gz> <mask.nii.gz> <out.nii.gz> <qc.json>
"""
import json
import sys

import nibabel as nib
import numpy as np
from lib.utils.fastsurfer_conform import rescale

orig_p, pred_p, mask_p, out_p, qc_p = sys.argv[1:6]
orig = nib.load(orig_p)
pred = nib.load(pred_p)
mask = np.asarray(nib.load(mask_p).dataobj) > 0

# Exactly the transform YADO applied to its input (scripts/preprocessing/conform.py).
full = rescale(orig.get_fdata(), 0, 255.999, 0.0, 0.999).astype(np.uint8)

# Voxel map pred -> orig must be a signed permutation plus an integer shift.
M = np.linalg.inv(orig.affine) @ pred.affine
R, t = M[:3, :3], M[:3, 3]
if not (np.allclose(R, np.round(R), atol=1e-3) and np.allclose(t, np.round(t), atol=1e-3)):
    sys.exit(f"ERROR: prediction grid is not a sub-grid of the input:\n{M}")
R, t = np.round(R).astype(int), np.round(t).astype(int)

p = np.asarray(pred.dataobj)
ijk = np.indices(p.shape).reshape(3, -1)
dst = R @ ijk + t[:, None]
inside = np.all((dst >= 0) & (dst < np.array(full.shape)[:, None]), axis=0)
if not inside.all():
    sys.exit(f"ERROR: {int((~inside).sum())} prediction voxels fall outside the input grid")
covered = np.zeros(full.shape, bool)
covered[tuple(dst)] = True
full[tuple(dst)] = p.reshape(-1)

mask_cov = float(covered[mask].mean())
qc = {
    "input": orig_p,
    "pred_shape": list(p.shape),
    "full_shape": list(full.shape),
    "pred_to_input_rotation": R.tolist(),
    "pred_offset_vox": t.tolist(),
    "mask_voxels": int(mask.sum()),
    "mask_fraction_inside_crop": mask_cov,
    "crop_fraction_of_fov": float(covered.mean()),
}
json.dump(qc, open(qc_p, "w"), indent=1)
print(json.dumps(qc))
if mask_cov < 1.0:
    sys.exit("ERROR: the crop does not cover the whole (dilated) brain mask")

out = nib.Nifti1Image(full, orig.affine, orig.header)
out.set_data_dtype(np.uint8)
out.header.set_slope_inter(1, 0)
nib.save(out, out_p)
