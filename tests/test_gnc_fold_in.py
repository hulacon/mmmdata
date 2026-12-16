"""Gradient-nonlinearity fold-in: the warp conversion, and the guards in the shell tools."""

import importlib.util
import re
import subprocess
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

GNC = Path(__file__).resolve().parents[1] / "scripts" / "gnc"
_spec = importlib.util.spec_from_file_location("warp_to_voxels", GNC / "warp_to_voxels.py")
w2v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w2v)

SHAPE, ZOOMS = (6, 5, 4), (1.8, 1.8, 2.0)
PATCHED = {
    "nipost/resampling.py",
    "fmriprep/interfaces/resampling.py",
    "fmriprep/workflows/bold/apply.py",
    "fmriprep/workflows/bold/base.py",
    "fmriprep/workflows/bold/fit.py",
}


def fsl_warp(shift, flip):
    """An FSL absolute-mm warp that moves every voxel by `shift` array voxels."""
    src = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1) + np.asarray(shift, float)
    if flip:
        src[..., 0] = SHAPE[0] - 1 - src[..., 0]
    return (src * ZOOMS).astype("f4")


@pytest.mark.parametrize("sign, flip", [(-1, False), (1, True)])
def test_displacement_in_array_voxels(sign, flip):
    """FSL flips its first axis for neurological affines; the displacement must not."""
    affine = np.diag([sign * ZOOMS[0], ZOOMS[1], ZOOMS[2], 1.0])
    shift = (0.5, -0.25, 1.0)
    out = w2v.voxel_displacement(fsl_warp(shift, flip), affine, ZOOMS)
    np.testing.assert_allclose(out, np.broadcast_to(shift, out.shape), atol=1e-5)


def test_main_writes_both_files_and_refuses_another_grid(tmp_path):
    affine = np.diag([-ZOOMS[0], ZOOMS[1], ZOOMS[2], 1.0])
    nb.save(nb.Nifti1Image(fsl_warp((0, 0, 0.5), False), affine), tmp_path / "fullWarp_abs.nii.gz")
    nb.save(nb.Nifti1Image(np.ones(SHAPE, "f4"), affine), tmp_path / "jacobian.nii.gz")
    nb.save(nb.Nifti1Image(np.ones((*SHAPE, 3), "f4"), affine), tmp_path / "bold.nii.gz")
    w2v.main(str(tmp_path), str(tmp_path / "bold.nii.gz"), str(tmp_path / "out"))
    assert nb.load(tmp_path / "out_warp.nii.gz").shape == (*SHAPE, 3)
    assert nb.load(tmp_path / "out_jacobian.nii.gz").shape == SHAPE

    nb.save(nb.Nifti1Image(np.ones((7, 5, 4), "f4"), affine), tmp_path / "other.nii.gz")
    with pytest.raises(SystemExit, match="not on the grid"):
        w2v.main(str(tmp_path), str(tmp_path / "other.nii.gz"), str(tmp_path / "bad"))


def run(script, *args):
    return subprocess.run(["bash", str(GNC / script), *map(str, args)], capture_output=True, text=True)


def test_unwarp_refuses_bad_arguments(tmp_path):
    img, grad = tmp_path / "in.nii.gz", tmp_path / "c.grad"
    img.touch(), grad.touch()
    common = ("--in", img, "--grad", grad, "--workdir", tmp_path / "w")
    assert "need --in" in run("unwarp_series.sh", "--in", img).stderr
    assert "overwrite --in" in run("unwarp_series.sh", *common, "--out", img).stderr
    (tmp_path / "out.nii.gz").touch()
    assert "output exists" in run("unwarp_series.sh", *common, "--out", tmp_path / "out.nii.gz").stderr


def test_patch_fmriprep_refuses_missing_container_and_existing_output(tmp_path):
    assert "no container" in run("patch_fmriprep.sh", tmp_path / "none.sif", tmp_path / "o").stderr
    (tmp_path / "x.sif").touch()
    assert "output exists" in run("patch_fmriprep.sh", tmp_path / "x.sif", tmp_path).stderr


def test_patch_touches_only_the_resampling_path():
    text = (GNC / "fmriprep_gnc.patch").read_text()
    assert set(re.findall(r"^\+\+\+ b/(\S+)", text, re.M)) == PATCHED
    assert "FMRIPREP_GNC_MAP has no entry for" in text
