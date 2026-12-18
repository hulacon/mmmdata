# scripts/gnc — checking a gradient coefficient file against the scanner

These scripts *measure* a scanner's gradient-nonlinearity field. They do not
correct data.

**The correction itself lives in duckbrain:** `scripts/gnc/unwarp_series.sh` (HCP's
gradunwarp + FSL recipe), the fMRIPrep patch under `patches/fmriprep/`, and the
method page `docs/gradient-correction.md`, which records every input, every step
and every difference from the HCP pipelines. Earlier copies of the unwarp script
and the patch lived here; they moved so that one copy is maintained.

| Script | What it does |
|---|---|
| `twin_field.py` | Pairs each uncorrected (`ND`) anatomical series with the scanner-corrected one from the same acquisition, and registers ND → corrected (ANTs BSplineSyN, no affine stage), which recovers the scanner's own field over the head |
| `sh_fit.py` | Fits a solid-harmonic field to those measurements, scores it on held-out points, and samples the points used to compare a coefficient file with the scanner |
| `registration_check.py` | Checks the registration chain itself: recovery of a known harmonic field, and the same pair at other B-spline mesh spacings |

**Caution when reading a gain off a twin field:** the recovered field's amplitude
depends on the registration's regularisation, chiefly the B-spline mesh spacing.
Check the chain on a known field, and at more than one mesh, before reading a
scale difference between a coefficient file and the scanner as real.
