# Denoising T1w images with YADO

`scripts/yado_t1w.sbatch` makes a denoised copy of each of a subject's T1w images
with [YADO](https://github.com/Deep-MI/YADO)
([paper](https://srassmann.github.io/assets/files/2026_ECCV_YADO.pdf)). The copies are
for building FreeSurfer surfaces. They go to `derivatives/yado/`, and the raw images are
not changed.

```bash
sbatch --export=ALL,SUBJECT=sub-## scripts/yado_t1w.sbatch
```

## What happens to each T1w

1. SynthStrip (`mri_synthstrip -t 2`, FreeSurfer 8.2.0) makes a brain mask, which is
   widened by 2 voxels.
2. YADO crops the image to that mask plus 10 voxels, and denoises the crop.
3. `scripts/yado_paste.py` puts the crop back into the full image.

The result has the same grid as the raw image and 256 grey levels (uint8). Inside the crop
it is YADO's prediction. Outside, it is the raw image on YADO's intensity scale, **not
denoised**. Use it for the brain, not for measures of the skull, face or background.

## What is YADO's default, and what is not

| | Here | YADO |
|---|---|---|
| Code, weights, container | The authors' release, unmodified | |
| Model | `oasis_t1w_1p0_u-ReN2N`: T1w, 1.0 mm, trained with ReN2N | Recommended for this contrast and voxel size |
| Guidance by a T2w | **None** (`u`, unguided) | Recommended where there is a matching T2w |
| Crop | Its own `--mask` option, with the mask from step 1 | Optional. Without it, a fixed box at the image's center |
| Space | Each scan's own, before any resampling | Suggests the final space, to avoid interpolating after denoising |
| Several scans of one person | Each denoised by itself; FreeSurfer then averages them | Not covered |
| Putting the crop back | **Ours** (step 3) | Outputs the crop only |

**Why no T2w guidance.** The dataset has a whole-brain T2w from one session only. A guided
model would treat that session's T1w differently from the others that it is averaged with.
The choice is for consistency. It does not rest on a comparison of the two models.

**Why the mask.** YADO only uses it to place the crop. Without one, the box is placed by
the image's center, whatever the head's position. The mask places it by the brain, and the
job stops if any of the mask falls outside.

**Why the crop is put back.** FreeSurfer centers its 1 mm grid on the image it is given. A
cropped image would move that grid relative to the raw scan's. Pasting keeps the whole head
on the scan's own grid.

## Which code and which GPU

The job stops before writing anything unless all of these match:

| | Version |
|---|---|
| YADO | commit `86f9d1a`, tag `publication-version` |
| Weights | [10.5281/zenodo.21065203](https://doi.org/10.5281/zenodo.21065203), by SHA-256 |
| Container | `dagobah.sif`, [10.5281/zenodo.19088324](https://doi.org/10.5281/zenodo.19088324), by SHA-256 |
| The two scripts here | as committed |

The job asks for one GPU type, a 40 GB slice of an A100, because another type can move some
voxels by one grey level. Each image's `.json` file records all of the versions, the GPU,
the mask settings and the SLURM job.
