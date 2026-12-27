# Guides to the code

How to run the code in this repository that converts, checks and processes the
dataset. These pages are read here on GitHub. The
[documentation site](https://hulacon.github.io/mmmdata/) covers the dataset and
the two tools for working with it, `mmmget` and `mmmview`.

| Guide | Covers |
|---|---|
| [conversion.md](conversion.md) | Scanner, behavioral and physio data to BIDS |
| [t1w-denoising.md](t1w-denoising.md) | Denoising T1w images with YADO: what is the tool's default and what is not |
| [stimulus-features.md](stimulus-features.md) | Running the stimulus feature extraction |
| [human-labels.md](human-labels.md) | Writing a labeling task and ingesting raters' answers |
| [model-ratings.md](model-ratings.md) | Film features made here: shots and editing pace, and ratings by a Claude model |
| [qc-guidance.md](qc-guidance.md) | What each image-quality metric measures, how runs get flagged, how to review one |
| [qc-library.md](qc-library.md) | Querying quality metrics and motion from Python |
| [MRIQC_README](../../scripts/MRIQC_README.md), [FMRIPREP_README](../../scripts/FMRIPREP_README.md) | Running MRIQC and fMRIPrep |
| [SLURM_README](../../scripts/SLURM_README.md), [QUICKSTART_SLURM](../../scripts/QUICKSTART_SLURM.md) | Submitting jobs |
| [README_DOCS](../../scripts/README_DOCS.md) | How the documentation site is built, and what goes on it |

Packages without a guide are documented by their docstrings
(`python -m pydoc <package>.<module>` from `src/python/`).
