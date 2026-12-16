# Querying quality metrics from Python

`neuroimaging.qc` reads MRIQC and fMRIPrep outputs.

| Function | Purpose |
|---|---|
| `get_iqm_table()` | Per-run MRIQC metrics as a table |
| `aggregate_iqms()` | Summary statistics by subject, session or task |
| `detect_outliers()` | Runs outside the IQR fences, across the dataset or within subject |
| `summarize_motion()` | fMRIPrep motion summaries across BOLD runs |
| `run_details()` | One run's metrics and motion profile |
| `processing_status()` | Which runs MRIQC and fMRIPrep have processed |

```python
from neuroimaging.constants import DEFAULT_MRIQC
from neuroimaging.qc import detect_outliers, summarize_motion

outliers = detect_outliers(f"<bids_root>/derivatives/{DEFAULT_MRIQC}", modality="bold", scope="global")
motion = summarize_motion("<bids_root>/derivatives/fmriprep", subject="##", fd_threshold=0.5)
```

MRIQC up to 24.x writes one `<stem>.json` per image; 26.x writes
`<stem>+iqms.parquet` with a `<stem>+iqms.json` sidecar. Both are read, one tree
at a time: the two versions' values are not comparable, so a tree holding both
raises `MriqcFormatError`. So does a tree with MRIQC output and no metrics file
in either format. For diffusion, `key_iqms()` and `invalid_iqms()` give the
shell keys and the unusable metrics for the version each file records.

`DEFAULT_MRIQC` in `neuroimaging.constants` names the tree that the MCP tools
and dashboard scripts read.

What each metric means and how to review a flagged run:
[qc-guidance.md](qc-guidance.md). Decision records are read and written by
`load_decisions` and `save_decision` in `neuroimaging.qc_dashboard`.
