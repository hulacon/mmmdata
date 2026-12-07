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
from neuroimaging.qc import detect_outliers, summarize_motion

outliers = detect_outliers("<bids_root>/derivatives/mriqc", modality="bold", scope="global")
motion = summarize_motion("<bids_root>/derivatives/fmriprep", subject="##", fd_threshold=0.5)
```

What each metric means and how to review a flagged run:
[qc-guidance.md](qc-guidance.md). Decision records are read and written by
`load_decisions` and `save_decision` in `neuroimaging.qc_dashboard`.
