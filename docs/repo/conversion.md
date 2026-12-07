# Converting data to BIDS

How to run the conversion code. What the conversion did to the data (task names,
fieldmap matching, eye-tracking and physio inclusion rules) is described on the
site, under
[BIDSification Pipelines](https://hulacon.github.io/mmmdata/doc/shared/bidsification).

Paths come from `config/base.toml`, overlaid by `config/local.toml`. Raw data is
in `[paths] source_dir`, outside the BIDS tree. Run everything from the
repository root.

## 1. Scanner data

[duckbrain](https://github.com/hulacon/duckbrain) runs dcm2bids. The config it
reads for each session is generated here, by `src/python/dcm2bids_config/`:

```bash
# preview
python -m src.python.dcm2bids_config.cli --subject sub-## --session ses-## --dry-run

# write it to config/dcm2bids_duckbrain/ (duckbrain: [paths] dcm2bids_config_dir)
python -m src.python.dcm2bids_config.cli --subject sub-## --session ses-## --layout duckbrain
```

| Module | Does |
|---|---|
| `session_defs.py` | Tasks and fieldmaps each session type should have, and the session schedule |
| `dicom_inspect.py` | Finds fieldmap and BOLD series in the DICOM directories |
| `overrides.py` | Applies a subject's exceptions |
| `config_builder.py` | Writes the dcm2bids JSON |

A session that departs from the schedule gets an entry in
`config/dcm2bids_overrides/sub-##/overrides.toml`: a different task list,
explicit fieldmap series numbers, or the series a run should come from. The
format, with an example, is in the docstring of `overrides.py`.

## 2. Everything else

After duckbrain has converted a session:

```bash
sbatch scripts/after_conversion.sbatch sub-## ses-## [ses-## ...]
```

In order, this defaces new anatomical images, triages physio recordings, rebuilds
the file inventory, converts events, behavioral and physio files for the named
sessions, checks that every stimulus named in an events file is in the registry,
writes `scans.tsv`, and reports any BOLD run without events or physio. Its header
documents each step.

The converters are in `src/python/raw2bids_converters/`. `run_all.py` reads
`file_inventory.csv`, which maps each source file to its BIDS destination, and
calls the converter for each row.

**Converters overwrite their outputs.** Always name the sessions, and preview
first:

```bash
cd src/python/raw2bids_converters
python run_all.py --subjects sub-## --sessions ses-## --dry-run
```

`file_inventory.csv`, `edf_triage.csv` and `physio_triage.csv` are generated, not
tracked. `generate_inventory.py`, `scripts/edf_triage.py` and
`generate_physio_triage.py` write them.

`spoken_recall.py` (recall transcripts) is run on its own, not by `run_all.py`.

## 3. Participant and session tables

| Script | Writes |
|---|---|
| `scripts/generate_sessions_tsv.py` | `sub-##_sessions.tsv`. Read its docstring before using `--bids`: new session notes have to be screened first |
| `scripts/generate_phenotype.py` | `participants.tsv` and `phenotype/` |
