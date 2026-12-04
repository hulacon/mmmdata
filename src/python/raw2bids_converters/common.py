#!/usr/bin/env python3
"""Shared utilities for raw-to-BIDS behavioral data converters."""

import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd

# === Paths ===
# Loaded from config/base.toml (with config/local.toml overlay). Fallback
# constants below preserve behavior if the config system is unreachable.
_FALLBACK_BIDS_ROOT = "/gpfs/projects/hulacon/shared/mmmdata"
_FALLBACK_SOURCE_DIR = "/gpfs/projects/hulacon/shared/mmmsourcedata"


def _load_paths():
    try:
        code_root = Path(__file__).resolve().parents[3]
        py_root = str(code_root / "src" / "python")
        if py_root not in sys.path:
            sys.path.insert(0, py_root)
        from core.config import _find_config_dir, load_config
        config_dir = _find_config_dir()
    except (ImportError, FileNotFoundError):
        # Config system unreachable (module or config dir not found). Only
        # discovery falls back: a found config that is broken (no base.toml,
        # bad TOML, missing key) must raise, not silently resolve to GPFS.
        return _FALLBACK_BIDS_ROOT, _FALLBACK_SOURCE_DIR
    cfg = load_config(config_dir)
    return cfg["paths"]["bids_project_dir"], cfg["paths"]["source_dir"]


BIDS_ROOT, SOURCE_DIR = _load_paths()
METAINFO_DIR = f"{SOURCE_DIR}/metainformation"

# === Session offsets ===
FR_SESSION_OFFSET = 18   # free recall session N -> BIDS ses-(N+18)
CR_SESSION_OFFSET = 3    # cued recall session N -> BIDS ses-(N+3)
FINAL_SESSION = 30

# === BIDS missing value ===
NA = "n/a"

# === Subject directory name mappings ===
# Source dirs use both underscore (sub_03) and hyphen (sub-03)
SUBJECT_NUMS = [3, 4, 5]


def bids_sub(num):
    """Return BIDS subject label, e.g. 'sub-03'."""
    return f"sub-{num:02d}"


def bids_ses(num):
    """Return BIDS session label, e.g. 'ses-04'."""
    return f"ses-{num:02d}"


# Sessions with two NATretrieval BOLD runs whose single PsychoPy CSV belongs
# to run-02 (run-01 crashed). Keyed on real BIDS labels because nothing in the
# CSV says which run it is; without a run entity the events file would apply
# to both runs by BIDS inheritance.
NAT_EVENTS_RUN = {("sub-04", "ses-20"): "02", ("sub-04", "ses-24"): "02"}


def bids_ses_fr(sess_num):
    """Map free recall session number to BIDS session label."""
    return bids_ses(sess_num + FR_SESSION_OFFSET)


def bids_ses_cr(sess_num):
    """Map cued recall session number to BIDS session label."""
    return bids_ses(sess_num + CR_SESSION_OFFSET)


# === Movie identity (stimulus registry, constellation contracts §4.2) ===
# NAT events carry the registry's canonical movie_name and its stimulus_id, so
# no consumer has to reconcile spellings. The PsychoPy CSVs do not agree on
# one spelling, which is why the registry declares the variants it accepts.
def movie_registry_path():
    return Path(BIDS_ROOT) / "stimuli" / "stimulus_registry" / "movies.tsv"


def load_movie_index(path=None):
    """Casefolded movie_name and every declared variant -> (stimulus_id, movie_name)."""
    path = Path(path) if path else movie_registry_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Stimulus registry not found: {path}. NAT events need it for "
            "canonical movie names and stimulus_id; build it with "
            "scripts/build_stimulus_registry.py.")
    index = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            variants = [v for v in row["movie_name_variants"].split("|") if v]
            for name in (row["movie_name"], *variants):
                index[name.strip().casefold()] = (row["stimulus_id"], row["movie_name"])
    return index


_MOVIE_INDEX = None


def load_movie_file_seconds(path=None):
    """stimulus_id -> the video file's length in seconds (registry ``file_s``).

    A NATencoding movie event lasts as long as the film was on screen: the
    routine's length, cut short where the file ends first. The PsychoPy CSV
    records only the routine, so the file's length comes from the registry.
    """
    path = Path(path) if path else movie_registry_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Stimulus registry not found: {path}. Build it with "
            "scripts/build_stimulus_registry.py.")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if rows and "file_s" not in rows[0]:
        raise KeyError(
            f"{path} has no file_s column, so a movie event's shown duration "
            "cannot be capped at its file's length. Fix: rebuild the registry "
            "with scripts/build_stimulus_registry.py.")
    return {row["stimulus_id"]: float(row["file_s"]) for row in rows}


_MOVIE_FILE_S = None


def movie_file_seconds(stimulus_id, table=None):
    """The length of *stimulus_id*'s video file, from the registry."""
    global _MOVIE_FILE_S
    if table is None:
        if _MOVIE_FILE_S is None:
            _MOVIE_FILE_S = load_movie_file_seconds()
        table = _MOVIE_FILE_S
    if stimulus_id not in table:
        raise KeyError(f"film {stimulus_id!r} has no file_s in {movie_registry_path()}")
    return table[stimulus_id]


def resolve_movie(name, index=None):
    """A title as the PsychoPy CSV spells it -> (stimulus_id, canonical movie_name).

    Raises on a title the registry does not list as a name or declared variant.
    """
    global _MOVIE_INDEX
    if index is None:
        if _MOVIE_INDEX is None:
            _MOVIE_INDEX = load_movie_index()
        index = _MOVIE_INDEX
    hit = index.get(str(name).strip().casefold())
    if hit is None:
        raise ValueError(
            f"Movie title {name!r} is neither a movie_name nor a declared variant "
            f"in {movie_registry_path()}. If it is a new spelling of a known film, "
            "add it to TITLE_VARIANTS in scripts/build_stimulus_registry.py and "
            "rebuild the registry; do not edit the events.")
    return hit


def na_value(val):
    """Replace NaN/None/empty with BIDS 'n/a'."""
    if pd.isna(val) or val == "" or val is None:
        return NA
    return val


def write_events_tsv(df, output_path, dry_run=False):
    """Write a BIDS events TSV file.

    - Tab-separated, no index column
    - NaN/missing replaced with 'n/a', and so are empty strings: BIDS allows no
      empty cell, and the PsychoPy converters fill non-applicable columns
      with "", which fillna does not see
    - Creates parent directories if needed
    """
    if dry_run:
        print(f"  [dry-run] Would write {len(df)} rows -> {output_path}")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = df.replace("", NA).fillna(NA)
    df.to_csv(output_path, sep="\t", index=False)
    print(f"  Wrote {len(df)} rows -> {output_path}")


def write_beh_tsv(df, output_path, dry_run=False):
    """Write a BIDS behavioral TSV file (same format as events)."""
    write_events_tsv(df, output_path, dry_run=dry_run)


def write_json_sidecar(descriptions, output_path, dry_run=False):
    """Write a BIDS JSON sidecar file with column descriptions.

    Parameters
    ----------
    descriptions : dict
        Maps column names to description dicts, e.g.:
        {"onset": {"Description": "Event onset time", "Units": "s"}}
    output_path : str
        Path for JSON file.
    """
    if dry_run:
        print(f"  [dry-run] Would write JSON -> {output_path}")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(descriptions, f, indent=4)
        f.write("\n")
    print(f"  Wrote JSON -> {output_path}")


def bids_output_path(sub_num, ses_num, modality, filename):
    """Build a full BIDS output path.

    Parameters
    ----------
    sub_num : int
        Subject number (e.g. 3)
    ses_num : int
        BIDS session number (already mapped, e.g. 19 for free recall session 1)
    modality : str
        'func' or 'beh'
    filename : str
        BIDS filename (e.g. 'sub-03_ses-19_task-encoding_run-01_events.tsv')
    """
    sub = bids_sub(sub_num)
    ses = bids_ses(ses_num)
    return os.path.join(BIDS_ROOT, sub, ses, modality, filename)


def int_or_na(val):
    """Convert to int if numeric, else return 'n/a'."""
    if pd.isna(val) or val == "" or val is None:
        return NA
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return NA


def float_or_na(val):
    """Convert to float if numeric, else return 'n/a'."""
    if pd.isna(val) or val == "" or val is None:
        return NA
    try:
        return float(val)
    except (ValueError, TypeError):
        return NA


def require_times(row, columns, source, trial_num):
    """Return ``{column: float}`` for timing columns a trial cannot lack.

    ``float(nan)`` is a valid float, so a missing PsychoPy timestamp used to
    pass straight into an events file as a NaN onset. Raise instead, naming
    the file, the trial and the column, before any event of the trial is built.
    """
    missing = [c for c in columns
               if c not in row or pd.isna(row[c]) or str(row[c]).strip() in ("", "None")]
    if missing:
        raise ValueError(
            f"{os.path.basename(source)}: trial {trial_num} has no "
            f"{', '.join(missing)}, so its events cannot be placed and no events "
            f"file was written. Check that this is the run's complete PsychoPy "
            f".csv (the script also writes an incremental .tsv log that can end "
            f"before the last trial), or exclude the run from the inventory."
        )
    return {c: float(row[c]) for c in columns}

