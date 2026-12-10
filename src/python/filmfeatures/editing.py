"""Shots and editing pace, calculated from a table of detected cuts.

    python -m filmfeatures.editing [--added-cuts <csv>] [--version X.Y.Z] [--dry-run]

Three tables per set. ``shots`` has one row per shot. ``frames`` has one row per
0.5 s, on the grid the extractors' film tables use: a row describes the window
``[time, time + 0.5)``, and the shot is the one on screen at ``time``. ``films``
has one row per film.

A missed cut joins two shots, so shot lengths read long and the cut rate reads
low. Misses are not spread evenly over films, so ``films`` also counts the
candidates the detector turned down: where there are many, look before comparing
that film's pace with another's. Dissolves and fades are not cuts here.

``--added-cuts`` takes a table (``stimulus_id``, ``time``) of candidates the
detector turned down that a later check found to be cuts, such as those a
``modelrate`` set answered ``cut``. Each must be one of the turned-down
candidates, at its time in the cuts table. They count as cuts, and ``films``
says how many were added.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import VALIDATION, sha256_file, write_set

NAME, VERSION = "film-editing", "0.1.0"
GRID_S = 0.5
#: Cut rate is counted over this many seconds, centred on the row's window.
RATE_WINDOW_S = 30.0

LABELS = {
    "shots": {"editing_shot_duration": "Length of the shot, seconds"},
    "frames": {
        "editing_cuts": "Cuts inside this 0.5 s window",
        "editing_shot_duration": "Length of the shot on screen at `time`, seconds",
        "editing_time_since_cut": "Seconds since the shot on screen at `time` began (since the film began, in shot 0)",
        "editing_cut_rate": f"Cuts per minute over {RATE_WINDOW_S:g} s centred on this window; at the ends of a film, "
                            "over the part of that window inside the film",
    },
    "films": {
        "editing_n_cuts": "Cuts in the film",
        "editing_cut_rate": "Cuts per minute over the whole film",
        "editing_median_shot_duration": "Median shot length, seconds",
        "editing_n_rejected": "Candidate cuts turned down and not added back: motion and flicker, but also any real "
                              "cut that was missed",
        "editing_n_added": "Candidates the detector turned down that were added back as cuts (`--added-cuts`)",
    },
}

#: What ``filmfeatures.release`` needs to publish this set under Contract B (its docstring says what each key
#: means). ``shot_idx`` gets the set's prefix there: every feature column carries one.
CONTRACT = {
    "stem": "editing",
    "rename": {"shot_idx": "editing_shot_idx"},
    "labels": {
        "default": {"interpretability": "nameable", "derivation": "formula-on-model",
                    "derived_from": "psytwill space-timescale cut classifier (cuts/cut_model.json)"},
        "columns": {
            "editing_shot_idx": {"derivation": "bookkeeping", "derived_from": None,
                                 "Description": "Index of the shot on screen at `time`, from 0"},
            "editing_n_rejected": {"derivation": "bookkeeping", "derived_from": None},
            "editing_n_added": {"derivation": "bookkeeping", "derived_from": None},
        },
    },
    "windows": {"editing_cuts": "grid", "editing_shot_idx": "event", "editing_shot_duration": "event",
                "editing_time_since_cut": "event", "editing_cut_rate": (RATE_WINDOW_S, "centred")},
    "nulls": {},
    "time": f"window start: a row describes [time, time + {GRID_S:g}) s",
    "generated_by": [{"Name": "mmmdata filmfeatures", "CodeURL": "https://github.com/hulacon/mmmdata",
                      "Description": "Film feature sets calculated or rated outside the *2psy suite "
                                     "(src/python/filmfeatures), released with filmfeatures.release"}],
}


def film_tables(cuts: np.ndarray, length: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(shots, frames)`` for one film *length* seconds long, cut at *cuts* seconds."""
    cuts = np.sort(np.asarray(cuts, float))
    if not length > 0:
        raise ValueError("a film needs a positive length")
    if len(cuts) and (cuts[0] <= 0 or cuts[-1] >= length or (np.diff(cuts) <= 0).any()):
        raise ValueError("cuts must be distinct times inside the film")
    onset, offset = np.r_[0.0, cuts], np.r_[cuts, length]
    shots = pd.DataFrame({"shot_idx": np.arange(len(onset)), "onset": onset, "offset": offset,
                          "editing_shot_duration": offset - onset})

    time = np.arange(int(np.floor(length / GRID_S)) + 1) * GRID_S
    time = time[time < length]
    at = np.searchsorted(onset, time, side="right") - 1
    mid = time + GRID_S / 2
    lo, hi = np.maximum(mid - RATE_WINDOW_S / 2, 0), np.minimum(mid + RATE_WINDOW_S / 2, length)
    frames = pd.DataFrame({
        "time": time, "shot_idx": at,
        "editing_cuts": _count(cuts, time, time + GRID_S),
        "editing_shot_duration": (offset - onset)[at],
        "editing_time_since_cut": time - onset[at],
        "editing_cut_rate": 60 * _count(cuts, lo, hi) / (hi - lo),
    })
    return shots, frames


def _count(cuts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Cuts in ``[lo, hi)``, per row."""
    return np.searchsorted(cuts, hi, side="left") - np.searchsorted(cuts, lo, side="left")


def build(cuts: pd.DataFrame, films: pd.DataFrame, corpus: str,
          added: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """All three tables for every film in the registry table *films*.

    *added* (``stimulus_id``, ``time``) turns some rejected candidates into cuts.
    """
    here = cuts[cuts.corpus == corpus]
    # A film with no candidate at all was never searched, which is not "no cuts".
    missing = sorted(set(films.stimulus_id) - set(here.id))
    if missing:
        raise ValueError(f"no rows in the cuts table for: {', '.join(missing)}")
    is_added = _match_added(here, added)
    rejected = here[~here.classifier_accept & ~is_added].groupby("id").size()
    n_added = here[is_added].groupby("id").size()
    here = here[here.classifier_accept | is_added]
    out: dict[str, list[pd.DataFrame]] = {"shots": [], "frames": []}
    for film in films.itertuples():
        for key, df in zip(out, film_tables(here.time[here.id == film.stimulus_id].to_numpy(), film.file_s)):
            df.insert(0, "stimulus_id", film.stimulus_id)
            out[key].append(df)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    shots = tables["shots"].groupby("stimulus_id").editing_shot_duration
    n_cuts = films.stimulus_id.map(shots.size() - 1)
    tables["films"] = pd.DataFrame({
        "stimulus_id": films.stimulus_id, "editing_n_cuts": n_cuts, "editing_cut_rate": 60 * n_cuts / films.file_s,
        "editing_median_shot_duration": films.stimulus_id.map(shots.median()),
        "editing_n_rejected": films.stimulus_id.map(rejected).fillna(0).astype(int),
        "editing_n_added": films.stimulus_id.map(n_added).fillna(0).astype(int),
    })
    return tables


def _match_added(here: pd.DataFrame, added: pd.DataFrame | None) -> np.ndarray:
    """Which rows of *here* the table *added* names; every row of *added* must name one rejected candidate."""
    hit = np.zeros(len(here), bool)
    if added is None or not len(added):
        return hit
    if added.duplicated(["stimulus_id", "time"]).any():
        raise ValueError("an added cut is listed twice")
    for row in added.itertuples():
        at = np.flatnonzero((here.id == row.stimulus_id).to_numpy() & np.isclose(here.time, row.time, rtol=0, atol=1e-6))
        if len(at) != 1 or here.classifier_accept.iloc[at[0]]:
            raise ValueError(f"added cut {row.stimulus_id} at {row.time} s is not one rejected candidate in the cuts table")
        hit[at[0]] = True
    return hit


def main(argv: list[str] | None = None) -> int:
    from core.config import load_config

    ap = argparse.ArgumentParser(prog="python -m filmfeatures.editing", description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default="mmmdata", help="the cuts table's name for the registry's films")
    ap.add_argument("--added-cuts", help="CSV (stimulus_id, time) of rejected candidates to count as cuts")
    ap.add_argument("--version", default=VERSION, help=f"version to write (default {VERSION}, which exists once built)")
    ap.add_argument("--validation", choices=VALIDATION, default="none", help="how far the cuts were checked")
    ap.add_argument("--validation-note", default="", help="what was checked, against what, with what result")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = ap.parse_args(argv)
    paths = load_config()["paths"]
    source = Path(paths["film_cuts_table"])
    registry = Path(paths["bids_project_dir"]) / "stimuli" / "stimulus_registry" / "movies.tsv"
    added = pd.read_csv(args.added_cuts) if args.added_cuts else None
    tables = build(pd.read_parquet(source), pd.read_csv(registry, sep="\t"), args.corpus, added)
    for name, df in tables.items():
        print(f"{name}: {len(df)} rows, {df.stimulus_id.nunique()} films")
    if args.dry_run:
        return 0
    inputs = [source, registry] + ([Path(args.added_cuts).resolve()] if args.added_cuts else [])
    print(write_set(paths["film_features_dir"], NAME, args.version, tables, {
        "kind": "calculated", "labels": LABELS,
        "parameters": {"grid_s": GRID_S, "rate_window_s": RATE_WINDOW_S,
                       "cuts": "classifier_accept" + (" + added_cuts" if args.added_cuts else "")},
        "inputs": {str(p): sha256_file(p) for p in inputs},
    }, args.validation, args.validation_note))
    return 0


if __name__ == "__main__":
    os.umask(0o002)  # the film features directory is shared by the lab group
    sys.exit(main())
