"""A catalog for a copy of the dataset, built on first use and kept current.

The lab's catalog is rebuilt every night inside the dataset. A copy has none, so
this indexes the copy with bids2table and keeps the result in the user's own
cache: nothing is written into the copy. ``core.catalog.for_root`` picks between
the two, so callers never choose.

The catalog holds the ``files``, ``datasets`` and ``sweep_meta`` tables, with the
column names the lab's has. It has no QC, expectation or session tables; those
describe the lab's working copy.

When it is rebuilt: the catalog lists every folder it looked in and when that
folder last changed. Adding, removing or renaming a file changes its folder, so
comparing the list with the disk finds a stale catalog without indexing again.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE_ENV = "MMMDATA_CACHE_DIR"
#: Part of the file name. Raise it when the tables below change.
FORMAT = 1
#: A catalog found current is not checked again for this long.
RECHECK_S = 60.0

_SUBJECT = re.compile(r"sub-[a-zA-Z0-9]+")
#: bids2table's columns about the dataset, which here describe the stand-in.
_NOT_KEPT = ("dataset", "root", "dataset_name", "dataset_type", "bids_version")
_checked: dict[Path, float] = {}


def cache_dir() -> Path:
    """``$MMMDATA_CACHE_DIR``, or ``mmmdata`` in the user's cache folder."""
    if os.environ.get(CACHE_ENV):
        return Path(os.environ[CACHE_ENV])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mmmdata"


def cached_path(bids_root: Path | str) -> Path:
    """Where the catalog of the copy at *bids_root* is kept."""
    root = os.path.realpath(bids_root)
    key = hashlib.sha256(root.encode()).hexdigest()[:16]
    return cache_dir() / f"catalog-v{FORMAT}-{key}.duckdb"


def _subdirs(folder: Path) -> list[Path]:
    with os.scandir(folder) as entries:
        return sorted(Path(e.path) for e in entries
                      if not e.name.startswith(".") and e.is_dir())


def scan(root: Path) -> tuple[list[str], dict[str, int]]:
    """The datasets under *root*, and every folder looked in with its mtime.

    A dataset has a ``dataset_description.json`` or ``sub-*`` folders. Below a
    dataset, its own subfolders and everything under its ``derivatives`` are
    searched, which is where bids2table looks. Paths are relative to *root*.
    """
    datasets: list[str] = []
    stamps: dict[str, int] = {}

    def stamp(folder: Path) -> str:
        rel = folder.relative_to(root).as_posix()
        stamps[rel] = folder.stat().st_mtime_ns
        return rel

    todo = [(root, True)]               # (folder, look below it if it is no dataset)
    while todo:
        folder, deeper = todo.pop()
        rel = stamp(folder)
        children = _subdirs(folder)
        subjects = [c for c in children if _SUBJECT.fullmatch(c.name)]
        others = [c for c in children if c not in subjects]
        if subjects or (folder / "dataset_description.json").is_file():
            datasets.append(rel)
            todo += [(c, c.name == "derivatives") for c in others]
            for subject in subjects:
                for top, _, _ in os.walk(subject):
                    stamp(Path(top))
        elif deeper:
            todo += [(c, True) for c in others]
    return sorted(datasets), stamps


def is_current(db: Path, root: Path) -> bool:
    """Is every folder the catalog was built from as it was?"""
    from .catalog import run_select

    try:
        _, rows = run_select(db, "SELECT folder, mtime_ns FROM folders")
    except Exception:                   # damaged, or cut short: build it again
        return False

    def same(row):
        try:
            return (root / row["folder"]).stat().st_mtime_ns == row["mtime_ns"]
        except OSError:
            return False
    with ThreadPoolExecutor(16) as pool:
        return bool(rows) and all(pool.map(same, rows))


def _pipeline(dataset: Path) -> tuple[str | None, str | None, str | None]:
    """(name, pipeline, pipeline version) from dataset_description.json."""
    try:
        meta = json.loads((dataset / "dataset_description.json").read_text())
        by = (meta.get("GeneratedBy") or [{}])[0]
        return meta.get("Name"), by.get("Name"), by.get("Version")
    except (OSError, ValueError, AttributeError, LookupError, TypeError):
        return None, None, None


def _index(dataset: Path, rel: str, work: Path):
    """bids2table's rows for one dataset, keyed by its path in the copy.

    It is given a plain folder of links to the dataset's ``sub-*`` folders, not
    the dataset. Given the dataset, it would leave out what a ``.bidsignore``
    lists (2.4 on; fMRIPrep's lists its confounds and surfaces), skip a folder
    with a dot in its name (``mmmdata-1.0``), fail on one with brackets, and
    repeat what it saw there earlier in the session.
    """
    import bids2table
    import pyarrow as pa

    stand_in = Path(tempfile.mkdtemp(dir=work, prefix="dataset"))
    for subject in _subdirs(dataset):
        if _SUBJECT.fullmatch(subject.name):
            (stand_in / subject.name).symlink_to(subject, target_is_directory=True)
    table = bids2table.index_dataset(stand_in)
    keep = [c for c in table.column_names if c not in _NOT_KEPT]
    table = table.select(keep)
    return table.append_column(
        "dataset_relpath", pa.array([rel] * table.num_rows, pa.string()))


def build(bids_root: Path | str, db: Path | None = None) -> Path:
    """Index the copy at *bids_root* and save its catalog in the cache.

    Replaces an earlier one only once the new one is complete, so a second
    process reading it, or building it too, is safe.
    """
    root = Path(os.path.realpath(bids_root))
    if not (root / "dataset_description.json").is_file():
        raise FileNotFoundError(
            f"No dataset at {bids_root}: it has no dataset_description.json. Give "
            "the top folder of your copy (the one holding sub-*/ and derivatives/), "
            "as bids_root= or in MMMDATA_BIDS_ROOT.")
    try:
        import bids2table
    except ImportError as err:
        raise ImportError(
            "Finding files in a copy of the dataset needs bids2table, which is not "
            "installed here: pip install bids2table") from err
    import logging

    import duckdb
    import pyarrow as pa

    db = cached_path(root) if db is None else Path(db)
    try:
        db.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=db.parent, prefix="building-")
    except OSError as err:
        raise OSError(
            f"Cannot write to the cache folder {db.parent} ({err.strerror}). Set "
            f"{CACHE_ENV} to a folder you can write to.") from err

    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"mmmget: indexing {root} (first use, or its files changed) ...",
          file=sys.stderr, flush=True)
    t0 = time.monotonic()
    log = logging.getLogger("bids2table")
    level = log.level
    with tmp as work:
        # folders are stamped before they are read: a change made meanwhile
        # makes this catalog stale, never silently incomplete
        datasets, stamps = scan(root)
        log.setLevel(logging.ERROR)     # it warns on datasets with no sub-*
        try:
            files = pa.concat_tables(
                [_index(root / d, d, Path(work)) for d in datasets])
        finally:
            log.setLevel(level)
        report = {"root": str(root), "started_at": started,
                  "built_by": "mmmdata core.copy_catalog",
                  "bids2table_version": getattr(bids2table, "__version__", None),
                  "total_rows": files.num_rows}
        new = Path(work) / "catalog.duckdb"
        about = [_pipeline(root / d) for d in datasets]
        text = pa.string()
        tables = {
            "files": files,
            "datasets": pa.table({
                "relpath": pa.array(datasets, text),
                "name": pa.array([a[0] for a in about], text),
                "pipeline": pa.array([a[1] for a in about], text),
                "pipeline_version": pa.array([a[2] for a in about], text)}),
            "folders": pa.table({
                "folder": pa.array(list(stamps), text),
                "mtime_ns": pa.array(list(stamps.values()), pa.int64())}),
        }
        with duckdb.connect(str(new)) as con:
            for name, table in tables.items():
                con.register("found", table)
                con.execute(f"CREATE TABLE {name} AS SELECT * FROM found")
                con.unregister("found")
            con.execute("CREATE TABLE sweep_meta AS SELECT 'report' AS key, ? AS value",
                        [json.dumps(report)])
        os.replace(new, db)
    print(f"mmmget: {files.num_rows:,} files in {time.monotonic() - t0:.0f} s",
          file=sys.stderr, flush=True)
    return db


def current(bids_root: Path | str) -> Path:
    """The cached catalog of the copy at *bids_root*, built or rebuilt if needed."""
    db = cached_path(bids_root)
    if db.exists():
        if time.monotonic() - _checked.get(db, float("-inf")) < RECHECK_S:
            return db
        if is_current(db, Path(os.path.realpath(bids_root))):
            _checked[db] = time.monotonic()
            return db
    build(bids_root, db)
    _checked[db] = time.monotonic()
    return db
