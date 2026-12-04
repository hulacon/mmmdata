"""files(): any BIDS-named input, by its entities, from the catalog.

The catalog is the dataset's BIDS index (Contract A): the nightly bids2table
sweep parses every BIDS name, in the raw dataset and in every derivative
dataset, into one row of entities. ``files()`` asks it what pybids'
``layout.get()`` would ask a layout, without re-indexing the tree:

    mmmget.files(dataset="fmriprep", subject="##", task="<label>", suffix="bold")
    mmmget.files(run, dataset="functional_space/cleaned_timeseries",
                 space="fsaverage6", desc="reference", suffix="bold")
    mmmget.file(run, dataset="raw", suffix="bold", ext=".nii.gz")   # exactly one

Every other getter finds its files through this query, so a BIDS name is the
only thing any of them relies on. Inputs that are not BIDS-named are not here:
the *2psy feature store (one parquet per group), the stimulus registry and the
template atlases stay config-keyed.

Datasets
    ``"raw"`` (or ``"."``) is the raw dataset. A derivative is its path under
    the BIDS root as the catalog lists it (``"derivatives/fmriprep"``), or that
    path without ``derivatives/`` (``"fmriprep"``). ``None`` searches all.

Entities
    Keyword arguments, named as in BIDS file names (``sub``, ``ses``, ``task``,
    ``run``, ``space``, ``res``, ``desc``, ``hemi``, ...), plus ``suffix``,
    ``ext`` and ``datatype``. pybids' long names are accepted too
    (``subject``, ``session``, ``extension``, ``description``, ...). An entity
    the catalog has no column for (``arm``) is matched in its
    ``extra_entities``. A value is a label (``sub="##"`` or ``"sub-##"``), a
    list of labels (any of them), or :data:`ABSENT` (the name has no such
    entity). ``space="<name>_res-<n>"`` sets both ``space`` and ``res``.

A run handle (``mmmget.runs()``, or anything with ``subject``, ``session``,
``task`` and ``run``) as the first argument supplies those four entities; a
list of handles queries each. A label the searched datasets never use is an
error naming the ones they do; a combination of real labels that matches
nothing is an empty answer.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from core import catalog

from . import _config
from .provenance import record


class _Absent:
    """The query value for "the file name has no such entity"."""

    _instance: Optional["_Absent"] = None

    def __new__(cls) -> "_Absent":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "mmmget.ABSENT"


#: Match files whose name lacks the entity (pybids' ``Query.NONE``).
ABSENT = _Absent()

#: pybids' long entity names -> the catalog's columns.
ALIASES: dict[str, str] = {
    "subject": "sub", "session": "ses", "acquisition": "acq",
    "reconstruction": "rec", "direction": "dir", "description": "desc",
    "hemisphere": "hemi", "resolution": "res", "density": "den",
    "extension": "ext", "ceagent": "ce", "tracer": "trc",
}
#: Catalog columns that are not entities.
NOT_ENTITIES = ("dataset", "root", "path", "dataset_relpath", "extra_entities")
#: How the raw dataset's root may be spelled in ``dataset_relpath``.
RAW_RELPATHS = (None, "", ".")
RAW_NAMES = ("raw", ".", "")
#: How many known labels an error lists before eliding the rest.
SHOW = 40


# ---------------------------------------------------------------------------
# the catalog's shape
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _columns(db: str, mtime_ns: int) -> dict[str, str]:
    """The files table's columns and their types (the test catalogs carry
    fewer columns than the real sweep, so nothing assumes a fixed set)."""
    _, rows = catalog.run_select(db, "DESCRIBE files")
    return {r["column_name"]: r["column_type"] for r in rows}


def columns(db: Path) -> dict[str, str]:
    return _columns(str(db), Path(db).stat().st_mtime_ns)


def _datasets(db: Path) -> list[str]:
    """Every dataset the catalog swept, ``"."`` for the raw one."""
    _, rows = catalog.run_select(db, "SELECT DISTINCT relpath FROM datasets")
    _, used = catalog.run_select(db, "SELECT DISTINCT dataset_relpath AS relpath FROM files")
    names = {("." if r["relpath"] in RAW_RELPATHS else r["relpath"]) for r in rows + used}
    return sorted(names)


def resolve_datasets(db: Path, dataset: str | Sequence[str] | None) -> Optional[list[str]]:
    """Catalog ``dataset_relpath`` values for *dataset*; None = every one."""
    if dataset is None:
        return None
    wanted = [dataset] if isinstance(dataset, str) else list(dataset)
    known = _datasets(db)
    out = []
    for name in wanted:
        if name in RAW_NAMES:
            out.append(".")
            continue
        name = name.strip("/")
        for cand in (name, f"derivatives/{name}"):
            if cand in known:
                out.append(cand)
                break
        else:
            derivs = [k for k in known if k != "."]
            raise LookupError(
                f"dataset {name!r} is not in the catalog ({db}). Datasets: 'raw', "
                + ", ".join(repr(k.removeprefix("derivatives/")) for k in derivs))
    return out


# ---------------------------------------------------------------------------
# the query
# ---------------------------------------------------------------------------

def _label(col: str, value: Any, coltype: str) -> Any:
    if col == "sub":
        return catalog.bare_label(str(value), "sub-")
    if col == "ses":
        return catalog.bare_label(str(value), "ses-")
    if coltype.upper() in ("INTEGER", "BIGINT", "SMALLINT", "TINYINT"):
        return int(str(value).split("-", 1)[-1]) if isinstance(value, str) else int(value)
    if col == "ext" and not str(value).startswith("."):
        return "." + str(value)
    return value


def _normalise(db: Path, entities: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(column filters, extra-entity filters), names resolved and labels
    normalised; None values (no filter) are dropped."""
    cols = columns(db)
    plain: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for name, value in entities.items():
        if value is None:
            continue
        col = ALIASES.get(name, name)
        if col in NOT_ENTITIES:
            raise ValueError(f"{name!r} is not an entity; files() filters on entities only")
        dest = plain if col in cols else extra
        if col in dest:
            raise ValueError(f"entity {col!r} given twice ({name!r} and another spelling)")
        if col == "space" and isinstance(value, str) and "_res-" in value:
            if any(entities.get(k) is not None for k in ("res", "resolution")):
                raise ValueError(f"space={value!r} already names the resolution; drop res=")
            value, _, res = value.partition("_res-")
            plain["res"] = res
        typ = cols.get(col, "VARCHAR")
        if value is ABSENT:
            dest[col] = ABSENT
        elif isinstance(value, (list, tuple, set, frozenset)):
            dest[col] = [_label(col, v, typ) for v in value]
        else:
            dest[col] = _label(col, value, typ)
    if extra and "extra_entities" not in cols:
        raise LookupError(f"no catalog column for {sorted(extra)} and this catalog ({db}) "
                          "has no extra_entities; known entities: "
                          + ", ".join(c for c in cols if c not in NOT_ENTITIES))
    return plain, extra


def _where(datasets: Optional[list[str]], plain: dict, extra: dict) -> tuple[list[str], list]:
    where: list[str] = []
    params: list[Any] = []
    if datasets is not None:
        parts = []
        named = [d for d in datasets if d != "."]
        if named:
            parts.append(f"dataset_relpath IN ({', '.join('?' * len(named))})")
            params += named
        if "." in datasets:
            parts.append("dataset_relpath IN ('.', '') OR dataset_relpath IS NULL")
        where.append("(" + " OR ".join(parts) + ")")
    for col, value in plain.items():
        ref = f'"{col}"'
        if value is ABSENT:
            where.append(f"{ref} IS NULL")
        elif isinstance(value, list):
            where.append(f"{ref} IN ({', '.join('?' * len(value))})")
            params += value
        else:
            where.append(f"{ref} = ?")
            params.append(value)
    for key, value in extra.items():
        ref = "extra_entities[?]"
        if value is ABSENT:
            where.append(f"{ref} IS NULL")
            params.append(key)
        elif isinstance(value, list):
            where.append(f"{ref} IN ({', '.join('?' * len(value))})")
            params += [key, *map(str, value)]
        else:
            where.append(f"{ref} = ?")
            params += [key, str(value)]
    return where, params


def query(db: Path, datasets: Optional[list[str]], plain: dict, extra: dict) -> list[dict]:
    """Catalog rows (every column) matching the resolved filters."""
    where, params = _where(datasets, plain, extra)
    sql = "SELECT * FROM files" + (" WHERE " + " AND ".join(where) if where else "")
    _, rows = catalog.run_select(db, sql, params)
    return rows


def check_labels(db: Path, datasets: Optional[list[str]], plain: dict, extra: dict,
                 within: Optional[dict] = None) -> None:
    """A label the searched datasets never use is a typo, not an answer:
    raise naming the labels that do occur. Called when a query matched
    nothing, so a correct query never pays for it. *within* (resolved column
    filters, e.g. ``{"datatype": "func"}``) narrows where labels are looked
    for."""
    scope, params = _where(datasets, within or {}, {})
    base = " WHERE " + " AND ".join(scope) if scope else ""
    where_ds = "the catalog" if datasets is None else ", ".join(datasets)
    for col, value in plain.items():
        if value is ABSENT:
            continue
        _, rows = catalog.run_select(
            db, f'SELECT DISTINCT "{col}" AS v FROM files{base}'
                + (" AND " if base else " WHERE ") + f'"{col}" IS NOT NULL ORDER BY 1', params)
        known = [r["v"] for r in rows]
        missing = [v for v in (value if isinstance(value, list) else [value]) if v not in known]
        if missing:
            more = f" (+{len(known) - SHOW} more)" if len(known) > SHOW else ""
            raise LookupError(f"{col}={missing[0]!r} does not occur in {where_ds} (catalog {db}); "
                              f"known values: {known[:SHOW]}{more}")
    for key, value in extra.items():
        _, rows = catalog.run_select(
            db, "SELECT DISTINCT unnest(map_keys(extra_entities)) AS k FROM files" + base, params)
        keys = sorted(r["k"] for r in rows)
        if key not in keys:
            raise LookupError(
                f"no file in {where_ds} carries a {key!r} entity (catalog {db}). Columns: "
                + ", ".join(c for c in columns(db) if c not in NOT_ENTITIES)
                + f"; extra entities: {keys}")
        if value is ABSENT:
            continue
        _, rows = catalog.run_select(
            db, "SELECT DISTINCT extra_entities[?] AS v FROM files" + base
                + (" AND " if base else " WHERE ") + "extra_entities[?] IS NOT NULL ORDER BY 1",
            [key, *params, key])
        known = [r["v"] for r in rows]
        missing = [str(v) for v in (value if isinstance(value, list) else [value]) if str(v) not in known]
        if missing:
            raise LookupError(f"{key}={missing[0]!r} does not occur in {where_ds} (catalog {db}); "
                              f"known values: {known[:SHOW]}")


def absolute(bids_root: Path, row: dict) -> Path:
    """A catalog row's file: its dataset's directory under *bids_root*, then
    its dataset-relative ``path``."""
    rel = row["dataset_relpath"]
    base = bids_root if rel in RAW_RELPATHS else bids_root / rel
    return base / row["path"]


# ---------------------------------------------------------------------------
# public
# ---------------------------------------------------------------------------

_SOURCE_ENTITIES = (("subject", "sub"), ("session", "ses"), ("task", "task"), ("run", "run"))


def _source_entities(source: Any) -> dict[str, Any]:
    """sub/ses/task/run of a run handle; a run-less handle means no run entity."""
    missing = [a for a, _ in _SOURCE_ENTITIES if not hasattr(source, a)]
    if missing:
        raise TypeError(f"{type(source).__name__} has no {missing}: files() takes a run "
                        "handle (mmmget.runs()) as its first argument, or none")
    out = {}
    for attr, col in _SOURCE_ENTITIES:
        v = getattr(source, attr)
        out[col] = ABSENT if (v is None and col in ("run", "ses")) else v
    return out


def describe_source(source: Any) -> str:
    """``sub-## ses-## task-<label> run-##`` for a run handle."""
    parts = [f"sub-{catalog.bare_label(source.subject, 'sub-')}"]
    if getattr(source, "session", None):
        parts.append(f"ses-{catalog.bare_label(source.session, 'ses-')}")
    parts.append(f"task-{source.task}")
    if getattr(source, "run", None):
        parts.append(f"run-{str(source.run).removeprefix('run-')}")
    return " ".join(parts)


def _merge(source_ents: dict, entities: dict) -> dict:
    out = dict(entities)
    for col, v in source_ents.items():
        given = [k for k in entities if ALIASES.get(k, k) == col and entities[k] is not None]
        if given:
            raise ValueError(f"{given[0]}= is given and also comes from the run handle; "
                             "drop one")
        out[col] = v
    return out


def _frame(rows: list[dict], root: Path, cols: dict[str, str]) -> pd.DataFrame:
    order = [c for c in cols if c not in NOT_ENTITIES]
    recs = []
    extra_keys: list[str] = []
    for r in rows:
        rec = {"dataset": "." if r.get("dataset_relpath") in RAW_RELPATHS else r["dataset_relpath"],
               "path": absolute(root, r)}
        rec.update({c: r.get(c) for c in order})
        for k, v in (r.get("extra_entities") or {}).items():
            if k not in extra_keys:
                extra_keys.append(k)
            rec[k] = v
        recs.append(rec)
    df = pd.DataFrame.from_records(recs, columns=["dataset", "path", *order, *extra_keys])
    keep = ["dataset", "path"] + [c for c in [*order, *extra_keys] if df[c].notna().any()]
    df = df[keep]
    if "run" in df:
        df["run"] = df["run"].astype("Int64")
    return df.sort_values("path", key=lambda s: s.map(str)).reset_index(drop=True)


def files(source: Any = None, /, dataset: str | Sequence[str] | None = None, *,
          bids_root: Path | str | None = None, **entities: Any) -> pd.DataFrame:
    """Files the catalog lists, by dataset and BIDS entities.

    Parameters
    ----------
    source : run handle or list of them, optional
        Supplies ``sub``, ``ses``, ``task`` and ``run``.
    dataset : str or list of str, optional
        ``"raw"``, a derivative (``"fmriprep"`` or ``"derivatives/fmriprep"``),
        or None for every dataset.
    bids_root : path, optional
        Overrides ``paths.bids_project_dir`` from config.
    **entities
        BIDS entities, ``suffix``, ``ext`` and ``datatype`` (see the module
        docstring for names and values).

    Returns
    -------
    DataFrame
        One row per file, sorted by path: ``dataset``, ``path`` (absolute),
        then every entity that any matched file carries (catalog columns,
        then extra entities). ``attrs["mmmget"]`` names the catalog and its
        sweep time.

    Raises
    ------
    FileNotFoundError, core.catalog.CatalogRootMismatch
        No catalog, or one built for another root (the message says how to
        rebuild it).
    LookupError
        An unknown dataset, or a label or entity the searched datasets never
        use.
    """
    root = _config.bids_root(bids_root)
    db = catalog.catalog_path(root)
    swept = (catalog.check_root(db, root) or {}).get("started_at")
    datasets = resolve_datasets(db, dataset)
    sources = (source if isinstance(source, (list, tuple)) else [source]) if source is not None else [None]

    rows: list[dict] = []
    asked = []
    for src in sources:
        ents = entities if src is None else _merge(_source_entities(src), entities)
        plain, extra = _normalise(db, ents)
        hit = query(db, datasets, plain, extra)
        if not hit:
            check_labels(db, datasets, plain, extra)
        else:
            # one real label in a list can carry hits past a typo beside it
            lists = {k: v for k, v in plain.items() if isinstance(v, list)}
            xlists = {k: v for k, v in extra.items() if isinstance(v, list)}
            if lists or xlists:
                check_labels(db, datasets, lists, xlists)
        rows += hit
        asked.append((plain, extra))

    seen, uniq = set(), []
    for r in rows:
        key = (r.get("dataset_relpath"), r["path"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    df = _frame(uniq, root, columns(db))
    # an empty list of run handles (runs() selected nothing) is an empty answer
    first = asked[0] if asked else _normalise(db, entities)
    show = {k: (repr(v) if v is ABSENT else v) for k, v in {**first[0], **first[1]}.items()
            if k not in ("sub", "ses", "task", "run") or source is None}
    info = {"catalog": str(db), "catalog_swept_at": swept,
            "dataset": datasets, "query": show or None}
    df.attrs["mmmget"] = info
    record("files", standard=True, dataset=datasets, query=show or None,
           n_sources=None if source is None else len(sources),
           n_files=len(df), catalog_swept_at=swept)
    return df


def file(source: Any = None, /, dataset: str | Sequence[str] | None = None, *,
         bids_root: Path | str | None = None, **entities: Any) -> Path:
    """The one file matching a :func:`files` query; anything else raises.

    With more than one match the error names the entities that tell them
    apart, which is the filter to add.
    """
    if isinstance(source, (list, tuple)):
        raise TypeError("file() takes one run handle; use files() for several")
    df = files(source, dataset, bids_root=bids_root, **entities)
    if len(df) == 1:
        return Path(df["path"].iloc[0])
    what = ", ".join(f"{k}={v}" for k, v in (df.attrs["mmmget"]["query"] or {}).items())
    who = "" if source is None else describe_source(source) + " "
    if df.empty:
        raise LookupError(f"no file matches {who}{what} in {df.attrs['mmmget']['dataset'] or 'the catalog'}")
    differ = [c for c in df.columns if c != "path" and df[c].nunique(dropna=False) > 1]
    names = ", ".join(Path(p).name for p in df["path"].head(6))
    raise LookupError(f"{len(df)} files match {who}{what}: {names}. They differ in {differ}; "
                      "filter on one of those")


def sidecar(path: Path | str) -> Optional[Path]:
    """The JSON sidecar beside a data file (same name, ``.json``), or None.

    BIDS inheritance (a sidecar higher up the tree) is not resolved; the
    sweep does not catalogue sidecars.
    """
    p = Path(path)
    name = p.name
    for ext in (".dtseries.nii", ".dscalar.nii", ".func.gii", ".nii.gz", ".tsv.gz",
                ".nii", ".tsv", ".gii"):
        if name.endswith(ext):
            side = p.with_name(name[: -len(ext)] + ".json")
            return side if side.exists() else None
    return None
