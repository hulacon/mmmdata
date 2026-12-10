"""Release a staged film-feature set into the stimulus feature tree.

    python -m filmfeatures.release <set> <version> [--record TEXT] [--metric M] [--value V]
                                   [--baseline B] [--ceiling C] [--dest DIR] [--dry-run]
    python -m filmfeatures.release <set> <version> --withdraw [--dest DIR] [--dry-run]

This implements Contract B 4.1, "Sets from producers outside the *2psy suite". The release reads the staged
set ``[paths] film_features_dir/<set>/<version>/`` (``write_set``'s output) and its producer's ``CONTRACT``
(``PRODUCERS`` below). It writes into ``--dest``, by default ``[paths] output_dir/stimuli_features/movies``:

- **The one table with a ``time`` column**, split per film: ``<film>/<stem>.csv`` with
  ``<film>/<stem>.meta.json``.
- **Every other table**, at set level: ``<stem>_<table>.csv``, described by ``<stem>.meta.json``.
- **The staged ``_native/<tool>/`` files**, unchanged, to ``_native/<tool>/``.
- **The set sidecar ``<set>.meta.json``**, written last. It lists every file of the set, so a set without
  one is incomplete.
- **One ``GeneratedBy`` entry per producer** in the tree's ``dataset_description.json``.

A producer's ``CONTRACT`` holds the following keys:

- ``stem``: the file stem and column prefix.
- ``rename``: optional; staged column → released column.
- ``labels``: Contract B labels, as ``default`` plus per-column ``columns``. Descriptions come from the
  staged meta's ``labels``. With ``derived_from_model``, ``derived_from`` is the rating model's checkpoint
  (the staged meta's ``model``).
- ``windows``: for each column of the time table, ``"grid"``, ``"event"`` or ``(seconds, "centred" |
  "trailing")``.
- ``nulls``: ``{column: {means, when}}`` for every column that may be empty.
- ``time``: what a row's ``time`` means.
- ``generated_by``: the ``GeneratedBy`` entries.

The tree holds one version of a set. Releasing a new version replaces the files the old set sidecar lists.
Releasing the same version again is refused. ``--withdraw`` takes the named version out of the tree: it
deletes the files its set sidecar lists, then the sidecar, and drops the ``GeneratedBy`` entries no other
released set still needs. The staged copy stays. The command writes under the BIDS root, so run it as a SLURM
job (``scripts/filmfeatures_release.sbatch``). ``--dry-run`` checks everything, prints the plan and writes
nothing.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .provenance import sha256_file

PRODUCERS = {"film-editing": "filmfeatures.editing", "causal-links": "filmfeatures.causal"}
SCHEMA_VERSION = "1.4"
#: Contract B's reserved (non-feature) columns.
RESERVED = {"stimulus_id", "filename", "filepath", "image_idx", "time", "onset", "offset", "chunk_idx",
            "chunk_label", "n_words", "word", "word_idx", "sentence_idx", "voice", "speaker", "turn_idx"}
#: Derivations that name a parent model (``derived_from``).
DERIVED = {"formula-on-model", "probe", "zero-shot"}
LABEL = {"provisional": "provisional", "none": "none", "partial": "partial",
         "existing human data": "validated", "new raters": "validated"}


def _package_version() -> str:
    try:
        from mmmget._version import __version__
        return __version__
    except ImportError:
        return "unknown"


def load_staged(staged: Path, name: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    meta = json.loads((staged / f"{name}.meta.json").read_text())
    tables = {}
    for fname, rec in meta["files"].items():
        path = staged / fname
        if sha256_file(path) != rec["sha256"]:
            raise ValueError(f"{path} differs from its record in {name}.meta.json")
        if fname.endswith(".csv") and "/" not in fname:
            tables[fname[:-4]] = pd.read_csv(path)
    return meta, tables


def merged(labels: dict, col: str) -> dict:
    """A column's labels after Contract B's merge: default, then its entry; a null removes the key."""
    out = dict(labels.get("default", {}))
    for k, v in labels.get("columns", {}).get(col, {}).items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def column_labels(contract: dict, descriptions: dict[str, str], cols: list[str], checkpoint: str | None,
                  windows: bool) -> dict:
    default = dict(contract["labels"].get("default", {}))
    if contract.get("derived_from_model"):
        if not checkpoint:
            raise ValueError("derived_from_model needs the staged meta's model checkpoint")
        default["derived_from"] = checkpoint
    columns = {}
    for c in cols:
        entry = dict(contract["labels"].get("columns", {}).get(c, {}))
        if c in descriptions and "Description" not in entry:
            entry["Description"] = descriptions[c]
        if windows:
            w = contract.get("windows", {}).get(c)
            if w is None:
                raise ValueError(f"{c}: a time-table column needs a window (CONTRACT['windows'])")
            if isinstance(w, str):
                entry["window_sec"] = w
            else:
                entry["window_sec"], entry["window_align"] = float(w[0]), w[1]
        lab = {"default": default, "columns": {c: entry}}
        m = merged(lab, c)
        if m.get("derivation") not in DERIVED and "derived_from" in m:
            entry["derived_from"] = None
            m.pop("derived_from")
        for k in ("interpretability", "derivation", "Description"):
            if not m.get(k):
                raise ValueError(f"{c}: no {k} after the labels merge")
        if m["derivation"] in DERIVED and not m.get("derived_from"):
            raise ValueError(f"{c}: derivation {m['derivation']} needs derived_from")
        columns[c] = entry
    return {"default": default, "columns": columns}


def plan_release(name: str, version: str, staged: Path, dest: Path, contract: dict, meta: dict,
                 tables: dict[str, pd.DataFrame], validation: dict) -> tuple[dict[str, Any], dict]:
    """Every file to write, relative to ``dest`` → bytes or a source path; and the set sidecar."""
    stem = contract["stem"]
    rename = contract.get("rename", {})
    tables = {t: df.rename(columns=rename) for t, df in tables.items()}
    descriptions = {}
    for t, d in meta.get("labels", {}).items():
        for c, text in d.items():
            descriptions.setdefault(t, {})[rename.get(c, c)] = text
    model = meta.get("model", {})
    checkpoint = model.get("checkpoint") or contract.get("checkpoint")
    known = {p.name for p in dest.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    set_key = {"name": name, "version": version, "producer": PRODUCERS[name]}
    base = {"schema_version": SCHEMA_VERSION, "extractor": "mmmdata", "extractor_version": _package_version(),
            "created_at": now, "set": set_key, "validation": validation}
    staged_input = {"type": "film-features set", "path": str(staged), "code_version": meta.get("code_version"),
                    "staged_at": meta.get("created"), "parameters": meta.get("parameters"),
                    "inputs": meta.get("inputs"), "renamed_columns": rename or None}
    timed = [t for t, df in tables.items() if "time" in df.columns]
    if len(timed) > 1:
        raise ValueError(f"one time table per set; this one has {timed}")
    files: dict[str, Any] = {}
    outputs: dict[str, dict] = {}

    def features(t: str, df: pd.DataFrame) -> list[str]:
        cols = [c for c in df.columns if c not in RESERVED]
        for c in cols:
            if not c.startswith(stem + "_"):
                raise ValueError(f"{t}.{c}: feature columns start with '{stem}_' (CONTRACT['rename'])")
            if df[c].isna().any() and c not in contract.get("nulls", {}):
                raise ValueError(f"{t}.{c} has empty cells and no CONTRACT['nulls'] entry")
        unknown = set(df.stimulus_id.astype(str)) - known
        if unknown:
            raise ValueError(f"{t}: stimulus ids with no directory in {dest}: {sorted(unknown)[:5]}")
        return cols

    def entry(cols: list[str], labels: dict, tabs: dict | None) -> dict:
        e = {"package": "mmmdata", "package_version": _package_version()}
        if checkpoint:
            e["checkpoint"] = checkpoint
        e["features"] = {"columns": sorted(cols)}
        if tabs:
            e["features"]["tables"] = tabs
        e["nulls"] = {c: v for c, v in contract.get("nulls", {}).items() if c in cols}
        e["labels"] = labels
        for k in ("prompt", "params", "keep_rule"):
            if k in model:
                e[k] = model[k]
        return e

    def csv_bytes(df: pd.DataFrame) -> bytes:
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode()

    def put(rel: str, df: pd.DataFrame) -> None:
        files[rel] = csv_bytes(df)
        outputs[rel] = {"rows": len(df), "columns": len(df.columns)}

    for t in timed:
        df = tables[t]
        cols = features(t, df)
        labels = column_labels(contract, descriptions.get(t, {}), cols, checkpoint, windows=True)
        for film, g in df.groupby("stimulus_id", sort=True):
            g = g.sort_values("time").reset_index(drop=True)
            rel = f"{film}/{stem}.csv"
            put(rel, g)
            side = {**base, "input": {**staged_input, "table": t, "time": contract.get("time")},
                    "output": {"path": str(dest / rel), "rows": len(g), "columns": len(g.columns)},
                    "index_column": "time", "models": {stem: entry(cols, labels, None)},
                    "total_runtime_sec": meta.get("total_runtime_sec")}
            files[f"{film}/{stem}.meta.json"] = (json.dumps(side, indent=1) + "\n").encode()
    flat = [t for t in tables if t not in timed]
    if flat:
        allcols, desc, tabs, out = [], {}, {}, {}
        for t in flat:
            cols = features(t, tables[t])
            for c in cols:
                d = descriptions.get(t, {}).get(c)
                if c in desc and d and desc[c] != d:
                    raise ValueError(f"{c} is described two ways in {stem}.meta.json's tables")
                if d:
                    desc[c] = d
                if c not in allcols:
                    allcols.append(c)
            tabs[t] = cols
            rel = f"{stem}_{t}.csv"
            put(rel, tables[t])
            out[t] = {"path": str(dest / rel), **outputs[rel]}
        labels = column_labels(contract, desc, allcols, checkpoint, windows=False)
        side = {**base, "input": staged_input, "output": out, "models": {stem: entry(allcols, labels, tabs)},
                "total_runtime_sec": meta.get("total_runtime_sec")}
        files[f"{stem}.meta.json"] = (json.dumps(side, indent=1) + "\n").encode()
    for fname in meta["files"]:
        if fname.startswith("_native/"):
            files[fname] = staged / fname
    natives = [{**n, "path": n["path"] if n["path"].startswith("_native/") else f"_native/{n['path']}"}
               for n in meta.get("native_outputs", [])]
    listing = {}
    for rel, body in files.items():
        listing[rel] = {**outputs.get(rel, {}),
                        "sha256": sha256_file(body) if isinstance(body, Path) else _sha(body)}
    set_side = {**base, "input": staged_input, "output": listing, "native_outputs": natives,
                "models": {stem: {"checkpoint": checkpoint, **{k: model[k] for k in ("prompt", "params", "keep_rule")
                                                               if k in model}}},
                "total_runtime_sec": meta.get("total_runtime_sec")}
    return files, set_side


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def generated_by(contract: dict, set_side: dict) -> list[dict]:
    tools = {n["tool"]: n.get("tool_version") for n in set_side.get("native_outputs", [])}
    out = []
    for g in contract.get("generated_by", []):
        g = dict(g)
        g.setdefault("Version", tools.get(g["Name"]) or _package_version())
        out.append(g)
    return out


def check_clashes(dest: Path, name: str, version: str, files: dict) -> dict | None:
    """The released set's old sidecar, if any. Refuses to overwrite another producer's files."""
    old = None
    p = dest / f"{name}.meta.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("set", {}).get("name") != name:
            raise FileExistsError(f"{p} is not this set's sidecar")
        if old["set"]["version"] == version:
            raise FileExistsError(f"{name} {version} is already released; a changed set needs a new version")
    mine = set(old["output"]) if old else set()
    for rel in files:
        if (dest / rel).exists() and rel not in mine:
            raise FileExistsError(f"{dest / rel} exists and is not this set's")
    return old


def release(name: str, version: str, staged_root: Path, dest: Path, validation: dict,
            dry_run: bool = False) -> dict:
    contract = importlib.import_module(PRODUCERS[name]).CONTRACT
    staged = staged_root / name / version
    meta, tables = load_staged(staged, name)
    validation = {"label": LABEL[meta["validation"]], **validation,
                  "note": meta.get("validation_note") or None}
    files, set_side = plan_release(name, version, staged, dest, contract, meta, tables, validation)
    old = check_clashes(dest, name, version, files)
    gb = generated_by(contract, set_side)
    if dry_run:
        n_film = len({r.split("/")[0] for r in files if "/" in r and not r.startswith("_native/")})
        print(f"{name} {version} → {dest}: {len(files)} files ({n_film} film dirs), validation {validation['label']}")
        for rel in sorted(r for r in files if "/" not in r):
            print(f"  {rel}")
        print(f"  {sum(r.startswith('_native/') for r in files)} native files")
        if old:
            gone = sorted(set(old["output"]) - set(files))
            print(f"  replaces {name} {old['set']['version']}; removes {len(gone)} files it no longer has")
        print("  GeneratedBy: " + ", ".join(f"{g['Name']} {g['Version']}" for g in gb))
        return set_side
    tmp = Path(tempfile.mkdtemp(prefix=f".release-{name}-", dir=dest))
    try:
        for rel, body in files.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(body, Path):
                shutil.copyfile(body, p)
            else:
                p.write_bytes(body)
        for rel in files:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp / rel, target)
        if old:
            for rel in set(old["output"]) - set(files):
                (dest / rel).unlink(missing_ok=True)
        _write_json(dest / f"{name}.meta.json", set_side)
        dd = dest.parent / "dataset_description.json"
        desc = json.loads(dd.read_text())
        entries = desc.setdefault("GeneratedBy", [])
        for g in gb:
            hit = [i for i, e in enumerate(entries) if e.get("Name") == g["Name"]]
            if hit:
                entries[hit[0]] = g
            else:
                entries.append(g)
        _write_json(dd, desc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"released {name} {version}: {len(files)} files + {name}.meta.json into {dest}")
    return set_side


def withdraw(name: str, version: str, dest: Path, dry_run: bool = False) -> list[str]:
    """Take a released set out of the tree. Returns the files removed (relative to ``dest``)."""
    side_path = dest / f"{name}.meta.json"
    if not side_path.exists():
        raise FileNotFoundError(f"{name} is not released in {dest}")
    side = json.loads(side_path.read_text())
    if side.get("set", {}).get("name") != name:
        raise ValueError(f"{side_path} is not this set's sidecar")
    if side["set"]["version"] != version:
        raise ValueError(f"{dest} holds {name} {side['set']['version']}, not {version}")
    files = sorted(side["output"])
    for rel in files:
        p = (dest / rel).resolve()
        if dest.resolve() not in p.parents:
            raise ValueError(f"{rel} is outside {dest}")
    mine = {g["Name"] for g in importlib.import_module(PRODUCERS[name]).CONTRACT.get("generated_by", [])}
    still = set()
    for other in dest.glob("*.meta.json"):
        o = json.loads(other.read_text())
        oname = o.get("set", {}).get("name") if isinstance(o.get("set"), dict) else None
        if oname and oname != name and oname in PRODUCERS:
            still |= {g["Name"] for g in importlib.import_module(PRODUCERS[oname]).CONTRACT.get("generated_by", [])}
    drop = sorted(mine - still)
    if dry_run:
        present = sum((dest / r).exists() for r in files)
        print(f"withdraw {name} {version} from {dest}: {present} of {len(files)} listed files present, "
              f"then {name}.meta.json; GeneratedBy drops {drop or 'nothing'}")
        return files
    for rel in files:
        (dest / rel).unlink(missing_ok=True)
    natives = sorted({(dest / r).parent for r in files if r.startswith("_native/")}, key=lambda p: -len(p.parts))
    for d in natives:  # empty directories left under _native/, deepest first, never _native itself
        while d != dest / "_native" and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            d = d.parent
    if drop:
        dd = dest.parent / "dataset_description.json"
        desc = json.loads(dd.read_text())
        desc["GeneratedBy"] = [g for g in desc.get("GeneratedBy", []) if g.get("Name") not in drop]
        _write_json(dd, desc)
    side_path.unlink()
    print(f"withdrew {name} {version}: {len(files)} files + {name}.meta.json; GeneratedBy dropped {drop or 'nothing'}")
    return files


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m filmfeatures.release", description=__doc__.split("\n\n")[0])
    ap.add_argument("set", choices=sorted(PRODUCERS))
    ap.add_argument("version")
    ap.add_argument("--record", help="where the validation is written up")
    ap.add_argument("--metric")
    ap.add_argument("--value", type=float)
    ap.add_argument("--baseline", type=float)
    ap.add_argument("--ceiling", type=float)
    ap.add_argument("--dest", type=Path, help="default: [paths] output_dir/stimuli_features/movies")
    ap.add_argument("--withdraw", action="store_true", help="take this released version out of the tree")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    from core.config import load_config
    paths = load_config()["paths"]
    dest = args.dest or Path(paths["output_dir"]) / "stimuli_features" / "movies"
    os.umask(0o002)
    t0 = time.time()
    if args.withdraw:
        withdraw(args.set, args.version, dest, args.dry_run)
        print(f"{time.time() - t0:.1f} s")
        return 0
    release(args.set, args.version, Path(paths["film_features_dir"]), dest,
            {k: getattr(args, k) for k in ("metric", "value", "baseline", "ceiling", "record")}, args.dry_run)
    print(f"{time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
