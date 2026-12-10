"""Write a feature set once, with a record of what made it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

#: How far a set has been checked against people. Every set says one of these.
#: ``provisional``: not yet compared with human labels, and the comparison is planned.
#: ``none``: released without a comparison. ``partial``: something it rests on was
#: checked, the set itself was not.
VALIDATION = ("provisional", "none", "partial", "existing human data", "new raters")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_version() -> str:
    """This checkout's commit, with ``-dirty`` if tracked files differ from it."""
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_set(root: str | Path, name: str, version: str, tables: dict[str, pd.DataFrame],
              meta: dict[str, Any], validation: str, validation_note: str = "",
              native: dict[str, str | Path] | None = None) -> Path:
    """Write ``<root>/<name>/<version>/``. A version that exists is never rewritten.

    ``native`` maps a path under ``_native/`` (``<tool>/...``, laid out as the tool writes it) to a file
    to copy there unchanged: a tool's own output for that tool's users, not a feature table.
    """
    if validation not in VALIDATION:
        raise ValueError(f"validation must be one of {', '.join(VALIDATION)}")
    if validation not in ("none", "provisional") and not validation_note.strip():
        raise ValueError("say what was checked, against what, in the validation note")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"no film features directory {root} ([paths] film_features_dir)")
    out = root / name / version
    if out.exists():
        raise FileExistsError(f"{out} exists; a changed set needs a new version")
    out.parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=out.parent))
    try:
        files = {}
        for table, df in tables.items():
            path = tmp / f"{table}.csv"
            df.to_csv(path, index=False, float_format="%.6g")
            files[path.name] = {"rows": len(df), "sha256": sha256_file(path)}
        for rel, src in (native or {}).items():
            rel = Path(rel)
            if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
                raise ValueError(f"native path {rel} must be <tool>/... under _native/")
            dst = tmp / "_native" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            files[f"_native/{rel.as_posix()}"] = {"sha256": sha256_file(dst)}
        record = {"set": name, "version": version, "validation": validation,
                  "validation_note": validation_note,
                  "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "code_version": code_version(), "files": files, **meta}
        (tmp / f"{name}.meta.json").write_text(json.dumps(record, indent=1) + "\n")
        # mkdtemp makes a private directory; this one is shared by the lab group.
        tmp.chmod(0o777 & ~_umask())
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask
