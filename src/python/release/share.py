"""The collaborator share tree: an allowlisted hard-link copy of the BIDS root.

A Globus share exposes everything under the path it points at, and transfer
filters are set by whoever starts the transfer, so they are not access
control. Anything that must not leave the lab therefore has to be absent from
the shared path itself. The working tree cannot be that path: it holds lab
code checkouts (``code/``), logs and other private material next to the data.

This module builds a separate tree, outside the BIDS root, out of **hard
links** to working-tree files:

* **allowlist, not denylist**: only top-level files matching ``top_files``
  and directories matching ``include`` are linked, so a new private
  directory stays out by default;
* ``exclude`` drops files inside included directories (participant free text
  that has not been read yet, such as free-recall transcripts);
* hard links cost no disk and never write to the working tree. A symlink
  inside an included directory is linked as its target file when that target
  is a regular file inside the same included directory, because Globus skips
  symlinks; any other symlink is refused and reported;
* **sync in place**: re-running adds new links, relinks a path whose
  working-tree file was replaced, and removes paths that left the source or
  the allowlist. It is idempotent, and the tree never disappears under an
  active share;
* **a missing directory is not a removal**: when an ``include`` pattern
  matches nothing in the working tree (a renamed or unmounted directory), the
  sync refuses before it changes anything, because every file already shared
  from that directory would otherwise be pruned. To stop sharing a
  directory, take its pattern out of ``include``.

A hard link shares the file, not a snapshot of it. A working-tree file edited
in place changes in the share tree too, unchecked; a file replaced by rename
keeps its old bytes in the share tree until the next sync. So **sync, then
run the checks, before every transfer** (``scripts/share_tree.sbatch``).

**Versions.** Each sync writes two files into the tree, so a collaborator can
say which state they copied and the lab can say what changed since:
``SHARE_MANIFEST.tsv.gz`` (path, size and modification time of every file) and
``SHARE_VERSION.json`` (the dataset version from ``CHANGES``, the sync time,
the code commit, and the manifest's sha256, which names the exact state). The
manifest reads the files themselves, so it also shows an in-place edit that
the link report cannot see. It records old states; it does not keep them.

The share root is guarded like a release stage: it may not be the BIDS root
or inside it, the source-data directory or inside it, or contain either. It
must be absent, empty, or already carry the marker file written by the first
sync, so a sync never prunes a directory it did not build.

The collaborator checks run on the built tree: :func:`find_transcripts`
(participant free text that slipped past ``exclude``), ``media`` (no
participant voices) and ``faces`` (no anatomical face).
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import gzip
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .media import find_media
from .stage import ReleaseConfig, StageError, _resolve, _within
from .sweep import SKIP_DIRS, Finding

MARKER = ".mmmdata-share"
MARKER_TEXT = ("This directory is a collaborator share tree built by mmmdata's "
               "scripts/share_tree.py. Files here are hard links into the BIDS "
               "working tree; do not edit them in place.\n")
VERSION_NAME = "SHARE_VERSION.json"
MANIFEST_NAME = "SHARE_MANIFEST.tsv.gz"
#: Files the sync writes itself: never pruned, never in the manifest.
GENERATED = frozenset({MARKER, VERSION_NAME, MANIFEST_NAME})


@dataclass(frozen=True)
class ShareConfig:
    share_dir: Path
    top_files: tuple[str, ...]
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    stimulus_media: tuple[str, ...] = ()
    withheld: tuple[str, ...] = ()


def load_share_config(config_dir: str | Path | None = None) -> ShareConfig:
    """Read ``[share]`` from ``config/*.toml``; every key but ``stimulus_media``
    and ``withheld`` is required."""
    from core.config import load_config

    cfg = load_config(config_dir=config_dir).get("share")
    if not cfg:
        raise StageError("no [share] section in config/base.toml (or local.toml)")
    missing = [k for k in ("share_dir", "top_files", "include", "exclude") if k not in cfg]
    if missing:
        raise StageError(f"[share] is missing {', '.join(missing)}")
    return ShareConfig(share_dir=Path(cfg["share_dir"]), top_files=tuple(cfg["top_files"]),
                       include=tuple(cfg["include"]), exclude=tuple(cfg["exclude"]),
                       stimulus_media=tuple(cfg.get("stimulus_media", ())),
                       withheld=tuple(cfg.get("withheld", ())))


def check_share_root(share_root: str | Path, cfg: ReleaseConfig) -> Path:
    """Return the resolved share root, or raise :class:`StageError`."""
    root = _resolve(share_root)
    bids = _resolve(cfg.bids_root)
    source = _resolve(cfg.source_dir)
    for name, protected in (("BIDS root", bids), ("source-data directory", source)):
        if _within(root, protected):
            raise StageError(f"refusing share root {root}: it is the configured {name} "
                             f"({protected}) or inside it")
        if protected.is_relative_to(root):
            raise StageError(f"refusing share root {root}: it contains the configured "
                             f"{name} ({protected})")
    if root.exists():
        if not root.is_dir():
            raise StageError(f"share root {root} exists and is not a directory")
        if any(root.iterdir()) and not (root / MARKER).is_file():
            raise StageError(f"share root {root} is not empty and has no {MARKER} marker; "
                             f"refusing to sync into a directory this tool did not build")
    return root


@dataclass
class Plan:
    links: dict[str, Path] = field(default_factory=dict)        # share-relative -> source file
    excluded: list[str] = field(default_factory=list)           # dropped by `exclude`
    refused: list[tuple[str, str]] = field(default_factory=list)  # (path, why)
    unmatched: list[str] = field(default_factory=list)          # `include` patterns matching nothing


def _excluded(rel: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) for p in patterns)


def plan(bids_root: str | Path, scfg: ShareConfig) -> Plan:
    """What the share tree should hold: every allowlisted file, as
    ``{root-relative path: working-tree file to link}``. Reads only."""
    root = _resolve(bids_root)
    out = Plan()
    for entry in sorted(root.iterdir()):
        if not any(fnmatch.fnmatchcase(entry.name, p) for p in scfg.top_files):
            continue
        if entry.is_symlink() or not entry.is_file():
            out.refused.append((entry.name, "top-level match is not a regular file"))
        elif _excluded(entry.name, scfg.exclude):
            out.excluded.append(entry.name)
        else:
            out.links[entry.name] = entry
    out.unmatched = [pat for pat in scfg.include if not any(root.glob(pat))]
    tops = sorted({d for pat in scfg.include for d in root.glob(pat)})
    for top in tops:
        if top.is_symlink() or not top.is_dir():
            out.refused.append((top.relative_to(root).as_posix(),
                                "included entry is not a real directory"))
            continue
        top_res = top.resolve()
        for dirpath, dirnames, filenames in os.walk(top):
            here = Path(dirpath)
            keep = []
            for d in sorted(dirnames):
                if d in SKIP_DIRS:
                    continue
                if (here / d).is_symlink():
                    out.refused.append(((here / d).relative_to(root).as_posix(),
                                        "symlinked directory (not followed)"))
                else:
                    keep.append(d)
            dirnames[:] = keep
            for name in sorted(filenames):
                p = here / name
                rel = p.relative_to(root).as_posix()
                if _excluded(rel, scfg.exclude):
                    out.excluded.append(rel)
                    continue
                if p.is_symlink():
                    target = p.resolve()
                    trel = target.relative_to(root).as_posix() if target.is_relative_to(root) else None
                    if (target.is_file() and target.is_relative_to(top_res)
                            and trel is not None and not _excluded(trel, scfg.exclude)):
                        out.links[rel] = target
                    else:
                        out.refused.append((rel, f"symlink to {target} (outside {top.name}/, "
                                                 f"excluded, or not a file)"))
                elif p.is_file():
                    out.links[rel] = p
                else:
                    out.refused.append((rel, "not a regular file"))
    return out


@dataclass
class SyncReport:
    share_root: str
    dry_run: bool
    linked: list[str] = field(default_factory=list)
    relinked: list[str] = field(default_factory=list)
    kept: int = 0
    pruned: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return dict(share_root=self.share_root, dry_run=self.dry_run, linked=len(self.linked),
                    relinked=len(self.relinked), kept=self.kept, pruned=len(self.pruned),
                    failed=len(self.failed), excluded=len(self.excluded),
                    refused=len(self.refused), unmatched=self.unmatched)


def sync(share_root: str | Path, cfg: ReleaseConfig, scfg: ShareConfig,
         dry_run: bool = False) -> SyncReport:
    """Make ``share_root`` hold exactly :func:`plan`'s links. Writes only under
    ``share_root``; the working tree is read (and its link counts rise).

    Refuses, with nothing written, when an ``include`` pattern matches nothing.
    A dry run reports it in ``unmatched`` instead, with what would be pruned."""
    root = check_share_root(share_root, cfg)
    p = plan(cfg.bids_root, scfg)
    rep = SyncReport(str(root), dry_run, excluded=p.excluded, refused=p.refused,
                     unmatched=p.unmatched)
    if p.unmatched and not dry_run:
        raise StageError(f"[share] include matches nothing in {cfg.bids_root}: {', '.join(p.unmatched)}. "
                         "Nothing was changed; a sync would prune whatever is already shared from there. "
                         "Fix the pattern, or remove it to stop sharing that directory")
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        if not (root / MARKER).exists():
            (root / MARKER).write_text(MARKER_TEXT)
    for rel, src in sorted(p.links.items()):
        dst = root / rel
        try:
            if dst.is_symlink() or dst.exists():
                if not dst.is_symlink() and os.path.samefile(src, dst):
                    rep.kept += 1
                    continue
                if not dry_run:
                    dst.unlink()
                    os.link(src, dst)
                rep.relinked.append(rel)
            else:
                if not dry_run:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dst)
                rep.linked.append(rel)
        except OSError as exc:
            rep.failed.append((rel, f"{type(exc).__name__}: {exc.strerror or exc}"))
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            here = Path(dirpath)
            for name in filenames + [d for d in dirnames if (here / d).is_symlink()]:
                f = here / name
                rel = f.relative_to(root).as_posix()
                if rel in GENERATED or rel in p.links:
                    continue
                if not dry_run:
                    f.unlink()
                rep.pruned.append(rel)
            if here != root and not dry_run and not any(here.iterdir()):
                here.rmdir()
    return rep


# --- versions ------------------------------------------------------------------

_CHANGES_ENTRY = re.compile(r"^(\d+)\.(\d+)\.(\d+)\s+\d{4}-\d{2}-\d{2}\s*$", re.MULTILINE)


def dataset_version(root: str | Path) -> str:
    """The highest ``X.Y.Z YYYY-MM-DD`` entry of ``CHANGES``, in either order."""
    path = Path(root) / "CHANGES"
    found = _CHANGES_ENTRY.findall(path.read_text(encoding="utf-8")) if path.is_file() else []
    if not found:
        raise StageError(f"{path} has no 'X.Y.Z YYYY-MM-DD' entry; the share needs a dataset version")
    return ".".join(max(found, key=lambda v: tuple(map(int, v))))


def build_manifest(root: str | Path) -> dict[str, tuple[int, str]]:
    """``{path: (size, UTC modification time)}`` of every file in the tree."""
    root = Path(root)
    out = {}
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if rel in GENERATED:
                continue
            st = p.stat()
            when = _dt.datetime.fromtimestamp(int(st.st_mtime), _dt.timezone.utc)
            out[rel] = (st.st_size, when.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return out


def manifest_bytes(manifest: dict[str, tuple[int, str]]) -> bytes:
    rows = [f"{rel}\t{size}\t{when}\n" for rel, (size, when) in sorted(manifest.items())]
    return ("path\tsize\tmodified\n" + "".join(rows)).encode("utf-8", "surrogateescape")


def read_manifest(path: str | Path) -> dict[str, tuple[int, str]]:
    text = gzip.decompress(Path(path).read_bytes()).decode("utf-8", "surrogateescape")
    rows = (line.rsplit("\t", 2) for line in text.split("\n")[1:] if line)
    return {rel: (int(size), when) for rel, size, when in rows}


def diff_manifests(old: dict, new: dict) -> dict[str, list[str]]:
    """Paths ``added``, ``removed`` and ``changed`` (size or time) from *old* to *new*."""
    return dict(added=sorted(new.keys() - old.keys()), removed=sorted(old.keys() - new.keys()),
                changed=sorted(p for p in new.keys() & old.keys() if new[p] != old[p]))


def _replace(path: Path, data: bytes) -> None:
    # a rename, so a transfer in progress never reads a half-written file
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_version(share_root: str | Path, code_version: str, record_dir: Path | None = None) -> dict:
    """Write the manifest and version files for the tree as it is now; return
    the version record plus ``changes`` since the previous sync (None on the
    first) and ``same_version``: content changed, but ``CHANGES`` did not move.
    *record_dir* gets a private copy of both files."""
    root = Path(share_root)
    version = dataset_version(root)
    manifest = build_manifest(root)
    old_files = root / MANIFEST_NAME, root / VERSION_NAME
    changes, same = None, False
    if all(p.is_file() for p in old_files):
        changes = diff_manifests(read_manifest(old_files[0]), manifest)
        same = any(changes.values()) and json.loads(old_files[1].read_text())["dataset_version"] == version
    table = manifest_bytes(manifest)
    record = dict(dataset_version=version,
                  synced=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  code_version=code_version, files=len(manifest),
                  bytes=sum(size for size, _ in manifest.values()),
                  manifest=MANIFEST_NAME, manifest_sha256=hashlib.sha256(table).hexdigest(),
                  manifest_sha256_of="the uncompressed table")
    packed = gzip.compress(table, mtime=0)
    text = (json.dumps(record, indent=2) + "\n").encode()
    for where in filter(None, (root, record_dir)):
        Path(where).mkdir(parents=True, exist_ok=True)
        _replace(Path(where) / MANIFEST_NAME, packed)
        _replace(Path(where) / VERSION_NAME, text)
    return dict(record, changes=changes, same_version=same)


def find_participant_media(root: str | Path, scfg: ShareConfig) -> list[Finding]:
    """Audio/video under ``root`` that is not known stimulus sound: every
    ``media`` finding whose path matches no ``stimulus_media`` pattern."""
    return [f for f in find_media(root) if not _excluded(f.path, scfg.stimulus_media)]


TRANSCRIPT_NAME = "word_timestamps"


def find_transcripts(root: str | Path, allowed_dirs: tuple[str, ...] = ("stimuli",)) -> list[Finding]:
    """Participant free-recall transcripts under ``root``, as ``transcript``
    findings: a ``.tsv``/``.csv`` whose name contains ``word_timestamps``, or
    whose header has a ``word`` column with word timing (``start`` and ``end``,
    or ``recording_onset``). Cue-word tables (``word`` with ``onset``) do not
    match. Top-level ``allowed_dirs`` are skipped (stimulus dialogue is not
    participant speech)."""
    root = Path(root)
    findings: list[Finding] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if here == root:
            dirnames[:] = [d for d in dirnames if d not in allowed_dirs]
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith((".tsv", ".csv")):
                continue
            p = here / name
            rel = p.relative_to(root).as_posix()
            if TRANSCRIPT_NAME in name:
                findings.append(Finding(rel, 0, "transcript", "file name"))
                continue
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    head = fh.readline()
            except OSError:
                continue
            sep = "\t" if "\t" in head else ","
            cols = {c.strip().strip('"').lstrip("﻿").lower() for c in head.split(sep)}
            if "word" in cols and ({"start", "end"} <= cols or "recording_onset" in cols):
                findings.append(Finding(rel, 1, "transcript", "header: word + word timing"))
    return findings
