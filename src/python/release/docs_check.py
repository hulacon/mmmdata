"""Do the dataset docs describe what the share tree holds, and nothing else?

The share tree's contents decide what mmmdata-docs documents. This compares the
two at the level of derivative trees, in both directions, from the docs' text
and a share manifest (``release.share``):

``not-shared``
    a tree the docs name (``derivatives/<name>`` anywhere, or an entry of a
    ``derivatives/`` directory listing) that the share does not hold;
``undocumented`` / ``no-section``
    a shared tree the docs never name, or name without a heading of its own;
``withheld-but-shared``
    a tree listed in ``[share] withheld`` that the share holds after all;
``version``
    the docs do not say "describes dataset version X.Y.Z", or name another one.

``withheld`` trees may be documented: the docs should say they exist and are
not distributed. Pages about how the study was run are not checked, and neither
are files inside a tree: that takes a reader.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .sweep import Finding

_PATH = re.compile(r"\bderivatives/([A-Za-z0-9][\w-]*)")
_LISTING_ENTRY = re.compile(r"^[├└]──\s+([A-Za-z0-9][\w-]*)/")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_VERSION = re.compile(r"describes?\s+dataset\s+version\s+\**(\d+\.\d+\.\d+)", re.IGNORECASE)


def shared_trees(paths: Iterable[str]) -> set[str]:
    """Derivative trees among root-relative *paths* (a manifest's keys)."""
    parts = (p.split("/") for p in paths)
    return {p[1] for p in parts if len(p) > 2 and p[0] == "derivatives"}


def documented_trees(docs: Path) -> tuple[dict[str, tuple[str, int]], list[str]]:
    """``{tree: (page, line) of its first mention}`` and every heading."""
    named: dict[str, tuple[str, int]] = {}
    headings: list[str] = []
    for page in sorted(docs.glob("*.md")):
        fenced = listing = False
        for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("```"):
                fenced, listing = not fenced, False
                continue
            found = _PATH.findall(line)
            if fenced:
                if line.rstrip() == "derivatives/":
                    listing = True
                elif listing and (m := _LISTING_ENTRY.match(line)):
                    found.append(m.group(1))
            elif m := _HEADING.match(line):
                headings.append(m.group(1))
            for tree in found:
                named.setdefault(tree, (page.name, n))
    return named, headings


def check_docs(docs: str | Path, manifest_paths: Iterable[str], version: str,
               withheld: Iterable[str] = ()) -> list[Finding]:
    docs = Path(docs)
    if not any(docs.glob("*.md")):
        raise FileNotFoundError(f"{docs} holds no .md pages (an uninitialised docs submodule?)")
    shared, withheld = shared_trees(manifest_paths), set(withheld)
    named, headings = documented_trees(docs)
    out = [Finding(page, line, "not-shared", f"derivatives/{tree}")
           for tree, (page, line) in sorted(named.items()) if tree not in shared | withheld]
    for tree in sorted(shared):
        if tree in withheld:
            out.append(Finding("", 0, "withheld-but-shared", f"derivatives/{tree}"))
        elif tree not in named:
            out.append(Finding("", 0, "undocumented", f"derivatives/{tree}"))
        elif not any(re.search(rf"(?<![\w-]){re.escape(tree)}(?![\w-])", h, re.IGNORECASE) for h in headings):
            out.append(Finding(*named[tree], "no-section", f"derivatives/{tree}"))
    stated = [(p.name, v) for p in sorted(docs.glob("*.md"))
              for v in _VERSION.findall(p.read_text(encoding="utf-8"))]
    if not stated:
        out.append(Finding("", 0, "version", f"no page says it describes dataset version {version}"))
    out += [Finding(page, 0, "version", f"describes {v}, the share is {version}")
            for page, v in stated if v != version]
    return out
