"""Reading QC decisions: which runs a person has kept or excluded.

The read side of the decision files ``neuroimaging.qc_dashboard`` writes, split
from it so ``mmmget.runs()`` can apply exclusions without the dashboard code.
The decision artifact is duckbrain's (mmmdata-agents contracts §3); see
:func:`decision_search_dirs` for where it is read from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

#: Decisions that may be recorded. ``pending`` is the state of a run that
#: no human has signed off on yet — it is what the auto-stub generator
#: writes, so an automated recommendation is never mistaken for a judgement.
VALID_DECISIONS = {"keep", "exclude", "investigate", "pending"}

#: Decisions that represent an actual human call.
SIGNED_OFF_DECISIONS = {"keep", "exclude", "investigate"}

#: Reviewer identifiers belonging to automation rather than a person.
#: Used to classify legacy records written before decisions carried an
#: explicit ``automated`` flag, so no migration of on-disk JSON is needed.
AUTOMATED_REVIEWERS = {"auto-stub", "auto", "automated", ""}


def _build_run_key(
    subject: str, session: str, task: str,
    run: str | None, suffix: str,
) -> str:
    """Construct a BIDS-style run key for lookups."""
    parts = [f"sub-{subject}", f"ses-{session}", f"task-{task}"]
    if run:
        parts.append(f"run-{run}")
    if suffix:
        parts.append(suffix)
    return "_".join(parts)


#: Root-relative directories decisions were written to historically. Read,
#: never written, never moved — a record is never rewritten because that
#: would restamp a decision with a provenance it does not have.
LEGACY_DECISION_DIRS = (
    Path("derivatives") / "preprocessing_qc",
    Path("derivatives") / "qc_review" / "decisions",
)


def decisions_dir(bids_root: str | Path) -> Path:
    """Where a decision is written: duckbrain's current location.

    Mirrors duckbrain ``core/qc.py`` (``derivatives/duckbrain/qc/decisions``
    for a default-configured project) — one place, always the current one,
    shared by both tools so a run reviewed in either reads the same in both.
    Purely a path computation; created on demand by :func:`save_decision`.
    """
    return Path(bids_root) / "derivatives" / "duckbrain" / "qc" / "decisions"


def decision_search_dirs(bids_root: str | Path) -> list[Path]:
    """Everywhere decisions may be read from, oldest location first.

    Order matters: :func:`load_decisions` appends each root's entries after
    the previous root's, so the current location's entries land last and a
    run reviewed in both places reads with its newest verdict current.
    """
    root = Path(bids_root)
    return [*(root / rel for rel in LEGACY_DECISION_DIRS),
            decisions_dir(bids_root)]


def is_signed_off(record: dict[str, Any] | None) -> bool:
    """Return True when *record* is a decision an identifiable human made.

    Three things must hold: the record exists, its decision is an actual
    call rather than ``'pending'``, and it is attributable to a named
    person. Records predating the ``automated`` flag are classified by
    reviewer name, so legacy auto-stub entries are correctly treated as
    unreviewed without rewriting anything on disk.
    """
    if not record:
        return False
    if record.get("automated"):
        return False
    if record.get("decision") not in SIGNED_OFF_DECISIONS:
        return False
    reviewer = (record.get("reviewer") or "").strip().lower()
    return bool(reviewer) and reviewer not in AUTOMATED_REVIEWERS


def _history_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    """A decision file's entries, oldest first, from either on-disk schema.

    mmmdata and current duckbrain write ``{"run_key", "decisions": [...]}``;
    earlier duckbrain wrote ``{"latest": {...}, "history": [...]}`` with the
    current entry outside the list. Reading only the first shape would drop
    every decision in the second, so an exclusion recorded there would never
    exclude anything. Mirrors duckbrain ``core/qc.py`` ``_history_of``.
    """
    if isinstance(data.get("decisions"), list):
        return [e for e in data["decisions"] if isinstance(e, dict)]
    history = [e for e in data.get("history", []) if isinstance(e, dict)]
    if isinstance(data.get("latest"), dict):
        history.append(data["latest"])
    return history


def load_decisions(
    decisions_dir: str | Path | Sequence[str | Path],
    subject: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load all QC decisions, optionally filtered by subject.

    Searched recursively, so duckbrain's flat layout and the legacy
    per-subject nesting are both found, and both on-disk schemas are read
    (see :func:`_history_of`).

    Parameters
    ----------
    decisions_dir : path or sequence of paths
        One directory, or several to merge — see
        :func:`decision_search_dirs`. When a run has entries under more
        than one root, histories are concatenated in the order the roots
        are given, so the last root's entries read as most recent.
    subject : str, optional
        Filter to one subject.

    Returns
    -------
    dict
        Keyed by run_key. Each value has ``latest`` (most recent entry)
        and ``history`` (full list).
    """
    if isinstance(decisions_dir, (str, Path)):
        roots = [Path(decisions_dir)]
    else:
        roots = [Path(d) for d in decisions_dir]

    prefix = f"sub-{subject}_" if subject else ""
    merged: dict[str, list[dict[str, Any]]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for json_path in sorted(root.rglob("*_decision.json")):
            with open(json_path) as f:
                data = json.load(f)
            run_key = data.get(
                "run_key", json_path.stem.replace("_decision", ""))
            if prefix and not run_key.startswith(prefix):
                continue
            merged.setdefault(run_key, []).extend(_history_of(data))

    return {run_key: {"latest": history[-1], "history": history}
            for run_key, history in merged.items() if history}
