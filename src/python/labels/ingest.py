"""Turn an export of raters' answers into one checked table per task.

Three kinds of trouble, handled differently:

* **The file** is wrong (an unknown field, a rater named by anything but an ID,
  answers missing that were there last time): nothing is written.
* **A row** breaks its spec: that row is refused, listed with its reasons, and
  left out of the table. It has to be fixed where it was collected.
* **A set of segments** is odd as a whole (a gap, an overlap, a segment over the
  suggested length): it is kept and noted, because that is how the rater
  divided the film.

Nothing is repaired, filled in or chosen between. The export itself is kept
unchanged, so a table can always be traced back to what the rater entered.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .spec import RESERVED, SLACK_S, TASK_ID, SpecError, Task, is_blank, is_number, load_task

FORMAT = "mmmdata-labels-export"
FORMAT_VERSION = 1
_DOC_KEYS = {"format", "format_version", "exported_at", "tasks", "held_back", "rows"}
_ROW_KEYS = {"row_id", "task_id", "spec_version", "rater_id", "stimulus_id", "level",
             "created_at", "modified_at", "answers"}
#: An ID and nothing else, so a name or an address cannot pass for one.
RATER_ID = re.compile(r"r\d{2,6}")
#: Segments closer than this meet.
_JOIN_S = 0.05

RATING_COLUMNS = [*RESERVED, "question_id", "value"]
REFUSED_COLUMNS = ["task_id", "spec_version", "rater_id", "stimulus_id", "entry_id", "problem"]
NOTE_COLUMNS = ["spec_version", "rater_id", "stimulus_id", "level", "note"]


class IngestError(ValueError):
    """The export as a whole cannot be used; nothing was written."""


@dataclass
class Report:
    """What an ingest did, or with ``dry_run`` would do."""

    tasks: dict[str, int] = field(default_factory=dict)   # task_id -> entries accepted
    refused: list[dict[str, str]] = field(default_factory=list)
    notes: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    held_back: int = 0
    written: list[Path] = field(default_factory=list)


def labels_paths() -> tuple[Path, Path]:
    """``(labels_dir, stimulus registry dir)`` from the config."""
    from core.config import load_config

    paths = load_config()["paths"]
    return Path(paths["labels_dir"]), Path(paths["bids_project_dir"]) / "stimuli" / "stimulus_registry"


def _time(value: Any) -> datetime | None:
    """An ISO 8601 time with a UTC offset, or None."""
    try:
        t = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return t.astimezone(timezone.utc) if t.tzinfo else None


def read_export(data: bytes) -> dict[str, Any]:
    """Parse an export and check everything that is not about a task's spec.

    Messages name fields and row numbers, never the values of unknown fields:
    those may be the identities an export is meant not to carry.
    """
    try:
        doc = json.loads(data.decode("utf-8-sig"))
    except ValueError as e:
        raise IngestError(f"not a JSON file: {type(e).__name__}") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise IngestError(f"not a labels export (format is not {FORMAT!r})")
    if doc.get("format_version") != FORMAT_VERSION:
        raise IngestError(f"export format_version is not {FORMAT_VERSION}, the one this code reads")
    if set(doc) != _DOC_KEYS:
        raise IngestError(f"export fields differ from the format: {', '.join(sorted(set(doc) ^ _DOC_KEYS))}")
    if _time(doc["exported_at"]) is None:
        raise IngestError("exported_at must be an ISO 8601 time with a UTC offset")
    if not isinstance(doc["held_back"], int) or isinstance(doc["held_back"], bool) or doc["held_back"] < 0:
        raise IngestError("held_back must be a count")
    tasks, rows = doc["tasks"], doc["rows"]
    if not isinstance(tasks, list) or not tasks or not all(
            isinstance(t, str) and TASK_ID.fullmatch(t) for t in tasks):
        raise IngestError("tasks must list the ids of the tasks this export covers")
    if not isinstance(rows, list):
        raise IngestError("rows must be a list")
    bad: list[str] = []
    seen: Counter = Counter()
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            fields = sorted(set(row) ^ _ROW_KEYS) if isinstance(row, dict) else []
            bad.append(f"row {n}: fields differ from the format: {', '.join(fields)}")
            continue
        seen[str(row["row_id"])] += 1
        if not isinstance(row["row_id"], int) or isinstance(row["row_id"], bool):
            bad.append(f"row {n}: row_id is not a whole number")
        if not isinstance(row["rater_id"], str) or not RATER_ID.fullmatch(row["rater_id"]):
            bad.append(f"row {n}: rater_id is not an ID like r01")
        if row["task_id"] not in tasks:
            bad.append(f"row {n}: its task is not one the export says it covers")
        for key in ("spec_version", "stimulus_id", "level"):
            if not isinstance(row[key], str):
                bad.append(f"row {n}: {key} is not a string")
        for key in ("created_at", "modified_at"):
            if _time(row[key]) is None:
                bad.append(f"row {n}: {key} is not an ISO 8601 time with a UTC offset")
        if not isinstance(row["answers"], dict):
            bad.append(f"row {n}: answers is not an object")
    bad += [f"row_id {r} appears {k} times" for r, k in seen.items() if k > 1]
    if bad:
        raise IngestError("\n".join(["the export is malformed:"] + [f"  - {b}" for b in bad]))
    return doc


def row_problems(row: dict[str, Any], task: Task) -> list[str]:
    """Every way one row breaks *task*'s spec."""
    if row["stimulus_id"] not in task.items:
        return ["stimulus_id is not one of the task's items"]
    level = task.levels.get(row["level"])
    if level is None:
        return ["level is not one of the task's levels"]
    answers = row["answers"]
    times = {"start", "end"} if task.shape == "segment" else set()
    out = [f"answers a question the spec does not ask: {q}" for q in sorted(set(answers) - set(level.questions) - times)]
    if times:
        start, end, length = answers.get("start"), answers.get("end"), task.items[row["stimulus_id"]]
        if not is_number(start) or not is_number(end):
            out.append("start and end must both be numbers of seconds")
        elif not 0 <= start < end:
            out.append("start must be 0 or later, and before end")
        elif end > length + SLACK_S:
            out.append(f"end {end} is past the stimulus, which is {length:g} s long")
    return out + [p for q in level.questions.values() if (p := q.problem(answers.get(q.id)))]


def segment_notes(rows: Iterable[dict[str, Any]], task: Task) -> list[dict[str, str]]:
    """Oddities in each rater's division of each stimulus, level by level."""
    sets: dict[tuple, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sets[r["rater_id"], r["stimulus_id"]][r["level"]].append((r["answers"]["start"], r["answers"]["end"]))
    out = []
    for (rater, sid), by_level in sorted(sets.items()):
        length = task.items[sid]
        for level in task.levels.values():
            segs = sorted(by_level.get(level.id, []))
            notes = []
            if not segs:
                notes.append("no segments")
            else:
                if segs[0][0] > SLACK_S:
                    notes.append(f"starts at {segs[0][0]:g} s")
                last = max(e for _, e in segs)
                if last < length - SLACK_S:
                    notes.append(f"stops at {last:g} of {length:g} s")
                reach = segs[0][1]
                for s, e in segs[1:]:
                    if s > reach + _JOIN_S:
                        notes.append(f"gap {reach:g}-{s:g} s")
                    elif s < reach - _JOIN_S:
                        notes.append(f"overlap {s:g}-{min(reach, e):g} s")
                    reach = max(reach, e)
                if level.max_s is not None:
                    notes += [f"{s:g}-{e:g} s is longer than {level.max_s:g} s" for s, e in segs
                              if e - s > level.max_s + _JOIN_S]
                if level.within is not None:
                    outer = by_level.get(level.within, [])
                    notes += [f"{s:g}-{e:g} s is not inside one {level.within} segment" for s, e in segs
                              if not any(a - _JOIN_S <= s and e <= b + _JOIN_S for a, b in outer)]
            out += [dict(spec_version=task.spec_version, rater_id=rater, stimulus_id=sid, level=level.id, note=n)
                    for n in notes]
    return out


def _types(task: Task) -> dict[str, dict[str, str]]:
    """``{level: {question: type}}``, in the order the table lists them."""
    times = {"start": "number", "end": "number"} if task.shape == "segment" else {}
    return {lv.id: times | {q.id: q.type for q in lv.questions.values()} for lv in task.levels.values()}


def _stamp(value: str, timespec: str = "seconds") -> str:
    return _time(value).isoformat(timespec=timespec).replace("+00:00", "Z")


def _cell(value: Any) -> str:
    if is_blank(value):
        return ""
    return value if isinstance(value, str) else json.dumps(value)


def _long(row: dict[str, Any], task: Task) -> list[dict[str, str]]:
    base = dict(task_id=task.task_id, spec_version=task.spec_version, rater_id=row["rater_id"],
                stimulus_set=task.stimulus_set, stimulus_id=row["stimulus_id"], level=row["level"],
                entry_id=str(row["row_id"]), recorded_at=_stamp(row["created_at"]),
                modified_at=_stamp(row["modified_at"]))
    return [base | dict(question_id=q, value=_cell(row["answers"].get(q))) for q in _types(task)[row["level"]]]


def _tsv(rows: list[dict[str, str]], columns: list[str]) -> bytes:
    # A rater's description may hold a line break. Quoted by hand because csv's
    # minimal quoting leaves a lone carriage return bare on some versions.
    def cell(text: str) -> str:
        return '"' + text.replace('"', '""') + '"' if re.search(r'[\t"\r\n]', text) else text

    lines = [columns] + [[cell(r[c]) for c in columns] for r in rows]
    return "".join("\t".join(line) + "\n" for line in lines).encode("utf-8")


def write_file(path: Path, data: bytes) -> Path:
    """Write beside the target and rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".partial.{os.getpid()}.{path.name}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def _previous(out_dir: Path) -> tuple[dict[str, Any], set[str]]:
    """The last ingest's sidecar and the row_ids its export held."""
    side = out_dir / "ratings.json"
    if not side.is_file():
        return {}, set()
    meta = json.loads(side.read_text(encoding="utf-8"))
    return meta, set(meta["row_ids"])


def ingest(export: str | Path, labels_dir: str | Path | None = None, registry_dir: str | Path | None = None,
           dry_run: bool = False, allow_removals: bool = False) -> Report:
    """Check *export* and write the tables of the tasks it covers.

    An export is a full snapshot of those tasks, so each task's table is
    rebuilt from it. If rows of the last snapshot are gone, the ingest stops
    unless *allow_removals*: a rater may have deleted a row on purpose, or the
    collection list may have been cleared.
    """
    if labels_dir is None or registry_dir is None:
        default_labels, default_registry = labels_paths()
        labels_dir, registry_dir = labels_dir or default_labels, registry_dir or default_registry
    labels_dir, registry_dir = Path(labels_dir), Path(registry_dir)
    if not labels_dir.is_dir():
        raise IngestError(f"no labels directory {labels_dir} (config [paths] labels_dir)")
    data = Path(export).read_bytes()
    doc = read_export(data)
    exported, sha = _time(doc["exported_at"]), hashlib.sha256(data).hexdigest()
    stamp = _stamp(doc["exported_at"], "milliseconds").replace("-", "").replace(":", "")
    report = Report(held_back=doc["held_back"])
    files: list[tuple[Path, bytes]] = []

    kept_export = labels_dir / "exports" / f"{stamp}.json"
    if kept_export.exists() and kept_export.read_bytes() != data:
        raise IngestError(f"{kept_export} exists and differs: two exports claim the same time")

    for task_id in sorted(set(doc["tasks"])):
        rows = [r for r in doc["rows"] if r["task_id"] == task_id]
        spec_root, out_dir = labels_dir / "tasks" / task_id, labels_dir / "ratings" / task_id
        # iterdir, not the rows' own strings: no path is ever built from a row.
        versions = {p.name: p for p in spec_root.iterdir() if p.is_dir()} if spec_root.is_dir() else {}
        if not versions:
            raise IngestError(f"no spec for task {task_id!r} under {labels_dir / 'tasks'}")
        before, had = _previous(out_dir)
        if before and _time(before["exported_at"]) > exported:
            raise IngestError(f"{task_id}: a later export ({before['exported_at']}) is already ingested")
        gone = had - {str(r["row_id"]) for r in rows}
        if gone and not allow_removals:
            raise IngestError(
                f"{task_id}: {len(gone)} row(s) of the last export are missing from this one "
                f"({', '.join(sorted(gone, key=int)[:10])}{', ...' if len(gone) > 10 else ''}). "
                "If they were deleted on purpose, run again with --allow-removals.")

        specs: dict[str, Task] = {}
        for version in sorted({r["spec_version"] for r in rows} & set(versions)):
            try:
                task = load_task(versions[version], registry_dir)
            except SpecError as e:
                raise IngestError(str(e)) from None
            if (task.task_id, task.spec_version) != (task_id, version):
                raise IngestError(f"{versions[version]} holds {task.task_id} {task.spec_version}")
            if before.get("specs", {}).get(version, {}).get("sha256", task.sha256) != task.sha256:
                raise IngestError(f"{task_id} {version} changed after answers were ingested under it; "
                                  "restore it and give the change a new spec_version")
            specs[version] = task

        problems: dict[int, list[str]] = {}
        for r in rows:
            task = specs.get(r["spec_version"])
            problems[r["row_id"]] = row_problems(r, task) if task else ["no spec with this version"]
        # A second form for the same item: which one counts is not ours to pick.
        forms = defaultdict(list)
        for r in rows:
            if (task := specs.get(r["spec_version"])) and task.shape == "rate":
                forms[r["rater_id"], r["stimulus_id"], r["spec_version"]].append(r["row_id"])
        for ids in forms.values():
            if len(ids) > 1:
                for i in ids:
                    problems[i].append(f"the rater answered this item more than once (rows {', '.join(map(str, ids))})")

        good = sorted((r for r in rows if not problems[r["row_id"]]), key=lambda r: r["row_id"])
        report.tasks[task_id] = len(good)
        report.refused += [dict(task_id=task_id, spec_version=r["spec_version"], rater_id=r["rater_id"],
                                stimulus_id=r["stimulus_id"], entry_id=str(r["row_id"]), problem=p)
                           for r in rows for p in problems[r["row_id"]]]
        report.notes[task_id] = [n for v, t in specs.items() if t.shape == "segment"
                                 for n in segment_notes((r for r in good if r["spec_version"] == v), t)]
        meta = {
            "task_id": task_id,
            "exported_at": _stamp(doc["exported_at"], "milliseconds"),
            "export": kept_export.name,
            "export_sha256": sha,
            # Versions seen before stay listed, so their specs stay frozen.
            "specs": before.get("specs", {}) | {v: {"sha256": t.sha256, "shape": t.shape, "card": t.card,
                                                    "held_out_for": list(t.held_out_for),
                                                    "types": _types(t)}
                                                for v, t in specs.items()},
            "entries": len(good),
            "entries_refused": sum(bool(problems[r["row_id"]]) for r in rows),
            "row_ids": sorted((str(r["row_id"]) for r in rows), key=int),
        }
        files += [
            (out_dir / "ratings.tsv", _tsv([x for r in good for x in _long(r, specs[r["spec_version"]])], RATING_COLUMNS)),
            (out_dir / "notes.tsv", _tsv(report.notes[task_id], NOTE_COLUMNS)),
            (out_dir / "refused.tsv", _tsv([r for r in report.refused if r["task_id"] == task_id], REFUSED_COLUMNS)),
            # Last, so a sidecar never describes a table that was not written.
            (out_dir / "ratings.json", (json.dumps(meta, indent=2) + "\n").encode()),
        ]
    if not dry_run:
        if not kept_export.exists():
            write_file(kept_export, data).chmod(0o440)
        report.written = [kept_export] + [write_file(p, d) for p, d in files]
    return report


def read_ratings(task_id: str, spec_version: str | None = None, level: str | None = None,
                 labels_dir: str | Path | None = None):
    """A task's accepted answers, one row per form, one column per question.

    Answers given under different spec versions, or at different levels of a
    segmentation, are never pooled: name one if the task has several. A blank
    answer is NaN; nothing is filled in.
    """
    import pandas as pd

    if not TASK_ID.fullmatch(task_id):
        raise ValueError(f"not a task id: {task_id!r}")
    path = Path(labels_dir or labels_paths()[0]) / "ratings" / task_id / "ratings.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"no ratings for {task_id!r}: {path}")
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    for column, wanted in (("spec_version", spec_version), ("level", level)):
        have = sorted(df[column].unique())
        if wanted is not None:
            if wanted not in have:
                raise ValueError(f"{task_id} has no {column} {wanted!r}; it has {have}")
            df = df[df[column] == wanted]
        elif len(have) > 1:
            raise ValueError(f"{task_id} has more than one {column}; pass one of {have}")
    keys = list(RESERVED)
    if df.empty:
        return pd.DataFrame(columns=keys)
    # Types as declared, not guessed: a text answer of "12" stays text.
    meta = json.loads(path.with_name("ratings.json").read_text(encoding="utf-8"))
    types = meta["specs"][df["spec_version"].iloc[0]]["types"][df["level"].iloc[0]]
    wide = df.pivot(index=keys, columns="question_id", values="value")[list(types)].reset_index()
    wide.columns.name = None
    for q, kind in types.items():
        answers = wide[q].where(wide[q] != "")
        wide[q] = pd.to_numeric(answers) if kind in ("int", "number") else answers
    return wide.sort_values("entry_id", key=lambda s: s.astype(int), ignore_index=True)
