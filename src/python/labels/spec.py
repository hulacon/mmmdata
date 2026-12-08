"""Load and validate a labeling task's spec.

A spec is a directory holding ``task.toml`` and an items table. Loading is
strict: an unknown key is an error, because a misspelt ``required`` or ``max``
would otherwise be a rule that silently never applies. Every problem in a spec
is reported at once.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

SHAPES = ("rate", "segment")
#: Only de-identified material. Nothing here restricts who can read a table.
TIERS = ("deid",)
#: Registry column holding a stimulus's length in seconds.
LENGTH_COLUMN = "file_s"
#: Raters mark times to about a second, so a film's last segment may end this
#: far past its measured length.
SLACK_S = 1.0

#: Also a directory name, so nothing that could step out of one.
TASK_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_QUESTION_ID = re.compile(r"[a-z][a-z0-9_]*")
_LEVEL_ID = re.compile(r"[A-Za-z0-9]+")

#: Columns every ratings table has, so no question can be called one of them.
RESERVED = ("task_id", "spec_version", "rater_id", "stimulus_set", "stimulus_id", "level", "entry_id",
            "recorded_at", "modified_at")
_TASK_KEYS = {"task_id", "spec_version", "title", "shape", "stimulus_set", "tier", "card", "items", "held_out_for"}
_RULE_KEYS = {"int": {"min", "max"}, "number": {"min", "max"}, "choice": {"choices"}, "text": {"max_length"}}


#: File types a browser plays, by how the form shows them.
MEDIA = {"video": (".mp4", ".webm"), "audio": (".mp3", ".wav"), "image": (".png", ".jpg", ".jpeg")}


def media_kind(path: str) -> str | None:
    """``video``, ``audio`` or ``image``; None if *path* is not a plain relative path to one."""
    p = PurePosixPath(path)
    if not path or p.is_absolute() or ".." in p.parts or re.search(r"[\\:?#]", path):
        return None
    return next((kind for kind, ends in MEDIA.items() if p.suffix.lower() in ends), None)


class SpecError(ValueError):
    """A spec that cannot be used. The message lists every problem found."""


def is_number(value: Any) -> bool:
    """A finite JSON number. ``True`` is an ``int`` in Python, not here."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    prompt: str
    required: bool = True
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()
    max_length: int | None = None

    def problem(self, value: Any) -> str | None:
        """Why *value* is not an answer to this question, or None if it is."""
        if is_blank(value):
            return f"{self.id}: blank, and the question is required" if self.required else None
        if self.type == "text":
            if not isinstance(value, str):
                return f"{self.id}: not text"
            if self.max_length is not None and len(value) > self.max_length:
                return f"{self.id}: {len(value)} characters, over {self.max_length}"
        elif self.type == "choice":
            if value not in self.choices:
                return f"{self.id}: not one of the choices"
        else:
            if not is_number(value) or (self.type == "int" and not isinstance(value, int)):
                return f"{self.id}: not {'a whole number' if self.type == 'int' else 'a number'}"
            if self.min is not None and value < self.min:
                return f"{self.id}: {value} is below {self.min}"
            if self.max is not None and value > self.max:
                return f"{self.id}: {value} is above {self.max}"
        return None


@dataclass(frozen=True)
class Level:
    """One kind of form. A ``rate`` task has a single level with an empty id."""

    id: str
    questions: dict[str, Question]
    name: str = ""
    within: str | None = None
    max_s: float | None = None


@dataclass(frozen=True)
class Task:
    task_id: str
    spec_version: str
    title: str
    shape: str
    stimulus_set: str
    tier: str
    card: str
    held_out_for: tuple[str, ...]
    levels: dict[str, Level]
    #: stimulus_id -> length in seconds (None for a ``rate`` task)
    items: dict[str, float | None] = field(repr=False)
    #: stimulus_id -> media file on the collection site ("" where not given)
    media: dict[str, str] = field(repr=False)
    items_file: str = field(repr=False)
    sha256: str = field(repr=False)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _questions(raw: Any, where: str, shape: str, bad: list[str]) -> dict[str, Question]:
    out: dict[str, Question] = {}
    if not isinstance(raw, dict):
        bad.append(f"{where}: must be a table of questions")
        return out
    for qid, q in raw.items():
        at = f"{where}.{qid}"
        if not _QUESTION_ID.fullmatch(qid):
            bad.append(f"{at}: a question id is lower-case letters, digits and _")
        if shape == "segment" and qid in ("start", "end"):
            bad.append(f"{at}: start and end are built in; don't declare them")
        if qid in RESERVED:
            bad.append(f"{at}: the ratings table already has a column of that name")
        if not isinstance(q, dict):
            bad.append(f"{at}: must be a table")
            continue
        kind = q.get("type")
        if not isinstance(kind, str) or kind not in _RULE_KEYS:
            bad.append(f"{at}: type must be one of {', '.join(_RULE_KEYS)}")
            continue
        for key in sorted(set(q) - {"type", "prompt", "required"} - _RULE_KEYS[kind]):
            bad.append(f"{at}: {key!r} does not apply to a {kind} question")
        if not isinstance(q.get("prompt"), str) or is_blank(q["prompt"]):
            bad.append(f"{at}: needs a prompt, the words the rater sees")
        if not isinstance(q.get("required", True), bool):
            bad.append(f"{at}: required must be true or false")
        lo, hi = q.get("min"), q.get("max")
        choices, longest = q.get("choices", []), q.get("max_length")
        if any(x is not None and not is_number(x) for x in (lo, hi)):
            bad.append(f"{at}: min and max must be numbers")
        elif lo is not None and hi is not None and lo >= hi:
            bad.append(f"{at}: min must be below max")
        if kind == "choice" and not (
            isinstance(choices, list) and len(choices) >= 2
            and all(isinstance(c, str) and not is_blank(c) for c in choices)
            and len(set(choices)) == len(choices)
        ):
            bad.append(f"{at}: choices must be two or more different, non-blank strings")
            choices = []
        if longest is not None and not (is_number(longest) and isinstance(longest, int) and longest > 0):
            bad.append(f"{at}: max_length must be a positive whole number")
        out[qid] = Question(qid, kind, q.get("prompt", ""), q.get("required", True), lo, hi,
                            tuple(choices) if kind == "choice" else (), longest)
    return out


def _levels(raw: dict[str, Any], shape: str, bad: list[str]) -> dict[str, Level]:
    if shape == "rate":
        if not raw.get("questions"):
            bad.append("questions: a rate task needs at least one")
        return {"": Level("", _questions(raw.get("questions", {}), "questions", shape, bad))}
    declared = raw.get("levels")
    if not isinstance(declared, dict) or not declared:
        bad.append("levels: a segment task needs at least one")
        return {}
    out: dict[str, Level] = {}
    for lid, lv in declared.items():
        at = f"levels.{lid}"
        if not _LEVEL_ID.fullmatch(lid):
            bad.append(f"{at}: a level id is letters and digits")
        if not isinstance(lv, dict):
            bad.append(f"{at}: must be a table")
            continue
        for key in sorted(set(lv) - {"questions", "name", "within", "max_s"}):
            bad.append(f"{at}: unknown key {key!r}")
        name, within, max_s = lv.get("name"), lv.get("within"), lv.get("max_s")
        if not isinstance(name, str) or is_blank(name):
            bad.append(f"{at}: needs a name, the word the rater sees")
        # Earlier levels only, so nesting cannot loop.
        if within is not None and within not in out:
            bad.append(f"{at}: within must name a level declared above it")
        if max_s is not None and not (is_number(max_s) and max_s > 0):
            bad.append(f"{at}: max_s must be a positive number of seconds")
        out[lid] = Level(lid, _questions(lv.get("questions", {}), f"{at}.questions", shape, bad), name, within, max_s)
    return out


def _items(path: Path, registry: Path, shape: str,
           bad: list[str]) -> tuple[dict[str, float | None], dict[str, str]]:
    if not path.is_file():
        bad.append(f"items: no file {path}")
        return {}, {}
    if not registry.is_file():
        bad.append(f"stimulus_set: no registry table {registry}")
        return {}, {}
    known = {r["stimulus_id"]: r for r in read_tsv(registry)}
    out: dict[str, float | None] = {}
    media: dict[str, str] = {}
    for n, row in enumerate(read_tsv(path), 2):
        sid = row.get("stimulus_id") or ""
        media[sid] = row.get("media") or ""
        if media[sid] and media_kind(media[sid]) is None:
            bad.append(f"{path.name} line {n}: media must be a relative path ending in "
                       + ", ".join(e for ends in MEDIA.values() for e in ends))
        if sid not in known:
            bad.append(f"{path.name} line {n}: {sid!r} is not a stimulus_id in {registry.name}")
        elif sid in out:
            bad.append(f"{path.name} line {n}: {sid!r} is listed twice")
        elif shape == "segment":
            try:
                length = float(known[sid].get(LENGTH_COLUMN) or "nan")
            except ValueError:
                length = math.nan
            if not (math.isfinite(length) and length > 0):
                bad.append(f"{path.name} line {n}: {registry.name} has no {LENGTH_COLUMN} for {sid!r}")
            out[sid] = length
        else:
            out[sid] = None
    if not out and not bad:
        bad.append(f"{path.name}: no items")
    return out, media


def load_task(task_dir: str | Path, registry_dir: str | Path) -> Task:
    """The task in *task_dir*, checked against the stimulus registry."""
    task_dir = Path(task_dir)
    toml = task_dir / "task.toml"
    if not toml.is_file():
        raise SpecError(f"no task.toml in {task_dir}")
    try:
        raw = tomllib.loads(toml.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise SpecError(f"{toml}: {e}") from None

    bad: list[str] = []
    shape = raw.get("shape")
    if shape not in SHAPES:
        raise SpecError(f"{toml}: shape must be one of {', '.join(SHAPES)}")
    for key in sorted(set(raw) - _TASK_KEYS - {"questions" if shape == "rate" else "levels"}):
        bad.append(f"unknown key {key!r}")
    text = {k: raw.get(k) for k in ("task_id", "spec_version", "title", "stimulus_set", "tier", "card",
                                    "items")}
    for key, value in text.items():
        if not isinstance(value, str) or is_blank(value):
            bad.append(f"{key}: must be a non-blank string")
            text[key] = ""
    if text["task_id"] and not TASK_ID.fullmatch(text["task_id"]):
        bad.append("task_id: lower-case letters and digits, joined by single hyphens")
    if text["spec_version"] and not _VERSION.fullmatch(text["spec_version"]):
        bad.append("spec_version: must read major.minor.patch, e.g. 0.1.0")
    if text["tier"] and text["tier"] not in TIERS:
        bad.append(f"tier: only {', '.join(TIERS)} is supported; nothing here gates identifiable material")
    for key in ("items", "stimulus_set"):
        if text[key] and Path(text[key]).name != text[key]:
            bad.append(f"{key}: a bare name, not a path")
            text[key] = ""
    held = raw.get("held_out_for", [])
    if not isinstance(held, list) or not all(isinstance(h, str) for h in held):
        bad.append("held_out_for: must be a list of strings")
        held = []
    levels = _levels(raw, shape, bad)
    items, media = {}, {}
    if text["items"] and text["stimulus_set"]:
        items, media = _items(task_dir / text["items"], Path(registry_dir) / f"{text['stimulus_set']}.tsv", shape, bad)
    if bad:
        raise SpecError(f"{toml}:\n" + "\n".join(f"  - {b}" for b in bad))
    digest = hashlib.sha256()
    for path in (toml, task_dir / text["items"]):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return Task(text["task_id"], text["spec_version"], text["title"], shape, text["stimulus_set"], text["tier"],
                text["card"], tuple(held), levels, items, media, text["items"], digest.hexdigest())
