"""Load and validate a rating set's spec, and build its requests.

A spec is a directory holding ``rating.toml`` and a units table. Questions are
written as in a human labeling task (``labels.spec``), and answers are checked
by the same rules, so a question can be put to raters and to the model
unchanged. Loading is strict and reports every problem at once.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labels.spec import TASK_ID, Question, SpecError, _questions, is_blank, read_tsv

from .cost import PRICES

EFFORTS = ("low", "medium", "high", "xhigh", "max")
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
UNIT_COLUMNS = ("unit_id", "stimulus_id", "onset", "offset", "images", "text")
#: A unit id goes into the API's custom_id, which allows 64 of these characters.
_UNIT_ID = re.compile(r"[A-Za-z0-9_-]{1,56}")
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_KEYS = {"set_id", "version", "title", "model", "effort", "max_tokens", "repeats", "units", "system", "prompt",
         "questions"}
#: A whole-number scale up to this long is sent as a list of allowed values;
#: the API's schemas take no minimum or maximum.
_MAX_ENUM = 101


@dataclass(frozen=True)
class Unit:
    unit_id: str
    stimulus_id: str
    onset: float | None
    offset: float | None
    images: tuple[Path, ...]
    text: str


@dataclass(frozen=True)
class RatingSpec:
    set_id: str
    version: str
    title: str
    model: str
    effort: str
    max_tokens: int
    repeats: int
    system: str
    prompt: str
    questions: dict[str, Question]
    units: dict[str, Unit] = field(repr=False)
    units_file: str = field(repr=False)
    sha256: str = field(repr=False)

    def calls(self) -> list[str]:
        """Every call's id, in units-table order: ``<unit_id>__r<repeat>``."""
        return [f"{u}__r{k}" for u in self.units for k in range(self.repeats)]

    def unit(self, call_id: str) -> Unit:
        return self.units[call_id.rsplit("__r", 1)[0]]

    def schema(self) -> dict[str, Any]:
        props = {q.id: _schema(q) for q in self.questions.values()}
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    def params(self, call_id: str) -> dict[str, Any]:
        """The Messages request for one call."""
        u = self.unit(call_id)
        content: list[dict[str, Any]] = [
            {"type": "image", "source": {"type": "base64", "media_type": IMAGE_TYPES[p.suffix.lower()],
                                         "data": base64.standard_b64encode(p.read_bytes()).decode()}}
            for p in u.images]
        asked = "\n".join(f"- `{q.id}`: {q.prompt}" for q in self.questions.values())
        content.append({"type": "text", "text": "\n\n".join(x for x in (u.text, self.prompt, asked) if x)})
        return {"model": self.model, "max_tokens": self.max_tokens, "system": self.system,
                "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema()}},
                "messages": [{"role": "user", "content": content}]}

    def problems(self, answer: Any) -> list[str]:
        """Why *answer* is not a full set of answers; empty if it is."""
        if not isinstance(answer, dict) or set(answer) != set(self.questions):
            return ["not an object with exactly the spec's questions"]
        return [p for q in self.questions.values() if (p := q.problem(answer[q.id]))]


def _schema(q: Question) -> dict[str, Any]:
    if q.type == "choice":
        s: dict[str, Any] = {"type": "string", "enum": list(q.choices)}
    elif q.type == "text":
        s = {"type": "string"}
    elif q.type == "number":
        s = {"type": "number"}
    else:
        s = {"type": "integer"}
        if q.min is not None and q.max is not None:
            values = list(range(math.ceil(q.min), math.floor(q.max) + 1))
            if len(values) <= _MAX_ENUM:
                s["enum"] = values
    return s if q.required else {"anyOf": [s, {"type": "null"}]}


def _time(value: str, at: str, bad: list[str]) -> float | None:
    if is_blank(value):
        return None
    try:
        t = float(value)
    except ValueError:
        t = math.nan
    if not (math.isfinite(t) and t >= 0):
        bad.append(f"{at}: {value!r} is not a time in seconds")
        return None
    return t


def _units(path: Path, registry: set[str] | None, bad: list[str]) -> dict[str, Unit]:
    if not path.is_file():
        bad.append(f"units: no file {path}")
        return {}
    rows = read_tsv(path)
    if not rows:
        bad.append(f"{path.name}: no units")
        return {}
    unknown = sorted(str(c) for c in set(rows[0]) - set(UNIT_COLUMNS))
    if unknown or "unit_id" not in rows[0] or "stimulus_id" not in rows[0]:
        bad.append(f"{path.name}: columns are {', '.join(UNIT_COLUMNS)}; the first two are required")
        return {}
    out: dict[str, Unit] = {}
    for n, row in enumerate(rows, 2):
        at = f"{path.name} line {n}"
        uid, sid = row["unit_id"] or "", row["stimulus_id"] or ""
        if not _UNIT_ID.fullmatch(uid):
            bad.append(f"{at}: a unit_id is 1-56 letters, digits, _ and -")
        elif uid in out:
            bad.append(f"{at}: {uid!r} is listed twice")
        if is_blank(sid) or (registry is not None and sid not in registry):
            bad.append(f"{at}: {sid!r} is not a stimulus_id in the registry")
        on, off = (_time(row.get(c) or "", at, bad) for c in ("onset", "offset"))
        if (on is None) != (off is None) or (on is not None and off is not None and on >= off):
            bad.append(f"{at}: onset and offset go together, onset first")
        images = tuple(path.parent / p.strip() for p in (row.get("images") or "").split("|") if p.strip())
        for p in images:
            if p.suffix.lower() not in IMAGE_TYPES:
                bad.append(f"{at}: {p.name} is not a {', '.join(IMAGE_TYPES)} file")
            elif not p.is_file():
                bad.append(f"{at}: no image {p}")
        text = row.get("text") or ""
        if not images and is_blank(text):
            bad.append(f"{at}: nothing to rate; give images, text or both")
        out[uid] = Unit(uid, sid, on, off, images, text)
    return out


def load_spec(spec_dir: str | Path, registry: str | Path | None = None) -> RatingSpec:
    """The spec in *spec_dir*. *registry*: a table whose ``stimulus_id`` the units must use."""
    spec_dir = Path(spec_dir)
    toml = spec_dir / "rating.toml"
    if not toml.is_file():
        raise SpecError(f"no rating.toml in {spec_dir}")
    try:
        raw = tomllib.loads(toml.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise SpecError(f"{toml}: {e}") from None

    bad = [f"unknown key {k!r}" for k in sorted(set(raw) - _KEYS)]
    text = {k: raw.get(k) for k in ("set_id", "version", "title", "model", "effort", "units", "system", "prompt")}
    for key, value in text.items():
        if not isinstance(value, str) or is_blank(value):
            bad.append(f"{key}: must be a non-blank string")
            text[key] = ""
    if text["set_id"] and not TASK_ID.fullmatch(text["set_id"]):
        bad.append("set_id: lower-case letters and digits, joined by single hyphens")
    if text["version"] and not _VERSION.fullmatch(text["version"]):
        bad.append("version: must read major.minor.patch, e.g. 0.1.0")
    if text["model"] and text["model"] not in PRICES:
        bad.append(f"model: no price on file for {text['model']!r} (modelrate.cost.PRICES)")
    if text["effort"] and text["effort"] not in EFFORTS:
        bad.append(f"effort: must be one of {', '.join(EFFORTS)}")
    if text["units"] and Path(text["units"]).name != text["units"]:
        bad.append("units: a bare name, not a path")
        text["units"] = ""
    whole = {"max_tokens": raw.get("max_tokens"), "repeats": raw.get("repeats", 1)}
    for key, value in whole.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            bad.append(f"{key}: must be a whole number, 1 or more")
    if not raw.get("questions"):
        bad.append("questions: needs at least one")
    questions = _questions(raw.get("questions", {}), "questions", "rate", bad)
    for qid in sorted(set(questions) & {"unit_id", "onset", "offset", "repeat"}):
        bad.append(f"questions.{qid}: the ratings table already has a column of that name")
    known = None if registry is None else {r["stimulus_id"] for r in read_tsv(Path(registry))}
    units = _units(spec_dir / text["units"], known, bad) if text["units"] else {}
    if bad:
        raise SpecError(f"{toml}:\n" + "\n".join(f"  - {b}" for b in bad))

    # The images are part of what was asked, so they are part of the identity.
    digest = hashlib.sha256()
    for path in (toml, spec_dir / text["units"], *(p for u in units.values() for p in u.images)):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return RatingSpec(text["set_id"], text["version"], text["title"], text["model"], text["effort"],
                      whole["max_tokens"], whole["repeats"], text["system"].strip(), text["prompt"].strip(),
                      questions, units, text["units"], digest.hexdigest())
