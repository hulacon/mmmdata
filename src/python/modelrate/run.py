"""Send a rating set's calls, keep every response, and build its table.

Everything about a run is on disk under ``<film_features_dir>/_modelrate/<set_id>/<version>/``::

    spec/                     the spec as first sent, never edited
    batches/<batch id>.json   what was sent, and the estimate and cap it was sent under
    batches/<batch id>.jsonl  every response, as it came back

What has been paid for, what is valid and what is left are all read from those
files, so any command can be rerun.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from filmfeatures.provenance import code_version, write_set

from .cost import PRICES_READ, Estimate, call_usd, ceiling, estimate
from .spec import RatingSpec, load_spec

#: The API takes 256 MB and 100,000 requests a batch.
MAX_BATCH_BYTES = 200 * 2**20
MAX_BATCH_CALLS = 50_000
#: A call that has failed this often is left alone and listed.
MAX_ATTEMPTS = 2
PILOT_SEED = 0


class RunError(RuntimeError):
    """The command stopped before doing anything that costs money."""


def read_key(path: str | Path) -> str:
    """The key in *path*. It goes to the client directly, never through the
    environment, where it would move other Claude tools onto the same bill."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise RunError(f"no key file {path}")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise RunError(f"others can read {path}; run: chmod 600 {path}")
    key = path.read_text().strip()
    if not key:
        raise RunError(f"{path} is empty")
    return key


class Run:
    """One spec version's calls, sent and received."""

    def __init__(self, spec_dir: str | Path, root: str | Path, registry: str | Path | None = None):
        self.spec_dir, self.root = Path(spec_dir), Path(root)
        self.spec: RatingSpec = load_spec(spec_dir, registry)
        self.dir = self.root / "_modelrate" / self.spec.set_id / self.spec.version
        self.batches = self.dir / "batches"

    # -- what is on disk ---------------------------------------------------
    def manifests(self) -> dict[str, dict[str, Any]]:
        return {p.stem: json.loads(p.read_text()) for p in sorted(self.batches.glob("*.json"))
                if not p.name.startswith("pending-")}

    def responses(self) -> Iterator[dict[str, Any]]:
        for p in sorted(self.batches.glob("*.jsonl")):
            with open(p, encoding="utf-8") as f:
                yield from (json.loads(line) for line in f)

    def usage(self) -> list[dict[str, int]]:
        """Tokens billed, per call that came back, valid or not."""
        return [r["usage"] for r in self.responses() if r["usage"]]

    def spent(self) -> float:
        return sum(call_usd(self.spec.model, u["input_tokens"], u["output_tokens"]) for u in self.usage())

    def answers(self) -> dict[str, dict[str, Any]]:
        """Each call's first valid answer."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.responses():
            if not r["problems"]:
                out.setdefault(r["call_id"], r["answer"])
        return out

    def open_batches(self) -> list[str]:
        return [b for b in self.manifests() if not (self.batches / f"{b}.jsonl").exists()]

    def todo(self) -> tuple[list[str], dict[str, list[str]]]:
        """Calls still to send, and calls given up on with what went wrong."""
        done, failed = self.answers(), {}
        for r in self.responses():
            if r["problems"] and r["call_id"] not in done:
                failed.setdefault(r["call_id"], []).append("; ".join(r["problems"]))
        given_up = {c: f for c, f in failed.items() if len(f) >= MAX_ATTEMPTS}
        return [c for c in self.spec.calls() if c not in done and c not in given_up], given_up

    # -- before sending ----------------------------------------------------
    def ready(self) -> None:
        """Refuse to send while anything already sent is unaccounted for."""
        if not self.root.is_dir():
            raise RunError(f"no directory {self.root} ([paths] film_features_dir)")
        pending = sorted(self.batches.glob("pending-*.json"))
        if pending:
            raise RunError(f"{pending[0]} was written just before a batch was sent, and no batch id was saved. Look for "
                           "a batch of that size and time in the Console. If there is one, rename the file to "
                           "<batch id>.json; if not, delete it")
        waiting = self.open_batches()
        if waiting:
            raise RunError(f"not fetched yet: {', '.join(waiting)}; run fetch first")
        self.check_frozen()

    def check_frozen(self) -> None:
        frozen = self.dir / "spec" / "SHA256"
        if frozen.exists() and frozen.read_text().strip() != self.spec.sha256:
            raise RunError(f"{self.spec.set_id} {self.spec.version} was already sent with a different spec or "
                           f"different images ({self.dir / 'spec'}); give the changed one a new version")

    def freeze(self) -> None:
        out = self.dir / "spec"
        if (out / "SHA256").exists():
            return
        self.batches.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=True)
        for name in ("rating.toml", self.spec.units_file):
            shutil.copyfile(self.spec_dir / name, out / name)
        (out / "SHA256").write_text(self.spec.sha256 + "\n")

    def estimate(self) -> tuple[Estimate, list[str]]:
        """The cost of everything left, from the calls that have come back."""
        left, _ = self.todo()
        return estimate(self.spec.model, self.usage(), len(left)), left

    # -- sending and fetching ----------------------------------------------
    def pilot(self, client: Any, n: int, cap_usd: float) -> list[str]:
        """Send *n* random calls, if even their ceiling fits under the cap."""
        self.ready()
        left, _ = self.todo()
        calls = random.Random(PILOT_SEED).sample(left, min(n, len(left)))
        counted = []
        for c in calls:
            p = self.spec.params(c)
            p.pop("max_tokens")
            counted.append(client.messages.count_tokens(**p).input_tokens)
        return self._send(client, calls, ceiling(self.spec.model, counted, self.spec.max_tokens), cap_usd, "pilot")

    def submit(self, client: Any, cap_usd: float) -> list[str]:
        """Send everything left, if what is spent plus its estimate fits under the cap."""
        self.ready()
        est, left = self.estimate()
        return self._send(client, left, est, cap_usd, "full")

    def _send(self, client: Any, calls: list[str], est: Estimate, cap_usd: float, kind: str) -> list[str]:
        if not calls:
            return []
        spent = self.spent()
        if not spent + est.upper <= cap_usd:
            raise RunError(f"not sent: ${spent:.2f} spent + up to ${est.upper:.2f} for {len(calls)} calls "
                           f"({est.basis}) is over the ${cap_usd:.2f} cap")
        self.freeze()
        sent = []
        for chunk in self._chunks(calls):
            record = {"kind": kind, "sent": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "spec_sha256": self.spec.sha256, "model": self.spec.model, "effort": self.spec.effort,
                      "cap_usd": cap_usd, "spent_before_usd": round(spent, 4), "expected_usd": round(est.expected, 4),
                      "upper_usd": round(est.upper, 4), "basis": est.basis, "prices_read": PRICES_READ,
                      "code_version": code_version(), "calls": [r["custom_id"] for r in chunk]}
            # Saved before sending: if the reply is lost, the batch still runs and is still billed.
            pending = self.batches / f"pending-{record['sent'].replace(':', '')}.json"
            pending.write_text(json.dumps(record, indent=1) + "\n")
            batch = client.messages.batches.create(requests=chunk)
            pending.rename(self.batches / f"{batch.id}.json")
            sent.append(batch.id)
        return sent

    def _chunks(self, calls: list[str]) -> Iterator[list[dict[str, Any]]]:
        chunk: list[dict[str, Any]] = []
        size = 0
        for c in calls:
            request = {"custom_id": c, "params": self.spec.params(c)}
            n = len(json.dumps(request))
            if chunk and (size + n > MAX_BATCH_BYTES or len(chunk) >= MAX_BATCH_CALLS):
                yield chunk
                chunk, size = [], 0
            chunk.append(request)
            size += n
        yield chunk

    def fetch(self, client: Any) -> tuple[list[str], list[str]]:
        """Keep the responses of every batch that has ended: ``(fetched, still running)``."""
        self.check_frozen()
        fetched, running = [], []
        for batch_id in self.open_batches():
            if client.messages.batches.retrieve(batch_id).processing_status != "ended":
                running.append(batch_id)
                continue
            tmp = self.batches / f"{batch_id}.jsonl.part"
            with open(tmp, "w", encoding="utf-8") as f:
                for r in client.messages.batches.results(batch_id):
                    f.write(json.dumps(self._response(r, batch_id)) + "\n")
            tmp.rename(self.batches / f"{batch_id}.jsonl")
            fetched.append(batch_id)
        return fetched, running

    def _response(self, r: Any, batch_id: str) -> dict[str, Any]:
        out = {"call_id": r.custom_id, "batch_id": batch_id, "result": r.result.type, "model": None, "stop_reason": None,
               "usage": None, "text": None, "answer": None, "problems": []}
        if r.result.type != "succeeded":
            out["problems"] = [f"the call {r.result.type}"]
            return out
        msg = r.result.message
        cached = (getattr(msg.usage, "cache_creation_input_tokens", 0) or 0) + (
            getattr(msg.usage, "cache_read_input_tokens", 0) or 0)
        out.update(model=msg.model, stop_reason=msg.stop_reason,
                   usage={"input_tokens": msg.usage.input_tokens + cached, "output_tokens": msg.usage.output_tokens},
                   text="".join(b.text for b in msg.content if b.type == "text"))
        if msg.stop_reason != "end_turn":
            out["problems"] = [f"stopped early: {msg.stop_reason}"]
            return out
        try:
            out["answer"] = json.loads(out["text"])
        except json.JSONDecodeError:
            out["problems"] = ["not JSON"]
            return out
        out["problems"] = self.spec.problems(out["answer"])
        return out

    # -- the table ---------------------------------------------------------
    def table(self) -> pd.DataFrame:
        """One row per valid answer; a call with none is left out, not filled in."""
        prefix = self.spec.set_id.replace("-", "_")
        rows = []
        for c, answer in self.answers().items():
            u = self.spec.unit(c)
            rows.append({"stimulus_id": u.stimulus_id, "onset": u.onset, "offset": u.offset, "unit_id": u.unit_id,
                         "repeat": int(c.rsplit("__r", 1)[1]), **{f"{prefix}_{q}": answer[q] for q in self.spec.questions}})
        order = {u: i for i, u in enumerate(self.spec.units)}
        return pd.DataFrame(rows).sort_values(["unit_id", "repeat"], key=lambda s: s.map(order) if s.name == "unit_id" else s,
                                              ignore_index=True)

    def build(self, validation: str = "none", validation_note: str = "") -> Path:
        self.check_frozen()
        left, given_up = self.todo()
        if left or self.open_batches():
            raise RunError(f"{len(left)} calls have no answer yet; submit or fetch first")
        if not self.answers():
            raise RunError("no call has a valid answer")
        prefix = self.spec.set_id.replace("-", "_")
        usage = self.usage()
        return write_set(self.root, self.spec.set_id, self.spec.version, {"ratings": self.table()}, {
            "kind": "rated by a model", "title": self.spec.title,
            "model": self.spec.model, "models_served": sorted({r["model"] for r in self.responses() if r["model"]}),
            "effort": self.spec.effort, "repeats": self.spec.repeats, "spec_sha256": self.spec.sha256,
            "system": self.spec.system, "prompt": self.spec.prompt,
            "labels": {f"{prefix}_{q.id}": q.prompt for q in self.spec.questions.values()},
            "responses": os.path.relpath(self.batches, self.root), "batches": list(self.manifests()),
            "no_valid_answer": given_up,
            "tokens": {k: sum(u[k] for u in usage) for k in ("input_tokens", "output_tokens")},
            "cost_usd": round(self.spent(), 2), "prices_read": PRICES_READ,
        }, validation, validation_note)
