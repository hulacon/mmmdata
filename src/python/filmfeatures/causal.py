"""Causal links between film events, from narRaters ratings, staged as a film-feature set.

    python -m filmfeatures.causal --run <dir> --tag <method_model> --prompt-file <txt>
                                  [--licence-file <txt>] [--version X.Y.Z] [--validation provisional] [--dry-run]

narRaters (Xian Li, Chen lab; Lee & Chen 2022's measure) asks a language model which pairs of a story's
events are causally linked and keeps the pairs it rates above 4 (scale 5-10). ``--run`` is a directory a
rating driver laid out like this:

- ``event_key.csv``: ``stimulus_id``, ``level``, ``event``, ``onset``, ``offset``. Events are numbered from
  1 in the order narRaters saw them.
- ``data/3_story_events/<stimulus_id>_<level>_events.xlsx``: narRaters' input.
- ``output/causal_rated/<tag>/rep<N>/<stimulus_id>_<level>_causal-<tag>.xlsx``: its output, one directory per
  repeat run (``event_A_number``, ``event_B_number``, ``rating``, ``reasoning``).
- ``output/causal_rated/<tag>/rep<N>/run.json``: the command and narRaters version.
- ``ledger_rep<N>.jsonl``, optional: one line per API call, with the request settings the driver dropped
  (``dropped``) and the ``max_tokens`` it sent.

Two tables per level:

- ``links_<level>``: one row per event pair that any run linked. ``causal_n_runs`` says how many runs did,
  and ``causal_rating`` is the mean rating over those runs.
- ``events_<level>``: one row per event, with its degree (links touching it) and weighted degree (summed
  ratings), each averaged over runs and z-scored within the film. A film whose degrees are all equal has no
  z: the cell is empty, and the sidecar says so (``undefined``).

The input and output workbooks go into the set unchanged under ``_native/narraters/``, for narRaters users.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import VALIDATION, sha256_file, write_set

NAME, VERSION = "causal-links", "0.1.0"
LEVELS = ("segc", "segb")

LABELS = {
    "links": {
        "causal_event_a": "Earlier event of the pair (`causal_event` in the events table)",
        "causal_event_b": "Later event of the pair",
        "causal_n_runs": "Runs, of all repeats, that rated the pair above 4",
        "causal_rating": "Causal-link rating (5-10) averaged over the runs that linked the pair",
    },
    "events": {
        "causal_event": "Event number, from 1 in onset order, as narRaters saw the events",
        "causal_degree": "Links touching the event, averaged over runs",
        "causal_weighted_degree": "Summed ratings of the links touching the event, averaged over runs",
        "causal_degree_z": "causal_degree z-scored within the film (population SD)",
        "causal_weighted_degree_z": "causal_weighted_degree z-scored within the film (population SD)",
    },
}

#: What ``filmfeatures.release`` needs to publish this set under Contract B.
CONTRACT = {
    "stem": "causal",
    "labels": {
        "default": {"interpretability": "nameable", "derivation": "formula-on-model"},
        "columns": {
            "causal_event": {"derivation": "bookkeeping"},
            "causal_event_a": {"derivation": "bookkeeping"},
            "causal_event_b": {"derivation": "bookkeeping"},
            "causal_n_runs": {"derivation": "bookkeeping"},
            "causal_rating": {"derivation": "zero-shot"},
        },
    },
    "derived_from_model": True,  # derived_from = the rating model's checkpoint, from the staged meta
    "windows": {},
    "nulls": {c: {"means": "undefined", "when": "every event of the film has the same degree, so there is no spread "
                                                "to z-score against"}
              for c in ("causal_degree_z", "causal_weighted_degree_z")},
    "generated_by": [
        {"Name": "mmmdata filmfeatures", "CodeURL": "https://github.com/hulacon/mmmdata",
         "Description": "Film feature sets calculated or rated outside the *2psy suite "
                        "(src/python/filmfeatures), released with filmfeatures.release"},
        {"Name": "narRaters", "CodeURL": "https://github.com/xianNeuro/narRaters",
         "Description": "Causal-link ratings between narrative events (Chen lab)",
         "License": "NarRaters Research and Non-Commercial License"},
    ],
}


def tables(key: pd.DataFrame, runs: list[dict[tuple[str, str], pd.DataFrame]],
           dropped: dict | None = None) -> dict[str, pd.DataFrame]:
    """``key`` as in ``event_key.csv``; ``runs[i][(stimulus_id, level)]`` = that run's rated pairs.

    A pair is unordered. A run that rates an event with itself, or one pair twice (both orders), says
    nothing more about two events: the self-pair is dropped and the pair counted once, at its higher
    rating. ``dropped``, when given, collects how many of each, per level.
    """
    out = {}
    dropped = {} if dropped is None else dropped
    for level in LEVELS:
        k = key[key.level == level].sort_values(["stimulus_id", "event"]).reset_index(drop=True)
        if k.empty:
            continue
        pairs, deg, wdeg = {}, np.zeros((len(runs), len(k))), np.zeros((len(runs), len(k)))
        row = {(f, e): i for i, (f, e) in enumerate(zip(k.stimulus_id, k.event))}
        for r, run in enumerate(runs):
            for f in k.stimulus_id.unique():
                x = run.get((f, level))
                if x is None:
                    raise FileNotFoundError(f"run {r + 1} has no ratings for {f} {level}")
                seen = {}
                for a, b, rating in zip(x.event_A_number, x.event_B_number, x.rating):
                    a, b = sorted((int(a), int(b)))
                    if (f, a) not in row or (f, b) not in row:
                        raise ValueError(f"run {r + 1}, {f} {level}: pair ({a}, {b}) is not two events of the key")
                    d = dropped.setdefault(level, {"self_pairs": 0, "repeated_pairs": 0})
                    if a == b:
                        d["self_pairs"] += 1
                    elif (a, b) in seen:
                        d["repeated_pairs"] += 1
                        seen[(a, b)] = max(seen[(a, b)], float(rating))
                    else:
                        seen[(a, b)] = float(rating)
                for (a, b), rating in seen.items():
                    pairs.setdefault((f, a, b), []).append(rating)
                    for e in (a, b):
                        deg[r, row[(f, e)]] += 1
                        wdeg[r, row[(f, e)]] += rating
        links = pd.DataFrame([dict(stimulus_id=f, causal_event_a=a, causal_event_b=b, causal_n_runs=len(v),
                                   causal_rating=float(np.mean(v))) for (f, a, b), v in sorted(pairs.items())],
                             columns=["stimulus_id", "causal_event_a", "causal_event_b", "causal_n_runs",
                                      "causal_rating"])
        ev = k[["stimulus_id", "onset", "offset", "event"]].rename(columns={"event": "causal_event"})
        ev["causal_degree"] = deg.mean(0)
        ev["causal_weighted_degree"] = wdeg.mean(0)
        for c in ("causal_degree", "causal_weighted_degree"):
            g = ev.groupby("stimulus_id")[c]
            sd = g.transform(lambda d: d.std(ddof=0))
            ev[f"{c}_z"] = ((ev[c] - g.transform("mean")) / sd).where(sd > 0)
        out[f"links_{level}"], out[f"events_{level}"] = links, ev
    return out


def read_run(run: Path, tag: str) -> tuple[pd.DataFrame, list[dict], list[Path], dict]:
    key = pd.read_csv(run / "event_key.csv")
    reps = sorted((run / "output/causal_rated" / tag).glob("rep*"), key=lambda p: int(p.name[3:]))
    if not reps:
        raise FileNotFoundError(f"no rep*/ under {run / 'output/causal_rated' / tag}")
    runs, files = [], []
    pat = re.compile(rf"^(.+)_({'|'.join(LEVELS)})_causal-{re.escape(tag)}\.xlsx$")
    for d in reps:
        got = {}
        for f in sorted(d.glob("*.xlsx")):
            m = pat.match(f.name)
            if m:
                got[(m[1], m[2])] = pd.read_excel(f)
                files.append(f)
        runs.append(got)
    info = {"reps": [d.name for d in reps], "runs": []}
    for d in reps:
        rj = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        info["runs"].append({"rep": d.name, "cmd": rj.get("cmd"), "narraters": rj.get("narraters")})
    dropped, max_tokens, models, calls = set(), set(), set(), 0
    for d in reps:
        led = run / f"ledger_{d.name}.jsonl"
        for line in led.read_text().splitlines() if led.exists() else []:
            j = json.loads(line)
            calls += 1
            dropped.update(j.get("dropped") or [])
            max_tokens.add(j.get("max_tokens"))
            models.add(j.get("model"))
    info["ledger"] = {"calls": calls, "dropped": sorted(dropped), "max_tokens": sorted(m for m in max_tokens if m),
                      "models": sorted(m for m in models if m)}
    return key, runs, files, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m filmfeatures.causal", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="the rating driver's run directory")
    ap.add_argument("--tag", required=True, help="output tag, <method>_<model> (e.g. api_<model id>)")
    ap.add_argument("--prompt-file", type=Path, required=True, help="the prompt text narRaters loaded")
    ap.add_argument("--licence-file", type=Path, help="narRaters' licence text, copied beside its files")
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--validation", choices=VALIDATION, default="provisional")
    ap.add_argument("--validation-note", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    key, runs, files, info = read_run(args.run, args.tag)
    dropped = {}
    tabs = tables(key, runs, dropped)
    model = info["ledger"]["models"][0] if len(info["ledger"]["models"]) == 1 else args.tag.split("_", 1)[-1]
    tool_version = next((v.split(":", 1)[1].strip() for r in info["runs"] for v in (r["narraters"] or [])
                         if v.startswith("Version:")), "unknown")
    native = {f"narraters/causal_rated/{args.tag}/{f.parent.name}/{f.name}": f for f in files}
    for f in sorted((args.run / "data/3_story_events").glob("*_events.xlsx")):
        native[f"narraters/3_story_events/{f.name}"] = f
    if args.licence_file:
        native["narraters/LICENSE.txt"] = args.licence_file
    meta = {
        "kind": "rated",
        "labels": {t: LABELS[t.split("_")[0]] for t in tabs},
        "model": {"checkpoint": model,
                  "prompt": {"id": args.prompt_file.stem, "version": f"narRaters {tool_version}",
                             "sha256": sha256_file(args.prompt_file)},
                  "params": {"sent": {"max_tokens": info["ledger"]["max_tokens"]},
                             "dropped": info["ledger"]["dropped"],
                             "note": "narRaters asks for temperature 0; the model rejects sampling settings, so the "
                                     "driver dropped them (listed in `dropped`)"},
                  "keep_rule": "pairs rated above 4 (narRaters' own threshold); self-pairs dropped, a pair rated "
                               "twice in one run counted once at its higher rating",
                  "dropped_pairs": dropped},
        "native_outputs": [{"path": "_native/narraters/", "format": "xlsx", "tool": "narRaters",
                            "tool_version": tool_version,
                            "licence": "NarRaters Research and Non-Commercial License"}],
        "inputs": {"run": str(args.run), "tag": args.tag, "reps": info["reps"], "calls": info["ledger"]["calls"],
                   "event_key_sha256": sha256_file(args.run / "event_key.csv")},
        "runs": info["runs"],
    }
    if args.dry_run:
        for t, df in tabs.items():
            print(f"{t}: {len(df)} rows, {df.stimulus_id.nunique()} films")
        print(f"{len(native)} native files; model {model}; narRaters {tool_version}; dropped settings "
              f"{info['ledger']['dropped']}; dropped pairs {dropped}")
        return 0
    from core.config import load_config
    root = load_config()["paths"]["film_features_dir"]
    print(write_set(root, NAME, args.version, tabs, meta, args.validation, args.validation_note, native=native))
    return 0


if __name__ == "__main__":
    sys.exit(main())
