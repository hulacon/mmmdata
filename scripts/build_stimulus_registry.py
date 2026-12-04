#!/usr/bin/env python3
"""
Build the dataset-owned stimulus_id registry (Contract A/B, contracts §4.2).

Writes one TSV per stimulus set into <bids_root>/stimuli/stimulus_registry/,
giving every stimulus one canonical `stimulus_id` and resolving every naming
convention in use (video/cue/annotation stems for movies, image filenames for
shared1000, word×voice audio for twp1000). Consumers (psytwill, the catalog
stimulus tier, agent tools) validate against these tables and never invent ids.

stimulus_id conventions (ratified 2026-08-17, workbench/stimulus-registry):
- movies:     kebab-case normalized title, leading article dropped
              ("adventure-time", "queen-of-basketball", "table-7")
- shared1000: image filename stem ("shared0001_nsd02951") — matches the
              §4.1 extractor default
- twp1000:    the word itself; voice is a reserved column on events/features

events→id rules (verified against all sub-03/04/05 events, 2026-08-17; NAT rule revised 2026-10-06):
- TB/FIN image trials:  events.mmmId  → shared1000.tsv mmmId
- TB/FIN word trials:   (events.word, events.voice) → twp1000.tsv + voice
- NAT trials:           events.stimulus_id → movies.tsv; events.movie_name is
                        the canonical spelling (the converters resolve source
                        titles through the declared TITLE_VARIANTS)

Usage:
    python build_stimulus_registry.py                # write all three TSVs
    python build_stimulus_registry.py --check        # exit 1 if on-disk TSVs differ
    python build_stimulus_registry.py --validate-events  # assert every events
                                                     # reference resolves
"""

import argparse
import csv
import io
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — use config if importable, else fall back to well-known path
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent

if str(_REPO_ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))
try:
    from core.config import load_config
    _config = load_config(config_dir=_REPO_ROOT / "config")
    BIDS_ROOT = Path(_config["paths"]["bids_project_dir"])
    STIMFEAT_ENV = _config["paths"].get("stimfeat_env")
except Exception:
    BIDS_ROOT = Path("/gpfs/projects/hulacon/shared/mmmdata")
    STIMFEAT_ENV = None

STIM_DIR = BIDS_ROOT / "stimuli"
REGISTRY_DIR = STIM_DIR / "stimulus_registry"
VOICES = ("echo", "nova", "onyx", "shimmer")

VIDEO_AFFIX = "_trimmed_normalized_filtered"
ANNOT_RE = re.compile(r"_annotation_master_[A-Z]+$")

# Movies present in the annotation tree but never shown in the experiment.
UNUSED_ANNOTATIONS = {"migration", "paddington"}
# Known gaps that should warn, not fail.
KNOWN_MISSING_ANNOTATIONS: set[str] = set()

# Annotations filed under the *source film* rather than the clip title. The
# token matcher cannot find these and must not try: "Finder's Fee" and "Fargo"
# share no token, and any matcher loose enough to join them would join things
# that are genuinely different films.
#
# finders-fee is a scene from Fargo -- Jerry pitching Wade and Stan, and the
# SEG-C text quotes the line the clip is named for ("What kind of finder's fee
# were you looking for?"). This file was read as a fourth unused annotation for
# a film never shown, while the registry separately recorded finders-fee as
# having no annotation at all; the two statements sat four lines apart here and
# in the generated README. Confirmed by content, not by title: the annotation's
# last SEG-C ends at 3.31 (m.ss) = 211 s, which is finders-fee's registry
# duration_s exactly, and the 23 SEG-C segments match the annotator's master
# sheet row for row.
ANNOTATION_ALIASES = {"finders-fee": "Fargo_annotation_master_SL.xlsx"}

# Every other spelling of a movie title the PsychoPy CSVs use, keyed by the
# canonical movie_name. This is the closed set behind movie_name_variants: the
# NAT converters resolve source titles through it and write the canonical name,
# so events stop carrying variants. It is declared rather than read off the
# events because, once the converters normalise, the events no longer show
# which spellings the sources use. A spelling found in events or sources that
# is not here is an error. Declare it; never edit events to match.
TITLE_VARIANTS = {"From Dad To Son": ("From Dad to Son",)}


def norm_tokens(title: str) -> list[str]:
    """Normalize a movie title or file stem to comparable tokens."""
    s = unicodedata.normalize("NFKD", title).lower().replace("&", " and ")
    s = re.sub(r"[’']", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    toks = []
    for t in s.split():
        if t == "s" and toks:  # possessive split by punctuation ("miner s")
            toks[-1] += "s"
        elif t not in {"the", "a", "an", "of"}:
            toks.append(t)
    return toks


def slug(title: str) -> str:
    return "-".join(norm_tokens(title))


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match_file(name_toks: list[str], pool: dict[str, list[str]], kind: str,
               title: str) -> str | None:
    """Resolve a title against a {filename: tokens} pool.

    Exact token match wins; else one token list being a prefix of the other;
    else subset. Ambiguity is an error — the registry must be deterministic.
    """
    hits = []
    for fname, toks in pool.items():
        if toks == name_toks:
            hits.append((3, fname))
        elif toks[: len(name_toks)] == name_toks or name_toks[: len(toks)] == toks:
            hits.append((2, fname))
        elif set(name_toks) <= set(toks) or set(toks) <= set(name_toks):
            hits.append((1, fname))
    if not hits:
        return None
    best = max(score for score, _ in hits)
    top = sorted(fname for score, fname in hits if score == best)
    if len(top) > 1:
        sys.exit(f"ERROR: {kind} match for '{title}' is ambiguous: {top}. "
                 f"Fix: disambiguate the filenames or extend norm_tokens().")
    return top[0]


# ---------------------------------------------------------------------------
# Per-set builders — each returns (header, rows) with rows fully validated
# ---------------------------------------------------------------------------

def _present(value) -> str:
    """A cell's value, or "" when it is empty or BIDS n/a."""
    v = (value or "").strip()
    return "" if v.lower() in {"n/a", "nan"} else v


def scan_nat_events() -> tuple[Counter, dict]:
    """Collect movie_name spellings (with counts) and movie_length values."""
    counts = Counter()
    durations = defaultdict(set)
    events = sorted(BIDS_ROOT.glob("sub-*/ses-*/func/*task-NAT*_events.tsv"))
    if not events:
        sys.exit(f"ERROR: no NAT events files under {BIDS_ROOT}. "
                 f"Fix: check bids_project_dir in config/base.toml.")
    for path in events:
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                name = _present(row.get("movie_name"))
                if not name:
                    continue
                counts[name] += 1
                length = _present(row.get("movie_length"))
                if length:
                    durations[name.lower()].add(float(length))
    return counts, durations


# The movie schedule was authored in Google Sheets, so its exported name
# carries spaces. Accept the tool-safe spelling too, so de-spacing the file
# (staleness-audit 2026-08 section 4) does not have to be atomic with this code.
MOVIE_SCHEDULE_NAMES = ("MMM_movies_Sheet1.csv", "MMM movies - Sheet1.csv")


def movie_schedule_path(mov: Path) -> Path:
    """First existing movie-schedule CSV, tool-safe spelling preferred."""
    for name in MOVIE_SCHEDULE_NAMES:
        candidate = mov / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No movie schedule in {mov}. Expected one of "
        f"{', '.join(MOVIE_SCHEDULE_NAMES)}; export the Google Sheet there.")


def video_seconds(path: Path) -> str:
    """A video file's container duration, as ffprobe prints it (seconds).

    The string is kept verbatim so a rebuild reproduces the table byte for
    byte. ffprobe comes from the stimfeat env named in the mmmdata config.
    """
    if not STIMFEAT_ENV:
        sys.exit("ERROR: no paths.stimfeat_env in the mmmdata config, so there is "
                 "no ffprobe to measure the movie files with. Fix: set it in "
                 "config/base.toml or local.toml.")
    ffprobe = Path(STIMFEAT_ENV) / "bin" / "ffprobe"
    if not ffprobe.exists():
        sys.exit(f"ERROR: ffprobe not found at {ffprobe}. Fix: point "
                 f"paths.stimfeat_env at an env that has it.")
    out = subprocess.run(
        [str(ffprobe), "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout.strip()
    float(out)  # a non-number is an error here, not a cell
    return out


def build_movies() -> tuple[list[str], list[list[str]]]:
    mov = STIM_DIR / "movies"
    videos = {f.name: norm_tokens(f.stem.replace(VIDEO_AFFIX, ""))
              for f in (mov / "movie_files").iterdir()}
    cues = {f.name: norm_tokens(f.stem.replace("_cue", ""))
            for f in (mov / "movie_cues").iterdir()}
    annots = {f.name: norm_tokens(ANNOT_RE.sub("", f.stem))
              for f in (mov / "movie_annotations").glob("*.xlsx")}

    styles = {}
    for row in read_csv_rows(movie_schedule_path(mov)):
        name, style = (row.get("Movie name") or "").strip(), (row.get("Movie style") or "").strip()
        if name and style:
            styles.setdefault(name.lower(), style)

    counts, durations = scan_nat_events()
    by_key = defaultdict(list)
    for name, n in counts.items():
        by_key[name.lower()].append((n, name))

    declared = {c.lower(): c for c in TITLE_VARIANTS}
    rows = []
    for key in sorted(by_key):
        spellings = {name for _, name in by_key[key]}
        canonical = declared.get(key)
        if canonical is None:
            if len(spellings) > 1:
                sys.exit(f"ERROR: events spell one film {len(spellings)} ways: "
                         f"{sorted(spellings)}. Fix: declare the canonical name "
                         f"and its variants in TITLE_VARIANTS.")
            canonical = spellings.pop()
        else:
            undeclared = spellings - {canonical, *TITLE_VARIANTS[canonical]}
            if undeclared:
                sys.exit(f"ERROR: undeclared spelling(s) of '{canonical}' in events: "
                         f"{sorted(undeclared)}. Fix: add them to TITLE_VARIANTS.")
        toks = norm_tokens(canonical)
        video = match_file(toks, videos, "video", canonical)
        cue = match_file(toks, cues, "cue", canonical)
        sid = slug(canonical)
        # An alias wins over matching: it exists precisely for the clip whose
        # annotation is filed under a title the matcher cannot reach.
        annot = ANNOTATION_ALIASES.get(sid) or match_file(
            toks, annots, "annotation", canonical)
        for kind, val in (("video", video), ("cue", cue)):
            if val is None:
                sys.exit(f"ERROR: no {kind} file matches '{canonical}'. "
                         f"Fix: add the file or record it as a known gap.")
        if sid in ANNOTATION_ALIASES and annot not in annots:
            sys.exit(f"ERROR: ANNOTATION_ALIASES maps '{sid}' to '{annot}', which is "
                     f"not in movie_annotations/. Fix: correct the alias or restore "
                     f"the file.")
        if annot is None:
            if sid not in KNOWN_MISSING_ANNOTATIONS:
                sys.exit(f"ERROR: no annotation matches '{canonical}' and it is "
                         f"not in KNOWN_MISSING_ANNOTATIONS.")
            print(f"  warning: '{canonical}' has no annotation file (known gap)")
        dur = sorted(durations[key])
        if len(dur) != 1:
            sys.exit(f"ERROR: conflicting movie_length for '{canonical}': {dur}.")
        if key not in styles:
            sys.exit(f"ERROR: '{canonical}' missing from the movies sheet.")
        rows.append([sid, canonical, "|".join(TITLE_VARIANTS.get(canonical, ())),
                     f"movie_files/{video}", f"movie_cues/{cue}",
                     f"movie_annotations/{annot}" if annot else "",
                     styles[key], f"{dur[0]:g}",
                     video_seconds(mov / "movie_files" / video)])

    unmatched = set(annots) - {r[5].split("/", 1)[1] for r in rows if r[5]}
    unexpected = {f for f in unmatched
                  if not set(norm_tokens(ANNOT_RE.sub("", Path(f).stem))) & UNUSED_ANNOTATIONS}
    if unexpected:
        sys.exit(f"ERROR: annotation files match no movie and are not known-unused: "
                 f"{sorted(unexpected)}")

    header = ["stimulus_id", "movie_name", "movie_name_variants", "video_file",
              "cue_file", "annotation_file", "style", "duration_s", "file_s"]
    return header, rows


def build_shared1000() -> tuple[list[str], list[list[str]]]:
    root = STIM_DIR / "shared1000"
    rows = []
    for row in read_csv_rows(root / "shared1000.csv"):
        fname = row["fileNames"]
        if not (root / "images" / fname).exists():
            sys.exit(f"ERROR: shared1000 image missing on disk: images/{fname}")
        rows.append([Path(fname).stem, f"images/{fname}", row["mmmId"],
                     row["nsdId"], row["cocoId"], row["cocoSplit"]])
    if len(rows) != 1000:
        sys.exit(f"ERROR: shared1000.csv has {len(rows)} rows, expected 1000.")
    for col, idx in (("stimulus_id", 0), ("mmmId", 2)):
        vals = [r[idx] for r in rows]
        if len(set(vals)) != len(vals):
            sys.exit(f"ERROR: duplicate {col} values in shared1000.")
    rows.sort(key=lambda r: int(r[2]))
    header = ["stimulus_id", "image_file", "mmmId", "nsdId", "cocoId", "cocoSplit"]
    return header, rows


def presented_voice_map() -> dict[str, str]:
    """The word -> voice assignment the experiment actually used.

    All four voice recordings exist for every word, but only ONE is ever
    presented, and the assignment is FROZEN across subjects -- it is not
    re-randomised per participant, and it is not derivable from `itmno`.
    That is a design fact recorded nowhere in `stimuli/`: it survives only in
    the events files. Deriving it here is what makes it declared rather than
    re-inferred by every consumer that needs it.

    The one-voice-per-word invariant is ASSERTED, not assumed. If a future
    subject is presented a word in a second voice, this exits rather than
    silently picking a winner -- at which point `presented_voice` is the wrong
    shape for the design and the column must become per-subject.
    """
    seen = defaultdict(set)
    for path in sorted(BIDS_ROOT.glob("sub-*/ses-*/func/*_events.tsv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                word = (row.get("word") or "").strip()
                voice = (row.get("voice") or "").strip()
                if not word or not voice:
                    continue
                if word.lower() in {"n/a", "nan"} or voice.lower() in {"n/a", "nan"}:
                    continue
                seen[word].add(voice)
    conflicts = {w: sorted(v) for w, v in seen.items() if len(v) > 1}
    if conflicts:
        for w, v in sorted(conflicts.items())[:10]:
            print(f"CONFLICT: '{w}' presented in {v}")
        sys.exit(f"ERROR: {len(conflicts)} words presented in more than one "
                 f"voice. The frozen word->voice assignment no longer holds, "
                 f"so `presented_voice` cannot be a single column.")
    return {w: next(iter(v)) for w, v in seen.items()}


def build_twp1000() -> tuple[list[str], list[list[str]]]:
    root = STIM_DIR / "twp1000"
    presented = presented_voice_map()
    rows = []
    for row in read_csv_rows(root / "twp1000.csv"):
        word, itmno = row["word"], row["itmno"]
        files = []
        for voice in VOICES:
            rel = f"{voice}/{word}_{voice}.mp3"
            if not (root / rel).exists():
                sys.exit(f"ERROR: twp1000 audio missing on disk: {rel}")
            files.append(rel)
        rows.append([word, itmno] + files + [presented.get(word, "")])
    if len(rows) != 1000:
        sys.exit(f"ERROR: twp1000.csv has {len(rows)} rows, expected 1000.")
    words = [r[0] for r in rows]
    if len(set(words)) != len(words):
        sys.exit("ERROR: duplicate words in twp1000.")
    n_presented = sum(1 for r in rows if r[-1])
    print(f"  twp1000: {n_presented}/1000 words have a presented voice "
          f"({len(VOICES) * 1000 - n_presented} of the {len(VOICES) * 1000} "
          f"recordings are never heard by anyone)")
    rows.sort(key=lambda r: int(r[1]))
    header = ["stimulus_id", "itmno"] + [f"audio_file_{v}" for v in VOICES] + ["presented_voice"]
    return header, rows


BUILDERS = {"movies": build_movies, "shared1000": build_shared1000,
            "twp1000": build_twp1000}


def render(header: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Events validation — the charter's settle condition, runnable on demand
# ---------------------------------------------------------------------------

def validate_events(tables: dict[str, str], root: Path = BIDS_ROOT) -> None:
    """Assert every stimulus-bearing events row resolves to a registry row.

    NAT rows must carry the canonical movie_name exactly (a declared variant
    is a converter that skipped the registry), and a stimulus_id, where the
    file has one, must be that movie's.
    """
    def col(table, name):
        lines = tables[table].splitlines()
        idx = lines[0].split("\t").index(name)
        return [ln.split("\t")[idx] for ln in lines[1:]]

    movie_ids = dict(zip(col("movies", "movie_name"), col("movies", "stimulus_id")))
    mmm_ids = set(col("shared1000", "mmmId"))
    words = set(col("twp1000", "stimulus_id"))

    def cell(row, key):
        v = (row.get(key) or "").strip()
        return "" if v.lower() in {"n/a", "nan"} else v

    bad = defaultdict(int)
    n_files = n_rows = 0
    for path in sorted(Path(root).glob("sub-*/ses-*/func/*_events.tsv")):
        n_files += 1
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                name = cell(row, "movie_name")
                if name:
                    n_rows += 1
                    if name not in movie_ids:
                        bad[f"movie_name '{name}' (not a canonical movie_name)"] += 1
                    sid = cell(row, "stimulus_id")
                    if sid and sid != movie_ids.get(name):
                        bad[f"stimulus_id '{sid}' for movie_name '{name}'"] += 1
                mmm = cell(row, "mmmId")
                if mmm:
                    n_rows += 1
                    if str(int(float(mmm))) not in mmm_ids:
                        bad[f"mmmId {mmm}"] += 1
                word = cell(row, "word")
                if word:
                    n_rows += 1
                    if word not in words:
                        bad[f"word '{word}'"] += 1
                    voice = cell(row, "voice")
                    if voice and voice not in VOICES:
                        bad[f"voice '{voice}'"] += 1
    if bad:
        for ref, n in sorted(bad.items()):
            print(f"UNRESOLVED: {ref} ({n} rows)")
        sys.exit(f"ERROR: {sum(bad.values())} events references do not resolve.")
    print(f"events validation OK: {n_rows} stimulus references across "
          f"{n_files} events files all resolve")


README = """\
# Stimulus registry

Dataset-owned canonical `stimulus_id` tables for the three stimulus sets
(constellation contracts §4.2). One TSV per set; consumers (psytwill, the
catalog stimulus tier, agent tools) validate against these tables and never
invent ids. Generated by `code/mmmdata/scripts/build_stimulus_registry.py` —
edit that script, not these files (`--check` compares, `--validate-events`
asserts every events reference resolves).

| Table | stimulus_id | Rows |
|---|---|---|
| `movies.tsv` | kebab-case normalized title, leading article dropped (`adventure-time`, `table-7`) | {movies} |
| `shared1000.tsv` | image filename stem (`shared0001_nsd02951`) | {shared1000} |
| `twp1000.tsv` | the word itself; voice is a reserved column | {twp1000} |

File-path columns are relative to the set's directory under `stimuli/`.

In `movies.tsv`, `duration_s` is the task's routine length for the film
(`mov_len` in the movie spreadsheet, the `movie_length` events column), and
`file_s` is the video file's own length (ffprobe). They differ: a film whose
file is shorter than its routine ended early and the screen stayed blank for
the rest. What was shown is the shorter of the two, and that is the NATencoding
`movie` event's `duration`; the routine's is in `routine_duration`.

## events→id rules (verified against all sub-03/04/05 events, 2026-08-17; NAT rule revised 2026-10-06)

- **TB/FIN image trials:** `events.mmmId` → `shared1000.tsv` `mmmId`.
- **TB/FIN word trials:** `(events.word, events.voice)` → `twp1000.tsv` row
  + voice column; `events.itmno` is a redundant join check.
- **NAT trials:** `events.stimulus_id` → `movies.tsv`; `events.movie_name`
  is the canonical spelling. `movie_name_variants` lists the declared source
  spellings the converters accept (`TITLE_VARIANTS` in the generator);
  consumers should not need it.

## Known gaps

- Every movie has an annotation file. `finders-fee`'s is filed under the source
  film's title (`Fargo_annotation_master_SL.xlsx`) because the clip is a scene
  from Fargo; the registry resolves it by an explicit alias, not by matching.
- Two annotation files cover movies never shown in the experiment and are
  deliberately absent from the registry: Migration, Paddington.
- `body-double`'s file is 171 s against a 267 s routine: participants saw
  171 s of film and then a blank screen. Its annotation stops at 171 s too, so
  it covers everything that was shown.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--check", action="store_true",
                        help="compare regenerated tables to the on-disk TSVs; "
                             "exit 1 on any difference, write nothing")
    parser.add_argument("--validate-events", action="store_true",
                        help="assert every events stimulus reference resolves "
                             "against the regenerated tables")
    parser.add_argument("--events-root", type=Path, default=BIDS_ROOT,
                        help="tree whose sub-*/ses-*/func events --validate-events "
                             "reads (default: the BIDS root)")
    args = parser.parse_args()

    tables = {}
    for name, builder in BUILDERS.items():
        print(f"building {name}...")
        tables[name] = render(*builder())
    counts = {name: len(content.splitlines()) - 1 for name, content in tables.items()}
    outputs = dict(tables)
    outputs["README.md"] = README.format(**counts)

    if args.validate_events:
        validate_events(tables, args.events_root)
    if args.check:
        stale = []
        for name, content in outputs.items():
            path = REGISTRY_DIR / (name if name.endswith(".md") else f"{name}.tsv")
            if not path.exists() or path.read_text() != content:
                stale.append(str(path))
        if stale:
            sys.exit(f"ERROR: registry out of date: {stale}. "
                     f"Fix: rerun {Path(__file__).name} without --check.")
        print(f"check OK: {len(outputs)} files match {REGISTRY_DIR}")
        return

    REGISTRY_DIR.mkdir(exist_ok=True)
    for name, content in outputs.items():
        path = REGISTRY_DIR / (name if name.endswith(".md") else f"{name}.tsv")
        path.write_text(content)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
