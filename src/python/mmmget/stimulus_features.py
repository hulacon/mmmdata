"""features(): stimulus features for stimuli, or for a run's stimulus events.

The feature store is the Contract B surface: psytwill's aggregate tables of
the viz2psy / aud2psy / word2psy outputs, one long-format parquet per
*group* (a stimulus set × source × granularity, e.g. ``shared1000_image``,
``movies_frames``, ``twp1000_word_chunks``) with a ``.meta.json`` sidecar.
Only extractor features are served: derived psytwill spaces
(``*_psytwill_space_*`` groups) are refused.

Grains (the row unit of the result):

``item``
    One row per stimulus, or per stimulus × coordinate (frame ``time``,
    ``chunk_idx``, ``word_idx``) for a time-resolved or text group: the
    store's own rows, pivoted wide, nothing aggregated. No run, no clock.
``trial``
    One row per stimulus event of a run, keeping the event's own onset
    (stimulus time). Only for features with one value per stimulus: a
    time-resolved feature would need a per-trial aggregate, which is a
    modelling choice mmmget does not make for you.
``TR``
    One row per BOLD volume of a run: the mean of the run's 0.5 s feature
    grid over each volume's span, **HRF-shifted by default** onto the BOLD
    clock. The stimulus side moves ``d`` TRs later (``d`` = the standard
    shift, ``[mmmget] hrf_shift_s``, 4.5 s = 3 TRs at TR 1.5 s); brain data
    is never moved. Every feature column names its delay (``clip_000@d3``),
    and ``delays=`` without the standard one (``0`` for unshifted) is
    recorded as non-standard. A delay set that contains it (an FIR such as
    ``[3, 4, 5]``) is standard: the standard shift is one of its columns.
    Placement follows psytwill compose (the rules the ``stimuli_features/
    {tb,nat}`` trees were built with) and, for film transcript words, the
    encoding harness (``stimuli.film_words``); see :mod:`mmmget._tr`. The
    grid is built on request from the store and the events file, so it
    always reflects what the store holds now.

Which stimulus an event presented follows its ``trial_type``
(:data:`PRESENTED`), never whichever id column is filled in: a word-cued
retrieval row also carries the paired image's ``mmmId``, and that image was
not on screen. The joins are the stimulus registry's
(``stimuli/stimulus_registry/README.md``): images by ``mmmId``, words by the
word itself (in the voice the registry says was presented), films by
``stimulus_id``. A film's cue image is stored under its cue file's stem
(the registry's ``cue_file``), and the result reports the film's
``stimulus_id``. An event that should resolve and does not is an error.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from . import _config, _tr
from .errors import SourceNotConfigured
from .provenance import record

GRAINS = ("item", "trial", "TR")

#: Coordinate columns a group may carry beside ``stimulus_id``.
COORDS = ("voice", "time", "onset", "offset", "chunk_idx", "word_idx")

#: Groups holding derived psytwill spaces, which features() does not serve.
DERIVED_MARK = "_psytwill_space"

#: Dataset-relative location of the stimulus registry.
REGISTRY_DIR = Path("stimuli") / "stimulus_registry"

#: The standard HRF shift, in seconds, when ``[mmmget] hrf_shift_s`` is not
#: set: 4.5 s, a priori and confirmed by the films' auditory envelope (peak
#: lag 3 TRs in every subject x session cell; mmmget decision F9).
HRF_SHIFT_S = 4.5

#: Groups whose rows are film transcript words or chunks with no timing of
#: their own: the TR grain times them from the ASR words (stimuli.film_words).
FILM_TRANSCRIPT_GROUPS = {"movies_transcript_words": "word_idx",
                          "movies_transcript_chunks": "chunk_idx"}


@dataclasses.dataclass(frozen=True)
class Presented:
    """What an event of one ``trial_type`` put in front of the participant."""

    stimulus_set: str
    #: ``"cue"`` reads only the set's cue groups (``movies_cue*``),
    #: ``"content"`` every other group of the set, ``None`` any group.
    kind: Optional[str] = None


#: trial_type -> the stimulus it presented. Event types not listed here
#: (``rest``, ``fixation``, ``title``, ``math``, ``recall``, ``prompt``, ...)
#: present no stimulus from a registered set; ``recall`` names the film being
#: recalled, which was not on screen.
PRESENTED: dict[str, Presented] = {
    "image": Presented("shared1000"),
    "word": Presented("twp1000"),
    "movie": Presented("movies", "content"),
    "cue": Presented("movies", "cue"),
}


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------

def store_dir() -> Path:
    """The feature store: ``[mmmget] stimulus_features_dir``, else
    ``<paths.output_dir>/stimuli_features/psytwill``.

    Config-keyed, not a ``files()`` query: the store is one parquet per
    feature group, keyed by group name and stimulus id, with no BIDS entities
    for the catalog to index (Contract B, not A)."""
    cfg = _config.config()
    override = _config.mmmget_section(cfg).get("stimulus_features_dir")
    path = Path(override) if override else (
        Path(cfg["paths"]["output_dir"]) / "stimuli_features" / "psytwill")
    if not path.is_dir():
        raise SourceNotConfigured(
            f"no stimulus feature store at {path}; set [mmmget] "
            "stimulus_features_dir, or paths.output_dir, in the mmmdata config")
    return path


def _set_of(group: str) -> str:
    return group.split("_", 1)[0]


def _kind_ok(group: str, kind: Optional[str]) -> bool:
    if kind is None:
        return True
    is_cue = group.split("_", 1)[1].startswith("cue") if "_" in group else False
    return is_cue if kind == "cue" else not is_cue


def groups(stimulus_set: Optional[str] = None) -> list[str]:
    """Feature groups in the store, optionally for one stimulus set.

    Derived psytwill-space groups are listed by :func:`derived_groups`, not
    here.
    """
    names = sorted(p.name.removesuffix("_features.parquet")
                   for p in store_dir().glob("*_features.parquet"))
    return [g for g in names if DERIVED_MARK not in g
            and (stimulus_set is None or _set_of(g) == stimulus_set)]


def derived_groups() -> list[str]:
    return sorted(p.name.removesuffix("_features.parquet")
                  for p in store_dir().glob(f"*{DERIVED_MARK}*_features.parquet"))


def _paths(group: str) -> tuple[Path, Path]:
    d = store_dir()
    return d / f"{group}_features.parquet", d / f"{group}_features.meta.json"


@lru_cache(maxsize=64)
def _meta_cached(path: str, mtime_ns: int) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def sidecar(group: str) -> tuple[dict, str]:
    """A group's sidecar and its sha256. A group without one is an error:
    nothing would say which extractor version or checkpoint made it."""
    _, meta = _paths(group)
    if not meta.exists():
        raise SourceNotConfigured(f"feature group {group!r} has no sidecar at {meta}")
    return _meta_cached(str(meta), meta.stat().st_mtime_ns)


def models(group: str) -> list[str]:
    """The models a group carries, from its sidecar."""
    return list(sidecar(group)[0].get("models", []))


def _check_not_derived(group: str) -> None:
    if DERIVED_MARK in group:
        raise ValueError(
            f"{group!r} holds a derived psytwill space; features() serves "
            "extractor (viz2psy / aud2psy / word2psy) features only")


class AmbiguousGroup(LookupError):
    """A model is carried by more than one group of the set; pass group=."""


def resolve_group(model: str, stimulus_set: str, kind: Optional[str] = None,
                  group: Optional[str] = None) -> str:
    """The one group of *stimulus_set* (and *kind*) carrying *model*.

    A model found in several groups (``fasttext`` on image captions and on
    human captions) is ambiguous: pass ``group=``.
    """
    if group is not None:
        _check_not_derived(group)
        if group not in groups():
            raise LookupError(f"no feature group {group!r}; groups: {groups()}")
        if _set_of(group) != stimulus_set or not _kind_ok(group, kind):
            raise ValueError(f"group {group!r} does not hold {stimulus_set} "
                             f"{kind or ''} features".replace("  ", " "))
        if model not in models(group):
            raise LookupError(f"group {group!r} has no model {model!r}; "
                              f"its models: {models(group)}")
        return group
    hits = [g for g in groups(stimulus_set) if _kind_ok(g, kind) and model in models(g)]
    if not hits:
        avail = sorted({m for g in groups(stimulus_set) if _kind_ok(g, kind)
                        for m in models(g)})
        raise LookupError(f"no {stimulus_set} feature group carries model {model!r}; "
                          f"models there: {avail}")
    if len(hits) > 1:
        raise AmbiguousGroup(f"model {model!r} is in several {stimulus_set} groups "
                          f"{hits}; pass group= to choose one")
    return hits[0]


def _read(group: str, model: str, ids: Optional[Iterable[str]],
          feature: Optional[Sequence[str]]) -> pd.DataFrame:
    parquet, _ = _paths(group)
    where, params = ["model = ?"], [model]
    if ids is not None:
        ids = sorted(set(ids))
        where.append(f"stimulus_id IN ({', '.join('?' * len(ids))})")
        params += ids
    if feature is not None:
        feature = list(feature)
        where.append(f"feature IN ({', '.join('?' * len(feature))})")
        params += feature
    import duckdb  # here, not at the top: importing mmmget must not need it

    con = duckdb.connect()
    try:
        con.execute("SET enable_progress_bar = false")
        df = con.execute(
            f"SELECT * FROM read_parquet(?) WHERE {' AND '.join(where)}",
            [str(parquet), *params]).df()
    finally:
        con.close()
    if feature is not None:
        missing = sorted(set(feature) - set(df["feature"]))
        if missing and not df.empty:
            raise LookupError(f"model {model!r} in {group!r} has no feature(s) {missing}")
    return df


def _versions(df: pd.DataFrame) -> list[str]:
    """The extractor versions behind these rows: recorded, never compared.

    A version bump that leaves a model's parity key alone does not change
    its output (Contract B), so a group holding cells from two package
    versions of one checkpoint is one model's output (psytwill rules
    3c.2-3c.3).
    """
    return sorted(df["extractor_version"].dropna().astype(str).unique())


def _parity_reason(model: str, checkpoints: list[str], where: str) -> Optional[str]:
    """Why a call is non-standard when one feature column mixes checkpoints.

    The store sidecar records each input's checkpoint (the other parity-key
    fields, gate and window, live in the per-cell sidecars and are psytwill
    parity's to check). Like psytwill parity, this warns and never refuses.
    """
    if len(checkpoints) <= 1:
        return None
    reason = (f"model {model!r} mixes {len(checkpoints)} checkpoints in {where} "
              f"{checkpoints}: its columns are not one model's output")
    warnings.warn(reason, stacklevel=3)
    return reason


def _checkpoints(meta: dict, model: str) -> list[str]:
    found = set()
    for inp in meta.get("inputs", []):
        ck = (inp.get("models") or {}).get(model, {}).get("checkpoint")
        if ck:
            found.add(str(ck))
    return sorted(found)


def _coords(df: pd.DataFrame) -> list[str]:
    """Coordinate columns that take more than one value within a stimulus
    and feature (a frame time, a chunk or word index). A coordinate that is
    constant per stimulus (one chunk per word) is not one."""
    if df.empty:
        return []
    g = df.groupby(["stimulus_id", "feature"], dropna=False)
    return [c for c in COORDS if c in df.columns and int(g[c].nunique().max()) > 1]


def _wide(df: pd.DataFrame, index: list[str]) -> pd.DataFrame:
    """Long rows -> one column per feature. Numeric features from ``value``,
    text features (captions) from ``value_str``. Missing stays missing."""
    text = set()
    if "value_str" in df.columns:
        text = {f for f, g in df.groupby("feature")
                if g["value"].isna().all() and g["value_str"].notna().any()}
    parts = []
    for names, col in ((set(df["feature"]) - text, "value"), (text, "value_str")):
        sub = df[df["feature"].isin(names)]
        if sub.empty:
            continue
        try:
            parts.append(sub.set_index([*index, "feature"])[col].unstack("feature"))
        except ValueError as exc:  # duplicate keys
            raise ValueError(f"more than one row per {index} and feature: {exc}") from None
    out = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
    out.columns.name = None
    return out


# ---------------------------------------------------------------------------
# events -> stimulus ids (the registry's rules)
# ---------------------------------------------------------------------------

def _registry(root: Path, stimulus_set: str) -> pd.DataFrame:
    # Not a files() query: the registry is one table per stimulus set under
    # stimuli/, keyed by set name; nothing in it is BIDS-named.
    path = root / REGISTRY_DIR / f"{stimulus_set}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"stimulus registry table missing: {path}")
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])


def _int_or_none(v: Any) -> Optional[int]:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "n/a":
        return None
    return int(float(v))


def resolve_events(events: pd.DataFrame, root: Path, where: str = "events") -> pd.DataFrame:
    """The stimulus events of a run: ``event_row, stimulus_set, kind,
    stimulus_id`` for every row whose ``trial_type`` presents a stimulus
    (:data:`PRESENTED`). Raises on a row that should resolve and does not."""
    if "trial_type" not in events.columns:
        raise ValueError(f"{where} has no trial_type column")
    rows = []
    regs: dict[str, pd.DataFrame] = {}
    for i, ev in events.iterrows():
        p = PRESENTED.get(ev["trial_type"])
        if p is None:
            continue
        reg = regs.setdefault(p.stimulus_set, _registry(root, p.stimulus_set))
        if p.stimulus_set == "shared1000":
            mmm = _int_or_none(ev.get("mmmId"))
            hit = reg[reg["mmmId"].astype(float).astype(int) == mmm] if mmm is not None else reg.iloc[:0]
            if len(hit) != 1:
                raise ValueError(f"{where} row {i}: image trial with mmmId "
                                 f"{ev.get('mmmId')!r} matches {len(hit)} shared1000 rows")
            sid = hit["stimulus_id"].iloc[0]
        elif p.stimulus_set == "twp1000":
            word, voice = ev.get("word"), ev.get("voice")
            hit = reg[reg["stimulus_id"] == word]
            if len(hit) != 1:
                raise ValueError(f"{where} row {i}: word trial {word!r} matches "
                                 f"{len(hit)} twp1000 rows")
            presented = hit["presented_voice"].iloc[0]
            if voice != presented:
                raise ValueError(
                    f"{where} row {i}: {word!r} was heard in voice {voice!r}, but "
                    f"the registry's presented_voice is {presented!r}; the store "
                    "holds features of the presented recording only")
            if "itmno" in ev and _int_or_none(ev["itmno"]) is not None and \
                    _int_or_none(ev["itmno"]) != _int_or_none(hit["itmno"].iloc[0]):
                raise ValueError(f"{where} row {i}: {word!r} has itmno {ev['itmno']}, "
                                 f"the registry {hit['itmno'].iloc[0]}")
            sid = word
        else:
            sid = ev.get("stimulus_id")
            if not isinstance(sid, str) or sid not in set(reg["stimulus_id"]):
                raise ValueError(f"{where} row {i}: {ev['trial_type']} event with "
                                 f"stimulus_id {sid!r} is not in the {p.stimulus_set} registry")
        store_id = sid
        if p.kind == "cue":
            cue = reg.loc[reg["stimulus_id"] == sid, "cue_file"]
            if cue.isna().all():
                raise ValueError(f"{where} row {i}: film {sid!r} has no cue_file in the registry")
            store_id = Path(cue.iloc[0]).stem
        rows.append({"event_row": i, "stimulus_set": p.stimulus_set,
                     "kind": p.kind, "stimulus_id": sid, "store_id": store_id})
    return pd.DataFrame(rows, columns=["event_row", "stimulus_set", "kind",
                                       "stimulus_id", "store_id"])


# ---------------------------------------------------------------------------
# the getter
# ---------------------------------------------------------------------------

def _as_list(x: str | Sequence[str] | None) -> Optional[list[str]]:
    if x is None:
        return None
    return [x] if isinstance(x, str) else list(x)


def _run_groups(stim: pd.DataFrame, events: pd.DataFrame, model: str,
                chosen: dict[str, str], wanted: Optional[list[str]], where: str):
    """``[(stimulus_set, kind, events, group)]`` for each set/kind of a run's
    stimulus events whose set has a group carrying *model*, and the event
    types skipped because theirs has none. An ambiguous group, or a skip the
    caller asked for explicitly, is an error."""
    resolved, skipped = [], []
    for (sset, kind), sub in stim.groupby(["stimulus_set", "kind"], dropna=False, sort=True):
        kind = None if pd.isna(kind) else kind
        types = sorted(events.loc[sub["event_row"], "trial_type"].unique())
        try:
            g = resolve_group(model, sset, kind, chosen.get(sset))
        except AmbiguousGroup as exc:
            raise AmbiguousGroup(
                f"{where}: {exc} for its {types} trials (or pass "
                f"group={{'{sset}': ...}}, or trial_type= to leave them out)") from None
        except LookupError:
            if wanted is not None or sset in chosen:
                raise
            skipped += types
            continue
        resolved.append((sset, kind, sub, g))
    if not resolved:
        raise LookupError(f"{where}: no stimulus event type in this run has a feature "
                          f"group carrying model {model!r} (event types skipped: {skipped})")
    return resolved, skipped


def _run_events(source: Any, trial_type, root: Path) -> tuple[pd.DataFrame, pd.DataFrame, str, Optional[list[str]]]:
    if source.events is None:
        raise SourceNotConfigured(f"the catalog lists no events file for {source}")
    events = pd.read_csv(source.events, sep="\t")
    where = Path(source.events).name
    wanted = _as_list(trial_type)
    if wanted is not None:
        unknown = sorted(set(wanted) - set(PRESENTED))
        if unknown:
            raise ValueError(f"trial_type {unknown} presents no registered stimulus; "
                             f"stimulus event types: {sorted(PRESENTED)}")
        events = events[events["trial_type"].isin(wanted)]
    return events, resolve_events(events, root, where), where, wanted


def bold_grid(run: Any, bids_root: Path | str | None = None) -> tuple[int, float]:
    """``(n_volumes, TR)`` of a run: its raw BOLD, found by the run's entities
    in the catalog (its header's volume count; ``RepetitionTime`` from the JSON
    sidecar beside it, else the header). The grid the composed trees span too."""
    from . import catalog_files as _files

    try:
        bold = _files.file(run, "raw", bids_root=bids_root, suffix="bold", ext=".nii.gz",
                           datatype="func")
    except LookupError as exc:
        raise SourceNotConfigured(f"{exc}: the TR grain needs the run's raw BOLD "
                                  "(its volume count and TR)") from None
    import nibabel as nib

    img = nib.load(str(bold))
    n_vol = int(img.shape[-1])
    side = _files.sidecar(bold)
    tr = (float(json.loads(side.read_text())["RepetitionTime"]) if side is not None
          else float(img.header.get_zooms()[-1]))
    return n_vol, tr


def standard_delay(tr: float) -> int:
    """The standard HRF shift in TRs; an error if it is not a whole number."""
    shift = float(_config.mmmget_section().get("hrf_shift_s", HRF_SHIFT_S))
    d = shift / tr
    if abs(d - round(d)) > 1e-6:
        raise ValueError(f"the standard HRF shift {shift} s is not a whole number of TRs "
                         f"(TR {tr} s); pass delays= explicitly")
    return int(round(d))


@lru_cache(maxsize=2)
def _film_word_times(root: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every film token's onset with its chunk, and the declared wordless
    chunks (``stimuli.film_words``), read once per store root."""
    from stimuli import film_words as fw

    return fw.film_word_chunks(Path(root)), fw.film_wordless_chunks(Path(root))


def _tr_grain(source: Any, model: str, chosen: dict[str, str], feats, trial_type,
              delays, bids_root) -> pd.DataFrame:
    root = _config.bids_root(bids_root)
    events, stim, where, wanted = _run_events(source, trial_type, root)
    resolved, skipped = _run_groups(stim, events, model, chosen, wanted, where)
    if len(resolved) > 1:
        sets = [(s, k, sorted(events.loc[sub["event_row"], "trial_type"].unique()))
                for s, k, sub, _ in resolved]
        raise ValueError(
            f"{where}: model {model!r} is carried for more than one kind of stimulus "
            f"event here {sets}; a TR mixes no two stimulus sets. Pass trial_type= "
            "to choose one")
    sset, kind, sub, g = resolved[0]
    n_vol, tr = bold_grid(source, bids_root)
    per_tr = tr / _tr.W
    if abs(per_tr - round(per_tr)) > 1e-6:
        raise ValueError(f"TR {tr} s is not a whole number of {_tr.W} s bins")
    per_tr = int(round(per_tr))
    std = standard_delay(tr)
    delays = (std,) if delays is None else (
        (int(delays),) if isinstance(delays, (int, np.integer)) else tuple(int(d) for d in delays))
    if not delays:
        raise ValueError("delays= is empty")
    n_bins = n_vol * per_tr

    ev = events.loc[sub["event_row"]]
    onset = ev["onset"].to_numpy(float)
    duration = ev["duration"].to_numpy(float)
    store_ids = sub["store_id"].to_numpy()
    df = _read(g, model, set(store_ids), feats)
    absent = sorted(set(store_ids) - set(df["stimulus_id"]))
    if absent:
        raise LookupError(f"{where}: {len(absent)} presented stimuli have no "
                          f"{model!r} rows in {g!r}: {absent[:10]}")
    numeric = df.groupby("feature")["value"].apply(lambda v: v.notna().any())
    text = sorted(numeric.index[~numeric]) if "value_str" in df.columns else []
    df = df[~df["feature"].isin(text)]
    if df.empty:
        raise ValueError(f"model {model!r} has only text features {text}; a TR mean "
                         "needs numbers (use grain='item')")
    coords = _coords(df)
    placement: dict[str, Any] = {}
    if g in FILM_TRANSCRIPT_GROUPS:
        unit = FILM_TRANSCRIPT_GROUPS[g]
        wide = _wide(df, ["stimulus_id", unit]).reset_index()
        cols = [c for c in wide.columns if c not in ("stimulus_id", unit)]
        words, wordless = _film_word_times(str(store_dir().parent))
        timed = wide.merge(words[["stimulus_id", unit, "onset"]], on=["stimulus_id", unit],
                           how="left")
        untimed = timed.loc[timed["onset"].isna(), ["stimulus_id", unit]]
        if unit == "chunk_idx":  # a chunk with no word must be one word2psy declares wordless
            untimed = untimed.merge(wordless, how="left", indicator="_w")
            untimed = untimed[untimed["_w"] == "left_only"]
        if len(untimed):
            raise ValueError(f"{g}: {len(untimed)} {unit} rows have no ASR word timing "
                             f"(e.g. {untimed.iloc[0].tolist()})")
        rows = timed.dropna(subset=["onset"]).reset_index(drop=True)
        # every showing of a film in the run gets its words
        pairs = [(i, j) for j, sid in enumerate(rows["stimulus_id"])
                 for i in np.flatnonzero(store_ids == sid)]
        pres = np.array([i for i, _ in pairs], dtype=np.int64)
        rows = rows.iloc[[j for _, j in pairs]].reset_index(drop=True)
        playing, b = _tr.place_words(onset, duration, pres, rows["onset"].to_numpy(float))
        x = rows[cols].to_numpy(float)[playing]
        b = b[playing]
        placement = dict(rule="film words (harness): a word in the bin holding its onset, "
                              "a bin the mean of its words",
                         unit=unit, words_placed=int(playing.sum()),
                         words_after_offset=int((~playing).sum()))
    elif not coords and not df.duplicated(["stimulus_id", "feature"]).any():
        wide = _wide(df, ["stimulus_id"])
        cols = list(wide.columns)
        rep, b, contested = _tr.place_untimed(onset, duration)
        x = wide.loc[store_ids[rep], cols].to_numpy(float)
        placement = dict(rule="untimed (compose): the presentation's bins covered by half",
                         contested_bins=contested,
                         presentations_without_bins=int(len(onset) - len(np.unique(rep))))
    elif coords == ["time"]:
        stamp = _tr.grid_stamp(df["time"].to_numpy(float))
        wide = _wide(df, ["stimulus_id", "time"]).reset_index()
        cols = [c for c in wide.columns if c not in ("stimulus_id", "time")]
        reps = [np.flatnonzero(store_ids == s) for s in wide["stimulus_id"]]
        pres = np.concatenate(reps)
        frames = np.repeat(np.arange(len(wide)), [len(r) for r in reps])
        mask, b, contested = _tr.place_gridded(onset, duration, pres,
                                               wide["time"].to_numpy(float)[frames])
        x = wide[cols].to_numpy(float)[frames][mask]
        b = b[mask]
        placement = dict(rule="gridded (compose): item bin 0 on the first covered bin, "
                              "covered bins only", stamp=stamp, contested_bins=contested,
                         frames_placed=int(mask.sum()), frames_dropped=int((~mask).sum()))
    else:
        raise NotImplementedError(
            f"group {g!r} times model {model!r} by {coords or 'repeated rows'}; the TR grain "
            "places one-value-per-stimulus models, frame grids (time) and film transcript "
            "words/chunks only. Use grain='item' for the store's own rows")
    if text:
        placement["text_features_left_out"] = text

    values, occupied = _tr.bin_table(n_bins, b, x)
    out = pd.DataFrame({"volume": np.arange(n_vol), "onset": np.arange(n_vol) * tr})
    blocks = []
    for d in delays:
        mean, cov = _tr.tr_means(values, occupied, n_vol, per_tr, d)
        block = pd.DataFrame(mean, columns=[f"{c}@d{d}" for c in cols])
        block[f"coverage@d{d}"] = cov
        blocks.append(block)
    out = pd.concat([out, *blocks], axis=1)

    meta, sha = sidecar(g)
    cks = _checkpoints(meta, model)
    reasons = []
    if std not in delays:
        reasons.append(f"delays {list(delays)} do not include the standard HRF shift "
                       f"{std} ({std * tr:g} s at TR {tr:g} s)")
    pr = _parity_reason(model, cks, repr(g))
    if pr:
        reasons.append(pr)
    reason = "; ".join(reasons) or None
    if std not in delays:
        warnings.warn(f"features(grain='TR'): {reasons[0]}", stacklevel=3)
    info = dict(grain="TR", model=model, groups=[g], stimulus_set=sset,
                extractor_version=_versions(df), checkpoint=cks, sidecar_sha256={g: sha},
                trial_types=sorted(ev["trial_type"].unique()),
                skipped_trial_types=sorted(set(skipped)) or None,
                delays=list(delays), standard_delay=std, hrf_shift_s=std * tr,
                tr=tr, n_volumes=n_vol, bin_s=_tr.W)
    out.attrs["mmmget"] = {**info, "placement": placement,
                           "nulls": {g: meta.get("model_nulls", {}).get(model, {})},
                           "events": str(source.events), "non_standard": reason}
    record("features", standard=reason is None, reason=reason, **info)
    return out


def features(
    source: Any = None,
    model: Optional[str] = None,
    *,
    grain: Optional[str] = None,
    stimulus_set: Optional[str] = None,
    group: str | dict[str, str] | None = None,
    trial_type: str | Sequence[str] | None = None,
    feature: str | Sequence[str] | None = None,
    delays: int | Sequence[int] | None = None,
    select: Any = None,
    layout: str = "wide",
    bids_root: Path | str | None = None,
) -> pd.DataFrame:
    """Stimulus features from one *2psy model.

    Parameters
    ----------
    source
        A run (anything with an ``events`` path, such as a
        :class:`~mmmget.Run`) for the ``trial`` grain; stimulus ids (one or
        a list), or None for every stimulus of the set, for the ``item``
        grain.
    model : str
        The extractor model (``"clip"``, ``"gist"``, ``"loudness"``, ...).
    grain : {"item", "trial", "TR"}, optional
        Defaults to ``trial`` for a run and ``item`` otherwise.
    stimulus_set : str
        ``shared1000``, ``twp1000`` or ``movies``. Required for ``item``.
    group : str or dict, optional
        The store group to read when a model is in more than one group of a
        set. A run can span sets (image and word trials), so the ``trial``
        grain also takes ``{stimulus_set: group}``.
    trial_type : str or list, optional
        ``trial`` grain: only these event types (keys of :data:`PRESENTED`).
        Event types whose set has no group carrying *model* are otherwise
        skipped, and recorded as skipped.
    feature : str or list, optional
        A subset of the model's feature columns.
    delays : int or list of int, optional
        ``TR`` grain only: the stimulus-side delays in TRs. Defaults to the
        standard HRF shift (``[mmmget] hrf_shift_s`` / TR, 3 at 4.5 s and TR
        1.5 s). A set holding the standard delay (``[3, 4, 5]``, an FIR) is
        standard; one without it (``0``, unshifted) works, warns, and is
        recorded as non-standard.
    select : mmmget.Selection, optional
        Events named once with :func:`mmmget.select`. ``trial``: only the
        selected trials. ``TR``: only the volumes of the selected events'
        windows, one row per (event, volume), labelled ``event_row``,
        ``trial_type``, ``stimulus_id``. ``item``: the stimuli the selection
        names (it must name films or stimulus ids).
    layout : {"wide", "long"}
        ``item`` grain only. ``long`` returns the store's own rows, one per
        (stimulus, coordinates, feature): ``stimulus_id``, every coordinate
        column the group carries, ``feature``, ``value`` (and ``value_str``).
        A row the store does not hold is absent, not NaN; code that reads row
        presence (a word is "on" where it has a row) needs this form.

    Returns
    -------
    pandas.DataFrame
        ``item``: indexed by ``stimulus_id`` (plus any coordinate that
        varies), one column per feature. ``trial``: one row per stimulus
        event, with ``event_row`` (its row in the events file), ``onset``,
        ``duration``, ``trial_type``, ``stimulus_set``, ``stimulus_id``,
        then one column per feature. Undefined values (no face, unvoiced)
        are NaN; what NaN means for each feature is in
        ``df.attrs["mmmget"]["nulls"]``, with the model's extractor
        versions, checkpoint and the store sidecar's sha256. Versions are
        recorded, not compared; a column mixing checkpoints warns and is
        recorded as non-standard. ``TR``: one row per volume, ``volume`` and
        ``onset`` (the volume's start, BOLD clock), then per delay ``d`` one
        ``<feature>@d<d>`` column per feature and ``coverage@d<d>``, the
        fraction of the volume's stimulus span the model's stimuli occupied.
        A volume whose span holds no defined value is NaN, never filled.
        ``df.attrs["mmmget"]["placement"]`` says which rule placed the model.
    """
    if not model:
        raise TypeError("features() needs model=")
    is_run = hasattr(source, "events")
    grain = grain or ("trial" if is_run else "item")
    if grain not in GRAINS:
        raise ValueError(f"grain {grain!r} is not one of {GRAINS}")
    if delays is not None and grain != "TR":
        raise TypeError("delays= is for grain='TR'")
    if layout not in ("wide", "long"):
        raise ValueError(f"layout {layout!r} is not 'wide' or 'long'")
    if layout == "long" and grain != "item":
        raise TypeError("layout='long' is for grain='item'")
    feats = _as_list(feature)
    if isinstance(group, dict):
        chosen = dict(group)
    else:
        chosen = {_set_of(group): group} if group else {}

    if grain == "TR":
        if not is_run:
            raise ValueError("grain='TR' needs a run (an object with an events path)")
        if stimulus_set is not None:
            raise TypeError("stimulus_set= is for the item grain; a run's events decide it")
        out = _tr_grain(source, model, chosen, feats, trial_type, delays, bids_root)
        return out if select is None else _selected_volumes(out, select, source, bids_root)

    if grain == "item":
        if is_run:
            raise ValueError("grain='item' takes stimulus ids, not a run")
        if select is not None:
            if source is not None:
                raise TypeError("give stimulus ids or select=, not both")
            if select.ids is None:
                raise TypeError("an item-grain selection names stimuli: select(film=...) "
                                "or select(stimulus_id=...)")
            if select.film is not None:
                if stimulus_set not in (None, "movies"):
                    raise ValueError(f"select(film=...) names films, not {stimulus_set} stimuli")
                stimulus_set = "movies"
            source = list(select.ids)
        if not stimulus_set:
            raise TypeError("grain='item' needs stimulus_set=")
        g = resolve_group(model, stimulus_set, None, chosen.get(stimulus_set))
        ids = _as_list(source)
        df = _read(g, model, ids, feats)
        if ids is not None:
            missing = sorted(set(ids) - set(df["stimulus_id"]))
            if missing:
                raise LookupError(f"{len(missing)} id(s) have no {model!r} rows in "
                                  f"{g!r}: {missing[:10]}")
        meta, sha = sidecar(g)
        if layout == "long":
            coords = [c for c in COORDS if c in df.columns and df[c].notna().any()]
            key = ["stimulus_id", *coords, "feature"]
            if df.duplicated(key).any():
                raise ValueError(f"more than one row per {key[:-1]} and feature in {g!r}")
            vals = ["value"] + (["value_str"] if "value_str" in df.columns and df["value_str"].notna().any() else [])
            out = df[key + vals].reset_index(drop=True)
        else:
            coords = _coords(df)
            out = _wide(df, ["stimulus_id", *coords]) if not df.empty else df
        cks = _checkpoints(meta, model)
        reason = _parity_reason(model, cks, repr(g))
        info = dict(grain="item", model=model, stimulus_set=stimulus_set,
                    groups=[g], extractor_version=_versions(df), checkpoint=cks,
                    sidecar_sha256={g: sha}, coordinates=coords or None, layout=layout)
        out.attrs["mmmget"] = {**info, "nulls": meta.get("model_nulls", {}).get(model, {}),
                               "non_standard": reason}
        record("features", standard=reason is None, reason=reason, **info,
               n_stimuli=int(df["stimulus_id"].nunique()))
        return out

    # trial grain
    if not is_run:
        raise ValueError("grain='trial' needs a run (an object with an events path)")
    if stimulus_set is not None:
        raise TypeError("stimulus_set= is for the item grain; a run's events decide it")
    root = _config.bids_root(bids_root)
    events, stim, where, wanted = _run_events(source, trial_type, root)

    resolved, skipped = _run_groups(stim, events, model, chosen, wanted, where)
    pieces, used = [], {}
    for sset, kind, sub, g in resolved:
        df = _read(g, model, sub["store_id"], feats)
        coords = _coords(df)
        if coords or df.duplicated(["stimulus_id", "feature"]).any():
            raise ValueError(
                f"model {model!r} in {g!r} has several rows per stimulus (over "
                f"{coords or 'an unnamed coordinate'}), "
                "so a trial row would need an aggregate mmmget does not make. Use "
                "grain='item' for the store's own rows")
        meta, sha = sidecar(g)
        used[g] = dict(version=_versions(df), checkpoint=_checkpoints(meta, model),
                       sha=sha, nulls=meta.get("model_nulls", {}).get(model, {}))
        wide = _wide(df, ["stimulus_id"]) if not df.empty else pd.DataFrame(index=pd.Index([], name="stimulus_id"))
        absent = sorted(set(sub["store_id"]) - set(wide.index))
        if absent:
            raise LookupError(f"{where}: {len(absent)} presented stimuli have no "
                              f"{model!r} rows in {g!r}: {absent[:10]}")
        pieces.append(sub.drop(columns="kind").merge(wide, left_on="store_id",
                                                     right_index=True, how="left")
                      .drop(columns="store_id"))

    out = pd.concat(pieces, ignore_index=True)
    ev_cols = [c for c in ("onset", "duration", "trial_type") if c in events.columns]
    out = (events.loc[out["event_row"], ev_cols].reset_index(drop=True)
           .join(out.reset_index(drop=True)))
    lead = ["event_row", *ev_cols, "stimulus_set", "stimulus_id"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out = out.sort_values("event_row", kind="stable").reset_index(drop=True)
    if select is not None:
        out = out[out["event_row"].isin(select.events(source, bids_root)["event_row"])]
        out = out.reset_index(drop=True)

    cks = sorted({c for u in used.values() for c in u["checkpoint"]})
    reason = _parity_reason(model, cks, f"{where} (groups {sorted(used)})")
    info = dict(grain="trial", model=model, groups=sorted(used),
                extractor_version=sorted({v for u in used.values() for v in u["version"]}),
                checkpoint=cks,
                sidecar_sha256={g: u["sha"] for g, u in used.items()},
                trial_types=sorted(out["trial_type"].unique()) if "trial_type" in out else None,
                skipped_trial_types=sorted(set(skipped)) or None)
    out.attrs["mmmget"] = {**info, "nulls": {g: u["nulls"] for g, u in used.items()},
                           "events": str(source.events), "non_standard": reason,
                           "select": None if select is None else select.describe()}
    record("features", standard=reason is None, reason=reason, **info)
    return out


def _selected_volumes(table: pd.DataFrame, select: Any, source: Any,
                      bids_root: Path | str | None) -> pd.DataFrame:
    """A TR-grain table's rows at a selection's volumes, labelled by event."""
    vol = select.volumes(source, bids_root)
    out = vol.merge(table, on="volume", how="left", validate="many_to_one")
    lead = ["volume", "onset", *[c for c in vol.columns if c != "volume"]]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.attrs["mmmget"] = {**table.attrs["mmmget"], "select": select.describe()}
    return out
