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
    One row per BOLD volume, HRF-shifted onto the BOLD clock. Not
    available in this version.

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

import duckdb
import pandas as pd

from . import _config
from .errors import SourceNotConfigured
from .provenance import record

GRAINS = ("item", "trial", "TR")

#: Coordinate columns a group may carry beside ``stimulus_id``.
COORDS = ("voice", "time", "onset", "offset", "chunk_idx", "word_idx")

#: Groups holding derived psytwill spaces, which features() does not serve.
DERIVED_MARK = "_psytwill_space"

#: Dataset-relative location of the stimulus registry.
REGISTRY_DIR = Path("stimuli") / "stimulus_registry"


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
    ``<paths.output_dir>/stimuli_features/psytwill``."""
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


def features(
    source: Any = None,
    model: Optional[str] = None,
    *,
    grain: Optional[str] = None,
    stimulus_set: Optional[str] = None,
    group: str | dict[str, str] | None = None,
    trial_type: str | Sequence[str] | None = None,
    feature: str | Sequence[str] | None = None,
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
        recorded as non-standard.
    """
    if not model:
        raise TypeError("features() needs model=")
    is_run = hasattr(source, "events")
    grain = grain or ("trial" if is_run else "item")
    if grain not in GRAINS:
        raise ValueError(f"grain {grain!r} is not one of {GRAINS}")
    if grain == "TR":
        raise NotImplementedError(
            "grain='TR' (HRF-shifted, one row per BOLD volume) is not available "
            "in this mmmget version; use grain='trial', or grain='item' for "
            "time-resolved features")
    feats = _as_list(feature)
    if isinstance(group, dict):
        chosen = dict(group)
    else:
        chosen = {_set_of(group): group} if group else {}

    if grain == "item":
        if is_run:
            raise ValueError("grain='item' takes stimulus ids, not a run")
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
        coords = _coords(df)
        out = _wide(df, ["stimulus_id", *coords]) if not df.empty else df
        cks = _checkpoints(meta, model)
        reason = _parity_reason(model, cks, repr(g))
        info = dict(grain="item", model=model, stimulus_set=stimulus_set,
                    groups=[g], extractor_version=_versions(df), checkpoint=cks,
                    sidecar_sha256={g: sha}, coordinates=coords or None)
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
    if source.events is None:
        raise SourceNotConfigured(f"the catalog lists no events file for {source}")
    root = _config.bids_root(bids_root)
    events = pd.read_csv(source.events, sep="\t")
    where = Path(source.events).name
    wanted = _as_list(trial_type)
    if wanted is not None:
        unknown = sorted(set(wanted) - set(PRESENTED))
        if unknown:
            raise ValueError(f"trial_type {unknown} presents no registered stimulus; "
                             f"stimulus event types: {sorted(PRESENTED)}")
        events = events[events["trial_type"].isin(wanted)]
    stim = resolve_events(events, root, where)

    pieces, used, skipped = [], {}, []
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
    if not pieces:
        raise LookupError(f"{where}: no stimulus event type in this run has a feature "
                          f"group carrying model {model!r} (event types skipped: {skipped})")

    out = pd.concat(pieces, ignore_index=True)
    ev_cols = [c for c in ("onset", "duration", "trial_type") if c in events.columns]
    out = (events.loc[out["event_row"], ev_cols].reset_index(drop=True)
           .join(out.reset_index(drop=True)))
    lead = ["event_row", *ev_cols, "stimulus_set", "stimulus_id"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out = out.sort_values("event_row", kind="stable").reset_index(drop=True)

    cks = sorted({c for u in used.values() for c in u["checkpoint"]})
    reason = _parity_reason(model, cks, f"{where} (groups {sorted(used)})")
    info = dict(grain="trial", model=model, groups=sorted(used),
                extractor_version=sorted({v for u in used.values() for v in u["version"]}),
                checkpoint=cks,
                sidecar_sha256={g: u["sha"] for g, u in used.items()},
                trial_types=sorted(out["trial_type"].unique()) if "trial_type" in out else None,
                skipped_trial_types=sorted(set(skipped)) or None)
    out.attrs["mmmget"] = {**info, "nulls": {g: u["nulls"] for g, u in used.items()},
                           "events": str(source.events), "non_standard": reason}
    record("features", standard=reason is None, reason=reason, **info)
    return out
