"""select(): one way to name events that every getter accepts.

A selection names events by film, by event type, or by stimulus id. Each
getter applies it on its own index:

* **trial-indexed** data (``features(grain="trial")``, and ``betas()`` when
  it exists) keeps the selected trials;
* **TR-indexed** data (``features(grain="TR")``, ``confounds()``, a BOLD
  series you load yourself) keeps the volumes of each selected event's window,
  on the BOLD clock. Brain data is never moved: the window is.

Window, standard: the volumes lying wholly inside
``[onset + shift, onset + duration + shift)``, ``shift`` being
``[mmmget] hrf_shift_s`` (4.5 s). The whole event is shifted, not truncated,
and nothing runs past its shifted offset. An event whose window holds no whole
volume (a 0.5 s word) keeps the one volume holding its shifted onset. Volume
``i`` spans ``[i*TR, (i+1)*TR)``. On TB runs this gives every 3 s image two
volumes and every word one, the word's being pattern_similarity's onset TR + 3.

``buffer_s`` trims the start of every window (non-standard, warned and
recorded): ``buffer_s=6`` reproduces functional-space's ``film_windows.tsv``,
whose windows drop the previous film's decaying response.

A ``movie`` event's ``duration`` is the time the film was on screen only in
events converted with the shown-duration fix (mmmdata#91), which also write
``routine_duration``. An older events file that lacks that column is refused
for movie events: its duration is the routine's length, which runs past a
short file.

The getters stay one run at a time; ``sel.runs(...)`` finds the runs that hold
a selected event.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from . import _config
from .errors import SourceNotConfigured
from .provenance import record

_EPS = 1e-6

#: The window rule, as provenance records it.
RULE = ("volumes wholly inside [onset + shift_s + buffer_s, onset + duration + shift_s); "
        "an event with none keeps the volume holding its window start")

#: Columns that label a selected volume or trial.
LABELS = ("event_row", "trial_type", "stimulus_id")


def shift_seconds() -> float:
    """The standard HRF shift (``[mmmget] hrf_shift_s``, else 4.5 s)."""
    from .stimulus_features import HRF_SHIFT_S

    return float(_config.mmmget_section().get("hrf_shift_s", HRF_SHIFT_S))


def event_windows(onset, duration, tr: float, n_vol: int, shift: float,
                  buffer: float = 0.0) -> pd.DataFrame:
    """Per event: ``start`` and ``n`` volumes, the ``rule`` that gave them
    (``inside``, ``floor`` or ``empty``), and whether the run's end ``clipped``
    the window."""
    onset = np.asarray(onset, float)
    a = onset + shift + buffer
    b = onset + np.asarray(duration, float) + shift
    start = np.ceil(a / tr - _EPS).astype(np.int64)
    want = np.floor(b / tr + _EPS).astype(np.int64)
    n = np.maximum(np.minimum(want, n_vol) - start, 0)
    held = np.floor(a / tr + _EPS).astype(np.int64)
    floor = (n == 0) & (b - a > _EPS) & (held >= 0) & (held < n_vol)
    return pd.DataFrame({
        "start": np.where(floor, held, start),
        "n": np.where(floor, 1, n),
        "rule": np.select([n > 0, floor], ["inside", "floor"], "empty"),
        "clipped": want > n_vol,
    })


def _tuple(x: str | Sequence[str] | None) -> Optional[tuple[str, ...]]:
    if x is None:
        return None
    return (x,) if isinstance(x, str) else tuple(x)


@dataclasses.dataclass(frozen=True)
class Selection:
    """Events named by film, event type or stimulus id. Build one with
    :func:`select`; the fields combine with AND."""

    trial_type: Optional[tuple[str, ...]] = None
    stimulus_id: Optional[tuple[str, ...]] = None
    film: Optional[tuple[str, ...]] = None
    buffer_s: float = 0.0

    @property
    def standard(self) -> bool:
        return self.buffer_s == 0

    @property
    def ids(self) -> Optional[tuple[str, ...]]:
        """The stimulus ids this selection names (films included), if any."""
        if self.film is None and self.stimulus_id is None:
            return None
        return tuple(self.film or ()) + tuple(self.stimulus_id or ())

    def describe(self) -> dict[str, Any]:
        """The selection as provenance records it."""
        d = {k: list(v) for k in ("film", "trial_type", "stimulus_id")
             if (v := getattr(self, k)) is not None}
        return {**d, "buffer_s": self.buffer_s}

    # -- events ------------------------------------------------------------

    def events(self, run: Any, bids_root: Path | str | None = None) -> pd.DataFrame:
        """The selected events of *run*: ``event_row`` (the events-file row),
        ``onset``, ``duration``, ``trial_type`` and ``stimulus_id`` (the
        stimulus the event presented, resolved as ``features()`` resolves it;
        NaN for an event that presented none)."""
        from .stimulus_features import PRESENTED, _registry, resolve_events

        if getattr(run, "events", None) is None:
            raise SourceNotConfigured(f"the catalog lists no events file for {run}")
        root = _config.bids_root(bids_root)
        where = Path(run.events).name
        ev = pd.read_csv(run.events, sep="\t")
        keep = pd.Series(True, index=ev.index)
        if self.trial_type is not None:
            keep &= ev["trial_type"].isin(self.trial_type)
        if self.film is not None:
            known = set(_registry(root, "movies")["stimulus_id"])
            unknown = sorted(set(self.film) - known)
            if unknown:
                raise ValueError(f"film {unknown} is not in the movies registry")
            keep &= (ev["trial_type"] == "movie") & ev.get("stimulus_id", pd.Series(
                index=ev.index, dtype=object)).isin(self.film)
        sel = ev[keep]
        if (sel["trial_type"] == "movie").any() and "routine_duration" not in ev.columns:
            raise SourceNotConfigured(
                f"{where} predates the shown-duration fix (no routine_duration column), "
                "so its movie durations are the routine's length, not what was shown. "
                "Fix: reconvert the run's events (psychopy_encoding, mmmdata#91).")
        stim = resolve_events(sel[sel["trial_type"].isin(list(PRESENTED))], root, where)
        sid = pd.Series(stim["stimulus_id"].to_numpy(), index=stim["event_row"].to_numpy(),
                        dtype=object)
        out = pd.DataFrame({
            "event_row": sel.index.to_numpy(),
            "onset": sel["onset"].to_numpy(float),
            "duration": sel["duration"].to_numpy(float),
            "trial_type": sel["trial_type"].to_numpy(),
            "stimulus_id": sid.reindex(sel.index).to_numpy(),
        })
        if self.stimulus_id is not None:
            out = out[out["stimulus_id"].isin(self.stimulus_id)]
        return out.reset_index(drop=True)

    # -- windows and volumes -------------------------------------------------

    def windows(self, run: Any, bids_root: Path | str | None = None) -> pd.DataFrame:
        """:meth:`events` plus each event's window: ``start`` and ``n``
        volumes, ``rule`` and ``clipped``. ``attrs["mmmget"]`` names the TR,
        volume count, shift, buffer and rule."""
        from .stimulus_features import bold_grid

        ev = self.events(run, bids_root)
        n_vol, tr = bold_grid(run.events)
        shift = shift_seconds()
        win = event_windows(ev["onset"], ev["duration"], tr, n_vol, shift, self.buffer_s)
        out = pd.concat([ev, win], axis=1)
        reason = None if self.standard else (
            f"buffer_s={self.buffer_s:g} trims the start of every window")
        info = dict(**self.describe(), shift_s=shift, rule=RULE)
        out.attrs["mmmget"] = {**info, "tr": tr, "n_vol": n_vol,
                               "events": str(run.events), "non_standard": reason}
        record("select", standard=reason is None, reason=reason, **info)
        return out

    def volumes(self, run: Any, bids_root: Path | str | None = None) -> pd.DataFrame:
        """One row per selected (event, volume): ``volume`` (0-based, the
        BOLD file's own index) and the event's labels. A volume two selected
        events share (a word and the image it cued) appears once for each."""
        win = self.windows(run, bids_root)
        n = win["n"].to_numpy()
        rep = np.repeat(np.arange(len(win)), n)
        offs = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
        out = win.iloc[rep][list(LABELS)].reset_index(drop=True)
        out.insert(0, "volume", win["start"].to_numpy()[rep] + offs)
        out = out.sort_values(["volume", "event_row"], kind="stable").reset_index(drop=True)
        out.attrs["mmmget"] = win.attrs["mmmget"]
        return out

    def runs(self, **kwargs: Any) -> list:
        """The runs (``mmmget.runs(**kwargs)``, QC exclusions applied) that
        hold at least one selected event."""
        from .catalog_runs import runs as _runs

        root = kwargs.get("bids_root")
        return [r for r in _runs(**kwargs)
                if getattr(r, "events", None) is not None and len(self.events(r, root))]


def select(film: str | Sequence[str] | None = None, *,
           trial_type: str | Sequence[str] | None = None,
           stimulus_id: str | Sequence[str] | None = None,
           buffer_s: float = 0.0) -> Selection:
    """Name events once and hand the result to any getter (``select=``).

    Parameters
    ----------
    film : str or list
        Films by registry ``stimulus_id``: their ``movie`` events (not their
        cue images; select ``trial_type="cue"`` with ``stimulus_id`` for those).
    trial_type : str or list
        Event types, as the events files name them (``"image"``,
        ``"word"``, ``"rest"``, ``"movie"`` ...).
    stimulus_id : str or list
        Presented stimuli, by registry id (images, words, films).
    buffer_s : float
        Seconds trimmed from the start of every window. Non-standard: it
        warns and is recorded. ``6`` reproduces ``film_windows.tsv``.
    """
    sel = Selection(trial_type=_tuple(trial_type), stimulus_id=_tuple(stimulus_id),
                    film=_tuple(film), buffer_s=float(buffer_s))
    if sel.trial_type is None and sel.ids is None:
        raise TypeError("select() needs film=, trial_type= or stimulus_id=")
    if sel.film is not None and sel.trial_type is not None and "movie" not in sel.trial_type:
        raise ValueError(f"film= selects movie events, and trial_type={list(sel.trial_type)} "
                         "leaves them out; the selection would be empty")
    if sel.buffer_s < 0:
        raise ValueError("buffer_s trims the start of a window; it cannot be negative")
    if sel.buffer_s:
        warnings.warn(f"buffer_s={sel.buffer_s:g} is not the standard window (no buffer); "
                      "results built on it are recorded as non-standard", UserWarning,
                      stacklevel=2)
    return sel
