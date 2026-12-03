"""Placement of stimulus features on a run's 0.5 s grid, and the TR aggregate.

The rules are psytwill compose's (``psytwill/compose.py``, the rules the
``stimuli_features/{tb,nat}`` trees were built with), so ``features(grain="TR")``
agrees with those trees bin for bin; film words follow the encoding harness
(``stimuli.film_words``). Bin ``b`` is the run-time interval ``[b*W, (b+1)*W)``.

* **untimed** values (one per stimulus) fill every bin the presentation
  ``[onset, onset + duration)`` covers by at least ``MIN_COVERAGE``; a
  presentation covering no bin that much keeps its best-covered bin(s), and a
  zero-duration one keeps none.
* **gridded** frames (a ``time`` axis stamped at bin starts or bin centres)
  keep their grid, item bin 0 on the first bin the presentation keeps, and
  land only on bins the presentation covers by ``MIN_COVERAGE`` (the same
  best-bin exception, per presentation).
* **one owner per bin**: where two presentations keep one bin, the one
  covering it more owns it, ties to the later onset, then the later event.
* **words** sit in the bin holding their onset, if the word starts while the
  film plays; a bin's value is the mean of its words' defined values.

The TR aggregate of volume ``i`` at delay ``d`` (in TRs) is the mean of the
defined bin values in ``[(i - d) * TR, (i - d + 1) * TR)``: the stimulus side
moved ``d`` TRs later onto the BOLD clock, never the brain side.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

#: The grid every composed table and the encoding harness use (seconds).
W = 0.5
#: A bin belongs to a presentation that covers at least this much of it.
MIN_COVERAGE = 0.5
_EPS = 1e-9


def grid_stamp(times: np.ndarray) -> Optional[str]:
    """``"start"`` or ``"center"``: where a gridded group's ``time`` values sit
    in their bins. Anything else (sparse event times such as beats) is refused."""
    t = np.asarray(times, dtype=float)
    t = t[np.isfinite(t)]
    if not len(t):
        return None
    frac = np.round(np.mod(t / W, 1.0), 6) % 1.0
    if np.allclose(frac, 0.0, atol=1e-6):
        return "start"
    if np.allclose(frac, 0.5, atol=1e-6):
        return "center"
    raise ValueError(f"time values sit on neither bin starts nor bin centres of the {W} s "
                     f"grid (e.g. {t[(frac > 1e-6) & (np.abs(frac - 0.5) > 1e-6)][:3]}); "
                     "they are not frames, so the TR grain does not place them")


def _coverage(bin_idx: np.ndarray, onset: np.ndarray, end: np.ndarray) -> np.ndarray:
    a = bin_idx * W
    return np.clip(np.minimum(a + W, end) - np.maximum(a, onset), 0.0, None) / W


def _keep(cov: np.ndarray, key: np.ndarray) -> np.ndarray:
    """At or above MIN_COVERAGE; a key with no such bin keeps its best one(s)."""
    best = pd.Series(cov).groupby(key).transform("max").to_numpy()
    return (cov >= MIN_COVERAGE - _EPS) | ((best < MIN_COVERAGE - _EPS)
                                           & (cov >= best - _EPS) & (best > 0))


def covered_bins(onset: np.ndarray, duration: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(presentation, bin, coverage)`` for every bin a presentation keeps."""
    onset = np.asarray(onset, float)
    end = onset + np.asarray(duration, float)
    first = np.floor(onset / W + _EPS).astype(np.int64)
    counts = np.maximum(0, np.ceil(end / W - _EPS).astype(np.int64) - first)
    if not counts.sum():
        return (np.zeros(0, np.int64),) * 2 + (np.zeros(0),)
    rep = np.repeat(np.arange(len(onset)), counts)
    within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    b = first[rep] + within
    cov = _coverage(b, onset[rep], end[rep])
    k = _keep(cov, rep)
    return rep[k], b[k], cov[k]


def _first_kept_bin(onset: np.ndarray, duration: np.ndarray) -> np.ndarray:
    out = np.floor(np.asarray(onset, float) / W + _EPS).astype(np.int64)
    rep, b, _ = covered_bins(onset, duration)
    idx, pos = np.unique(rep, return_index=True)
    out[idx] = b[pos]
    return out


def one_owner(pres: np.ndarray, b: np.ndarray, cov: np.ndarray,
              onset: np.ndarray) -> tuple[np.ndarray, int]:
    """Mask of claims that own their bin, and the number of contested bins.
    ``onset`` is per presentation; presentations are in event order."""
    claims = pd.DataFrame({"bin": b, "cov": np.round(cov, 9), "onset": onset[pres], "ord": pres})
    n = claims.groupby("bin")["ord"].transform("nunique").to_numpy()
    if not (n > 1).any():
        return np.ones(len(b), bool), 0
    owner = (claims.sort_values(["cov", "onset", "ord"], kind="stable")
             .groupby("bin")["ord"].last())
    keep = claims["bin"].map(owner).to_numpy() == pres
    return keep, int(claims.loc[n > 1, "bin"].nunique())


def place_untimed(onset: np.ndarray, duration: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """``(presentation, bin)`` of every owned bin, and the contested count."""
    rep, b, cov = covered_bins(onset, duration)
    keep, contested = one_owner(rep, b, cov, np.asarray(onset, float))
    return rep[keep], b[keep], contested


def place_gridded(onset: np.ndarray, duration: np.ndarray, pres: np.ndarray,
                  time: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """For frames ``(pres[j], time[j])``: a mask of frames placed, their bins,
    and the contested count."""
    onset = np.asarray(onset, float)
    end = onset + np.asarray(duration, float)
    shift = _first_kept_bin(onset, duration)[pres]
    b = np.floor(np.asarray(time, float) / W + _EPS).astype(np.int64) + shift
    cov = _coverage(b, onset[pres], end[pres])
    keep = _keep(cov, pres)
    owned, contested = one_owner(pres[keep], b[keep], cov[keep], onset)
    idx = np.flatnonzero(keep)[owned]
    mask = np.zeros(len(b), bool)
    mask[idx] = True
    return mask, b, contested


def place_words(onset: np.ndarray, duration: np.ndarray, pres: np.ndarray,
                word_onset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For words ``(pres[j], word_onset[j])`` in film time: a mask of words
    that start while the film plays, and their run bins."""
    w = np.asarray(word_onset, float)
    playing = (w >= -_EPS) & (w < np.asarray(duration, float)[pres] - _EPS)
    b = np.floor((np.asarray(onset, float)[pres] + w) / W + _EPS).astype(np.int64)
    return playing, b


def bin_table(n_bins: int, b: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(values, occupied)`` per bin: the mean of the defined values landing in
    each bin (NaN where none is defined), and whether anything landed there.
    Bins outside ``[0, n_bins)`` are dropped (before the scan, after it)."""
    inside = (b >= 0) & (b < n_bins)
    b, x = b[inside], x[inside]
    defined = np.isfinite(x)
    s = np.zeros((n_bins, x.shape[1]))
    c = np.zeros((n_bins, x.shape[1]))
    np.add.at(s, b, np.where(defined, x, 0.0))
    np.add.at(c, b, defined)
    occupied = np.zeros(n_bins, bool)
    occupied[b] = True
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan), occupied


def tr_means(values: np.ndarray, occupied: np.ndarray, n_vol: int, per_tr: int,
             delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Per volume at one delay: the mean of the defined bin values in the
    volume's stimulus span, and the fraction of that span's bins occupied."""
    starts = (np.arange(n_vol) - delay) * per_tr
    idx = starts[:, None] + np.arange(per_tr)[None, :]
    inside = (idx >= 0) & (idx < len(values))
    safe = np.where(inside, idx, 0)
    v = np.where(inside[..., None], values[safe], np.nan)
    defined = np.isfinite(v)
    n = defined.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.where(defined, v, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
    cov = (occupied[safe] & inside).sum(axis=1) / per_tr
    return mean, cov
