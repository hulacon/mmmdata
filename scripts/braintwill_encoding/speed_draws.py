#!/usr/bin/env python3
"""Random spans of a block's unique subspace U, matched in speed to its shared subspace S.

BOLD follows slow features better than fast ones whatever they encode, so a subspace can win an
encoding contrast by being slower. This writes, beside ``rescue.py project --subspaces``'s table, the
draws ``U@slow.dNNN``: d-dimensional spans inside U (d = dim S) as slow as S. ``harness.py subspaces
--speed-draws`` scores them and ``subspaces.py read --speed-draws`` contrasts S with them.

**Speed of a span** with orthonormal basis W: tr(W'HW) / tr(W'CW). C is the covariance of the
span's coordinates within films, on the frames the edge trims keep; H is the same after a canonical HRF.
So it is the share of within-film variance the HRF leaves. It does not depend on the basis. Within
film, because the encoder centres features and responses in each film.

**A draw** is the span of V exp(b mu) V^-1 G: G Gaussian, (mu, V) U's speed eigenbasis (H v = mu C v).
b = 0 is an ordinary random span; b is solved per draw so that the speed equals S's. The coordinates
are orthonormal combinations of U's, so they stay orthonormal on the block's fit rows.

A chunk-keyed block (L) has no time axis until its words are placed, so its speed is measured on the
series the encoder reads: each word bin takes its chunk's coordinates, centred over the film's word
bins, 0 between words (``harness.words_on_grid``, ``text_modulators``). Placing is linear, so the draws
stay combinations of U's chunk coordinates and the harness places them like any other object.

Reads features only, never responses.

Usage:
    python speed_draws.py --block V.<tag> --draws 5 --lead-trim-s 5.0 --trim-final-frame
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

#: The match's fixed settings.
MATCH = {"hrf": "double gamma (shapes 6 and 16, ratio 1/6), 30 s", "tolerance": 1e-3, "seed": 0}


def hrf(dt: float) -> np.ndarray:
    from scipy.stats import gamma

    t = np.arange(0, 30, dt)
    k = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    return k / k.sum()


def speed_moments(x: np.ndarray, film: np.ndarray, time: np.ndarray, dt: float, lead_s: float = 0.0,
                  trim_final: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(C, H): the coordinates' within-film covariance, raw and after the HRF, over the same frames.

    A frame undefined in any coordinate splits its film: nothing is filled in, and only runs
    longer than the HRF contribute."""
    from scipy.signal import fftconvolve

    k = hrf(dt)
    C = np.zeros((x.shape[1],) * 2)
    H, n = C.copy(), 0
    for f in pd.unique(film):
        ix = np.flatnonzero(film == f)
        ix = ix[np.argsort(time[ix], kind="stable")]
        if trim_final:
            ix = ix[:-1]
        ix = ix[time[ix] >= lead_s]
        ok = np.isfinite(x[ix]).all(axis=1)
        cut = np.flatnonzero(~ok[1:] | ~ok[:-1] | (np.abs(np.diff(time[ix]) - dt) > dt / 2)) + 1
        raw, smooth = [], []
        for run in np.split(ix, cut):
            if len(run) > len(k) and np.isfinite(x[run]).all():
                raw.append(x[run][len(k) - 1:])
                smooth.append(fftconvolve(x[run], k[:, None], mode="valid", axes=0))
        if not raw:
            continue
        for acc, parts in ((C, raw), (H, smooth)):
            a = np.concatenate(parts)
            a = a - a.mean(axis=0)
            acc += a.T @ a
        n += sum(map(len, raw))
    if not n:
        raise SystemExit("no film has a defined run longer than the HRF")
    return C / n, H / n


def placed_words(x: np.ndarray, base: pd.DataFrame, tokens: pd.DataFrame, wordless: pd.DataFrame,
                 grid: dict[str, int], lead_s: float = 0.0, trim_final: bool = False
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A chunk-keyed block's coordinates as the encoder sees them: (values, film, time) on each
    film's whole grid, placed at its words as ``film_block_words`` does. Centred over the word bins
    the trims keep. No subject's window is used, so one set of draws serves every subject."""
    import harness as h

    wl = set(zip(wordless["stimulus_id"], wordless["chunk_idx"].astype(int)))
    spoken = np.array([k not in wl for k in zip(base["stimulus_id"], base["chunk_idx"].astype(int))], bool)
    xs, films, times = [], [], []
    for sid in pd.unique(base["stimulus_id"]):
        m = (base["stimulus_id"] == sid).to_numpy() & spoken
        if not m.any():
            continue
        n = grid[sid]
        t = np.arange(n) * h.fs_enc.FRAME_S
        rows = pd.DataFrame(x[m], index=base.loc[m, "chunk_idx"].astype(int))
        w, on = h.words_on_grid(rows, tokens[tokens["stimulus_id"] == sid], n, sid)
        on &= t >= lead_s
        if trim_final:
            on[-1] = False
        xs.append(h.text_modulators(w, on))
        films.append(np.repeat(sid, n))
        times.append(t)
    return np.concatenate(xs), np.concatenate(films), np.concatenate(times)


def span_speed(C: np.ndarray, H: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        return float(np.trace(H) / np.trace(C))
    return float(np.sum(w * (H @ w)) / np.sum(w * (C @ w)))


def matched_span(C: np.ndarray, H: np.ndarray, d: int, target: float, seed) -> tuple[np.ndarray, float]:
    """An orthonormal basis (dim U x d) of a random span of speed ``target``, and its tilt b."""
    from scipy.linalg import eigh
    from scipy.optimize import brentq

    if not d < len(C):
        raise SystemExit(f"U has {len(C)} dimensions and the draw needs {d}: no span is left to choose")
    mu, v = eigh(H, C)
    g = (v.T @ C) @ np.random.default_rng(seed).standard_normal((len(C), d))

    def span(b):
        e = b * mu
        return np.linalg.qr((v * np.exp(e - e.max())) @ g)[0]

    def off(b):
        return span_speed(C, H, span(b)) - target

    # Past this tilt the d favoured directions span > 1e6 in weight and the draw's columns collapse.
    slower = off(0.0) < 0
    spread = mu[-1] - mu[-d] if slower else mu[d - 1] - mu[0]
    cap = (1.0 if slower else -1.0) * np.log(1e6) / max(spread, 1e-2 * (mu[-1] - mu[0]))
    far = cap / 1024
    while off(far) * np.sign(cap) < 0:
        if far == cap:
            raise SystemExit(f"no {d}-dimensional span of U reaches speed {target:.3f} "
                             f"({target + off(cap):.3f} at the largest tilt)")
        far = cap if abs(far * 2) > abs(cap) else far * 2
    b = brentq(off, min(0.0, far), max(0.0, far), xtol=1e-6)
    w = span(b)
    if abs(span_speed(C, H, w) - target) > MATCH["tolerance"]:
        raise RuntimeError(f"tilt {b}: speed {span_speed(C, H, w)} against {target}")
    return w, float(b)


def build(base: pd.DataFrame, objs: dict[str, dict], draws: int, lead_s: float, trim_final: bool,
          words: dict | None = None) -> tuple[pd.DataFrame, dict[str, dict], dict]:
    """The draws' table (the projection's keys and rows), their object entries, and the match's numbers.
    ``words``: a chunk-keyed block's ``tokens``, ``wordless`` and ``grid`` (``placed_words``)."""
    import harness as h

    keys = h.projection_keys(base)
    if ("chunk_idx" in keys) != (words is not None):
        raise SystemExit("a chunk-keyed projection needs its films' words, and only that one does")
    d, d_u = objs["S"]["dim"], objs["U"]["dim"]
    s = base[h.subspace_columns(base, "S", d)].to_numpy(np.float64)
    u = base[h.subspace_columns(base, "U", d_u)].to_numpy(np.float64)
    bad = ~(np.isfinite(s).all(axis=1) & np.isfinite(u).all(axis=1))
    both = np.hstack([s, u])
    both[bad] = np.nan
    if words is None:
        film, time = base["stimulus_id"].to_numpy(), base["time"].to_numpy(np.float64)
    else:
        both, film, time = placed_words(both, base, words["tokens"], words["wordless"], words["grid"], lead_s, trim_final)
    C, H = speed_moments(both, film, time, h.fs_enc.FRAME_S, lead_s, trim_final)
    target = span_speed(C[:d, :d], H[:d, :d])
    Cu, Hu = C[d:, d:], H[d:, d:]
    cols, out = {}, {}
    for r in range(draws):
        w, b = matched_span(Cu, Hu, d, target, [MATCH["seed"], r])
        name = f"U@slow.d{r:03d}"
        x = u @ w
        cols.update({f"{name}__{j:03d}": x[:, j] for j in range(d)})
        out[name] = {"kind": "unique-union", "dim": d, "columns": f"{name}__000..{name}__{d - 1:03d}",
                     "gate_passed": None, "draw_of": "U", "speed": span_speed(Cu, Hu, w), "tilt": b}
    table = pd.concat([base[keys].reset_index(drop=True), pd.DataFrame(cols)], axis=1)
    return table, out, {"speed_S": target, "speed_U": span_speed(Cu, Hu)}


def main() -> None:
    import harness as h

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", required=True, help="a projected block, <letter>.<tag>")
    ap.add_argument("--draws", type=int, default=20)
    h.add_edge_trim_args(ap)
    args = ap.parse_args()
    paths = h.Paths()
    proj = h.subspace_projection(paths.out, args.block, h.RESCUE_CORPUS["films"])
    base, meta = h.read_subspace_projection(proj)
    words = None
    if h.block_stream(args.block) in h.CHUNK_BLOCKS:
        words = {"tokens": h.film_word_chunks(paths.stimfeat), "wordless": h.film_wordless_chunks(paths.stimfeat),
                 "grid": h.film_grid(paths.stimfeat, base[["stimulus_id"]].drop_duplicates())}
    table, objs, speeds = build(base, meta["subspaces"]["objects"], args.draws, args.lead_trim_s,
                                args.trim_final_frame, words)
    out = h.speed_draws_path(proj)
    table.to_parquet(out, index=False)
    side = {"block": args.block, "projection": str(proj), "projection_stamp": h.projection_stamp(proj),
            "match": MATCH, "edge_trims": {"lead_trim_s": args.lead_trim_s, "trim_final_frame": args.trim_final_frame},
            **speeds, "objects": objs, "provenance": h.provenance("numpy", {}),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    out.with_suffix(".json").write_text(json.dumps(side, indent=2, default=str) + "\n")
    print(f"wrote {out}: {len(objs)} draws of {objs['U@slow.d000']['dim']} dims at speed {speeds['speed_S']:.3f} "
          f"(U {speeds['speed_U']:.3f}), tilts {min(o['tilt'] for o in objs.values()):.2f} to "
          f"{max(o['tilt'] for o in objs.values()):.2f}")


if __name__ == "__main__":
    main()
