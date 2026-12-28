#!/usr/bin/env python3
"""CNeuroMod friends register for braintwill's encoding harness (an outside comparison dataset).

The same harness as ``harness.py`` and ``nsd.py`` (nested grouped CV, banded kernel ridge,
per-column held-out R², scores cached by feature-set content, register spec and subject), on
CNeuroMod's ``friends.fmriprep`` runs in ``fsLR 91k`` grayordinates. It exists for brain reads
on external data (psytwill-space rule 6.6: a covered member's add-one read never touches this
dataset's own brains). Scores never go into this dataset's derivatives: ``--cache`` is required.

Register ``friends``:

  rows       the volumes of each scored segment whose every FIR delay reads video time inside
             the segment (film time ``t = v * TR - offset``), cleaned under one data-quality
             confound regime (``neuroimaging.confounds``; non-steady-state volumes dropped)
             and z-scored per column within the segment.
  groups     the episode (``s01e04`` for ``s01e04a`` ... ``s01e04d``): halves of one episode
             never sit on both sides of a fold.
  columns    the 91,282 grayordinates of the run's CIFTI (fsLR 32k cortex + subcortex).
  features   per-segment tables on the 0.5 s grid (every ``<work>/features/<task>/*.csv``,
             keyed by ``time``), one band per ``--bands name=regex`` in order. FIR delays are
             the films'; the α grid, band-weight search and solver are the rescue spaces'
             (``harness.model_spec`` with per-group sums), so an add-one read here is the films'
             read on other brains.
  timing     video time ``t = v * TR - offset``; ``OFFSET_S`` is the register's default. It labels
             the clock one TR early (see its note), so a FIR delay of ``d`` TR here reads features
             ``d - 1`` TR before the volume.
  rows kept  ``SCORED_SEGMENTS`` segments per subject by default (the first N of the pool).

Segments come from the CNeuroMod manifest (``--manifest``; role ``dev`` by default), limited
to those every listed subject has. ``select`` splits them once, seeded and stratified by season,
into a **mask set** (``isc`` builds the reliability mask there and nothing there is ever scored)
and an ordered **scored pool**; ``score --n-segments N`` takes the first N of the pool.

Verbs:

  segments  the dev segments every subject has, with season and paths
  timing    run length against video length per run: n_vols * TR - video duration (ffprobe)
  select    write ``<work>/selection.json`` (mask set + scored order)
  features  aud2psy models on the selected segments' video (CPU) -> ``<work>/features``
  clean     one subject's segments -> ``<work>/cleaned/sub-XX/<task>.npy`` (float32)
  isc       the inter-subject reliability mask over the mask set -> ``<work>/isc.npz``:
            ``reliability.py``'s films statistic with subjects in place of showings, its
            circular-shift null and BH q < Q
  onset     the timing scan: an HRF-convolved regressor at whole-TR shifts, per-column r
  plan / score   as ``nsd.py``
  rois      HCP-MMP1's 22 sections on the register's grayordinates, from the fsLR 32k
            ``dlabel`` (area names mapped through the staged area table) -> ``<work>/rois.tsv``
  read      ``rescue.py``'s rule (its own functions and ``RULE``) on this register: per
            subject and section, the add-one ΔR² of each member over a base, inside the ISC
            mask -> ``rescue_<block>_friends.{json,csv}``

Usage:
    python cneuromod.py timing --manifest M --root R --media V --out timing.tsv
    python cneuromod.py select --manifest M --root R --media V --work W --n-mask 8 --seed 0
    python cneuromod.py clean  --manifest M --root R --media V --work W --sub 01 [--tasks a,b | --set mask]
    python cneuromod.py isc    --manifest M --root R --media V --work W
    python cneuromod.py score  --manifest M --root R --media V --work W --sub 01 \\
        --bands loudness='^loudness_',spectral='^spectral_' --cache C
    python cneuromod.py rois   --manifest M --root R --media V --work W --dlabel <HCP-MMP1 32k_fs_LR dlabel>
    python cneuromod.py read   --manifest M --root R --media V --work W --block A \\
        --base base='^pspace_A_' --member m1='^m1_' --member m2='^m2_' --cache C --out <dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as h  # noqa: E402  (also puts braintwill, functional_space and src/python on the path)
import reliability as rel  # noqa: E402
from braintwill.encoding import (FrameFeatures, ScoreCache, cache_key,  # noqa: E402
                                 feature_set_hash, fir_design, score)
from neuroimaging import data_quality as dq  # noqa: E402
from neuroimaging.confounds import get_regime, regime_design  # noqa: E402

REGISTER = "friends"
DATASET = "friends.fmriprep"
TR = 1.49  # CNeuroMod's functional TR (every friends run)
DEFAULT_REGIME = "reference"  # functional_space/clean_timeseries.py's default
#: Video time 0 on the register's clock, relative to the first saved volume's start
#: (``--offset-s``). Run lengths do not pin it (the scan's end varies by more than a TR), so it was
#: set from the BOLD with an onset-shift scan of an HRF-convolved loudness regressor. That scan
#: assumes a canonical HRF, and here it reads about one TR early: against the same people's
#: responses to images with recorded onsets, the video starts with the first saved volume (0, not
#: ``-TR``). The value is kept so scores and caches stay comparable. FIR windows are therefore
#: labelled one TR late: delays 3-7 on this clock are true delays 2-6 TR. To line events with
#: recorded onsets up with this register, move them one TR earlier as well, or pass
#: ``--offset-s 0`` and shift the delays.
OFFSET_S = -TR
#: Segments scored per subject (the first N of the scored order): the largest count whose two-band
#: rescue fit fits one 80 GB GPU. Grouped 5 x 5 CV needs at least 7 episodes.
SCORED_SEGMENTS = 24
#: HCP-MMP1 area -> section table (names only, so its fsaverage grid does not matter).
AREA_TABLE = Path("tpl-fsaverage") / "anat" / "tpl-fsaverage_den-41k_atlas-HCPMMP1_dseg.tsv"
BOLD_KIND = "bold.dtseries.nii"
CONF_KIND = "timeseries.tsv"


def episode(task: str) -> str:
    """``s01e04a`` -> ``s01e04``: the CV group (a segment is one part of an episode)."""
    return task[:-1] if task[-1:].isalpha() else task


# ---------------------------------------------------------------------------
# segments

def runs(manifest: Path, role: str = "dev") -> pd.DataFrame:
    """One row per (subject, task) run of ``role``: bold and confounds paths, season."""
    m = pd.read_csv(manifest, sep="\t", dtype=str)
    m = m[(m["dataset"] == DATASET) & (m["role"] == role)]
    bold = m[m["kind"] == BOLD_KIND][["subject", "session", "task", "season", "path"]].rename(columns={"path": "bold"})
    conf = m[m["kind"] == CONF_KIND][["subject", "session", "task", "path"]].rename(columns={"path": "confounds"})
    out = bold.merge(conf, on=["subject", "session", "task"], how="left", validate="one_to_one")
    if out["confounds"].isna().any():
        bad = out[out["confounds"].isna()][["subject", "task"]].head(3).to_dict("records")
        raise RuntimeError(f"{int(out['confounds'].isna().sum())} {role} runs have no confounds row, e.g. {bad}")
    # a segment shown twice (a re-run in a later session) keeps its first showing: every other
    # subject saw each segment once, and a second viewing is a different response
    out = out.sort_values(["subject", "task", "session"])
    repeats = out[out.duplicated(["subject", "task"], keep="first")]
    for r in repeats.itertuples(index=False):
        print(f"note: {r.subject} {r.task} also in {r.session}; the first showing is kept", file=sys.stderr)
    out = out.drop_duplicates(["subject", "task"], keep="first")
    return out.sort_values(["subject", "task"]).reset_index(drop=True)


def video_path(media: Path, task: str, season: str) -> Path:
    return Path(media) / f"s{int(season)}" / f"friends_{task}.mkv"


def segments(a) -> pd.DataFrame:
    """Tasks every subject has (``--subjects`` or all in the manifest), one row per task."""
    r = runs(a.manifest, a.role)
    subs = sorted(r["subject"].unique()) if not a.subjects else [f"sub-{s.removeprefix('sub-')}" for s in a.subjects.split(",")]
    r = r[r["subject"].isin(subs)]
    counts = r.groupby("task")["subject"].nunique()
    common = counts[counts == len(subs)].index
    seg = r[r["task"].isin(common)].drop_duplicates("task")[["task", "season"]].sort_values("task").reset_index(drop=True)
    seg["video"] = [str(video_path(a.media, t, s)) for t, s in zip(seg["task"], seg["season"])]
    missing = [v for v in seg["video"] if not Path(v).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} segment videos are missing, e.g. {missing[0]}")
    seg.attrs["subjects"] = subs
    return seg


def cmd_segments(a) -> None:
    seg = segments(a)
    print(f"{len(seg)} {a.role} segments common to {', '.join(seg.attrs['subjects'])}")
    print(seg.groupby("season").size().to_string())


def video_seconds(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def n_volumes(path: Path) -> int:
    import nibabel as nib

    return int(nib.load(str(path)).shape[0])  # from the header: the data are not read


def cmd_timing(a) -> None:
    """Run length against video length for every run of the role (rule: arithmetic first)."""
    r = runs(a.manifest, a.role)
    if a.subjects:
        r = r[r["subject"].isin([f"sub-{s.removeprefix('sub-')}" for s in a.subjects.split(",")])]
    dur: dict[str, float] = {}
    rows = []
    for x in r.itertuples(index=False):
        if x.task not in dur:
            dur[x.task] = video_seconds(video_path(a.media, x.task, x.season))
        n = n_volumes(Path(a.root) / x.bold)
        rows.append({"subject": x.subject, "task": x.task, "n_vols": n, "run_s": round(n * TR, 3),
                     "video_s": round(dur[x.task], 3), "surplus_s": round(n * TR - dur[x.task], 3)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    s = out["surplus_s"]
    within = bool(((s >= 0) & (s < TR)).all())
    print(json.dumps({"runs": len(out), "surplus_s_min_q50_max": [float(s.min()), float(s.median()), float(s.max())],
                      "every_run_0_le_s_lt_TR": within,
                      "runs_outside": int((~((s >= 0) & (s < TR))).sum())}, indent=1))


# ---------------------------------------------------------------------------
# selection

def cmd_select(a) -> None:
    """Mask set (n per season, round robin, seeded) and the scored pool's seeded order."""
    seg = segments(a)
    rng = np.random.default_rng(a.seed)
    by_season = {s: list(rng.permutation(g["task"].to_numpy())) for s, g in seg.groupby("season", sort=True)}
    mask: list[str] = []
    seasons = sorted(by_season)
    i = 0
    while len(mask) < a.n_mask:
        s = seasons[i % len(seasons)]
        # a whole episode at a time, so no episode is split across the mask set and the pool
        if by_season[s]:
            ep = episode(by_season[s][0])
            take = [t for t in by_season[s] if episode(t) == ep]
            mask += take
            by_season[s] = [t for t in by_season[s] if episode(t) != ep]
        i += 1
        if i > 10_000:
            raise RuntimeError("cannot fill the mask set")
    pool = [t for t in seg["task"] if t not in set(mask)]
    pool = list(rng.permutation(np.array(pool, dtype=object)))
    out = {"register": REGISTER, "role": a.role, "subjects": seg.attrs["subjects"], "seed": a.seed,
           "n_mask_requested": a.n_mask, "mask": sorted(mask), "scored_order": [str(t) for t in pool],
           "note": "mask segments build the reliability mask and are never scored; score takes the "
                   "first N of scored_order; whole episodes go to the mask set"}
    dest = Path(a.work) / "selection.json"
    if dest.exists() and not a.force:
        old = json.loads(dest.read_text())
        if old != out:
            raise SystemExit(f"{dest} exists and differs; a selection is fixed once (--force to replace)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"mask {len(mask)} segments ({len({episode(t) for t in mask})} episodes); pool {len(pool)} -> {dest}")


def selection(work: Path) -> dict:
    p = Path(work) / "selection.json"
    if not p.exists():
        raise FileNotFoundError(f"{p}: run `select` first")
    return json.loads(p.read_text())


def tasks_for(a) -> list[str]:
    sel = selection(a.work)
    if getattr(a, "tasks", None):
        return a.tasks.split(",")
    if getattr(a, "set", None) == "mask":
        return sel["mask"]
    n = getattr(a, "n_segments", None)
    return sel["scored_order"][:n] if n else sel["scored_order"]


# ---------------------------------------------------------------------------
# features

def cmd_features(a) -> None:
    py = a.extractor_python or sys.executable
    seg = segments(a).set_index("task")
    for task in tasks_for(a):
        for model in a.models.split(","):
            out = Path(a.work) / "features" / task / f"{model}.csv"
            if out.with_suffix(".meta.json").exists() and not a.redo:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [py, "-m", "aud2psy.cli", model, seg.loc[task, "video"], "-o", str(out), "--hop", "0.5"]
            t0 = time.time()
            subprocess.run(cmd, check=True)
            print(f"{task} {model} {time.time() - t0:.1f}s", flush=True)


def load_features(work: Path, task: str, bands: dict[str, str]) -> FrameFeatures:
    """One segment's feature frames: every model table on its ``time`` grid, columns by band."""
    import re

    d = Path(work) / "features" / task
    tables = [pd.read_csv(p, float_precision="round_trip").set_index("time") for p in sorted(d.glob("*.csv"))]
    if not tables:
        raise FileNotFoundError(f"no feature tables in {d}")
    df = pd.concat([t.drop(columns=[c for c in t.columns if c in ("stimulus_id", "filename")]) for t in tables],
                   axis=1, join="inner").sort_index()
    cols, layout = [], {}
    for band, pattern in bands.items():
        got = [c for c in df.columns if re.search(pattern, c) and c not in cols]
        if not got:
            raise KeyError(f"{d}: no column matches band {band!r} ({pattern})")
        layout[band] = slice(len(cols), len(cols) + len(got))
        cols += got
    # aud2psy declares the trailing grid window `undefinable` (at most one row per clip): drop it
    if len(df) and not np.isfinite(df[cols].iloc[-1].to_numpy(np.float64)).all():
        df = df.iloc[:-1]
    times = df.index.to_numpy(np.float64)
    step = np.diff(times)
    if not np.allclose(step, 0.5):
        raise RuntimeError(f"{d}: tables are not on one 0.5 s grid")
    x = df[cols].to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise RuntimeError(f"{d}: {int((~np.isfinite(x)).any(1).sum())} frames hold an undefined value; this "
                           "register takes ungated features only")
    return FrameFeatures(task, times - times[0], x, 0.5, layout)


# ---------------------------------------------------------------------------
# responses

def run_row(a, sub: str, task: str):
    r = runs(a.manifest, a.role)
    hit = r[(r["subject"] == sub) & (r["task"] == task)]
    if len(hit) != 1:
        raise KeyError(f"{sub} {task}: {len(hit)} manifest runs")
    return hit.iloc[0]


def cleaned_path(work: Path, sub: str, task: str) -> Path:
    return Path(work) / "cleaned" / sub / f"{task}.npy"


def clean_run(a, sub: str, task: str) -> Path:
    """Residualise one run on the regime's design; NaN rows are non-steady-state volumes."""
    import nibabel as nib

    dest = cleaned_path(a.work, sub, task)
    if dest.exists() and not getattr(a, "redo", False):
        return dest
    row = run_row(a, sub, task)
    raw = np.asarray(nib.load(str(Path(a.root) / row["bold"])).get_fdata(dtype=np.float32))
    conf = pd.read_csv(Path(a.root) / row["confounds"], sep="\t")
    design = regime_design(get_regime(a.regime), conf)
    finite = np.isfinite(raw[~design.nss]).all(axis=0)
    varying = np.ptp(np.where(np.isfinite(raw[~design.nss]), raw[~design.nss], 0), axis=0) > 0
    valid = finite & varying
    out = np.full(raw.shape, np.nan, dtype=np.float32)
    out[:, valid] = dq.clean(raw[:, valid], design).residuals
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part.npy")
    np.save(tmp, out)
    tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps({
        "bold": row["bold"], "confounds": row["confounds"], "regime": a.regime,
        "regime_version": design.regime.version, "n_vols": int(raw.shape[0]), "nss": int(design.nss.sum()),
        "invalid_columns": int((~valid).sum())}, indent=1))
    return dest


def cmd_clean(a) -> None:
    for sub in [f"sub-{s.removeprefix('sub-')}" for s in a.sub.split(",")]:
        for task in tasks_for(a):
            t0 = time.time()
            p = clean_run(a, sub, task)
            print(f"{sub} {task} -> {p} ({time.time() - t0:.1f}s)", flush=True)


def volume_rows(n_vols: int, nss: np.ndarray, video_s: float, offset_s: float,
                delays=h.fs_enc.DELAYS_TR) -> np.ndarray:
    """Volumes kept: steady state, and every delay's read inside the video.

    Volume ``v`` starts at video time ``v * TR - offset_s`` and reads bins from
    ``start - max(delays) * TR`` to ``start + TR - min(delays) * TR``.
    """
    v = np.arange(n_vols)
    start = v * TR - offset_s
    ok = (start - max(delays) * TR >= -1e-6) & (start + TR - min(delays) * TR <= video_s + 1e-6)
    return v[ok & ~nss]


# ---------------------------------------------------------------------------
# the ISC mask

def cmd_isc(a) -> None:
    t0 = time.time()
    sel = selection(a.work)
    subs = sel["subjects"]
    stacks, bounds, at = [], [], 0
    for task in sel["mask"]:
        series = [np.load(cleaned_path(a.work, s, task)) for s in subs]
        n = min(len(x) for x in series)  # runs of one segment can differ by a volume
        keep = np.ones(n, bool)
        for x in series:
            keep &= np.isfinite(x[:n]).any(axis=1)  # drop non-steady-state rows of any subject
        z = np.stack([rel._zscore(x[:n][keep]) for x in series])
        if z.shape[1] <= 2 * rel.MIN_SHIFT_TR:
            raise RuntimeError(f"{task}: {z.shape[1]} volumes is too short for the shift null")
        stacks.append(z)
        bounds.append((at, at + z.shape[1]))
        at += z.shape[1]
    z = np.concatenate(stacks, axis=1)
    valid = np.isfinite(z).all(axis=(0, 1))
    zv = z[:, :, valid]
    r = rel.mean_pair_corr(zv)
    rng = np.random.default_rng(rel.SEED)
    exceed = np.zeros(r.size, np.int64)
    for _ in range(a.n_null):
        exceed += rel.mean_pair_corr(rel.shifted(zv, bounds, rng)) >= r
    p = (1 + exceed) / (a.n_null + 1)
    q = rel.bh(p)

    def full(v, fill=np.nan):
        out = np.full(valid.size, fill, dtype=np.float32 if fill is not False else bool)
        out[valid] = v
        return out

    mask = full(q < rel.Q, False)
    dest = Path(a.work) / "isc.npz"
    np.savez(dest, r_mean=full(r), p=full(p), q=full(q), mask=mask, valid=valid)
    side = {"register": REGISTER, "statistic": "mean inter-subject correlation (reliability.py films statistic, "
                                               "subjects in place of showings)",
            "subjects": subs, "segments": sel["mask"], "volumes": int(z.shape[1]),
            "null": {"kind": "independent circular shift per subject per segment", "n": a.n_null, "seed": rel.SEED,
                     "min_shift_tr": rel.MIN_SHIFT_TR},
            "q": rel.Q, "n_valid": int(valid.sum()), "n_mask": int(mask.sum()),
            "r_mean_q50_q95_q99": [round(float(v), 4) for v in np.quantile(r, [0.5, 0.95, 0.99])],
            "seconds": round(time.time() - t0, 1)}
    dest.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps(side, indent=1))


# ---------------------------------------------------------------------------
# the onset scan

def glover(tr: float, length_s: float = 32.0) -> np.ndarray:
    """SPM / Glover canonical HRF sampled at ``tr`` (peak ~5 s, undershoot ~15 s)."""
    from scipy.stats import gamma

    t = np.arange(0, length_s, tr)
    hrf = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0
    return hrf / hrf.sum()


def cmd_onset(a) -> None:
    """Per shift s (whole TRs): a feature column, HRF-convolved and sampled at ``v*TR - s*TR``, against
    each cleaned column; the mean r of the top ``--top`` columns and the count with Fisher z > 5."""
    sub = f"sub-{a.sub.removeprefix('sub-')}"
    tasks = tasks_for(a)
    shifts = list(range(-a.max_shift, a.max_shift + 1))
    res = {s: [] for s in shifts}
    ys, regs = [], {s: [] for s in shifts}
    for task in tasks:
        feat = pd.read_csv(Path(a.work) / "features" / task / f"{a.model}_frames.csv").set_index("time").sort_index()
        feat = feat[np.isfinite(feat[a.column])]
        f = feat[a.column].to_numpy(np.float64)
        y = np.load(cleaned_path(a.work, sub, task))
        n = len(y)
        grid = feat.index.to_numpy() - feat.index[0]
        hrf_hi = glover(0.5)
        conv = np.convolve(f - f.mean(), hrf_hi)[: f.size]
        keep = np.isfinite(y).any(axis=1)  # NaN rows = non-steady state; NaN columns = invalid
        y = y[keep]
        ys.append(rel._zscore(y))
        for s in shifts:
            t = np.arange(n)[keep] * TR - s * TR
            regs[s].append(np.interp(t, grid, conv, left=0.0, right=0.0))
    y = np.concatenate(ys)
    valid = np.isfinite(y).all(axis=0)
    y = y[:, valid]
    if y.shape[0] < 100 or y.shape[1] < a.top:
        raise RuntimeError(f"onset: {y.shape[0]} rows x {y.shape[1]} valid columns is too few to read")
    for s in shifts:
        x = np.concatenate(regs[s])
        x = (x - x.mean()) / x.std()
        r = (x @ y) / len(x)
        z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(len(x) - 3)
        top = np.sort(r)[-a.top:]
        res[s] = {"top_mean_r": round(float(top.mean()), 5), "n_z_gt_5": int((z > 5).sum())}
    if any(not np.isfinite(res[s]["top_mean_r"]) for s in shifts):
        raise RuntimeError(f"onset: non-finite top-{a.top} mean r: {res}")
    best_top = max(shifts, key=lambda s: res[s]["top_mean_r"])
    best_n = max(shifts, key=lambda s: res[s]["n_z_gt_5"])
    out = {"sub": sub, "tasks": tasks, "model": a.model, "column": a.column, "shifts_tr": res,
           "argmax_top_mean": best_top, "argmax_count": best_n, "agree": best_top == best_n}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# plan / score

class Request:
    def __init__(self, a) -> None:
        self.a = a
        self.sub = f"sub-{a.sub.removeprefix('sub-')}"
        self.tasks = tasks_for(a)
        self.bands = dict(part.split("=", 1) for part in a.bands.split(","))
        self.feats = {t: load_features(a.work, t, self.bands) for t in self.tasks}
        seg = segments(a).set_index("task")
        self.video_s = {t: float(seg.loc[t, "video_s"]) if "video_s" in seg else video_seconds(seg.loc[t, "video"])
                        for t in self.tasks}
        # the rescue spaces' spec (harness ``model_spec``: float64 eigh, alphas batched, per-group
        # sums for ``rescue.py read``'s group bootstrap), so friends add-one reads match films'
        self.spec = dataclasses.replace(h.model_spec(a.solver, a.n_iter, group_sums=True),
                                        outer_folds=a.outer_folds)
        prov = hashlib.sha256()
        for t in self.tasks:
            prov.update(cleaned_path(a.work, self.sub, t).with_suffix(".json").read_bytes())
        self.register = {"name": REGISTER, "design": "fir", "tr": TR, "frame_s": 0.5,
                         "delays_tr": list(h.fs_enc.DELAYS_TR), "groups": "episode",
                         "offset_s": a.offset_s, "segments": list(self.tasks),
                         "responses": {"space": "fsLR 91k", "regime": a.regime,
                                       "standardize": "z-score per column per segment",
                                       "cleaned_sha256": prov.hexdigest()}}
        self.key = cache_key(feature_set_hash(self.feats.values()), self.register, self.spec, self.sub)

    def design(self):
        xs, ys, groups, bands = [], [], [], None
        for t in self.tasks:
            y = np.load(cleaned_path(self.a.work, self.sub, t))
            v = volume_rows(len(y), ~np.isfinite(y).any(axis=1), self.video_s[t], self.a.offset_s)
            starts = v * TR - self.a.offset_s
            x, bands = fir_design(self.feats[t], starts, TR, h.fs_enc.DELAYS_TR, end=self.video_s[t])
            xs.append(x)
            ys.append(rel._zscore(y[v]))
            groups += [episode(t)] * len(v)
        return np.concatenate(xs), np.concatenate(ys).astype(np.float32), np.array(groups), bands

    def summary(self) -> dict:
        first = next(iter(self.feats.values()))
        return {"register": REGISTER, "sub": self.sub, "segments": len(self.tasks),
                "episodes": len({episode(t) for t in self.tasks}),
                "bands": {b: sl.stop - sl.start for b, sl in first.bands.items()},
                "outer_folds": self.spec.outer_folds}


def cmd_plan(a) -> None:
    req = Request(a)
    cache = ScoreCache(a.cache)
    print(json.dumps({**req.summary(), "spec_hash": req.key["spec_hash"], "feature_hash": req.key["feature_hash"],
                      "path": str(cache.path(req.key)), "cached": cache.get(req.key) is not None}, indent=2))


def cmd_score(a) -> None:
    req = Request(a)
    cache = ScoreCache(a.cache)
    hit = cache.get(req.key)
    if hit is not None:
        print(f"cached: {cache.path(req.key)}\n{json.dumps(hit.summary)}")
        return
    t0 = time.time()
    x, y, groups, bands = req.design()
    t_load = time.time() - t0
    peak = None
    if a.backend.startswith("torch_cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats()
    result = score(x, y, groups, bands, req.spec, backend=a.backend)
    if a.backend.startswith("torch_cuda"):
        import torch

        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    seconds = {"load": round(t_load, 1), "score": round(time.time() - t0 - t_load, 1)}
    h._ensure_root(Path(a.cache))
    dest = cache.put(req.key, result, {**h.provenance(a.backend, seconds), "gpu_peak_gib": peak},
                     {"bands": req.bands, "rows": int(x.shape[0]), "design_columns": int(x.shape[1])})
    print(f"wrote {dest}\n{json.dumps({'rows': int(x.shape[0]), 'seconds': seconds, 'gpu_peak_gib': peak, **result.summary})}")


# ---------------------------------------------------------------------------
# rois: HCP-MMP1 sections on the register's grayordinates

def grayordinate_sections(dlabel: Path, bold: Path, area_table: Path) -> pd.DataFrame:
    """One row per grayordinate of ``bold``'s CIFTI: its HCP-MMP1 area and 22-section name
    (``""`` off cortex and on the medial wall). Matched by (structure, vertex), so the
    dlabel's own grayordinate order does not matter; every area of the table must appear."""
    import nibabel as nib

    ref = nib.load(str(bold)).header.get_axis(1)
    img = nib.load(str(dlabel))
    lax, table = img.header.get_axis(1), img.header.get_axis(0).label[0]
    keys = np.asarray(img.get_fdata(dtype=np.float32)[0]).astype(int)
    for st in ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"):
        if lax.nvertices.get(st) != ref.nvertices.get(st):
            raise ValueError(f"{dlabel}: {st} has {lax.nvertices.get(st)} vertices, the BOLD "
                             f"{ref.nvertices.get(st)}")
    area_of = {(st, int(v)): table[k][0] for st, v, k in zip(lax.name, lax.vertex, keys) if v >= 0}
    areas = pd.read_csv(area_table, sep="\t")
    section_of = dict(zip(areas["name"], areas["section"]))
    rows = []
    for i, (st, v) in enumerate(zip(ref.name, ref.vertex)):
        a = area_of.get((st, int(v)), "") if v >= 0 else ""
        rows.append({"column": i, "structure": st.removeprefix("CIFTI_STRUCTURE_"), "vertex": int(v),
                     "area": a, "section": section_of.get(a, "")})
    out = pd.DataFrame(rows)
    named = {a for a in area_of.values() if a and a != "???"}
    unknown = sorted(named - set(section_of))
    if unknown:
        raise ValueError(f"{dlabel}: {len(unknown)} labels are not HCP-MMP1 areas, e.g. {unknown[:3]}")
    missing = sorted(set(section_of) - set(out["area"]))
    if missing:
        raise ValueError(f"{len(missing)} HCP-MMP1 areas cover no grayordinate, e.g. {missing[:3]}")
    return out


def cmd_rois(a) -> None:
    import cha

    bold = Path(a.root) / runs(a.manifest, a.role).iloc[0]["bold"]
    area_table = Path(a.area_table) if a.area_table else cha.Paths().atlases / AREA_TABLE
    out = grayordinate_sections(Path(a.dlabel), bold, area_table)
    dest = Path(a.work) / "rois.tsv"
    out.to_csv(dest, sep="\t", index=False)
    per = out[out["section"] != ""].groupby("section").size()
    side = {"register": REGISTER, "family": "familyD (HCP-MMP1 22 sections, hemispheres pooled)",
            "dlabel": {"path": str(Path(a.dlabel).resolve()), "sha256": file_sha256(Path(a.dlabel))},
            "area_table": {"path": str(area_table), "sha256": file_sha256(area_table)},
            "reference_bold": str(bold), "columns": len(out), "sectioned": int(per.sum()),
            "sections": {k: int(v) for k, v in per.items()}}
    dest.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps(side, indent=1))


def file_sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
    return d.hexdigest()


# ---------------------------------------------------------------------------
# read: rescue.py's rule on this register

def _scored(a, cache, sub: str, bands: str):
    """The cached score of ``bands`` for ``sub``, keyed exactly as ``score`` keys it."""
    req = Request(argparse.Namespace(**{**vars(a), "sub": sub, "bands": bands}))
    got = cache.get(req.key)
    if got is None:
        raise SystemExit(f"sub-{sub.removeprefix('sub-')} --bands {bands} is not scored: {cache.path(req.key)}; "
                         f"run cneuromod.py score with these --bands (same segments, offset and folds)")
    if got.groups is None:
        raise SystemExit(f"{cache.path(req.key)} has no per-group sums")
    return req.key, got


def cmd_read(a) -> None:
    import rescue as rs
    from braintwill.encoding import resampled_r2

    rule = rs.RULE
    base_bands = dict(part.split("=", 1) for part in a.base.split(","))
    members = dict(m.split("=", 1) for m in a.member)
    clash = sorted(set(members) & set(base_bands))
    if clash:
        raise SystemExit(f"member names collide with base bands: {clash}")
    rois_t = pd.read_csv(a.rois or Path(a.work) / "rois.tsv", sep="\t", keep_default_na=False)
    labels = rois_t["section"].to_numpy(object)
    with np.load(Path(a.work) / "isc.npz") as z:
        mask = z["mask"]
    if labels.size != mask.size:
        raise RuntimeError(f"ROI table has {labels.size} columns, the ISC mask {mask.size}")
    cache = ScoreCache(a.cache)
    subs = [f"sub-{s.removeprefix('sub-')}" for s in (a.subs.split(",") if a.subs else selection(a.work)["subjects"])]
    per = {m: {} for m in members}
    keys, checks = {}, {}
    for sub in subs:
        bkey, base = _scored(a, cache, sub, a.base)
        keys[sub] = {"base": bkey["feature_hash"], "spec": bkey["spec_hash"]}
        v = base.valid
        if v.size != mask.size:
            raise RuntimeError(f"{sub}: scores hold {v.size} columns, the ISC mask {mask.size}")
        back = resampled_r2(rs._restrict(base.groups, np.flatnonzero(v)), np.ones(len(base.groups["labels"])))
        checks[sub] = float(np.nanmax(np.abs(back - base.r2[v])))
        if checks[sub] > 1e-4:
            raise RuntimeError(f"{sub}: per-group sums miss the stored R² by {checks[sub]:.2g}")
        rois = rs.roi_columns(labels, mask, v, rule["min_cols"])
        counts = rs.draw_counts(len(base.groups["labels"]), rule["n_boot"], rule["seed"])
        for m, pattern in members.items():
            mkey, got = _scored(a, cache, sub, f"{a.base},{m}={pattern}")
            keys[sub][m] = mkey["feature_hash"]
            if not np.array_equal(got.valid, v):
                raise RuntimeError(f"{sub} {m}: valid columns differ from the base's")
            d = rs.roi_deltas(base.groups, got.groups, rois, counts)
            adj = rs.holm({r: x["p"] for r, x in d.items()})
            per[m][sub] = {r: {**x, "p_holm": adj[r]} for r, x in d.items()}
            print(f"{sub} {m}: {len(d)} ROIs; best ΔR² "
                  f"{max((x['delta'] for x in d.values()), default=float('nan')):.4f}", flush=True)
    out = {"block": a.block, "register": REGISTER, "subjects": subs, "rule": rule,
           "base": base_bands, "members": {m: {**rs.verdict(per[m], rule), "per_subject": per[m]} for m in members},
           "mask": {"kind": "ISC", "path": str(Path(a.work) / "isc.npz"), "n": int(mask.sum())},
           "keys": keys, "group_sums_check_max_abs": checks,
           "provenance": h.provenance("read", {}),
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / f"rescue_{a.block}_{REGISTER}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    rows = [{"member": m, "sub": s, "roi": r, **x} for m in members for s, d in per[m].items() for r, x in d.items()]
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    for m in members:
        v = out["members"][m]
        print(f"{m}: {'RESCUED by ' + ', '.join(v['rescued_by']) if v['rescued'] else 'not rescued'}")
    print(f"wrote {stem}.json, {stem}.csv")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)

    def common(p, work=True):
        p.add_argument("--manifest", type=Path, required=True, help="CNeuroMod manifest.tsv")
        p.add_argument("--root", type=Path, required=True, help="root the manifest's paths are relative to")
        p.add_argument("--media", type=Path, required=True, help="friends video root (s1/ ... s7/)")
        p.add_argument("--role", default="dev")
        p.add_argument("--subjects", help="comma list (default: every subject the manifest lists)")
        p.add_argument("--regime", default=DEFAULT_REGIME)
        if work:
            p.add_argument("--work", type=Path, required=True, help="selection, features and cleaned series")
        return p

    def segment_set(p, n_default=None):
        p.add_argument("--tasks", help="comma list of segments (overrides --set)")
        p.add_argument("--set", choices=["mask", "pool"], help="mask = the ISC set; pool = the scored order (default)")
        p.add_argument("--n-segments", type=int, default=n_default,
                       help="the first N of the scored order" + (f" (default {n_default})" if n_default else ""))
        return p

    def fit_args(p, sub=True):
        if sub:
            p.add_argument("--sub", required=True)
        p.add_argument("--offset-s", type=float, default=OFFSET_S,
                       help=f"video t 0 = first volume start + offset (default {OFFSET_S})")
        p.add_argument("--solver", default="random_search")
        p.add_argument("--n-iter", type=int)
        p.add_argument("--outer-folds", type=int, default=h.OUTER_FOLDS)
        p.add_argument("--backend", default="torch_cuda")
        p.add_argument("--cache", type=Path, required=True, help="score cache (never this dataset's derivatives)")
        return p

    common(sub.add_parser("segments"), work=False).set_defaults(func=cmd_segments)
    p = common(sub.add_parser("timing"), work=False)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_timing)
    p = common(sub.add_parser("select"))
    p.add_argument("--n-mask", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_select)
    for name, func in (("features", cmd_features), ("clean", cmd_clean)):
        p = segment_set(common(sub.add_parser(name)))
        p.add_argument("--redo", action="store_true")
        if name == "features":
            p.add_argument("--models", default="loudness,spectral")
            p.add_argument("--extractor-python", help="interpreter with aud2psy (default: this one)")
        else:
            p.add_argument("--sub", required=True, help="comma list of subjects")
        p.set_defaults(func=func)
    p = common(sub.add_parser("isc"))
    p.add_argument("--n-null", type=int, default=rel.N_NULL)
    p.set_defaults(func=cmd_isc)
    p = segment_set(common(sub.add_parser("onset")))
    p.add_argument("--sub", required=True)
    p.add_argument("--model", default="loudness")
    p.add_argument("--column", required=True)
    p.add_argument("--max-shift", type=int, default=3)
    p.add_argument("--top", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_onset)
    for name, func in (("plan", cmd_plan), ("score", cmd_score)):
        p = fit_args(segment_set(common(sub.add_parser(name)), SCORED_SEGMENTS))
        p.add_argument("--bands", required=True, help="name=regex,... over the feature tables' columns")
        p.set_defaults(func=func)
    p = common(sub.add_parser("rois"))
    p.add_argument("--dlabel", type=Path, required=True, help="HCP-MMP1 on fsLR 32k (BALSA dlabel)")
    p.add_argument("--area-table", type=Path, help=f"area -> section table (default <atlases>/{AREA_TABLE})")
    p.set_defaults(func=cmd_rois)
    p = segment_set(common(sub.add_parser("read")), SCORED_SEGMENTS)
    fit_args(p, sub=False)
    p.add_argument("--block", required=True, help="the reduced block's label (output name)")
    p.add_argument("--base", required=True, help="the base fit's --bands (name=regex,...)")
    p.add_argument("--member", action="append", required=True,
                   help="name=regex: the member band added to the base (repeat per member)")
    p.add_argument("--subs", help="comma list (default: the selection's subjects)")
    p.add_argument("--rois", type=Path, help="ROI table (default <work>/rois.tsv)")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_read)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
