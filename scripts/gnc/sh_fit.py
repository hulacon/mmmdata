#!/usr/bin/env python3
"""Spherical-harmonic fit of the scanner's GNC field, held out by head placement.

Reads the per-placement twin fields written by ``twin_field.py`` (one directory per
session under ``--root``, each with ``pairs.json`` and ``<pair>/field.nii.gz``) and fits
one field for the gradient coil, scored on placements the fit never saw.

Model. A gradient coil's nonlinearity displaces the encoded position along each
physical axis by a harmonic function of position, so each displacement component
(mm, scanner LPS, origin at isocentre) is a sum of real regular solid harmonics,
the form a vendor ``.grad`` file stores:

    d_j(p) = sum_{n<=L, m<=n} (r/R)^n P_n^m(cos theta) [a_nm^j cos(m phi) + b_nm^j sin(m phi)]

with P_n^m Schmidt semi-normalised and R = ``R_FIT_MM`` (an internal scale; the
coefficients are re-expressed at the vendor radius on export). Every term from n = 0
is included, so a translation or linear part the data carry is fitted, not assumed away.

Units. One placement (one head position in one session) is one unit. Its T1w pairs
are averaged (two pairs at one placement measure one field; see twin_field.py floor),
and it contributes
``N_TRAIN`` brain points to training, so sessions with two T1w pairs are not
weighted double. Order L is chosen by inner leave-one-placement-out mean squared
residual inside the training placements only.

Subcommands (all outputs under ``--root``, a scratch directory):

    fov      per placement, the EPI field of view: the single-band reference of
             the BOLD run acquired nearest the T1w pair (by series number;
             diffusion SBRefs excluded), converted from the source DICOM with the
             BIDS conversion's dcm2niix; writes <placement>/fov.json
    samples  per placement: training points (brain), scoring points (brain ∩ EPI
             FOV, every second voxel per axis), the T2w / coronal cross-check
             points, and the pre-fit frame check; writes samples.npz + check.json
    check    prints every placement's frame check (no fit, no held-out number)
    fit      outer leave-one-placement-out fit and the bar's legs 2-4, the T2w
             cross-check, and a fit on all placements; writes fit.json and
             coefs_all.json

Usage:
    python sh_fit.py fov     --root <d2_twins dir> [--placements sub-##_ses-## ...]
    python sh_fit.py samples --root <d2_twins dir> [--placements ...]
    python sh_fit.py check   --root <d2_twins dir>
    python sh_fit.py fit     --root <d2_twins dir> --bbr-root <stage0_armB dir>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from math import factorial
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.special import lpmv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_field as tf  # noqa: E402  (same directory; shares the converter and config)

SCHEMA_VERSION = "1.0"
# Fixed before any held-out number was read; changing one means re-reading the bar from scratch.
R_FIT_MM = 100.0            # internal radius scale: points sit within ~1.3 R, so columns stay comparable
ORDERS = tuple(range(1, 11))  # candidate maximum degree L
N_TRAIN = 30_000            # training points per placement, brain mask, fixed seed
SCORE_STRIDE = 2            # scoring keeps every 2nd voxel per axis (1/8 of brain ∩ FOV)
SEED = 0
CHECK_SMOOTH_VOX = 2.0      # Gaussian sigma for the frame check's |d| minimum
BAR = {"median_mm": 0.1, "p95_mm": 0.3, "removed_at_p95": 0.90, "bbr_ratio": (0.5, 2.0)}
LPS = np.diag([-1.0, -1.0, 1.0])
SBREF = re.compile(r"^Series_(\d+)_(.+)_SBRef$")


# ---------------------------------------------------------------------------
# Basis
# ---------------------------------------------------------------------------

def n_terms(order: int) -> int:
    return (order + 1) ** 2


def term_labels(order: int) -> list[tuple[int, int, str]]:
    """(n, m, 'c'|'s') per column, ordered by degree so a lower order is a leading block."""
    out = []
    for n in range(order + 1):
        out.append((n, 0, "c"))
        for m in range(1, n + 1):
            out += [(n, m, "c"), (n, m, "s")]
    return out


def solid_harmonics(pos_mm: np.ndarray, order: int, radius_mm: float = R_FIT_MM) -> np.ndarray:
    """Real regular solid harmonics, Schmidt semi-normalised, at (N, 3) LPS points (mm).

    Column order is ``term_labels(order)``. Legendre functions carry no Condon-Shortley
    phase (the geophysics / vendor convention).
    """
    p = np.asarray(pos_mm, dtype=np.float64) / radius_mm
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    with np.errstate(invalid="ignore", divide="ignore"):
        ct = np.where(r > 0, z / r, 1.0)
    phi = np.arctan2(y, x)
    cols = []
    for n in range(order + 1):
        rn = r ** n
        for m in range(n + 1):
            pnm = lpmv(m, n, ct) * (-1.0) ** m  # undo scipy's Condon-Shortley phase
            if m:
                pnm = pnm * np.sqrt(2.0 * factorial(n - m) / factorial(n + m))
                cols += [rn * pnm * np.cos(m * phi), rn * pnm * np.sin(m * phi)]
            else:
                cols.append(rn * pnm)
    return np.stack(cols, axis=1)


def moments(pos: np.ndarray, d: np.ndarray, order: int) -> dict:
    A = solid_harmonics(pos, order)
    return {"G": A.T @ A, "b": A.T @ d, "yy": (d * d).sum(axis=0), "n": len(d)}


def solve(G: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, *_ = np.linalg.lstsq(G, b, rcond=None)
    return c


def mse_from_moments(mom: dict, c: np.ndarray) -> float:
    """Mean squared residual magnitude on one placement, from its moments alone."""
    k = c.shape[0]
    G, b = mom["G"][:k, :k], mom["b"][:k]
    sse = mom["yy"].sum() - 2.0 * np.sum(c * b) + np.sum(c * (G @ c))
    return float(sse / mom["n"])


def select_order(moms: dict[str, dict], train: list[str]) -> tuple[int, dict[int, float]]:
    """L minimising inner leave-one-placement-out MSE (equal weight per inner placement)."""
    kmax = n_terms(max(ORDERS))
    G_all = sum(moms[p]["G"] for p in train)
    b_all = sum(moms[p]["b"] for p in train)
    cv = {}
    for L in ORDERS:
        k = n_terms(L)
        errs = []
        for i in train:
            G = (G_all - moms[i]["G"])[:k, :k]
            b = (b_all - moms[i]["b"])[:k]
            errs.append(mse_from_moments(moms[i], solve(G, b)))
        cv[L] = float(np.mean(errs))
    assert kmax == G_all.shape[0]
    return min(cv, key=cv.get), cv


def fit_on(moms: dict[str, dict], train: list[str], order: int) -> np.ndarray:
    k = n_terms(order)
    G = sum(moms[p]["G"] for p in train)[:k, :k]
    b = sum(moms[p]["b"] for p in train)[:k]
    return solve(G, b)


def evaluate(pos: np.ndarray, c: np.ndarray) -> np.ndarray:
    order = int(round(np.sqrt(c.shape[0]))) - 1
    out = np.empty((len(pos), 3))
    for s in range(0, len(pos), 200_000):
        out[s:s + 200_000] = solid_harmonics(pos[s:s + 200_000], order) @ c
    return out


def affine_part(pos: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Least-squares d ≈ t + M p over the points; returns M (3x3, per mm)."""
    X = np.column_stack([np.ones(len(pos)), pos])
    coef, *_ = np.linalg.lstsq(X, d, rcond=None)
    return coef[1:].T


# ---------------------------------------------------------------------------
# Placements on disk
# ---------------------------------------------------------------------------

def placements(root: Path, only: list[str] | None) -> list[Path]:
    dirs = sorted(p for p in root.glob("sub-*_ses-*") if (p / "pairs.json").is_file())
    if only:
        missing = set(only) - {p.name for p in dirs}
        if missing:
            sys.exit(f"no twin fields for {sorted(missing)} under {root}")
        dirs = [p for p in dirs if p.name in only]
    if not dirs:
        sys.exit(f"no placements (sub-*_ses-*/pairs.json) under {root}")
    return dirs


def t1w_pairs(manifest: dict) -> list[dict]:
    return [p for p in manifest["pairs"] if p["name"].startswith("ABCD_T1w")]


def _series_number(series: str) -> int:
    return int(series.split("_")[1])


def cmd_fov(args) -> None:
    cfg = tf.load_config()["paths"]
    container = Path(cfg["singularity_dir"]) / tf.DCM2NIIX_CONTAINER
    for pdir in placements(args.root, args.placements):
        man = json.loads((pdir / "pairs.json").read_text())
        t1 = t1w_pairs(man)
        if not t1:
            sys.exit(f"{pdir.name}: no T1w pair")
        t1_num = min(_series_number(p["nd"]) for p in t1)
        dicom_dir = Path(man["dicom_dir"])
        cands = []
        for s in dicom_dir.iterdir():
            m = SBREF.match(s.name)
            if s.is_dir() and m and "diff" not in m.group(2):
                cands.append((abs(int(m.group(1)) - t1_num), int(m.group(1)), s))
        if not cands:
            sys.exit(f"{pdir.name}: no BOLD SBRef series under {dicom_dir}")
        _, num, series = min(cands)
        fdir = pdir / "fov"
        fdir.mkdir(exist_ok=True)
        nii = fdir / f"{series.name}.nii.gz"
        if not nii.exists():
            tf._run(["apptainer", "exec", "-B", "/gpfs", str(container), "dcm2niix", "-z", "y", "-b", "y",
                     "-ba", "y", "-x", "n", "-f", series.name, "-o", str(fdir), str(series)], fdir / "fov.log")
        img = nib.load(nii)
        rec = {"placement": pdir.name, "series": series.name, "series_number": num, "t1w_nd_series_number": t1_num,
               "shape": list(img.shape[:3]), "affine": img.affine.tolist(),
               "bbox_extent_mm": (np.abs(img.affine[:3, :3]) @ np.array(img.shape[:3])).round(1).tolist()}
        (pdir / "fov.json").write_text(json.dumps(rec, indent=2))
        print(f"{pdir.name}: {series.name} (Δseries {num - t1_num:+d}), bbox {rec['bbox_extent_mm']} mm")


# ---------------------------------------------------------------------------
# Samples + frame check
# ---------------------------------------------------------------------------

def _load_field(pair_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = nib.load(pair_dir / "field.nii.gz")
    m = np.asarray(nib.load(pair_dir / "brainmask.nii.gz").dataobj) > 0
    return np.asarray(f.dataobj, dtype=np.float32), m, f.affine


def _lps_points(ijk: np.ndarray, affine: np.ndarray) -> np.ndarray:
    ras = ijk @ affine[:3, :3].T + affine[:3, 3]
    return ras @ LPS.T


def _in_fov(pos_lps: np.ndarray, fov: dict) -> np.ndarray:
    A = np.asarray(fov["affine"])
    ras = pos_lps @ LPS.T
    vox = (ras - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T
    shape = np.asarray(fov["shape"])
    return np.all((vox >= -0.5) & (vox <= shape - 0.5), axis=1)


def _software(pdir: Path, series: str) -> str:
    side = json.loads((pdir / "nifti" / f"{series}.json").read_text())
    return str(side.get("SoftwareVersions", "unknown"))


def cmd_samples(args) -> None:
    rng = np.random.default_rng(SEED)
    for pdir in placements(args.root, args.placements):
        man = json.loads((pdir / "pairs.json").read_text())
        fov_file = pdir / "fov.json"
        if not fov_file.is_file():
            sys.exit(f"{pdir.name}: no fov.json; run `fov` first")
        fov = json.loads(fov_file.read_text())
        t1 = t1w_pairs(man)
        fields, masks, aff = [], [], None
        for p in t1:
            f, m, a = _load_field(pdir / p["name"])
            if aff is not None and not np.allclose(a, aff, atol=1e-4):
                sys.exit(f"{pdir.name}: T1w pairs are not on one grid")
            fields.append(f)
            masks.append(m)
            aff = a
        field = np.mean(fields, axis=0)
        mask = np.logical_and.reduce(masks)
        ijk = np.argwhere(mask)
        pos = _lps_points(ijk.astype(np.float64), aff)
        d = field[mask].astype(np.float64)
        fov_in = _in_fov(pos, fov)
        tr = rng.choice(len(pos), size=min(N_TRAIN, len(pos)), replace=False)
        sc = fov_in & np.all(ijk % SCORE_STRIDE == 0, axis=1)

        # Frame check: where the (lightly smoothed) field magnitude is smallest in the brain.
        sm = np.stack([ndimage.gaussian_filter(field[..., j], CHECK_SMOOTH_VOX) for j in range(3)], axis=-1)
        mag = np.linalg.norm(sm[mask], axis=1)
        k = int(np.argmin(mag))
        origin_vox = np.linalg.inv(aff) @ np.r_[0.0, 0.0, 0.0, 1.0]  # origin is the same point in RAS and LPS
        o = np.round(origin_vox[:3]).astype(int)
        origin_in_brain = bool(np.all((o >= 0) & (o < mask.shape)) and mask[tuple(o)])
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        check = {"placement": pdir.name, "t1w_pairs": [p["name"] for p in t1],
                 "software": _software(pdir, t1[0]["nd"]),
                 "brain_voxels": int(mask.sum()), "brain_fov_voxels": int(fov_in.sum()),
                 "fov_fraction_of_brain": float(fov_in.mean()),
                 "min_abs_field_at_lps_mm": pos[k].round(1).tolist(),
                 "min_abs_field_mm": float(mag[k]),
                 "min_distance_from_isocentre_mm": float(np.linalg.norm(pos[k])),
                 "isocentre_in_brain": origin_in_brain,
                 "brain_bbox_lps_mm": [lo.round(1).tolist(), hi.round(1).tolist()],
                 "field_median_mm": float(np.median(np.linalg.norm(d, axis=1)))}

        out = {"train_pos": pos[tr].astype(np.float32), "train_d": d[tr].astype(np.float32),
               "score_pos": pos[sc].astype(np.float32), "score_d": d[sc].astype(np.float32)}
        # Cross-check pairs (T2w, coronal T2): their own field and the T1w field at their points.
        cross = []
        for p in man["pairs"]:
            if p in t1:
                continue
            f2, m2, a2 = _load_field(pdir / p["name"])
            ijk2 = np.argwhere(m2)
            ijk2 = ijk2[np.all(ijk2 % SCORE_STRIDE == 0, axis=1)]
            pos2 = _lps_points(ijk2.astype(np.float64), a2)
            keep = _in_fov(pos2, fov)
            ijk2, pos2 = ijk2[keep], pos2[keep]
            vox1 = (pos2 @ LPS.T - aff[:3, 3]) @ np.linalg.inv(aff[:3, :3]).T
            inside = ndimage.map_coordinates(mask.astype(np.float32), vox1.T, order=0, mode="constant") > 0.5
            t1_at = np.stack([ndimage.map_coordinates(field[..., j], vox1.T, order=1, mode="nearest")
                              for j in range(3)], axis=1)
            name = p["name"]
            out[f"x_{name}_pos"] = pos2[inside].astype(np.float32)
            out[f"x_{name}_d"] = f2[tuple(ijk2[inside].T)].astype(np.float32)
            out[f"x_{name}_t1w"] = t1_at[inside].astype(np.float32)
            cross.append(name)
        check["cross_pairs"] = cross
        np.savez_compressed(pdir / "samples.npz", **out)
        (pdir / "check.json").write_text(json.dumps(check, indent=2))
        print(f"{pdir.name}: {len(tr)} train, {int(sc.sum())} score, cross {cross}; |d| min "
              f"{check['min_abs_field_mm']:.3f} mm at {check['min_distance_from_isocentre_mm']:.1f} mm from isocentre")


def cmd_check(args) -> None:
    rows = [json.loads((p / "check.json").read_text()) for p in placements(args.root, None) if (p / "check.json").is_file()]
    if not rows:
        sys.exit("no check.json; run `samples` first")
    print(f"{'placement':16} {'software':22} {'FOV∩brain':>9} {'min|d|':>7} {'dist':>6} {'iso in brain':>12}  min at (LPS mm)")
    for r in rows:
        print(f"{r['placement']:16} {r['software'][:22]:22} {r['fov_fraction_of_brain']:9.2f} {r['min_abs_field_mm']:7.3f} "
              f"{r['min_distance_from_isocentre_mm']:6.1f} {str(r['isocentre_in_brain']):>12}  {r['min_abs_field_at_lps_mm']}")


# ---------------------------------------------------------------------------
# Fit + bar
# ---------------------------------------------------------------------------

def _stats(v: np.ndarray) -> dict:
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def _bbr(bbr_root: Path, sub: str) -> list[float] | None:
    f = bbr_root / f"sub-{sub}" / f"sub-{sub}_desc-stage0_deltas.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text())["shared"]["B9_scale_diag_pct"]


def _code_version() -> str:
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown (not a git checkout)"


def cmd_fit(args) -> None:
    pdirs = placements(args.root, None)
    data = {}
    for p in pdirs:
        if not (p / "samples.npz").is_file():
            sys.exit(f"{p.name}: no samples.npz; run `samples` first")
        z = np.load(p / "samples.npz")
        data[p.name] = {k: z[k].astype(np.float64) for k in z.files}
        data[p.name]["check"] = json.loads((p / "check.json").read_text())
    names = sorted(data)
    Lmax = max(ORDERS)
    moms = {p: moments(data[p]["train_pos"], data[p]["train_d"], Lmax) for p in names}

    folds = []
    for h in names:
        train = [p for p in names if p != h]
        L, cv = select_order(moms, train)
        c = fit_on(moms, train, L)
        D = data[h]
        pred = evaluate(D["score_pos"], c)
        res = np.linalg.norm(D["score_d"] - pred, axis=1)
        raw = np.linalg.norm(D["score_d"], axis=1)
        M_fit = affine_part(D["score_pos"], pred)
        M_obs = affine_part(D["score_pos"], D["score_d"])
        fold = {"placement": h, "software": D["check"]["software"], "order": L, "inner_cv_mse": cv,
                "n_score": int(len(res)), "residual_mm": _stats(res), "field_mm": _stats(raw),
                "removed_at_p95": float(1.0 - np.percentile(res, 95) / np.percentile(raw, 95)),
                "affine_scale_pct_fit": (np.diag(M_fit) * 100).tolist(),
                "affine_scale_pct_observed": (np.diag(M_obs) * 100).tolist(), "cross": {}}
        fold["leg2_pass"] = bool(fold["residual_mm"]["median"] <= BAR["median_mm"]
                                 and fold["residual_mm"]["p95"] <= BAR["p95_mm"])
        fold["leg3_pass"] = bool(fold["removed_at_p95"] >= BAR["removed_at_p95"])
        for name in D["check"]["cross_pairs"]:
            pos, d2, t1 = D[f"x_{name}_pos"], D[f"x_{name}_d"], D[f"x_{name}_t1w"]
            fold["cross"][name] = {"n": int(len(pos)),
                                   "fit_vs_pair_mm": _stats(np.linalg.norm(d2 - evaluate(pos, c), axis=1)),
                                   "t1w_vs_pair_mm": _stats(np.linalg.norm(d2 - t1, axis=1))}
        folds.append(fold)

    # Leg 4: per subject, the median over its held-out placements of the fitted field's affine scale.
    subjects = {}
    for f in folds:
        subjects.setdefault(f["placement"].split("_")[0][4:], []).append(f)
    leg4 = {}
    for sub, fs in sorted(subjects.items()):
        bbr = _bbr(args.bbr_root, sub)
        fit_pct = np.median([f["affine_scale_pct_fit"] for f in fs], axis=0)
        obs_pct = np.median([f["affine_scale_pct_observed"] for f in fs], axis=0)
        row = {"placements": [f["placement"] for f in fs], "fit_scale_pct": fit_pct.tolist(),
               "observed_scale_pct": obs_pct.tolist(), "bbr_scale_pct": bbr}
        if bbr is None:
            row["pass"] = None  # no BBR output for this subject (never preprocessed): leg 4 not scored
        else:
            ok = []
            for ax in (0, 2):  # L-R and S-I; A-P excluded (SDC-constrained)
                ratio = fit_pct[ax] / bbr[ax] if bbr[ax] else np.nan
                ok.append(bool(ratio >= BAR["bbr_ratio"][0] and ratio <= BAR["bbr_ratio"][1]))
                row[f"ratio_{'LR' if ax == 0 else 'SI'}"] = float(ratio)
            row["pass"] = bool(all(ok))
        leg4[sub] = row

    L_all, cv_all = select_order(moms, names)
    c_all = fit_on(moms, names, L_all)
    labels = term_labels(L_all)
    coefs = {"schema_version": SCHEMA_VERSION, "model": "real regular solid harmonics, Schmidt semi-normalised, "
             "no Condon-Shortley phase; d_j(p) = sum c[k, j] (r/R)^n P_n^m(cos theta) {cos, sin}(m phi); "
             "p and d in mm, scanner LPS, origin at isocentre; d maps a corrected (DIS3D) point to its "
             "uncorrected position", "radius_mm": R_FIT_MM, "order": L_all, "inner_cv_mse": cv_all,
             "terms": [{"n": n, "m": m, "kind": k} for n, m, k in labels],
             "coef_mm": c_all.tolist(), "placements": names}
    (args.root / "coefs_all.json").write_text(json.dumps(coefs, indent=2))

    by_era = {}
    for f in folds:
        by_era.setdefault(f["software"], []).append(f["residual_mm"]["median"])
    summary = {
        "leg2_pass_all": all(f["leg2_pass"] for f in folds),
        "leg3_pass_all": all(f["leg3_pass"] for f in folds),
        "leg4_pass_all": all(r["pass"] for r in leg4.values() if r["pass"] is not None),
        "residual_median_by_era_mm": {k: float(np.median(v)) for k, v in by_era.items()},
        "orders_chosen": [f["order"] for f in folds],
    }
    summary["bar_pass"] = summary["leg2_pass_all"] and summary["leg3_pass_all"] and summary["leg4_pass_all"]
    out = {"schema_version": SCHEMA_VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
           "code_version": _code_version(), "bar": BAR,
           "settings": {"radius_mm": R_FIT_MM, "orders": list(ORDERS), "n_train": N_TRAIN, "score_stride": SCORE_STRIDE,
                        "seed": SEED, "bbr_root": str(args.bbr_root)},
           "summary": summary, "folds": folds, "leg4": leg4}
    (args.root / "fit.json").write_text(json.dumps(out, indent=2))

    print(f"{'held out':16} {'L':>2} {'res med':>7} {'res p95':>7} {'|d| p95':>7} {'removed':>7}  leg2 leg3")
    for f in folds:
        print(f"{f['placement']:16} {f['order']:2d} {f['residual_mm']['median']:7.3f} {f['residual_mm']['p95']:7.3f} "
              f"{f['field_mm']['p95']:7.3f} {f['removed_at_p95']:7.2f}  {str(f['leg2_pass']):5} {f['leg3_pass']}")
    print("\nleg 4 (scale %, L-R / S-I): fit | observed | BBR 9-dof")
    for sub, r in leg4.items():
        b = r["bbr_scale_pct"]
        print(f"  sub-{sub}: {r['fit_scale_pct'][0]:+.2f} / {r['fit_scale_pct'][2]:+.2f} | "
              f"{r['observed_scale_pct'][0]:+.2f} / {r['observed_scale_pct'][2]:+.2f} | "
              + (f"{b[0]:+.2f} / {b[2]:+.2f}  pass={r['pass']}" if b else "no BBR"))
    print("\nsummary:", json.dumps(summary, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fov", "samples", "check", "fit"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, type=Path, help="twin_field.py output root (one dir per placement)")
        if name in ("fov", "samples"):
            p.add_argument("--placements", nargs="*", help="sub-##_ses-## dirs (default: all)")
        if name == "fit":
            p.add_argument("--bbr-root", required=True, type=Path,
                           help="alignment-strategy stage-0 arm-B output (sub-##/sub-##_desc-stage0_deltas.json)")
    args = ap.parse_args(argv)
    {"fov": cmd_fov, "samples": cmd_samples, "check": cmd_check, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
