#!/usr/bin/env python3
"""Does the twin-registration chain itself put non-harmonic content into a GNC field?

A gradient coil's field is harmonic, so whatever part of a measured twin field a
solid-harmonic fit cannot represent (even fitted to its own placement) came from
somewhere else. Two checks on one placement, outputs under ``--out`` (scratch):

    synth   known-truth recovery: warp the ND image by a harmonic field H (a
            ``sh_fit.py`` coefficient file), S(x) = ND(x + H(x)) on the DIS3D grid,
            then register ND -> S with twin_field.py's fixed settings. The recovered
            field's distance from H, and the non-harmonic part of it, are what the
            chain adds when the truth is exactly harmonic.
    mesh    the real ND -> DIS3D pair re-registered with another B-spline mesh
            spacing (mm); everything else as in twin_field.py.
    score   for each run directory: the recovered field on brain ∩ EPI FOV (every
            2nd voxel), its residual after a per-placement solid-harmonic fit (L 8
            and 10), and its distance from the truth (synth) or from the original
            twin field (mesh); writes score.json

Usage:
    python registration_check.py synth --placement-dir <d2_twins/sub-##_ses-##> --pair <name> \
        --coefs <coefs_all.json> --out <dir> [--threads N]
    python registration_check.py mesh  --placement-dir <...> --pair <name> --mesh 13 --out <dir>
    python registration_check.py score --placement-dir <...> --pair <name> --runs <dir> [<dir> ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sh_fit as shf  # noqa: E402
import twin_field as tf  # noqa: E402


def _pair(pdir: Path, name: str) -> dict:
    pairs = {p["name"]: p for p in json.loads((pdir / "pairs.json").read_text())["pairs"]}
    if name not in pairs:
        sys.exit(f"{pdir.name}: no pair {name!r}; have {sorted(pairs)}")
    return pairs[name]


def _coefs(path: Path) -> np.ndarray:
    c = json.loads(path.read_text())
    if c["radius_mm"] != shf.R_FIT_MM:
        sys.exit(f"{path}: radius {c['radius_mm']} mm, this code evaluates at {shf.R_FIT_MM} mm")
    return np.asarray(c["coef_mm"])


def _grid_lps(img: nib.Nifti1Image) -> np.ndarray:
    ijk = np.indices(img.shape[:3]).reshape(3, -1).T.astype(np.float64)
    return shf._lps_points(ijk, img.affine)


def cmd_synth(args) -> None:
    pair = _pair(args.placement_dir, args.pair)
    nd_path = args.placement_dir / "nifti" / f"{pair['nd']}.nii.gz"
    nd = nib.load(nd_path)
    args.out.mkdir(parents=True, exist_ok=True)
    synth = args.out / "synth_dis3d.nii.gz"
    if not synth.exists():
        pos = _grid_lps(nd)
        H = shf.evaluate(pos, _coefs(args.coefs))
        ras = (pos + H) @ shf.LPS.T
        vox = (ras - nd.affine[:3, 3]) @ np.linalg.inv(nd.affine[:3, :3]).T
        data = np.asarray(nd.dataobj, dtype=np.float32)
        S = ndimage.map_coordinates(data, vox.T, order=3, mode="constant", cval=0.0).reshape(nd.shape[:3])
        nib.save(nib.Nifti1Image(np.clip(S, 0, None).astype(np.float32), nd.affine), synth)
    warp = tf.ants_syn(synth, nd_path, args.out / "nd2synth_", args.out / "register.log", args.threads)
    field, aff = tf.read_warp(warp)
    nib.save(nib.Nifti1Image(field, aff), args.out / "field.nii.gz")
    (args.out / "run.json").write_text(json.dumps({"kind": "synth", "pair": args.pair, "coefs": str(args.coefs),
                                                   "transform": tf.SYN_TRANSFORM}, indent=2))
    print(f"synth: recovered field -> {args.out / 'field.nii.gz'}")


def cmd_mesh(args) -> None:
    pair = _pair(args.placement_dir, args.pair)
    nii = args.placement_dir / "nifti"
    args.out.mkdir(parents=True, exist_ok=True)
    transform = f"BSplineSyN[0.1,{args.mesh:g},0,3]"
    warp = tf.ants_syn(nii / f"{pair['dis3d']}.nii.gz", nii / f"{pair['nd']}.nii.gz", args.out / "nd2dis3d_",
                       args.out / "register.log", args.threads, transform=transform)
    field, aff = tf.read_warp(warp)
    nib.save(nib.Nifti1Image(field, aff), args.out / "field.nii.gz")
    (args.out / "run.json").write_text(json.dumps({"kind": "mesh", "pair": args.pair, "mesh_mm": args.mesh,
                                                   "transform": transform}, indent=2))
    print(f"mesh {args.mesh:g} mm: field -> {args.out / 'field.nii.gz'}")


def _stats(v: np.ndarray) -> dict:
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}


def _own_fit_residual(pos: np.ndarray, d: np.ndarray, order: int) -> np.ndarray:
    m = shf.moments(pos, d, order)
    return np.linalg.norm(d - shf.evaluate(pos, shf.solve(m["G"], m["b"])), axis=1)


def cmd_score(args) -> None:
    pdir = args.placement_dir
    pair_dir = pdir / args.pair
    mask = np.asarray(nib.load(pair_dir / "brainmask.nii.gz").dataobj) > 0
    ijk = np.argwhere(mask)
    ijk = ijk[np.all(ijk % shf.SCORE_STRIDE == 0, axis=1)]
    ref = nib.load(pair_dir / "field.nii.gz")
    pos = shf._lps_points(ijk.astype(np.float64), ref.affine)
    keep = shf._in_fov(pos, json.loads((pdir / "fov.json").read_text()))
    ijk, pos = ijk[keep], pos[keep]
    sel = tuple(ijk.T)
    d_ref = np.asarray(ref.dataobj, dtype=np.float64)[sel]

    def describe(d: np.ndarray) -> dict:
        return {"field_mm": _stats(np.linalg.norm(d, axis=1)),
                "own_fit_residual_L8_mm": _stats(_own_fit_residual(pos, d, 8)),
                "own_fit_residual_L10_mm": _stats(_own_fit_residual(pos, d, 10))}

    out = {"placement": pdir.name, "pair": args.pair, "n_points": int(len(pos)),
           "original_twin_field": describe(d_ref), "runs": {}}
    for run in args.runs:
        meta = json.loads((run / "run.json").read_text())
        f = nib.load(run / "field.nii.gz")
        if f.shape[:3] != ref.shape[:3] or not np.allclose(f.affine, ref.affine, atol=1e-4):
            sys.exit(f"{run}: field not on the pair's grid")
        d = np.asarray(f.dataobj, dtype=np.float64)[sel]
        row = {**meta, **describe(d)}
        if meta["kind"] == "synth":
            H = shf.evaluate(pos, _coefs(Path(meta["coefs"])))
            err = d - H
            row["error_vs_truth_mm"] = _stats(np.linalg.norm(err, axis=1))
            row["error_vs_truth_nonharmonic_L8_mm"] = _stats(_own_fit_residual(pos, err, 8))
            row["truth_field_mm"] = _stats(np.linalg.norm(H, axis=1))
        else:
            row["vs_original_twin_field_mm"] = _stats(np.linalg.norm(d - d_ref, axis=1))
        out["runs"][run.name] = row
    (args.out if args.out else pdir).joinpath("registration_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    for name in ("synth", "mesh", "score"):
        p = sub.add_parser(name)
        p.add_argument("--placement-dir", required=True, type=Path)
        p.add_argument("--pair", required=True)
        p.add_argument("--threads", type=int, default=threads)
        if name == "synth":
            p.add_argument("--coefs", required=True, type=Path)
        if name == "mesh":
            p.add_argument("--mesh", required=True, type=float, help="B-spline mesh spacing, mm")
        if name in ("synth", "mesh"):
            p.add_argument("--out", required=True, type=Path)
        else:
            p.add_argument("--runs", required=True, nargs="+", type=Path)
            p.add_argument("--out", type=Path, help="where registration_check.json goes (default: placement dir)")
    args = ap.parse_args(argv)
    {"synth": cmd_synth, "mesh": cmd_mesh, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
