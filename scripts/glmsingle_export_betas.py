#!/usr/bin/env python3
"""Export one GLMsingle TB fit's betas per run, under BIDS names the catalog indexes.

GLMsingle keeps a fit's single-trial betas (``betasmd``) inside one pickled
dict (``glmsingle_outputs/TYPED_FITHRF_GLMDENOISE_RR.npy``, ~12 GB for a
42-run volume fit). The catalog cannot list it (no BIDS name) and nothing can
read one run's trials without loading all of it. ``mmmget.betas()`` finds
betas through the catalog only, so this writes each run's columns of the fit
as its own files under the fit's tree:

    <tree>/sub-##/ses-##/func/      (``--type TYPEB`` / ``TYPEC``: desc-TYPEB / desc-TYPEC)
      <run>_arm-<arm>_space-MNI152NLin2009cAsym_res-2_desc-TYPED_betas.nii.gz
          4-D float32, one volume per trial, the fit's grid (every voxel the
          fit ran over, air included; nothing is masked)
      <run>_arm-<arm>_space-fsaverage6_desc-TYPED_betas.dscalar.nii
          CIFTI-2, one map per trial, on the functional-space grayordinates
          (``functional_space/cleaned_timeseries/grayordinates.tsv``):
          cortex from the fsaverage6 surface refit
          (``functional_space/glmsingle_tb_fsaverage6``), subcortex from the
          volume fit at the table's voxels, hippocampus NaN (no TB fit).
          Only arms with a surface refit (``enc``) get one.
      <run>_arm-<arm>_space-<space>_desc-TYPED_betas.tsv
          the run's rows of the fit's ``trial_info.csv``, in beta order, plus
          ``fit_trial`` (the row's column in the whole fit)
      <run>_arm-<arm>_space-<space>_desc-TYPED_betas.json
          the source pickle and its sha256, the arm, the fit's run list, the
          GLMsingle type, units and the export's code version

``<run>`` is ``sub-##_ses-##_task-<label>_run-##``. A run's beta columns are
the fit's ``trial_info.csv`` rows for that (session, run): contiguous and in
time order, or the export refuses.

The grayordinate cortex and subcortex are placed exactly as the encoding
harness places them (``braintwill_encoding/harness.py`` ``tb_betas``), so
its stage-B move onto ``mmmget.betas()`` changes no array.

Loading a volume pickle needs RAM for the whole dict (~16 GB for ``enc``):
run it under sbatch. Existing exports are kept unless ``--force``.

Usage:
    python glmsingle_export_betas.py --subject sub-## --arm enc [--space both]
        [--type TYPED|TYPEC|TYPEB]
        [--tree <glmsingle_tb tree>] [--surface-tree <surface refit tree>]
        [--out <alternative output root, e.g. scratch, for a test export>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = str(Path(__file__).resolve().parents[1] / "src" / "python")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
_FS = str(Path(__file__).resolve().parent / "functional_space")

SPACE_MNI = "MNI152NLin2009cAsym_res-2"
SPACE_GRAY = "fsaverage6"
#: Beta type (the ``desc-`` label) -> GLMsingle's output name. TYPEB fits an
#: HRF per voxel, TYPEC adds GLMdenoise, TYPED adds ridge (fracridge).
TYPES = {"TYPEB": "TYPEB_FITHRF", "TYPEC": "TYPEC_FITHRF_GLMDENOISE",
         "TYPED": "TYPED_FITHRF_GLMDENOISE_RR"}
DESC = "TYPED"
FIT_FILE = TYPES[DESC] + ".npy"
#: The arms written by default: the final fits (TB + ses-30 FIN for retrieval).
#: The ``-tbonly`` retrieval fits are exported only when named.
DEFAULT_ARMS = ("enc", "ret-image", "ret-word")
SURFACE_TREE = Path("functional_space") / "glmsingle_tb_fsaverage6"
GRAYORDINATES = Path("functional_space") / "cleaned_timeseries"


# ---------------------------------------------------------------------------
# pure helpers (tested without a fit)
# ---------------------------------------------------------------------------

def _bare(label: str, prefix: str) -> str:
    return label[len(prefix) + 1:] if str(label).startswith(prefix + "-") else str(label)


def run_groups(trials: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray]]:
    """``(session, run, task, fit columns)`` per run, in fit order.

    A run's rows must be contiguous, of one task and in time order: the fit's
    columns are its trial table's rows, and a run's betas are one slice of them.
    """
    key = trials["session"].astype(str) + "/" + trials["run"].astype(str)
    starts = np.flatnonzero(np.r_[True, key.to_numpy()[1:] != key.to_numpy()[:-1]])
    if key.iloc[starts].duplicated().any():
        dup = sorted(set(key.iloc[starts][key.iloc[starts].duplicated()]))
        raise ValueError(f"trial_info rows of {dup} are not contiguous")
    out = []
    bounds = list(starts) + [len(trials)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = trials.iloc[a:b]
        tasks = rows["task"].unique()
        if len(tasks) != 1:
            raise ValueError(f"{key.iloc[a]}: trials of {len(tasks)} tasks {list(tasks)}")
        if not rows["onset"].is_monotonic_increasing:
            raise ValueError(f"{key.iloc[a]}: trial_info is not in time order")
        out.append((str(rows["session"].iloc[0]), str(rows["run"].iloc[0]), str(tasks[0]),
                    np.arange(a, b)))
    return out


def stem(subject: str, session: str, task: str, run: str, arm: str, space: str,
         desc: str = DESC) -> str:
    """``sub-##_ses-##_task-T_run-##_arm-A_space-S_desc-<type>_betas`` (no extension)."""
    return (f"sub-{_bare(subject, 'sub')}_ses-{_bare(session, 'ses')}_task-{task}"
            f"_run-{_bare(run, 'run')}_arm-{arm}_space-{space}_desc-{desc}_betas")


def grayordinate_betas(surface: np.ndarray, vertex_index: pd.DataFrame, table: pd.DataFrame,
                       volume: np.ndarray | None, n_cortex_hemi: int) -> np.ndarray:
    """``(n_trials, n_grayordinates)``: cortex from the surface fit, subcortex
    from the volume fit at the table's voxels, every other column NaN.

    *surface* is ``(n_rows, n_trials)``, row ``i`` the vertex named by row
    ``i`` of *vertex_index*; *volume* is ``(X, Y, Z, n_trials)`` or None (then
    subcortex stays NaN). The cortex placement is the harness's
    (``tb_betas``): hemisphere R is offset by one hemisphere's vertices.
    """
    vi = vertex_index
    if not np.array_equal(vi["row"].to_numpy(), np.arange(len(vi))) or len(vi) != surface.shape[0]:
        raise ValueError("vertex_index does not match the surface beta rows")
    out = np.full((surface.shape[1], len(table)), np.nan, dtype=np.float32)
    cols = np.where(vi["hemi"].to_numpy() == "R", n_cortex_hemi, 0) + vi["vertex"].to_numpy()
    cortex = np.flatnonzero(table["piece"].to_numpy() == "cortex")
    if not np.isin(cols, cortex).all():
        raise ValueError("a surface row lands outside the table's cortex")
    out[:, cols] = surface.T
    if volume is not None:
        rows = np.flatnonzero(table["piece"].to_numpy() == "subcortex")
        ijk = table.loc[rows, ["i", "j", "k"]].to_numpy().astype(int)
        out[:, rows] = volume[ijk[:, 0], ijk[:, 1], ijk[:, 2], :].T
    return out


def trial_table(trials: pd.DataFrame, cols: np.ndarray) -> pd.DataFrame:
    """The run's trial rows, in beta order, with ``fit_trial`` first."""
    t = trials.iloc[cols].reset_index(drop=True)
    t.insert(0, "fit_trial", cols)
    return t


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_version() -> str:
    repo = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--",
                                "scripts/glmsingle_export_betas.py"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".partial." + path.name)
    write(tmp)
    os.replace(tmp, path)


def write_volume(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    img.set_data_dtype(np.float32)
    _atomic(path, lambda p: img.to_filename(str(p)))


def write_dscalar(data: np.ndarray, axis, names: list[str], path: Path) -> None:
    from nibabel import cifti2

    scalars = cifti2.ScalarAxis(names)
    img = cifti2.Cifti2Image(np.asarray(data, dtype=np.float32), header=(scalars, axis))
    img.nifti_header.set_data_dtype(np.float32)
    # nibabel picks the intent from the extension, so the temp name keeps it
    tmp = path.with_name(".partial." + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.to_filename(str(tmp))
    os.replace(tmp, path)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    _atomic(path, lambda p: df.to_csv(p, sep="\t", index=False, na_rep="n/a"))


def write_json(obj: dict, path: Path) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2) + "\n"))


def load_betasmd(path: Path) -> np.ndarray:
    t0 = time.time()
    fit = np.load(path, allow_pickle=True).item()
    b = np.asarray(fit["betasmd"])
    del fit
    print(f"  loaded {path} ({path.stat().st_size / 1e9:.1f} GB) in {time.time() - t0:.0f} s; "
          f"betasmd {b.shape}", flush=True)
    return b


def grayordinate_axis(cleaned: Path, table: pd.DataFrame):
    """The cleaned time series' brain-model axis, checked against *table*."""
    import nibabel as nib

    if _FS not in sys.path:
        sys.path.insert(0, _FS)
    import grayordinates as go

    manifest = pd.read_csv(cleaned / "manifest.tsv", sep="\t", dtype=str)
    axis = nib.load(str(cleaned / manifest["path"].iloc[0])).header.get_axis(1)
    try:
        pd.testing.assert_frame_equal(go.grayordinate_table(axis), table, check_dtype=False)
    except AssertionError as exc:
        raise ValueError(f"{cleaned}: the dtseries axis differs from grayordinates.tsv: {exc}") from None
    return axis, go.FSAVERAGE6_N


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--space", choices=("mni", "grayordinate", "both"), default="both",
                    help="which betas to write (grayordinate only where a surface refit exists)")
    ap.add_argument("--type", choices=sorted(TYPES), default=DESC, help="which GLMsingle betas")
    ap.add_argument("--tree", default=None, help="GLMsingle tree; default <output_dir>/glmsingle_tb")
    ap.add_argument("--surface-tree", default=None,
                    help=f"surface refit tree; default <output_dir>/{SURFACE_TREE}")
    ap.add_argument("--out", default=None,
                    help="write under this root instead of --tree (a test export)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    from core.config import load_config
    from neuroimaging.io import FmriprepRun  # noqa: F401  (import check: mmmdata on path)

    deriv = Path(load_config()["paths"]["output_dir"])
    tree = Path(args.tree) if args.tree else deriv / "glmsingle_tb"
    surf_tree = Path(args.surface_tree) if args.surface_tree else deriv / SURFACE_TREE
    out_root = Path(args.out) if args.out else tree
    sub = f"sub-{_bare(args.subject, 'sub')}"
    arm_dir = tree / sub / args.arm
    fit_file = TYPES[args.type] + ".npy"
    src = arm_dir / "glmsingle_outputs" / fit_file
    if not src.exists():
        sys.exit(f"ERROR: {src} missing; nothing to export")
    trials = pd.read_csv(arm_dir / "trial_info.csv", dtype={"mmmId": str})
    meta = json.loads((arm_dir / "run_metadata.json").read_text())
    groups = run_groups(trials)
    if len(groups) != len(meta.get("run_labels", groups)):
        sys.exit(f"ERROR: trial_info has {len(groups)} runs, run_metadata lists "
                 f"{len(meta['run_labels'])}")

    surf_dir = surf_tree / sub / args.arm
    want_mni = args.space in ("mni", "both")
    want_gray = args.space in ("grayordinate", "both")
    if want_gray and not (surf_dir / "glmsingle_outputs" / fit_file).exists():
        if args.space == "grayordinate":
            sys.exit(f"ERROR: {sub}/{args.arm} has no surface refit under {surf_tree}")
        print(f"{sub}/{args.arm}: no surface refit; volume betas only", flush=True)
        want_gray = False

    def target(ses, run, task, space, ext):
        d = out_root / sub / f"ses-{_bare(ses, 'ses')}" / "func"
        return d / (stem(sub, ses, task, run, args.arm, space, args.type) + ext)

    spaces = [(SPACE_MNI, ".nii.gz")] * want_mni + [(SPACE_GRAY, ".dscalar.nii")] * want_gray
    todo = [(g, sp, ext) for g in groups for sp, ext in spaces
            if args.force or not target(g[0], g[1], g[2], sp, ext).exists()]
    if not todo:
        print(f"{sub}/{args.arm} {args.type}: every export exists; --force to rewrite")
        return 0

    common = {
        "Description": "GLMsingle single-trial betas (betasmd) of one run, split out of a "
                       "whole-fit pickle; trials are the rows of the companion .tsv",
        "GLMsingleType": TYPES[args.type],
        "Units": "percent signal change (GLMsingle betasmd)",
        "Arm": args.arm,
        "FitRuns": meta.get("run_labels"),
        "FitTrials": int(len(trials)),
        "CodeVersion": code_version(),
    }
    if args.type == "TYPED":
        common["Caveat"] = ("TYPED's ridge step leaks part of a neighbouring trial into each beta; "
                            "the arm's operator/ maps measure it")
    import nibabel as nib

    vol = None
    need_vol = want_mni or want_gray  # the grayordinate subcortex is the volume fit's
    if need_vol:
        vol = load_betasmd(src)
        if vol.ndim != 4 or vol.shape[3] != len(trials):
            sys.exit(f"ERROR: betasmd {vol.shape} for {len(trials)} trials")
        src_sha = sha256(src)
    if want_mni:
        from mmmget import runs as mm_runs

        ses0, run0, task0, _ = groups[0]
        ref_run = mm_runs(subject=sub, session=ses0, task=task0, run=run0, space=SPACE_MNI,
                          include_excluded=True)
        if not ref_run or ref_run[0].boldref is None:
            sys.exit(f"ERROR: the catalog lists no {SPACE_MNI} boldref for {sub} {ses0} {run0}")
        ref = nib.load(str(ref_run[0].boldref))
        if tuple(ref.shape[:3]) != vol.shape[:3]:
            sys.exit(f"ERROR: betasmd grid {vol.shape[:3]} != the runs' {SPACE_MNI} grid {ref.shape[:3]}")
        affine = ref.affine
    if want_gray:
        table = pd.read_csv(deriv / GRAYORDINATES / "grayordinates.tsv", sep="\t")
        axis, n_hemi = grayordinate_axis(deriv / GRAYORDINATES, table)
        s_trials = pd.read_csv(surf_dir / "trial_info.csv", dtype={"mmmId": str})
        if not s_trials.equals(trials):
            sys.exit(f"ERROR: {surf_dir}/trial_info.csv differs from the volume fit's")
        s_src = surf_dir / "glmsingle_outputs" / fit_file
        sb = load_betasmd(s_src)
        sb = sb.reshape(sb.shape[0], -1)
        if sb.shape[1] != len(trials):
            sys.exit(f"ERROR: surface betasmd {sb.shape} for {len(trials)} trials")
        vi = pd.read_csv(surf_dir / "vertex_index.tsv", sep="\t")
        s_sha = sha256(s_src)

    for (ses, run, task, cols), space, ext in todo:
        path = target(ses, run, task, space, ext)
        side = dict(common, RunTrials=int(cols.size))
        if space == SPACE_MNI:
            write_volume(vol[..., cols], affine, path)
            side["Sources"] = [{"path": str(src), "sha256": src_sha}]
            side["Grid"] = f"the fit's {SPACE_MNI} grid, unmasked"
        else:
            data = grayordinate_betas(sb[:, cols], vi, table, vol[..., cols], n_hemi)
            write_dscalar(data, axis, [f"trial-{c}" for c in cols], path)
            side["Sources"] = [{"path": str(s_src), "sha256": s_sha, "piece": "cortex"},
                               {"path": str(src), "sha256": src_sha, "piece": "subcortex"}]
            side["Grid"] = (f"{GRAYORDINATES}/grayordinates.tsv; hippocampus NaN "
                            "(no TB fit); medial wall NaN")
        base = path.name[: -len(ext)]
        write_tsv(trial_table(trials, cols), path.with_name(base + ".tsv"))
        write_json(side, path.with_name(base + ".json"))
        print(f"  {path.relative_to(out_root)}  ({cols.size} trials)", flush=True)
    print(f"{sub}/{args.arm} {args.type}: wrote {len(todo)} exports under {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
