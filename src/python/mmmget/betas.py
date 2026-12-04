"""betas(): GLMsingle single-trial betas for a run, found through the catalog.

Betas are trial-indexed brain data, as a BOLD series is TR-indexed brain data:
a separate input, not a grain of ``features()``. A selection (``select()``)
keeps the selected trials.

The standard fit is GLMsingle **TYPED** (``TYPED_FITHRF_GLMDENOISE_RR``) on the
**nordic** variant (mmmget-features decision F8). Until that fit exists the
default call raises :class:`~mmmget.errors.SourceNotConfigured` naming it, and
never falls back; ``variant="fmriprep"`` reads the current fits and is
recorded as non-standard.

Betas are read only from files the catalog lists: one fit's betas, split per
run by ``scripts/glmsingle_export_betas.py``, as

    <variant tree>/sub-##/ses-##/func/
      <run>_arm-<arm>_space-<space>_desc-TYPED_betas.{nii.gz,dscalar.nii}
      <run>_arm-<arm>_space-<space>_desc-TYPED_betas.tsv   (the trials, in beta order)

Spaces:

``MNI152NLin2009cAsym_res-2`` (the default, as in ``runs()``)
    The volume fit's grid, unmasked. ``data`` columns are the grid's voxels
    in C order; :meth:`Betas.masked` takes an ROI mask on that grid
    (``roi(...).mask()``).
``fsaverage6``
    The functional-space grayordinates (``functional_space/cleaned_timeseries
    /grayordinates.tsv``): cortex from the fsaverage6 surface refit, subcortex
    from the volume fit, hippocampus NaN (no TB fit). Only ``enc`` has one.

Arms: a TB run is fitted in one arm by default, the final fit holding it
(``enc``; ``ret-image`` / ``ret-word``, which pool TB and the ses-30 final
recall runs by cue). The retrieval default may change after the
re-preprocessing (Ben, 2026-12-04). ``arm=`` names another (the
``ret-*-tbonly`` fits) and is recorded as non-standard.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from core import catalog
from neuroimaging.constants import DEFAULT_SPACE

from . import _config
from .catalog_runs import _abs, _run_int, split_space
from .errors import SourceNotConfigured
from .provenance import record

#: Catalog dataset of each variant's TB GLMsingle fits.
BETAS_DIRS: dict[str, str] = {
    "fmriprep": "derivatives/glmsingle_tb",
    "fmriprep_nordic": "derivatives/glmsingle_tb_nordic",
}
#: The standard variant (F8): TYPED on nordic.
STANDARD_VARIANT = "fmriprep_nordic"
DESC = "TYPED"
GLMSINGLE_TYPE = "TYPED_FITHRF_GLMDENOISE_RR"
#: The space label of the grayordinate betas.
GRAYORDINATE_SPACE = "fsaverage6"
#: The final fit of each TB trial: encoding, and retrieval by cue (TB + FIN).
FINAL_ARMS = ("enc", "ret-image", "ret-word")
#: Trial onsets in a fit's trial table and the events file agree to this (s).
ONSET_TOL = 1e-3

_ARM = re.compile(r"_arm-([^_]+)_")
_DATA_EXT = {True: ".dscalar.nii", False: ".nii.gz"}


@dataclasses.dataclass(frozen=True)
class Betas:
    """Single-trial betas of one or more runs.

    Attributes
    ----------
    data : ndarray
        ``(n_trials, n_columns)`` float32; row ``i`` is ``trials`` row ``i``.
    trials : DataFrame
        One row per trial: ``subject``, ``arm``, ``fit_trial`` (the trial's
        column in the whole fit), the fit's trial table (``session``, ``run``,
        ``task``, ``onset``, ``duration``, ``mmmId``, ...), and
        ``stimulus_id``: the trial's shared1000 image, the fit's condition.
    space, variant : str
    affine, shape
        Volume spaces: the grid; ``data`` columns are its voxels in C order.
    axis
        The grayordinate space: the CIFTI brain-model axis of the columns.
    """

    data: np.ndarray
    trials: pd.DataFrame
    space: str
    variant: str
    affine: Optional[np.ndarray] = None
    shape: Optional[tuple[int, ...]] = None
    axis: Any = None

    def masked(self, mask: Any) -> np.ndarray:
        """``(n_trials, n_voxels)``: the columns inside *mask*, a boolean
        array or nibabel image on the volume grid (``roi(...).mask()``)."""
        if self.shape is None:
            raise ValueError(f"masked() takes a volume mask; {self.space} betas are grayordinates")
        m = np.asarray(getattr(mask, "dataobj", mask)).astype(bool)
        if m.shape != self.shape:
            raise ValueError(f"mask shape {m.shape} is not the betas' grid {self.shape}")
        return self.data[:, m.ravel()]


def _runs(source: Any) -> list:
    if isinstance(source, (list, tuple)):
        return list(source)
    return [source]


def _fit_rows(db: Path, tree: str, run: Any) -> list[dict]:
    sub = catalog.bare_label(run.subject, "sub-")
    ses = catalog.bare_label(run.session, "ses-")
    run_i = _run_int(run.run)
    where = ["dataset_relpath = ?", "sub = ?", "ses = ?", "task = ?", "suffix = 'betas'",
             "\"desc\" = ?"]
    params: list[Any] = [tree, sub, ses, run.task, DESC]
    if run_i is None:
        where.append("run IS NULL")
    else:
        where.append("run = ?")
        params.append(run_i)
    _, rows = catalog.run_select(
        db, "SELECT dataset_relpath, space, res, ext, path FROM files WHERE "
        + " AND ".join(where), params)
    return rows


def _no_fit(variant: str, tree: str, db: Path) -> SourceNotConfigured:
    why = (" The standard fit (GLMsingle TYPED on the nordic variant, decision F8) "
           "waits on the re-preprocessing (preprocessing-v2). variant='fmriprep' "
           "reads the current fits and is recorded as non-standard."
           if variant == STANDARD_VARIANT else
           " Export the fits per run (scripts/glmsingle_export_betas.py) and rebuild the catalog.")
    return SourceNotConfigured(
        f"no GLMsingle {DESC} betas are catalogued for variant {variant!r} "
        f"({tree}, catalog {db}).{why}")


def _pick_arm(rows: list[dict], arm: Optional[str], key: str) -> str:
    arms = sorted({m.group(1) for r in rows if (m := _ARM.search(Path(r["path"]).name))})
    if arm is not None:
        if arm not in arms:
            raise LookupError(f"{key}: no {DESC} betas in arm {arm!r}; catalogued arms: {arms}")
        return arm
    final = [a for a in arms if a in FINAL_ARMS]
    if len(final) != 1:
        raise LookupError(
            f"{key}: {len(final)} final fits hold this run ({final}; every arm: {arms}). "
            "Name one with arm=")
    return final[0]


def _load(path: Path, grayordinate: bool) -> tuple[np.ndarray, dict[str, Any]]:
    import nibabel as nib

    img = nib.load(str(path))
    if grayordinate:
        return np.asarray(img.dataobj, dtype=np.float32), {"axis": img.header.get_axis(1)}
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 3:  # a run with one trial
        arr = arr[..., None]
    data = np.moveaxis(arr, -1, 0).reshape(arr.shape[-1], -1)
    return data, {"affine": img.affine, "shape": tuple(arr.shape[:3])}


def _same_geometry(a: dict, b: dict) -> bool:
    if "axis" in a:
        return a["axis"] == b["axis"]
    return a["shape"] == b["shape"] and np.allclose(a["affine"], b["affine"])


def betas(
    source: Any,
    *,
    space: str = DEFAULT_SPACE,
    variant: str = STANDARD_VARIANT,
    select: Any = None,
    arm: Optional[str] = None,
    bids_root: Path | str | None = None,
) -> Betas:
    """GLMsingle TYPED single-trial betas for one run or several.

    Parameters
    ----------
    source : Run or list of Run
        Runs as :func:`~mmmget.runs` returns them (anything with ``subject``,
        ``session``, ``task``, ``run`` and, for ``select``, ``events``).
        Several runs are stacked in the order given.
    space : str
        ``"MNI152NLin2009cAsym_res-2"`` (volume) or ``"fsaverage6"``
        (grayordinates).
    variant : str
        Whose fit: ``"fmriprep_nordic"`` (standard, F8; not fitted yet, so
        this raises) or ``"fmriprep"`` (non-standard).
    select : Selection, optional
        Keep the trials whose onset is a selected event's (``select()``).
    arm : str, optional
        A fit other than the run's final one (``"ret-image-tbonly"``);
        non-standard.
    bids_root : path, optional
        Overrides ``paths.bids_project_dir``.

    Raises
    ------
    SourceNotConfigured
        The variant has no catalogued betas (the default, until the nordic
        fit exists), or a run's betas lack their trial table.
    LookupError
        A run has no betas in *space*, or in the arm asked for, or two final
        fits hold it.
    """
    from .stimulus_features import resolve_events

    if variant not in BETAS_DIRS:
        raise ValueError(f"variant {variant!r} is not one of {tuple(BETAS_DIRS)}")
    runs = _runs(source)
    if not runs:
        raise ValueError("betas() needs at least one run")
    root = _config.bids_root(bids_root)
    db = catalog.catalog_path(root)
    swept = (catalog.check_root(db, root) or {}).get("started_at")
    tree = BETAS_DIRS[variant]
    _, n = catalog.run_select(
        db, "SELECT count(*) AS n FROM files WHERE dataset_relpath = ? AND suffix = 'betas'", [tree])
    if not n or not n[0]["n"]:
        raise _no_fit(variant, tree, db)

    gray = space == GRAYORDINATE_SPACE
    cat_space, cat_res = split_space(space)
    datas, tables, geom, arms = [], [], None, set()
    for run in runs:
        key = (f"sub-{catalog.bare_label(run.subject, 'sub-')} ses-{catalog.bare_label(run.session, 'ses-')} "
               f"task-{run.task} run-{run.run}")
        rows = [r for r in _fit_rows(db, tree, run) if r["space"] == cat_space and r["res"] == cat_res]
        if not rows:
            raise LookupError(f"{key}: no {DESC} betas in space {space!r} under {tree}")
        a = _pick_arm(rows, arm, key)
        arms.add(a)
        mine = [r for r in rows if f"_arm-{a}_" in Path(r["path"]).name]
        data_row = [r for r in mine if r["ext"] == _DATA_EXT[gray]]
        tsv_row = [r for r in mine if r["ext"] == ".tsv"]
        if len(data_row) != 1:
            raise LookupError(f"{key}: {len(data_row)} {space} betas files in arm {a}")
        if len(tsv_row) != 1:
            raise SourceNotConfigured(f"{key}: the {space} betas in arm {a} have no trial table (.tsv)")
        path = _abs(root, data_row[0])
        data, g = _load(path, gray)
        t = pd.read_csv(_abs(root, tsv_row[0]), sep="\t", dtype={"mmmId": str})
        if len(t) != data.shape[0]:
            raise ValueError(f"{path.name}: {data.shape[0]} betas for {len(t)} trials")
        if geom is None:
            geom = g
        elif not _same_geometry(geom, g):
            raise ValueError(f"{path.name}: a different grid from the runs before it")
        ids = resolve_events(t.assign(trial_type="image"), root, tsv_row[0]["path"])
        t.insert(0, "subject", catalog.bare_label(run.subject, "sub-"))
        t.insert(1, "arm", a)
        t["stimulus_id"] = pd.Series(ids["stimulus_id"].to_numpy(),
                                     index=ids["event_row"].to_numpy()).reindex(t.index)
        if select is not None:
            onsets = select.events(run, bids_root)["onset"].to_numpy(float)
            keep = np.isclose(t["onset"].to_numpy(float)[:, None], onsets[None, :],
                              atol=ONSET_TOL).any(axis=1)
            t, data = t[keep], data[keep]
        datas.append(data)
        tables.append(t)

    reasons = []
    if variant != STANDARD_VARIANT:
        reasons.append(f"variant={variant!r}: not the standard {STANDARD_VARIANT} fit (F8)")
    off = sorted(arms - set(FINAL_ARMS))
    if off:
        reasons.append(f"arm {off}: not the final fit")
    trials = pd.concat(tables, ignore_index=True)
    record("betas", standard=not reasons, reason="; ".join(reasons) or None,
           variant=variant, space=space, glmsingle=GLMSINGLE_TYPE, arms=sorted(arms),
           select=select.describe() if select is not None else None,
           n_runs=len(runs), n_trials=len(trials), catalog_swept_at=swept)
    return Betas(data=np.concatenate(datas, axis=0), trials=trials, space=space, variant=variant,
                 affine=geom.get("affine"), shape=geom.get("shape"), axis=geom.get("axis"))
