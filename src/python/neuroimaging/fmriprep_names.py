"""What fMRIPrep calls one run's native-space references and transforms, in every version we read.

fMRIPrep 26.0 renamed these files, and with a session or subject BOLD template
(``--bold-coreg-level``) it splits the run -> T1w transform in two. Every reader
goes through here, so a name is spelled once::

    role          23.2 - 25.2                          26.0 on
    boldref       desc-coreg_boldref                   space-run_boldref
    hmc_boldref   desc-hmc_boldref                     space-orig_desc-hmc_boldref
    mask          desc-brain_mask                      space-run_desc-brain_mask
    hmc_xfm       from-orig_to-boldref_..desc-hmc_xfm  from-orig_to-run_..desc-hmc_xfm
    fmap_xfm      from-boldref_to-B0map*_xfm           from-run_to-B0map*_xfm
    run -> T1w    from-boldref_to-T1w                  from-run_to-T1w, or
                                                       from-run_to-{session,subject} +
                                                       from-{session,subject}_to-T1w

The preprocessed BOLD on the run's own grid is ``desc-preproc_bold``, with no
``space-`` entity, in both. Names in T1w and template spaces did not change.
fMRIPrep's own list of both sets is ``fmriprep/data/func_spec.yml`` (26.0).

One tree can mix levels: a run that cannot join the template is coregistered
alone. So each run is resolved by the files it has, never by the tree's version.

No match, and more than one match, are errors that name the patterns and the
folder. :func:`find_or_none` is for records whose fields are documented as
``None`` when a file is absent; it still raises when the answer is ambiguous.

This module also says which trees cannot be used to resample raw BOLD without
the gradient-nonlinearity warp (:func:`needs_gradient_warp`). Standard library
and numpy only: scripts import it inside the fMRIPrep container.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

__all__ = [
    "AmbiguousOutput", "CATALOG_ENTITIES", "RunToT1w", "SUFFIXES", "find", "find_or_none",
    "fieldmap_xfm", "fmriprep_version", "needs_gradient_warp", "read_itk_affine",
    "refuse_raw_bold", "run_prefixes", "run_to_t1w",
]

#: What follows ``<run prefix>_``, per role: the 23.2-25.2 name, then the 26.0 name.
#: ``*`` stands for the fieldmap's identifier.
SUFFIXES: dict[str, tuple[str, ...]] = {
    "boldref": ("desc-coreg_boldref.nii.gz", "space-run_boldref.nii.gz"),
    "hmc_boldref": ("desc-hmc_boldref.nii.gz", "space-orig_desc-hmc_boldref.nii.gz"),
    "mask": ("desc-brain_mask.nii.gz", "space-run_desc-brain_mask.nii.gz"),
    "hmc_xfm": ("from-orig_to-boldref_mode-image_desc-hmc_xfm.txt",
                "from-orig_to-run_mode-image_desc-hmc_xfm.txt"),
    "fmap_xfm": ("from-boldref_to-B0map*_xfm.txt", "from-run_to-B0map*_xfm.txt"),
    # the run's own step towards T1w; run_to_t1w adds the template's step
    "coreg_xfm": ("from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt",
                  "from-run_to-T1w_mode-image_desc-coreg_xfm.txt",
                  "from-run_to-session_mode-image_desc-coreg_xfm.txt",
                  "from-run_to-subject_mode-image_desc-coreg_xfm.txt"),
}

#: The same names as BIDS entities, for readers of the catalog.
CATALOG_ENTITIES: dict[str, tuple[dict[str, Optional[str]], ...]] = {
    "boldref": ({"desc": "coreg", "space": None}, {"desc": None, "space": "run"}),
    "mask": ({"desc": "brain", "space": None}, {"desc": "brain", "space": "run"}),
}

#: First fMRIPrep major version whose trees we fit on gradient-unwarped images.
GRADIENT_WARP_SINCE = 26


class AmbiguousOutput(ValueError):
    """More than one file could be the output asked for."""


# ---------------------------------------------------------------------------
# Finding files
# ---------------------------------------------------------------------------

def _hits(func_dir: Path, prefix: str, suffixes: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for s in suffixes:
        name = f"{prefix}_{s}"
        if "*" in s:
            out += sorted(Path(func_dir).glob(name))
        elif (Path(func_dir) / name).exists():
            out.append(Path(func_dir) / name)
    return out


def _patterns(prefix: str, suffixes: Iterable[str]) -> str:
    return " or ".join(f"{prefix}_{s}" for s in suffixes)


def _only(hits: list[Path], func_dir: Path, what: str) -> Optional[Path]:
    if len(hits) > 1:
        raise AmbiguousOutput(
            f"{len(hits)} files match {what} in {func_dir}: {', '.join(h.name for h in hits)}. "
            "One run must come from one fMRIPrep version at one coregistration level")
    return hits[0] if hits else None


def find_or_none(func_dir: Path | str, prefix: str, role: str) -> Optional[Path]:
    """The run's file for ``role`` (a key of :data:`SUFFIXES`), or None. Raises if two files match."""
    func_dir = Path(func_dir)
    return _only(_hits(func_dir, prefix, SUFFIXES[role]), func_dir, _patterns(prefix, SUFFIXES[role]))


def find(func_dir: Path | str, prefix: str, role: str) -> Path:
    """The run's file for ``role`` (a key of :data:`SUFFIXES`). Raises unless exactly one matches.

    ``prefix`` is the run's name up to its last run-level entity:
    ``sub-##_ses-##_task-<label>[_run-##]``.
    """
    hit = find_or_none(func_dir, prefix, role)
    if hit is None:
        raise FileNotFoundError(f"no {role}: nothing matches {_patterns(prefix, SUFFIXES[role])} in {func_dir}")
    return hit


def run_prefixes(func_dir: Path | str, role: str = "hmc_xfm") -> list[str]:
    """The prefixes of every run in the folder that has a ``role`` file. Raises if there are none."""
    func_dir = Path(func_dir)
    out = {p.name.split(f"_{s.split('*')[0]}")[0]
           for s in SUFFIXES[role] for p in func_dir.glob(f"sub-*_{s}")}
    if not out:
        raise FileNotFoundError(f"no runs: nothing matches {_patterns('sub-*', SUFFIXES[role])} in {func_dir}")
    return sorted(out)


def fieldmap_xfm(func_dir: Path | str, prefix: str) -> tuple[Path, str]:
    """The run's transform to its fieldmap, and the fieldmap's identifier (``B0map...``)."""
    path = find(func_dir, prefix, "fmap_xfm")
    return path, path.name.split("_to-")[1].split("_")[0]


# ---------------------------------------------------------------------------
# Run -> T1w
# ---------------------------------------------------------------------------

def read_itk_affine(path: Path) -> tuple[Any, Any, Any]:
    """(matrix 3x3, translation 3, center 3) of a single-transform ITK affine text file.

    ITK maps a physical point x (LPS) as ``A (x - c) + c + t``.
    """
    import numpy as np

    params = fixed = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("Parameters:"):
            params = np.array(line.split(":", 1)[1].split(), dtype=float)
        elif line.startswith("FixedParameters:"):
            fixed = np.array(line.split(":", 1)[1].split(), dtype=float)
    if params is None or params.size != 12:
        raise ValueError(f"{path}: expected one 3-D affine (12 parameters)")
    return params[:9].reshape(3, 3), params[9:], (fixed if fixed is not None else np.zeros(3))


@dataclasses.dataclass(frozen=True)
class RunToT1w:
    """One run's coregistration to T1w: one transform, or two through a BOLD template.

    ``files`` is in image order, the run's own step first, as fMRIPrep's
    resampler and ``antsApplyTransforms -t`` take it. An ITK transform named
    ``from-A_to-B`` resamples images from A to B, so it maps *points* from B
    to A. A T1w point therefore goes through the last file first::

        run point = files[0]( files[1]( T1w point ) )

    which is fMRIPrep's own ``run2anat = run2template @ template2anat``.
    """

    files: tuple[Path, ...]
    level: str  # "run", "session" or "subject"

    def map_lps(self, points: Any) -> Any:
        """T1w points (N x 3, LPS mm) -> points of the run's boldref."""
        for f in reversed(self.files):
            a, t, c = read_itk_affine(f)
            points = (points - c) @ a.T + c + t
        return points

    def matrix(self) -> Any:
        """The 4x4 LPS map from T1w points to points of the run's boldref."""
        import numpy as np

        M = np.eye(4)
        for f in self.files:
            a, t, c = read_itk_affine(f)
            step = np.eye(4)
            step[:3, :3], step[:3, 3] = a, t + c - a @ c
            M = M @ step
        return M


def run_to_t1w(func_dir: Path | str, prefix: str) -> RunToT1w:
    """The run's transform(s) to T1w, whatever level it was coregistered at.

    ``func_dir`` is ``<tree>/sub-##/ses-##/func``. A session template's step to
    T1w is in that folder; a subject template's is in ``<tree>/sub-##/func``.
    """
    func_dir = Path(func_dir)
    first = find(func_dir, prefix, "coreg_xfm")
    level = first.name.split("_to-")[1].split("_")[0]
    if level == "T1w":
        return RunToT1w((first,), "run")
    sub, ses = prefix.split("_")[:2]
    where, stem = (func_dir, f"{sub}_{ses}") if level == "session" else (func_dir.parents[1] / "func", sub)
    second = where / f"{stem}_from-{level}_to-T1w_mode-image_desc-coreg_xfm.txt"
    if not second.exists():
        raise FileNotFoundError(f"{first.name} needs the {level} template's step to T1w: no {second.name} in {where}")
    return RunToT1w((first, second), level)


# ---------------------------------------------------------------------------
# Raw BOLD and the gradient-nonlinearity warp
# ---------------------------------------------------------------------------

def fmriprep_version(tree: Path | str) -> str:
    """The fMRIPrep version that a derivative tree's ``dataset_description.json`` records."""
    desc = Path(tree) / "dataset_description.json"
    if not desc.exists():
        raise FileNotFoundError(f"no dataset_description.json in {tree}, so its fMRIPrep version is unknown")
    for g in json.loads(desc.read_text()).get("GeneratedBy") or []:
        if str(g.get("Name", "")).lower() == "fmriprep" and g.get("Version"):
            return str(g["Version"])
    raise ValueError(f"{desc} records no fMRIPrep version (GeneratedBy)")


def needs_gradient_warp(tree: Path | str) -> bool:
    """True if raw BOLD resampled with this tree's transforms must also get the gradient warp.

    From fMRIPrep 26 our trees are fitted on gradient-unwarped images
    (``scripts/gnc/``), so their transforms start from unwarped positions, not
    from the positions of the raw voxels. The tree itself does not record
    whether its input was unwarped; the version is what can be read.
    """
    version = fmriprep_version(tree)
    try:
        return int(version.split(".")[0]) >= GRADIENT_WARP_SINCE
    except ValueError:
        raise ValueError(f"cannot read a major version from {version!r} ({tree})") from None


def refuse_raw_bold(tree: Path | str, what: str) -> None:
    """Raise if ``what``, which resamples raw BOLD to match or extend this tree, would lose the gradient warp."""
    if needs_gradient_warp(tree):
        raise RuntimeError(
            f"{what} resamples raw BOLD without the gradient-nonlinearity warp, but {tree} is fMRIPrep "
            f"{fmriprep_version(tree)}: its transforms were estimated on gradient-unwarped images, so the result "
            "would be misplaced. Fix: use the tree's own preprocessed BOLD; or rerun fMRIPrep with the new "
            "output space through the patched container (scripts/gnc/patch_fmriprep.sh) with FMRIPREP_GNC_MAP set; "
            "or, for the run's native grid, scripts/resample_bold_to_func.py --gnc-map")


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m neuroimaging.fmriprep_names refuse-raw-bold <tree> <what>``, for shell scripts."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3 or args[0] != "refuse-raw-bold":
        print(main.__doc__, file=sys.stderr)
        return 2
    try:
        refuse_raw_bold(args[1], args[2])
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
