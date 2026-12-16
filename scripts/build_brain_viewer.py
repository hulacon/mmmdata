#!/usr/bin/env python3
"""
build_brain_viewer.py — self-contained NiiVue viewer bundles for brain maps.

One command turns an underlay + overlay spec into a single .html file that
opens over file:// with no network (NiiVue vendored, data base64-inlined) and
exports a .nvd for FreeBrowse from an in-page button. Library:
src/python/neuroimaging/viewer.py (masking + sentinel conventions documented
there). Bundles are findings — they land beside the data (viz/ dirs), never in
a repo; the claude.ai artifact route caps at 16 MB (surfaces ship per hemi).

Generic subcommands take explicit files; overlay/layer specs are
PATH[:key=value[,key=value...]] with keys name,label,colormap,cal_min,
cal_max,opacity,visible,shade,angle_legend:

    python build_brain_viewer.py volume --underlay boldref.nii.gz \\
        --overlay zmap.nii.gz:colormap=viridis,cal_min=3,cal_max=8 \\
        --out view.html
    python build_brain_viewer.py surface --mesh surf/lh.inflated \\
        --layer surf/lh.curv:shade=1,colormap=gray,cal_min=0.3,cal_max=0.8 \\
        --layer maps/lh_stat.shape.gii:cal_min=0,cal_max=5 --out lh.html

The prf subcommand knows the dataset layout (config-driven, --deriv-root to
override off-cluster, e.g. at a checkout of the remote-cache branch):

    python build_brain_viewer.py prf --subject 03                    # pooled product
    python build_brain_viewer.py prf --subject 03 --session 02 --mode volume
    python build_brain_viewer.py prf --subject 03 --session 02 --mode surface \\
        --hemi L --polarity prf
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
# Guarded like glm_bakeoff.py: tests import this module with src/python
# already on sys.path, and a duplicate entry fails the conftest
# idempotency check in tests/test_portability.py.
if str(_REPO_ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

from neuroimaging import fmriprep_names, viewer  # noqa: E402
from neuroimaging.constants import DEFAULT_VARIANT  # noqa: E402

ARTIFACT_CAP_MB = 16.0
R2_FLOOR_DEFAULT = 10.0  # percent, the pilot's supra-threshold cut

# per-parameter display defaults for the prf subcommand; cal_max=None means
# "99th percentile of surviving samples"
PRF_PARAMS = {
    "R2": {"colormap": "viridis", "cal_max": None},
    "angle": {"colormap": "hsv", "cal_min": 0.0, "cal_max": 360.0,
              "angle_legend": True},
    "eccentricity": {"colormap": "turbo", "cal_min": 0.0, "cal_max": None},
    "size": {"colormap": "plasma", "cal_min": 0.0, "cal_max": None},
}
HEMIS = {"L": "lh", "R": "rh"}


def _variant_rank(v):
    """Plain fit first, its negative second, confound variants after."""
    return ({"prf": 0, "negprf": 1}.get(v, 2), v)


def _variant_list(args, prf, r2_prefix, ext):
    """The pRF fit variants one bundle covers: --variants as given (comma
    list), 'auto' = every fit with an R2 map in the unit directory, or the
    single --polarity when --variants is absent."""
    if args.variants is None:
        return [args.polarity]
    if args.variants != "auto":
        return [v for v in args.variants.split(",") if v]
    found = sorted((p.name[len(r2_prefix):-len(ext)]
                    for p in prf.glob(f"{r2_prefix}*{ext}")),
                   key=_variant_rank)
    if not found:
        sys.exit(f"ERROR: --variants auto found no {r2_prefix}*{ext} "
                 f"in {prf}")
    return found


def deriv_root(override):
    if override:
        return Path(override)
    try:
        from core.config import load_config
        cfg = load_config(config_dir=_REPO_ROOT / "config")
        return Path(cfg["paths"]["output_dir"])
    except Exception:
        sys.exit("ERROR: could not resolve derivatives root from config; "
                 "pass --deriv-root explicitly")


# ---------------------------------------------------------------------------
# spec parsing
# ---------------------------------------------------------------------------

_BOOL_KEYS = ("visible", "shade", "angle_legend")
_SPEC_KEYS = ("name", "label", "colormap", "cal_min", "cal_max", "opacity",
              "visible", "shade", "angle_legend", "variant")


def parse_spec(text):
    """PATH[:key=value[,key=value...]] -> dict. The first ':' whose tail
    contains '=' starts the options (paths with literal ':' must be renamed)."""
    path, opts = text, ""
    if ":" in text:
        head, tail = text.split(":", 1)
        if "=" in tail:
            path, opts = head, tail
    spec = {"path": path}
    if opts:
        for kv in opts.split(","):
            if "=" not in kv:
                sys.exit(f"ERROR: bad spec option {kv!r} in {text!r} "
                         "(expected key=value)")
            k, v = kv.split("=", 1)
            if k not in _SPEC_KEYS:
                sys.exit(f"ERROR: unknown spec key {k!r} in {text!r} "
                         f"(known: {', '.join(_SPEC_KEYS)})")
            if k in _BOOL_KEYS:
                spec[k] = v.lower() in ("1", "true", "yes")
            else:
                spec[k] = v
    if not Path(spec["path"]).exists():
        sys.exit(f"ERROR: no such file: {spec['path']}")
    return spec


def report(out, mode):
    mb = out.stat().st_size / 1e6
    note = ("" if mb <= ARTIFACT_CAP_MB
            else f"  [exceeds the {ARTIFACT_CAP_MB:.0f} MB artifact cap — "
                 "file:// only]")
    print(f"wrote {out}  ({mb:.1f} MB, {mode} mode){note}")


def provenance(sources, extra=""):
    lines = [f"built {datetime.date.today().isoformat()} by "
             "mmmdata/scripts/build_brain_viewer.py (workbench brain-viewer)"]
    if extra:
        lines.append(extra)
    lines += [f"  {Path(s).name}" for s in sources]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

def cmd_volume(args):
    underlay = parse_spec(args.underlay)
    overlays = [parse_spec(s) for s in args.overlay]
    if args.mask:
        mask = Path(args.mask)
        if not mask.exists():
            sys.exit(f"ERROR: no such mask: {mask}")
        for spec in overlays:
            spec["image"] = viewer.masked_volume(spec["path"], mask,
                                                 args.mask_floor)
    srcs = [underlay["path"]] + [o["path"] for o in overlays]
    out = viewer.build_volume_viewer(
        underlay, overlays, args.out, title=args.title,
        notes=provenance(srcs, f"mask: {args.mask} > {args.mask_floor}"
                         if args.mask else ""))
    report(out, "volume")


def cmd_surface(args):
    layers = [parse_spec(s) for s in args.layer]
    out = viewer.build_surface_viewer(
        args.mesh, layers, args.out, title=args.title,
        notes=provenance([args.mesh] + [l["path"] for l in layers]))
    report(out, "surface")


def _prf_unit(root, subject, session):
    """Resolve the fit unit the way fit_prf.py / project_prf_fsnative.py do.

    No session -> the POOLED product (derivatives/prf/sub-XX, space-T1w, no
    ses- entity); a session -> that session's evidence fit
    (derivatives/prf_unpooled/sub-XX/ses-YY, native func). Returns the
    directory, the filename base, the volume space label, the underlay the
    volume mode draws on, and a label for titles.
    """
    if session is None:
        d = root / "prf" / f"sub-{subject}"
        base = f"sub-{subject}_task-prf"
        fp = root / DEFAULT_VARIANT / f"sub-{subject}"
        # fMRIPrep's T1w carries an acq- entity in this dataset and no space-
        # (it IS the T1w space); pick it without hardcoding acq. It sits at the
        # subject level (sub-03/04/05) or, where fMRIPrep kept the session of
        # the one T1w it used, under ses-*/anat (sub-06/07) -- one file per
        # subject either way, so the fallback is unambiguous.
        cands = sorted(x for pat in (f"anat/sub-{subject}*_desc-preproc_T1w.nii.gz",
                                     f"ses-*/anat/sub-{subject}*_desc-preproc_T1w.nii.gz")
                       for x in fp.glob(pat) if "_space-" not in x.name)
        if len(cands) > 1:
            sys.exit(f"ERROR: {len(cands)} candidate T1w underlays for sub-{subject}: "
                     f"{[c.name for c in cands]}; pass the unit's session or fix the tree")
        underlay = cands[0] if cands else fp / "anat" / f"sub-{subject}_desc-preproc_T1w.nii.gz"
        label = f"sub-{subject} (pooled)"
        space = "T1w"
    else:
        d = root / "prf_unpooled" / f"sub-{subject}" / f"ses-{session}"
        base = f"sub-{subject}_ses-{session}_task-prf"
        underlay = None     # the run's boldref; only the volume mode looks for it
        label = f"sub-{subject} ses-{session}"
        space = "func"
    if not d.is_dir():
        sys.exit(f"ERROR: no pRF directory at {d}")
    return d, base, space, underlay, label


def _p99(values):
    good = values[np.isfinite(values) & (values != viewer.MASK_SENTINEL)]
    if good.size == 0:
        sys.exit("ERROR: a masked pRF map has no surviving samples — "
                 "check --r2-floor against the fit's R2 range")
    return float(np.percentile(good, 99))


def _prf_volume(args, root, out_dir):
    prf, base, space, underlay, label = _prf_unit(root, args.subject, args.session)
    if underlay is None:
        func = root / DEFAULT_VARIANT / f"sub-{args.subject}" / f"ses-{args.session}" / "func"
        try:
            underlay = fmriprep_names.find(func, f"{base}_run-01", "boldref")
        except (FileNotFoundError, fmriprep_names.AmbiguousOutput) as exc:
            sys.exit(f"ERROR: no underlay: {exc}")
    if not underlay.exists():
        sys.exit(f"ERROR: no underlay at {underlay}")
    variants = _variant_list(args, prf, f"{base}_space-{space}_desc-R2_",
                             ".nii.gz")

    overlays, srcs = [], [underlay]
    for variant in variants:
        r2 = prf / f"{base}_space-{space}_desc-R2_{variant}.nii.gz"
        srcs.append(r2)
        for param, disp in PRF_PARAMS.items():
            path = prf / f"{base}_space-{space}_desc-{param}_{variant}.nii.gz"
            if not path.exists():
                sys.exit(f"ERROR: no parameter volume at {path}")
            img = viewer.masked_volume(path, r2, args.r2_floor)
            data = np.asarray(img.dataobj)
            spec = {"image": img, "name": path.name, "label": param,
                    "variant": variant if len(variants) > 1 else None, **disp}
            spec.setdefault("cal_min", args.r2_floor if param == "R2" else 0.0)
            if spec["cal_max"] is None:
                spec["cal_max"] = round(_p99(data), 2)
            overlays.append(spec)

    vname = variants[0] if len(variants) == 1 else "prfvariants"
    out = out_dir / f"{base}_space-{space}_desc-viewer_{vname}.html"
    out = viewer.build_volume_viewer(
        {"path": underlay, "label": "T1w" if space == "T1w" else "boldref"},
        overlays, out,
        title=f"pRF {'+'.join(variants)} {label} ({space})",
        notes=provenance(srcs, f"all maps masked to R2 > {args.r2_floor}% "
                         "(each variant to its own R2)"))
    report(out, "volume")


def _prf_surface(args, root, out_dir, hemi):
    prf, base, _space, _underlay, label = _prf_unit(root, args.subject, args.session)
    fs = (root / DEFAULT_VARIANT / "sourcedata" / "freesurfer"
          / f"sub-{args.subject}" / "surf")
    mesh = fs / f"{HEMIS[hemi]}.{args.surf}"
    curv = fs / f"{HEMIS[hemi]}.curv"
    for p in (mesh, curv):
        if not p.exists():
            sys.exit(f"ERROR: no FreeSurfer file at {p}")
    base = f"{base}_space-fsnative_hemi-{hemi}"
    variants = _variant_list(args, prf, f"{base}_desc-R2_", ".shape.gii")

    layers = [{"path": curv, "label": "curvature", "shade": True,
               "colormap": "gray", "cal_min": 0.3, "cal_max": 0.8,
               "opacity": 0.7}]
    srcs = [mesh, curv]
    for variant in variants:
        r2 = prf / f"{base}_desc-R2_{variant}.shape.gii"
        if not r2.exists():
            sys.exit(f"ERROR: no projected R2 map at {r2} — run "
                     "project_prf_fsnative.py first")
        srcs.append(r2)
        for param, disp in PRF_PARAMS.items():
            path = prf / f"{base}_desc-{param}_{variant}.shape.gii"
            if not path.exists():
                sys.exit(f"ERROR: no projected map at {path}")
            vals = viewer.masked_shape_values(path, r2, args.r2_floor)
            spec = {"values": vals, "name": path.name, "label": param,
                    "variant": variant if len(variants) > 1 else None, **disp}
            spec.setdefault("cal_min", args.r2_floor if param == "R2" else 0.0)
            if spec["cal_max"] is None:
                spec["cal_max"] = round(_p99(vals), 2)
            layers.append(spec)

    vname = variants[0] if len(variants) == 1 else "prfvariants"
    out = out_dir / f"{base}_desc-viewer_{vname}.html"
    out = viewer.build_surface_viewer(
        mesh, layers, out,
        title=f"pRF {'+'.join(variants)} {label} hemi-{hemi} ({args.surf})",
        notes=provenance(srcs, f"vertices masked to R2 > {args.r2_floor}% "
                         "(each variant to its own R2)"))
    report(out, "surface")


def cmd_prf(args):
    root = deriv_root(args.deriv_root)
    out_dir = (Path(args.out_dir) if args.out_dir
               else _prf_unit(root, args.subject, args.session)[0] / "viz")
    if args.mode in ("volume", "both"):
        _prf_volume(args, root, out_dir)
    if args.mode in ("surface", "both"):
        hemis = ("L", "R") if args.hemi == "both" else (args.hemi,)
        for hemi in hemis:
            _prf_surface(args, root, out_dir, hemi)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("volume", help="NIfTI underlay + stat-map overlays")
    v.add_argument("--underlay", required=True, help="spec (see module doc)")
    v.add_argument("--overlay", action="append", default=[], help="spec; repeatable")
    v.add_argument("--mask", help="NIfTI whose value must exceed --mask-floor")
    v.add_argument("--mask-floor", type=float, default=0.0)
    v.add_argument("--title", default="brain viewer")
    v.add_argument("--out", required=True, type=Path)
    v.set_defaults(func=cmd_volume)

    s = sub.add_parser("surface", help="FreeSurfer mesh + per-vertex layers")
    s.add_argument("--mesh", required=True, help="e.g. surf/lh.inflated")
    s.add_argument("--layer", action="append", default=[],
                   help="spec; repeatable; shade=1 marks the always-on "
                        "shading layer (curv/sulc)")
    s.add_argument("--title", default="brain viewer")
    s.add_argument("--out", required=True, type=Path)
    s.set_defaults(func=cmd_surface)

    p = sub.add_parser("prf", help="dataset-aware pRF bundles")
    p.add_argument("--subject", required=True, help="bare label, e.g. 03")
    p.add_argument("--session", default=None,
                   help="bare label, e.g. 02, for one session's evidence fit "
                        "(derivatives/prf_unpooled). Omit for the subject's "
                        "POOLED product (derivatives/prf, space-T1w)")
    p.add_argument("--polarity", choices=("prf", "negprf"), default="prf")
    p.add_argument("--variants", default=None,
                   help="comma-separated fit variants to merge into ONE "
                        "bundle behind a variant selector (e.g. "
                        "prf,negprf,motion6prf), or 'auto' for every fit "
                        "with a desc-R2 map in the unit directory; "
                        "default: just --polarity, one bundle per call")
    p.add_argument("--mode", choices=("volume", "surface", "both"),
                   default="both")
    p.add_argument("--hemi", choices=("L", "R", "both"), default="both")
    p.add_argument("--surf", default="inflated",
                   help="FreeSurfer mesh flavor (inflated, white, pial)")
    p.add_argument("--r2-floor", type=float, default=R2_FLOOR_DEFAULT)
    p.add_argument("--deriv-root", help="override config derivatives root")
    p.add_argument("--out-dir", help="override <prf unit dir>/viz/")
    p.set_defaults(func=cmd_prf)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
