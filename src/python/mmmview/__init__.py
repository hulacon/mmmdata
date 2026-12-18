"""
mmmview — one path into the dataset in, the right interactive view out.

    mmmview [DIR]
    mmmview PATH [--no-open] [--out-dir DIR] [--underlay NII | --mesh SURF]
                 [--surf inflated|pial|white] [--r2-floor F] [--force]
                 [--films-dir DIR]
    mmmview glm [SUB [TASK]] [--ses S] [--space S] [--desc D] [--stat S]
    mmmview prf [SUB] [--space S] [--r2-floor F]
    mmmview stimfeat [SET [MODEL]] [--film F] [--grain G]
    mmmview stimfeat tb [SUB [SES [RUN]]]
    mmmview check PATH [--strict] [--format text|json|github]
    mmmview serve | reap ...

`mmmview DIR` opens a page about any folder that is not itself one view: what
it holds, its subfolders, which file exists for which run, tables with their
column meanings, pictures and sound, and a "view" link on each map. With no
DIR it starts at the top of the dataset. The pages are live, written as you
ask for them by a server that runs until Ctrl-C; the link carries a random
key, because other users of a shared machine can reach its ports. Without a
terminal, or with --no-open, a static list of the folder is written instead.

The label verbs (glm, prf, stimfeat) open results by name rather than by
path, and each lists what exists when called with fewer labels. A label
matches case-insensitively by exact name, else unique prefix, else every
value containing it (tb -> TBencoding, clap -> every clap model); `all` and
comma lists work. Each verb's --help has its flags.

`mmmview glm` finds GLM maps by label through the tree's maps.tsv (a fit's
directory depends on whether it pooled sessions, so the table is the way
in): with no TASK it lists what exists; with one it builds a bundle per
(scope, space, hemi, desc, stat), contrasts as layers, and opens the
subject's viz index. Defaults: the pooled fit, every space, AR(1), z.

`mmmview prf` opens a subject's pRF maps from derivatives/prf (the pooled
product): one bundle per space (and hemi), every fit variant (prf, negprf,
...) behind a selector, masked to R2 above --r2-floor. With no SUB it lists
each subject's spaces, variants and parameters.

`mmmview stimfeat` opens Contract B feature tables from
derivatives/stimuli_features by stimulus set and model label (a model is a
sidecar stem, so caption_clap_text opens its _chunks and _words tables
together; --grain keeps one). With no SET it lists the sets; with no MODEL, a set's models by
extractor. Films carry per-film tables (--film); `stimfeat movies timeline`
opens psytwill's movies viewer over the whole set, and `stimfeat tb SUB SES
RUN` a composed TB run's timeline (RUN may be a fragment: enc = every
encoding run of the session).

mmmview is a dispatcher, not a viewer. The viewers exist (the NiiVue bundle
builder in src/python/neuroimaging/viewer.py, the three *2psy dashboards);
this module's only job is the resolution rule from a path's BIDS entities and
Contract B sidecar to (renderer, underlay or mesh, display profile). Three
stages, each a pure function with its own tests (tests/test_mmmview.py):

    classify(path)          -> [Target]   what the file is, from its name
    resolve(target, roots)  -> Plan       underlay/mesh/command + display
    render(plan)            -> out_path   build, then open unless --no-open

Exit codes: 0 built (and opened if it could); 2 could not place the file
(the message names the flag that would place it); 3 the renderer failed
(its stderr passed through).

What it places:

    *.nii.gz with BIDS entities          volume bundle; underlay by space-
    *.shape.gii / *.func.gii with hemi-  surface bundle; fsnative mesh by hemi-
    a directory of either                one bundle per (space, hemi, suffix)
                                         group, every map a toggle layer;
                                         pRF fit variants (prf, negprf,
                                         motion6prf, ...) merge into ONE
                                         bundle per (space, hemi) with a
                                         variant selector, named
                                         *_desc-viewer_prfvariants.html
    *.csv / *.parquet + *.meta.json      the dashboard of the sidecar's
                                         extractor (viz2psy, aud2psy, word2psy)
    movies_*_features.csv/.parquet       psytwill's movies timeline viewer,
    (one table, or a directory of them)  over the whole table directory; the
                                         per-film media tree is the sibling
                                         movies/ directory (or --films-dir).
                                         Covers composed TB runs laid out the
                                         same way (workbench tb-timelines)
    stimuli_features/movies/             the same film timeline
    an image set (shared1000/, ...)      one dashboard over every image
                                         model, with the images
    another directory of feature tables  lists its models and asks for one
                                         (with --no-open or no terminal: a
                                         page listing the files)
    *.tsv + *.vl.json (a Vega-Lite spec  one results page, a chart per spec,
    with usermeta.mmmview), or a         Vega vendored and the table inlined;
    directory of them                    the contract is in
                                         src/python/resultsview/page.py
    *_events.tsv, *_beh.tsv              not here; the MCP plot tools cover them

Display profiles live in DISPLAY_PROFILES below, keyed on the entity that
names the quantity (desc- for pRF parameters, stat- for GLM maps; the _tsnr
suffix for the data-quality tSNR maps, one fixed 0-100 scale so a run's
regime layers compare by eye). They are
recreated in the viewer per family and never written to disk (decided
2026-09-11). A z/t/effect map's negative tail is a second toggle layer
(the template has no two-tailed colormap); the pRF profile extends the
table in build_brain_viewer.py.

Bundles are findings: they land in <sub-##>/viz/ beside the data, never in a
repo. Views of raw data, of stimuli, of a shared copy of the dataset, and of
anything in a folder you cannot write to land in your own cache instead
(MMMVIEW_CACHE_DIR, else ~/.cache/mmmview), which can be deleted at any time. A second call on unchanged inputs reuses the bundle (a sha256 key over
the inputs and profile is written into the provenance note). A viz dir
holding more than one bundle also gets a data-free index.html — a pulldown
over every bundle present, shown in an iframe — regenerated from the
directory listing whenever a bundle lands, and opened (preselecting the
bundle just built) instead of "the first of N outputs".

Under `mmmview serve`, index and results pages check on load whether they
are current with the data (the same claims + key reap uses) and offer
"Refresh from current data", which rebuilds stale outputs (or all, with
"rebuild even if current"). Opened as files, they say freshness is checked
only when served.

Roots come from config/base.toml (+ local.toml): paths.output_dir,
paths.bids_project_dir, paths.stimfeat_env.
"""

import argparse
import csv
import collections
import dataclasses
import datetime
import errno
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass, field
from html import escape as _escape
from pathlib import Path

import numpy as np

from .folder import page as folderpage
from .folder.server import Access
from . import viewer
from mmmget._lib.constants import default_variant
from mmmget._lib.fmriprep_names import SUFFIXES
from resultsview import page as resultspage

EXIT_UNPLACEABLE = 2
EXIT_RENDER = 3
R2_FLOOR_DEFAULT = 10.0   # percent, as build_brain_viewer.py
PROFILE_VERSION = 4       # bump when a display profile or the viewer page
                          # changes: keys change, existing bundles rebuild
                          # (4: crosshair readout box)

HEMIS = {"L": "lh", "R": "rh"}
MAP_EXTS = (".nii.gz", ".nii")
CIFTI_EXTS = (".dscalar.nii", ".dtseries.nii", ".dlabel.nii")
SURF_EXTS = (".shape.gii", ".func.gii")
FEATURE_EXTS = (".csv", ".parquet")
TABLE_SUFFIXES = ("_events.tsv", "_beh.tsv")
RESULT_SPEC_EXT = resultspage.SPEC_EXT       # before .json: longest wins
_ALL_EXTS = (MAP_EXTS + SURF_EXTS + FEATURE_EXTS
             + (".gii", ".tsv", RESULT_SPEC_EXT, ".json", ".html"))

FEATURE_EXTRACTORS = ("viz2psy", "aud2psy", "word2psy")

# Stimulus registry fallback (contracts §4.2): store subdirectory -> the
# stimulus set's image or audio directory under <bids>/stimuli. Used only
# when the sidecar's own recorded input path no longer exists.
STORE_IMAGE_DIRS = {
    "shared1000": ("shared1000", "images"),
    "movie_cues": ("movies", "movie_cues"),
    "movies": ("movies", "movie_files"),
}


class Unplaceable(Exception):
    """The path cannot be placed; message names the flag that would. Exit 2."""


class RenderError(Exception):
    """A renderer failed; message carries its stderr. Exit 3."""


# ---------------------------------------------------------------------------
# filename grammar (key-value_ entities only; no pybids, no catalog)
# ---------------------------------------------------------------------------

def split_name(name):
    """'sub-01_task-x_bold.nii.gz' -> ('sub-01_task-x_bold', '.nii.gz')."""
    for ext in _ALL_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)], ext
    return Path(name).stem, Path(name).suffix


def parse_entities(name):
    """Return (entities as an ordered dict, suffix, ext) from a filename.

    The grammar is the BIDS ``key-value_`` chain; the last dash-less token
    is the suffix. Anything else in the name is ignored.
    """
    stem, ext = split_name(name)
    ents, suffix = {}, None
    for part in stem.split("_"):
        if "-" in part:
            k, v = part.split("-", 1)
            if k.isalnum() and v:
                ents[k] = v
                continue
        suffix = part
    return ents, suffix, ext


@dataclass
class Target:
    kind: str                       # volume | surface | features | movies
                                    # | results (maps = the specs)
    maps: list                      # Path(s); one for a file, many for a dir
    entities: dict = field(default_factory=dict)   # shared, filename order
    suffix: str = None              # None when variants spans several
    sidecar: Path = None            # features only
    extractor: str = None           # features only
    source: Path = None             # what the user pointed at
    variants: tuple = None          # >1 pRF fit variants merged in one bundle


PRF_DESCS = ("R2", "angle", "eccentricity", "size", "sigma", "gain",
             "exponent")


def _variant_rank(v):
    """Stable variant order: the plain fit first, its negative second,
    everything else (confound variants etc.) alphabetically after."""
    return ({"prf": 0, "negprf": 1}.get(v, 2), v or "")


def family_of(entities, suffix):
    """Display family from the entity that names the quantity."""
    if suffix == "dseg":
        return "dseg"
    if suffix == "tsnr":
        return "tsnr"
    if entities.get("desc") in PRF_DESCS and suffix and suffix.endswith("prf"):
        return "prf"
    stat = entities.get("stat")
    if stat in ("z", "t", "effect"):
        return f"glm-{stat}"
    return "unknown"


# ---------------------------------------------------------------------------
# stage 1 — classify
# ---------------------------------------------------------------------------

def classify(path):
    """Return a list of Targets for *path* (one for a file, one per group
    for a directory). Raises Unplaceable with a message naming the flag or
    tool that would place the file."""
    path = Path(path)
    if path.is_dir():
        return _classify_dir(path)
    if not path.exists():
        raise Unplaceable(f"no such file: {path}")
    name = path.name
    if name.endswith(CIFTI_EXTS):
        raise Unplaceable(f"{name} is CIFTI (surface and volume together), "
                          "which mmmview does not draw; Connectome Workbench "
                          "(wb_view) does")
    if name.endswith(MAP_EXTS):
        return [_classify_map(path)]
    if name.endswith(SURF_EXTS):
        return [_classify_surface(path)]
    if name.endswith(FEATURE_EXTS):
        return [_classify_features(path)]
    if name.endswith(RESULT_SPEC_EXT):
        return [_results_target([path], source=path)]
    if name.endswith(TABLE_SUFFIXES):
        raise Unplaceable(
            f"{path} is a behavioral/events table; mmmview draws result "
            "tables, not per-trial ones — use the MCP plot tools "
            "(plot_timeline_responses, plot_accuracy_by_condition, "
            "plot_rt_distribution, ...) on it")
    if name.endswith(resultspage.TABLE_EXT):
        specs = resultspage.specs_for_table(path)
        if not specs:
            raise Unplaceable(
                f"no Vega-Lite spec reads {name}; write "
                f"{split_name(name)[0]}{RESULT_SPEC_EXT} beside it (contract: "
                "src/python/resultsview/page.py) and mmmview will draw it")
        return [_results_target(specs, source=path)]
    raise Unplaceable(f"cannot place {path}; pass --underlay/--mesh, or see "
                      "build_brain_viewer.py")


def _classify_map(path):
    ents, suffix, _ = parse_entities(path.name)
    return Target("volume", [path], ents, suffix, source=path)


def _classify_surface(path):
    ents, suffix, _ = parse_entities(path.name)
    if "hemi" not in ents:
        raise Unplaceable(f"{path.name} carries no hemi- entity, so no mesh "
                          "can be chosen; pass --mesh SURF")
    if ents["hemi"] not in HEMIS:
        raise Unplaceable(f"hemi-{ents['hemi']} in {path.name} is not L/R; "
                          "pass --mesh SURF")
    space = ents.get("space")
    if space is not None and space != "fsnative":
        raise Unplaceable(
            f"space-{space} in {path.name}: only fsnative surfaces are "
            "placed in the first cut (no template mesh is vendored); "
            "build_brain_viewer.py surface --mesh takes an explicit mesh")
    return Target("surface", [path], ents, suffix, source=path)


def _group_key(target):
    e = target.entities
    return (target.kind, e.get("tpl"), e.get("atlas"), e.get("space"),
            e.get("hemi"), e.get("ses"), e.get("task"), e.get("run"),
            target.suffix)


def _classify_dir(path):
    singles = []
    for p in sorted(path.iterdir()):
        if not p.is_file() or "_desc-viewer" in p.name:
            continue
        if p.name.endswith(MAP_EXTS) and not p.name.endswith(CIFTI_EXTS):
            t = _classify_map(p)
            # entity-less volumes cannot be grouped; a template's label
            # maps (tpl-*_dseg) can — the template T1w beside them is
            # their underlay, not a map
            if "sub" in t.entities or ("tpl" in t.entities
                                       and t.suffix == "dseg"):
                singles.append(t)
        elif p.name.endswith(SURF_EXTS):
            try:
                singles.append(_classify_surface(p))
            except Unplaceable:
                continue        # a directory skips what it cannot place
    specs = sorted(p for p in path.iterdir()
                   if p.is_file() and p.name.endswith(RESULT_SPEC_EXT))
    results = [_results_target(specs, source=path)] if specs else []
    if not singles and results:
        return results
    if not singles:
        # a movies feature-table directory, or a composed-run root holding
        # one as features/ (the tb-timelines compose layout: features/ +
        # movies/ side by side)
        for cand in (path, path / "features"):
            if cand.is_dir() and any(is_movies_table(p.name)
                                     for p in cand.iterdir() if p.is_file()):
                return [_movies_target(cand, source=path)]
        raise Unplaceable(f"no brain maps (*.nii.gz, *.shape.gii, "
                          f"*.func.gii), no movies feature tables "
                          f"(movies_*_features.*) and no result specs "
                          f"(*{RESULT_SPEC_EXT}) in {path}; pass one file")
    subs = {t.entities.get("sub") for t in singles}
    if len(subs) > 1:
        raise Unplaceable(f"maps in {path} span several subjects "
                          f"({', '.join(sorted(s or '?' for s in subs))}); "
                          "point mmmview at one sub-## directory")
    groups = {}
    for t in singles:
        groups.setdefault(_group_key(t), []).append(t)
    # pRF fit variants (same space/hemi/ses/task/run, different suffix —
    # prf/negprf/motion6prf/...) merge into ONE bundle carrying a variant
    # selector; every other key keeps a bundle per suffix.
    buckets = {}
    for key, members in groups.items():
        is_prf = family_of(members[0].entities, key[-1]) == "prf"
        bucket = (key[:-1], True) if is_prf else (key, False)
        buckets.setdefault(bucket, []).append((key[-1], members))
    out = []
    for variant_groups in buckets.values():
        variant_groups.sort(key=lambda kv: _variant_rank(kv[0]))
        members = [t for _, ms in variant_groups for t in ms]
        common = dict(members[0].entities)
        for t in members[1:]:
            common = {k: v for k, v in common.items()
                      if t.entities.get(k) == v}
        vnames = tuple(v for v, _ in variant_groups)
        out.append(Target(members[0].kind, [t.maps[0] for t in members],
                          common,
                          suffix=vnames[0] if len(vnames) == 1 else None,
                          source=path,
                          variants=vnames if len(vnames) > 1 else None))
    return out + results


def glm_split(target):
    """The narrower bundles inside one directory-level GLM group: one per
    (desc, stat). A directory merge of a GLM tree puts every contrast x stat
    x fit variant on one page (80+ maps, >100 MB); `mmmview glm` builds these
    instead, and `_claims_for` claims them so reap keeps them. Returns []
    when the group is not stat maps or already holds a single (desc, stat)."""
    if target.kind not in ("volume", "surface") or target.variants:
        return []
    groups = {}
    for m in target.maps:
        ents = parse_entities(m.name)[0]
        if "stat" not in ents:
            return []
        groups.setdefault((ents.get("desc") or "", ents["stat"]), []).append(m)
    if len(groups) < 2:
        return []
    out = []
    for _, maps in sorted(groups.items()):
        common = parse_entities(maps[0].name)[0]
        for m in maps[1:]:
            ents = parse_entities(m.name)[0]
            common = {k: v for k, v in common.items() if ents.get(k) == v}
        out.append(Target(target.kind, maps, common, target.suffix,
                          source=target.source))
    return out


def _results_target(specs, source):
    """A results page over one or more specs. Every spec is validated here
    so a broken one fails at classify with the contract's own message."""
    for s in specs:
        try:
            resultspage.load_spec(s)
        except resultspage.SpecError as exc:
            raise Unplaceable(str(exc))
    return Target("results", list(specs), {}, None, source=source)


def find_sidecar(path):
    """Contract B sidecar for a feature file: <stem>.meta.json, else the
    prefix family (clap_text_chunks.csv -> clap_text.meta.json)."""
    stem, _ = split_name(path.name)
    parts = stem.split("_")
    for i in range(len(parts), 0, -1):
        cand = path.parent / ("_".join(parts[:i]) + ".meta.json")
        if cand.exists():
            return cand
    return None


def is_movies_table(name):
    """A psytwill movie-schema table: movies_<grain>_features.csv/.parquet.
    The naming is the dispatch signal itself — composed TB runs (workbench
    tb-timelines) carry no sidecar but use the same schema and names."""
    stem, ext = split_name(name)
    return (ext in FEATURE_EXTS and stem.startswith("movies_")
            and stem.endswith("_features"))


def _movies_target(features_dir, source):
    tables = sorted(p for p in features_dir.iterdir()
                    if p.is_file() and is_movies_table(p.name))
    return Target("movies", tables, {}, None, source=source)


def _classify_features(path):
    sidecar = find_sidecar(path)
    if sidecar is None:
        if is_movies_table(path.name):
            return _movies_target(path.parent, source=path)
        raise Unplaceable(
            f"no Contract B sidecar (*.meta.json) beside {path}; mmmview "
            "dispatches feature files by the sidecar's extractor")
    try:
        meta = json.loads(sidecar.read_text())
    except (OSError, ValueError) as exc:
        raise Unplaceable(f"cannot read {sidecar}: {exc}")
    extractor = meta.get("extractor")
    if extractor == "psytwill":
        if is_movies_table(path.name):
            return _movies_target(path.parent, source=path)
        raise Unplaceable(
            f"{path.name} is a psytwill aggregate ({sidecar.name} says "
            "extractor psytwill); psytwill's browse verb covers the movies "
            "set only (movies_*_features tables -> psytwill viz movies), "
            "and this is not one")
    if extractor not in FEATURE_EXTRACTORS:
        raise Unplaceable(
            f"{sidecar.name} names extractor {extractor!r}; mmmview knows "
            f"{', '.join(FEATURE_EXTRACTORS)}")
    return Target("features", [path], {}, None, sidecar=sidecar,
                  extractor=extractor, source=path)


# ---------------------------------------------------------------------------
# stage 2 — resolve
# ---------------------------------------------------------------------------

@dataclass
class Roots:
    deriv: Path
    bids: Path
    stimfeat_env: Path = None
    catalog_db: Path = None


def load_roots(deriv_override=None):
    try:
        from mmmget._lib.config import load_config
        # The normal search: MMMDATA_CONFIG_DIR, then the clone's config/,
        # then the base.toml a pinned install carries.
        cfg = load_config()
    except Exception as exc:
        if deriv_override:
            return Roots(Path(deriv_override), Path(deriv_override).parent)
        sys.exit(f"ERROR: could not load config/base.toml ({exc}); pass "
                 "--deriv-root")
    paths = cfg["paths"]
    deriv = Path(deriv_override) if deriv_override else Path(paths["output_dir"])
    bids = Path(paths["bids_project_dir"])
    env = paths.get("stimfeat_env")
    return Roots(deriv, bids, Path(env) if env else None,
                 bids / "inventory" / "catalog.duckdb")


SHARE_MARKS = (".mmmdata-share", "SHARE_VERSION.json")


def share_root(path):
    """The top of the shared copy *path* is in, or None."""
    path = Path(os.path.abspath(path))
    for d in (path, *path.parents):
        if any((d / m).is_file() for m in SHARE_MARKS):
            return d
    return None


def roots_for(path, deriv_override=None):
    """Roots for a path: the shared copy it is in, so that a view of a copy
    never reads the configured dataset, else the configured roots."""
    roots = load_roots(deriv_override)
    share = None if deriv_override else share_root(path)
    if share is None:
        return roots
    return dataclasses.replace(roots, bids=share, deriv=share / "derivatives",
                               catalog_db=share / "inventory" / "catalog.duckdb")


class NoDataset(Exception):
    """No path was given, and there is no dataset here to default to."""


def default_root(deriv_override=None):
    """What `mmmview` opens when given no path: the shared copy the working
    directory is in, else the configured dataset. Off the lab's machines the
    configured one does not exist, and saying so beats a blank page."""
    here = share_root(Path.cwd())
    if here is not None:
        return here
    bids = load_roots(deriv_override).bids
    if bids.is_dir():
        return bids
    raise NoDataset(
        f"no dataset to open: the configured one ({bids}) is not on this "
        "machine. Give the path of your copy, for example: "
        "mmmview /path/to/mmmdata-share")


@dataclass
class Opts:
    underlay: str = None
    mesh: str = None
    surf: str = "inflated"
    r2_floor: float = R2_FLOOR_DEFAULT
    out_dir: str = None
    force: bool = False
    films_dir: str = None          # movies: per-film media tree override
    hash_inputs: bool = True       # False: names only (is there a view to offer?)


@dataclass
class Plan:
    renderer: str                  # volume | surface | features | movies
    out: Path
    title: str
    inputs: dict = field(default_factory=dict)   # named source paths
    display: list = field(default_factory=list)  # one entry per map
    command: list = None           # features: argv to run
    messages: list = field(default_factory=list)
    key: str = ""                  # idempotence key (bundles)
    notes: str = ""
    shipped: Path = None           # this view as it came with a read-only copy


# display profiles — the table Ben asked to live in the dispatcher.
# cal_max None = 99th percentile of the surviving samples.
PRF_DISPLAY = {
    "R2": {"colormap": "viridis", "cal_max": None},
    "angle": {"colormap": "hsv", "cal_min": 0.0, "cal_max": 360.0,
              "angle_legend": True},
    "eccentricity": {"colormap": "turbo", "cal_min": 0.0, "cal_max": None},
    "size": {"colormap": "plasma", "cal_min": 0.0, "cal_max": None},
    "sigma": {"colormap": "plasma", "cal_min": 0.0, "cal_max": None},
    "gain": {"colormap": "viridis", "cal_min": 0.0, "cal_max": None},
    "exponent": {"colormap": "viridis", "cal_min": 0.0, "cal_max": None},
}
# units the crosshair readout appends to a pRF parameter's value
PRF_UNITS = {"R2": "%", "angle": "°", "eccentricity": "°", "size": "°",
             "sigma": "°", "gain": "", "exponent": ""}
DISPLAY_PROFILES = {
    # masked at R2 > floor; per-parameter colormap from PRF_DISPLAY
    "prf": {"mask": "R2", "tails": False},
    # positive tail warm, negative tail (as |z|) winter; cal_min = the
    # displayed floor, the conventional threshold is in the label
    "glm-z": {"tails": True, "cal_min": 2.3, "threshold": 3.1,
              "pos": "warm", "neg": "winter"},
    "glm-t": {"tails": True, "cal_min": 2.0, "threshold": None,
              "pos": "warm", "neg": "winter"},
    "glm-effect": {"tails": True, "cal_min": 0.0, "threshold": None,
                   "pos": "warm", "neg": "winter"},
    # one fixed scale for every tSNR map, so the layers of a run (one per
    # confound regime in derivatives/data_quality) compare by eye; a per-layer
    # p99 would rescale each regime to look alike. 100 clears the upper tail
    # of a typical 2 mm tSNR map; the viewer's slider moves the floor
    "tsnr": {"tails": False, "colormap": "viridis", "cal_min": 0.0,
             "cal_max": 100.0, "quantity": "tSNR"},
    "unknown": {"tails": False, "colormap": "viridis", "cal_min": 0.0},
    # integer regions coloured and named from the sibling <stem>.tsv
    # (index/name/color); no threshold, no colorbar
    "dseg": {"tails": False, "labels": True, "opacity": 0.6},
}
_FAMILY_ORDER = {"prf": 0, "glm-z": 1, "glm-t": 2, "glm-effect": 3,
                 "tsnr": 4, "unknown": 5, "dseg": 6}


def display_for(map_path, entities, suffix, r2_floor):
    """One display entry for a map: family, profile, mask, label."""
    family = family_of(entities, suffix)
    prof = dict(DISPLAY_PROFILES[family])
    entry = {"map": Path(map_path), "family": family, "profile": prof,
             "mask": None, "label": _label(entities, suffix, family),
             "message": None}
    if family == "prf":
        param = entities["desc"]
        prof.update(PRF_DISPLAY[param])
        prof.setdefault("cal_min", r2_floor if param == "R2" else 0.0)
        prof["floor"] = r2_floor
        r2 = Path(map_path).with_name(
            Path(map_path).name.replace(f"_desc-{param}_", "_desc-R2_"))
        if param == "R2":
            # R2 thresholds itself, which is what cal_min already does in
            # display — so embed it unthresholded and let the viewer's
            # threshold slider walk the floor down to 0
            pass
        elif r2.exists():
            entry["mask"] = r2
        else:
            entry["message"] = (f"no R2 map beside {Path(map_path).name}; "
                                "drawn unmasked")
    elif family == "dseg":
        tsv = Path(map_path).with_name(split_name(Path(map_path).name)[0]
                                       + ".tsv")
        entry["lut"] = tsv if tsv.exists() else None
        if entry["lut"] is None:
            entry["message"] = (f"no lookup table ({tsv.name}) beside "
                                f"{Path(map_path).name}; regions numbered")
    elif family == "unknown":
        entry["message"] = (f"no display profile for {Path(map_path).name} "
                            "(desc/stat names no known family), using default")
    return entry


def _label(entities, suffix, family):
    if family == "prf":
        return entities["desc"]
    bits = [f"{k}-{v}" for k, v in entities.items()
            if k in ("contrast", "desc", "stat", "label")]
    return " ".join(bits) or (suffix or "map")


def _sorted_display(entries):
    return sorted(entries, key=lambda e: (_FAMILY_ORDER[e["family"]],
                                          _variant_rank(e.get("variant")),
                                          str(e["map"])))


def _natural(text):
    """Sort key that orders scale-200 before scale-1000."""
    return [int(t) if t.isdigit() else t
            for t in re.split(r"(\d+)", text or "")]


def _label_axes(display):
    """Selector axes for a set of label maps: the entities that vary
    across them. The last varying entity (filename order) becomes the
    variant radio group, the rest name the overlay; one varying entity is
    an overlay list alone. Sets entry label/variant in place, sorts
    naturally, and returns (overlay_title, variant_title)."""
    ents = [parse_entities(e["map"].name)[0] for e in display]
    keys = [k for k in ents[0] if len({x.get(k) for x in ents}) > 1] \
        if len(ents) > 1 else []
    for k in (k for x in ents for k in x):
        if k not in keys and len({x.get(k) for x in ents}) > 1:
            keys.append(k)
    lab_keys, var_key = (keys[:-1], keys[-1]) if len(keys) > 1 else (keys, None)
    for e, x in zip(display, ents):
        e["label"] = " ".join(f"{k}-{x.get(k)}" for k in lab_keys) or \
            e["label"]
        e["variant"] = f"{var_key}-{x.get(var_key)}" if var_key else None
    display.sort(key=lambda e: (_natural(e["variant"]), _natural(e["label"])))
    return (" ".join(lab_keys) or None, var_key)


def find_template_underlay(entities, start):
    """TemplateFlow T1w for a tpl-* map: tpl-<name>[_res-NN]_T1w.nii.gz
    in the map's directory or any ancestor up to the tpl-<name> directory.
    Resolution matches numerically (TemplateFlow spells res-02 where
    derived atlases often say res-2)."""
    tpl, res = entities["tpl"], entities.get("res")
    dirs = []
    for d in (Path(start), *Path(start).parents):
        dirs.append(d)
        if d.name == f"tpl-{tpl}":
            break
    else:
        dirs = dirs[:2]

    def same_res(v):
        if res is None or v is None:
            return res == v
        return (int(v) == int(res)) if (v.isdigit() and res.isdigit()) \
            else v == res

    for d in dirs:
        cands = []
        for p in sorted(d.glob(f"tpl-{tpl}*_T1w.nii.gz")):
            ents, sfx, _ = parse_entities(p.name)
            if sfx == "T1w" and set(ents) <= {"tpl", "res"} and \
                    same_res(ents.get("res")):
                cands.append(p)
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            raise Unplaceable(f"template underlay for tpl-{tpl} is ambiguous "
                              f"({', '.join(p.name for p in cands)}); pass "
                              "--underlay NII")
    want = (f"tpl-{tpl}_res-{int(res):02d}_T1w.nii.gz"
            if res and res.isdigit() else f"tpl-{tpl}_T1w.nii.gz")
    raise Unplaceable(f"no template T1w for tpl-{tpl} (expected {want} beside "
                      f"the maps or in the tpl-{tpl} directory — TemplateFlow "
                      "carries it); pass --underlay NII")


def label_lut(entry):
    """NiiVue label colormap for a dseg entry: {R,G,B,A,I,labels}, index 0
    transparent background. Colours come from the table's `color` column
    with lightness spread per region — atlas tables often give every
    parcel of a network the same colour, which would hide parcel
    boundaries; the hue (the network) is kept. Without a table, regions
    are the map's integer values, numbered, on golden-ratio hues."""
    import colorsys
    import csv
    rows = []
    if entry.get("lut") is not None:
        with open(entry["lut"], newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("index", "").strip().lstrip("-").isdigit():
                    rows.append((int(r["index"]), r.get("name") or r["index"],
                                 (r.get("color") or "").strip()))
    else:
        import nibabel as nib
        vals = np.unique(np.asarray(nib.load(str(entry["map"])).dataobj))
        rows = [(int(v), str(int(v)), "") for v in vals if int(v) > 0]
    rows = sorted(r for r in rows if r[0] > 0)
    lut = {"R": [0], "G": [0], "B": [0], "A": [0], "I": [0], "labels": [""]}
    for idx, name, color in rows:
        spread = ((idx * 0.6180339887) % 1.0) - 0.5
        if len(color) == 7 and color.startswith("#"):
            rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            h, l, s = colorsys.rgb_to_hls(*rgb)
            l = min(0.82, max(0.3, l + 0.36 * spread))
            s = max(s, 0.45)
        else:
            h, l, s = (idx * 0.6180339887) % 1.0, 0.55 + 0.2 * spread, 0.75
        r, g, b = (round(c * 255) for c in colorsys.hls_to_rgb(h, l, s))
        for k, v in zip("RGBAI", (r, g, b, 255, idx)):
            lut[k].append(v)
        lut["labels"].append(name)
    return lut


def find_underlay(entities, roots):
    """fMRIPrep underlay for a volume map by its space- entity."""
    sub = entities.get("sub")
    if not sub:
        raise Unplaceable("no sub- entity in the filename, so no underlay "
                          "can be chosen; pass --underlay NII")
    fp = roots.deriv / default_variant(roots.deriv)
    anat = fp / f"sub-{sub}" / "anat"
    space = entities.get("space")
    # fMRIPrep writes native-anatomical outputs (dseg, probseg, masks)
    # without a space- entity; with no task- they cannot be functional
    if space is None and not entities.get("task"):
        space = "T1w"
    if space in ("T1w", "MNI152NLin2009cAsym"):
        if space == "T1w":
            pat = f"sub-{sub}*_desc-preproc_T1w.nii.gz"
            keep = lambda p: "_space-" not in p.name  # noqa: E731
        else:
            res = entities.get("res")
            pat = (f"sub-{sub}*_space-{space}_"
                   + (f"res-{res}_" if res else "*") + "desc-preproc_T1w.nii.gz")
            keep = lambda p: True  # noqa: E731
        cands = [p for p in sorted(anat.glob(pat))
                 if keep(p) and "_ses-" not in p.name]
        where = f"{anat}/{pat}" + (" (no space-)" if space == "T1w" else "")
        if not cands:
            # fMRIPrep puts the anatomy under ses-##/anat/ when one session
            # holds the only T1w; more than one session stays ambiguous
            cands = [p for p in sorted(fp.glob(f"sub-{sub}/ses-*/anat/{pat}"))
                     if keep(p)]
            where += f" or {fp}/sub-{sub}/ses-*/anat/"
    elif space is None:
        ses, task, run = (entities.get(k) for k in ("ses", "task", "run"))
        if not (ses and task):
            raise Unplaceable("a space-less map needs ses- and task- to find "
                              "its coreg boldref; pass --underlay NII")
        func = fp / f"sub-{sub}" / f"ses-{ses}" / "func"
        base = f"sub-{sub}_ses-{ses}_task-{task}"
        pats = [f"{base}*_{s}" for s in SUFFIXES["boldref"]]
        cands = sorted(p for pat in pats for p in func.glob(pat))
        if run:
            exact = [p for p in cands if f"_run-{run}_" in p.name]
            cands = exact or [p for p in cands if "_run-" not in p.name]
        else:
            cands = [p for p in cands if "_run-" not in p.name] or cands
        where = f"{func}/ ({' or '.join(pats)})"
    else:
        raise Unplaceable(f"no underlay rule for space-{space}; pass "
                          "--underlay NII")
    if len(cands) == 1:
        return cands[0]
    narrowed = _catalog_underlay(entities, roots)
    if len(narrowed) == 1:
        return narrowed[0]
    if not cands and not narrowed:
        raise Unplaceable(f"no underlay for sub-{sub} space-{space or 'func'} "
                          f"at {where}; pass --underlay NII")
    names = ", ".join(p.name for p in (narrowed or cands))
    raise Unplaceable(f"underlay for sub-{sub} space-{space or 'func'} is "
                      f"ambiguous ({names}); pass --underlay NII")


def _catalog_underlay(entities, roots):
    """Read-only catalog lookup, used only when the glob is empty or
    ambiguous (the catalog knows about deleted variants). Any failure is an
    empty result — never a fallback to another subject's anatomy."""
    db = roots.catalog_db
    if not db or not Path(db).exists():
        return []
    try:
        from mmmget._lib import catalog
        space = entities.get("space")
        if space is None:
            sql = ("SELECT dataset_relpath, path FROM files WHERE sub = ? AND ses = ? "
                   "AND task = ? AND suffix = 'boldref' AND ext = '.nii.gz' "
                   # fMRIPrep 23.2-25.2, then 26.0 (neuroimaging.fmriprep_names)
                   "AND ((\"desc\" = 'coreg' AND space IS NULL) "
                   "OR (\"desc\" IS NULL AND space = 'run'))")
            params = [entities["sub"], entities["ses"], entities["task"]]
        else:
            sql = ("SELECT dataset_relpath, path FROM files WHERE sub = ? AND ses IS NULL "
                   "AND \"desc\" = 'preproc' AND suffix = 'T1w' AND ext = "
                   "'.nii.gz' AND space IS NOT DISTINCT FROM ?")
            params = [entities["sub"], None if space == "T1w" else space]
            if entities.get("res"):
                sql += " AND res = ?"
                params.append(entities["res"])
        _, rows = catalog.run_select(db, sql, params)
    except Exception:
        return []
    fp = (roots.deriv / default_variant(roots.deriv)).resolve()
    out = []
    for r in rows:
        # root-relative, not the absolute `root` column: that names the tree
        # the catalog was swept from, which a copy of the dataset is not
        rel = r.get("dataset_relpath")
        base = roots.bids if rel in (None, "", ".") else roots.bids / rel
        p = base / r["path"]
        if p.exists() and str(p.resolve()).startswith(str(fp)):
            out.append(p)
    return sorted(set(out))


def find_mesh(entities, roots, surf):
    sub, hemi = entities.get("sub"), entities.get("hemi")
    if not sub:
        raise Unplaceable("no sub- entity, so no FreeSurfer mesh can be "
                          "chosen; pass --mesh SURF")
    d = (roots.deriv / default_variant(roots.deriv) / "sourcedata" / "freesurfer"
         / f"sub-{sub}" / "surf")
    mesh, curv = d / f"{HEMIS[hemi]}.{surf}", d / f"{HEMIS[hemi]}.curv"
    if not mesh.exists():
        raise Unplaceable(f"no FreeSurfer mesh at {mesh}; pass --mesh SURF")
    return mesh, (curv if curv.exists() else None)


def viz_dir_for(path):
    """<sub-##>/viz when the path sits under a subject directory, else
    <parent>/viz (a directory input uses itself as the parent). viz, not qc:
    a bundle is a view of the data, not a review of its quality."""
    path = Path(path)
    start = path if path.is_dir() else path.parent
    for anc in (start, *start.parents):
        if anc.name.startswith("sub-"):
            return anc / "viz"
    return start / "viz"


def _viz_of(target):
    """The viz dir a target's view belongs in, beside its data."""
    if target.kind == "movies":
        return target.maps[0].parent.parent / "movies" / "viz" / "timeline"
    if target.kind == "features":
        return viz_dir_for(target.maps[0])
    return viz_dir_for(target.source)


def _under(path, root):
    """Is *path* inside *root*? By name first, then with symlinks resolved."""
    path, root = Path(os.path.abspath(path)), Path(os.path.abspath(root))
    return (root in (path, *path.parents)
            or root.resolve() in (path.resolve(), *path.resolve().parents))


#: the dataset's inputs, at its root: no tool adds files to these
INPUT_DIRS = ("sub-*", "stimuli", "phenotype")


def is_input(path, roots):
    return any(_under(path, top) for d in INPUT_DIRS
               for top in Path(roots.bids).glob(d))


def may_write(viz, roots):
    """May a view be built in this viz dir? Not in a shared copy (its files
    are hard links into the lab's tree, or a download that should stay as it
    was), not among raw data or stimuli, and not where this user cannot."""
    if share_root(viz) is not None:
        return False
    if is_input(viz, roots):
        return False
    d = viz
    while not d.exists() and d != d.parent:
        d = d.parent
    return os.access(d, os.W_OK)


def cache_dir():
    """Views that may not be written beside their data. Private: they hold
    the participant's images."""
    base = os.environ.get("MMMVIEW_CACHE_DIR")
    if base:
        return Path(os.path.abspath(base))
    return (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "mmmview")


def make_cache():
    """Create the cache, readable by its owner only. A folder that is there
    already keeps the permissions its owner gave it."""
    d = cache_dir()
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        d.mkdir(mode=0o700, exist_ok=True)


def cache_for(viz):
    """The cache's stand-in for a viz dir, one per absolute path."""
    viz = Path(os.path.abspath(viz))
    tag = hashlib.sha256(str(viz).encode()).hexdigest()[:10]
    owner = viz.parent.name or "root"
    return cache_dir() / f"{owner}-{tag}"


def bundle_name(entities, suffix):
    # desc- belongs to the viewer marker, so a desc every map shares (one
    # map, or a `mmmview glm` selection) is kept as srcdesc-: dropping it
    # gave desc-variant twins (a GLM's OLS and AR(1) z-map) one name
    bits = [f"{k}-{v}" for k, v in entities.items() if k != "desc"]
    if entities.get("desc"):
        bits.append(f"srcdesc-{entities['desc']}")
    bits.append("desc-viewer")
    name = "_".join(bits)
    return name + (f"_{suffix}" if suffix else "") + ".html"


_SHA_CACHE = {}


def _sha(path):
    """Content hash, memoized on (path, mtime, size). A reap sweep resolves
    every map in a directory and they share one underlay — without this the
    underlay is re-hashed once per map."""
    try:
        st = os.stat(path)
        ck = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        ck = None
    if ck is not None and ck in _SHA_CACHE:
        return _SHA_CACHE[ck]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if ck is not None:
        _SHA_CACHE[ck] = digest
    return digest


def _key(inputs, display, opts):
    if not opts.hash_inputs:
        return ""
    h = hashlib.sha256()
    h.update(f"v{PROFILE_VERSION}".encode())
    for p in sorted(str(p) for p in inputs if p):
        h.update(p.encode())
        h.update(_sha(p).encode())
    prof = [(str(e["map"]), e["family"], e.get("variant"),
             json.dumps(e["profile"], sort_keys=True))
            for e in display]
    h.update(json.dumps(prof).encode())
    h.update(f"{opts.r2_floor}|{opts.surf}".encode())
    return h.hexdigest()


def resolve(target, roots, opts=None):
    """Turn a Target into a Plan: where the underlay/mesh/command comes from,
    which profile each map gets, and where the output lands."""
    opts = opts or Opts()
    if opts.out_dir:
        return _resolve(target, roots, opts)
    viz = _viz_of(target)
    if may_write(viz, roots):
        return _resolve(target, roots, opts)
    cache = cache_for(viz)
    plan = _resolve(target, roots, dataclasses.replace(opts, out_dir=str(cache)))
    shipped = viz / plan.out.relative_to(cache)
    plan.shipped = shipped if shipped.is_file() else None
    return plan


#: images that are a picture in themselves, not a measurement to lay over one
PICTURES = ("T1w", "T2w", "FLAIR", "sbref", "boldref", "epi", "magnitude",
            "magnitude1", "magnitude2")


def _is_picture(target, opts):
    return (target.kind == "volume" and len(target.maps) == 1
            and target.suffix in PICTURES and not opts.underlay)


def _resolve(target, roots, opts):
    if target.kind == "features":
        return _resolve_features(target, roots, opts)
    if target.kind == "movies":
        return _resolve_movies(target, roots, opts)
    if target.kind == "results":
        return _resolve_results(target, opts)

    out_dir = Path(opts.out_dir) if opts.out_dir else viz_dir_for(target.source)
    out = out_dir / bundle_name(
        target.entities, "prfvariants" if target.variants else target.suffix)
    display = []
    for m in target.maps:
        ents, sfx, _ = parse_entities(m.name)
        entry = display_for(m, ents, sfx, opts.r2_floor)
        entry["variant"] = sfx if target.variants else None
        display.append(entry)
    display = _sorted_display(display)
    axes = (None, None)
    if display and all(e["family"] == "dseg" for e in display):
        axes = _label_axes(display)
    for e in display:
        e["axes"] = axes
    messages = [e["message"] for e in display if e["message"]]
    inputs = {"maps": list(target.maps)}
    sub = target.entities.get("sub", "?")
    if _is_picture(target, opts):
        image = target.maps[0]
        title = " ".join(x for x in (f"sub-{sub}", _title_bits(target),
                                     target.entities.get("space")) if x)
        key = _key([image], [], opts)
        return Plan("volume", out, title, {"maps": [], "underlay": image},
                    key=key, notes=_provenance([image], [], key, opts))
    tpl = None if "sub" in target.entities else target.entities.get("tpl")
    if target.kind == "volume":
        if opts.underlay:
            underlay = Path(opts.underlay)
            if not underlay.exists():
                raise Unplaceable(f"--underlay {underlay} does not exist")
        elif tpl:
            underlay = find_template_underlay(target.entities,
                                              target.maps[0].parent)
        else:
            underlay = find_underlay(target.entities, roots)
        inputs["underlay"] = underlay
        if tpl:
            res = target.entities.get("res")
            title = (f"tpl-{tpl} {_title_bits(target)}"
                     + (f" (res-{res})" if res else ""))
        else:
            space = target.entities.get("space") or "func"
            title = f"sub-{sub} {_title_bits(target)} ({space})"
        srcs = [underlay] + list(target.maps)
    else:
        if opts.mesh:
            mesh = Path(opts.mesh)
            if not mesh.exists():
                raise Unplaceable(f"--mesh {mesh} does not exist")
            curv = mesh.with_name(mesh.name.split(".")[0] + ".curv")
            curv = curv if curv.exists() else None
        else:
            mesh, curv = find_mesh(target.entities, roots, opts.surf)
        inputs["mesh"], inputs["curv"] = mesh, curv
        title = (f"sub-{sub} {_title_bits(target)} hemi-"
                 f"{target.entities.get('hemi')} ({mesh.name})")
        srcs = [mesh, curv] + list(target.maps)
    masks = sorted({e["mask"] for e in display if e["mask"]}
                   | {e["lut"] for e in display if e.get("lut")})
    key = _key(srcs + masks, display, opts)
    notes = _provenance(srcs + masks, display, key, opts)
    return Plan(target.kind, out, title, inputs, display, None, messages,
                key, notes)


def _title_bits(target):
    e = target.entities
    bits = [f"{k}-{v}" for k, v in e.items()
            if k in ("ses", "task", "run", "atlas", "contrast", "stat",
                     "desc")]
    if target.variants:
        bits.append("+".join(target.variants))
    elif target.suffix:
        bits.append(target.suffix)
    return " ".join(bits)


def _provenance(sources, display, key, opts):
    fams = sorted({e["family"] for e in display})
    lines = [f"built {datetime.date.today().isoformat()} by "
             "mmmdata mmmview (workbench brain-viewer)",
             f"families: {', '.join(fams)}; r2 floor {opts.r2_floor}% "
             "(pRF maps masked to R2 > floor); z/t/effect negative tails "
             "are a separate layer",
             f"mmmview-key: {key}"]
    variants = [v for v in dict.fromkeys(e.get("variant") for e in display) if v]
    if variants:
        lines.insert(2, f"variants: {', '.join(variants)} — each masked to "
                        "its own R2; selector in the viewer")
    lines += [f"  {Path(s).name}" for s in sources if s]
    return "\n".join(lines)


#: each renderer command -> the package that provides it. None is on PyPI;
#: all are public on GitHub under the same name.
RENDERER_PACKAGES = {"viz2psy-viz": "viz2psy", "aud2psy": "aud2psy",
                     "word2psy": "word2psy", "psytwill": "psytwill"}
#: the packages that bring torch and their models' packages with them
HEAVY_RENDERERS = ("viz2psy", "aud2psy", "word2psy")


def _renderer(env, name):
    """(command, note) for renderer *name*: from paths.stimfeat_env when that
    has it, else from PATH. The packaged config names the lab's env, which
    other machines lack; a tool installed in the user's own environment must
    still be found. When neither has it, the bare name is returned and
    missing_tool() says so."""
    if env and (Path(env) / "bin" / name).exists():
        return str(Path(env) / "bin" / name), None
    found = shutil.which(name)
    # An env that is not on this machine (the lab's, off the cluster) is not
    # worth a note; one that exists but lacks the tool is.
    note = (f"paths.stimfeat_env ({env}) has no {name}; running {name} from PATH"
            if env and Path(env).is_dir() else None)
    return found or name, note


def missing_tool(plan):
    """The renderer this plan runs that this machine lacks, or None."""
    if plan.renderer not in ("features", "movies"):
        return None
    return None if shutil.which(plan.command[0]) else Path(plan.command[0]).name


def install_line(tool):
    pkg = RENDERER_PACKAGES.get(tool, tool)
    return f'pip install "{pkg} @ git+https://github.com/hulacon/{pkg}"'


def _and(names):
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def missing_message(tools, count=None):
    """What is missing and how to get it, for a set of renderer names."""
    tools = sorted(set(tools))
    pkgs = [RENDERER_PACKAGES.get(t, t) for t in tools]
    named = _and([t if RENDERER_PACKAGES.get(t, t) == t
                  else f"{t} (from {RENDERER_PACKAGES[t]})" for t in tools])
    if count is None:
        head = f"{named} {'is' if len(tools) == 1 else 'are'} not installed here."
    else:
        head = (f"{count} dashboard{'s' if count != 1 else ''} here need "
                f"{named}, which {'is' if len(tools) == 1 else 'are'} not "
                "installed here; the tables still open as tables.")
    heavy = [p for p in pkgs if p in HEAVY_RENDERERS]
    return " ".join(
        [head, f"{'It is' if len(pkgs) == 1 else 'They are'} not on PyPI; "
               "to build the dashboards, install from GitHub: "
               + "; ".join(install_line(t) for t in tools) + "."]
        + ([f"{_and(heavy)} bring{'s' if len(heavy) == 1 else ''} torch."]
           if heavy else [])
        + ["Or set paths.stimfeat_env to an environment that has "
           f"{'it' if len(tools) == 1 else 'them'}."])


def _resolve_features(target, roots, opts):
    csv = target.maps[0]
    whole_set = len(target.maps) > 1            # image_set_target
    meta = json.loads(target.sidecar.read_text())
    out_dir = Path(opts.out_dir) if opts.out_dir else viz_dir_for(csv)
    out = out_dir / ((ALL_MODELS if whole_set else split_name(csv.name)[0])
                     + "_desc-viewer.html")
    env = roots.stimfeat_env
    messages = []
    inputs_meta = meta.get("input") or {}
    paths = inputs_meta.get("paths") or []
    first = Path(paths[0]) if paths else None
    subdir = csv.parent.name

    def exe(name):
        command, note = _renderer(env, name)
        if note:
            messages.append(note)
        return command

    if target.extractor == "viz2psy":
        cmd = [exe("viz2psy-viz"), "dashboard", *map(str, target.maps),
               "-o", str(out)]
        root = first.parent if first and first.parent.is_dir() else None
        if root is None and subdir in STORE_IMAGE_DIRS:
            cand = roots.bids / "stimuli" / Path(*STORE_IMAGE_DIRS[subdir])
            root = cand if cand.is_dir() else None
        if root is not None:
            cmd += ["--image-root", str(root)]
        else:
            cmd.append("--no-images")
            messages.append("image root not resolvable from the sidecar or "
                            "the stimulus registry; dashboard builds without "
                            "thumbnails")
    elif target.extractor == "aud2psy":
        cmd = [exe("aud2psy"), "viz", "browse", str(csv), "-o", str(out)]
        if first is not None and first.exists():
            cmd += ["--audio", str(first)]
        else:
            messages.append("audio input from the sidecar is missing; "
                            "dashboard builds without playback (pass "
                            "--audio to aud2psy viz browse yourself)")
    else:
        cmd = [exe("word2psy"), "viz", "browse", str(csv), "-o", str(out)]
    title = f"{target.extractor} {ALL_MODELS if whole_set else csv.name}"
    inputs = ({p.name: p for p in target.maps} if whole_set
              else {"csv": csv, "sidecar": target.sidecar})
    return Plan("features", out, title, inputs, [], cmd, messages)


def _resolve_movies(target, roots, opts):
    """psytwill's movies timeline viewer over a directory of movie-schema
    tables. The per-film media tree (frames/, audio, transcripts) is the
    sibling movies/ directory in both layouts that exist — the real set
    (stimuli_features/{psytwill,movies}) and a composed TB run
    (<run>/{features,movies}, workbench tb-timelines)."""
    features_dir = target.maps[0].parent
    if opts.films_dir:
        films = Path(opts.films_dir)
        if not films.is_dir():
            raise Unplaceable(f"--films-dir {films} does not exist")
    else:
        films = features_dir.parent / "movies"
        if not films.is_dir():
            raise Unplaceable(
                f"no per-film media tree beside the tables (expected "
                f"{films}); pass --films-dir DIR")
    # default where psytwill puts it: relative media links stay valid there
    out_dir = Path(opts.out_dir) if opts.out_dir else films / "viz" / "timeline"
    exe, note = _renderer(roots.stimfeat_env, "psytwill")
    messages = [note] if note else []
    cmd = [exe, "viz", "movies", "--features-dir", str(features_dir),
           "--films-dir", str(films), "-o", str(out_dir)]
    registry = roots.bids / "stimuli" / "stimulus_registry"
    if registry.is_dir():
        cmd += ["--registry", str(registry)]
    else:
        messages.append("no stimulus registry at "
                        f"{registry}; film titles fall back to slugs")
    title = f"psytwill movies timeline ({features_dir})"
    inputs = {t.name: t for t in target.maps}
    return Plan("movies", out_dir / "index.html", title, inputs, [], cmd,
                messages)


RESULTS_MARK = "_desc-viewer_results"


def results_name(source):
    """<dir>_desc-viewer_results.html for a directory, <stem>_... for a
    table or spec."""
    source = Path(source)
    stem = source.name if source.is_dir() else split_name(source.name)[0]
    return f"{stem}{RESULTS_MARK}.html"


def _resolve_results(target, opts):
    src = target.source
    out_dir = Path(opts.out_dir) if opts.out_dir else viz_dir_for(src)
    tables = []
    for s in target.maps:
        t = resultspage.load_spec(s)["table"]
        if t not in tables:
            tables.append(t)
    inputs = {p.name: p for p in list(target.maps) + tables}
    h = hashlib.sha256()
    h.update(f"results-v{resultspage.PAGE_VERSION}|".encode())
    h.update(json.dumps(resultspage.VEGA_VERSIONS, sort_keys=True).encode())
    # the Refresh widget is part of the page: editing it makes pages stale
    h.update(hashlib.sha256(REFRESH_WIDGET.encode()).hexdigest().encode())
    for p in sorted(str(p) for p in inputs.values()):
        h.update(p.encode())
        if opts.hash_inputs:
            h.update(_sha(p).encode())
    key = h.hexdigest() if opts.hash_inputs else ""
    notes = "\n".join(
        [f"built {datetime.date.today().isoformat()} by "
         "mmmdata mmmview (workbench mmmview-browse, increment 6)",
         f"mmmview-key: {key}"]
        + [f"  {n}" for n in inputs])
    title = f"{Path(src).name} — results"
    # command is the regenerate recipe shown on the page; render never runs it
    return Plan("results", out_dir / results_name(src), title, inputs, [],
                ["mmmview", str(src)], [], key, notes)


# ---------------------------------------------------------------------------
# stage 3 — render and open
# ---------------------------------------------------------------------------

def is_current(plan):
    """True when the output exists and was built from these inputs."""
    if not plan.out.exists():
        return False
    if plan.renderer in ("features", "movies"):
        newest = max(Path(p).stat().st_mtime for p in plan.inputs.values())
        return plan.out.stat().st_mtime >= newest
    with open(plan.out, "r", errors="replace") as f:
        return f"mmmview-key: {plan.key}" in f.read()


def _p99(values):
    good = values[np.isfinite(values) & (values != viewer.MASK_SENTINEL)]
    if good.size == 0:
        return None
    return round(float(np.percentile(good, 99)), 2)


def _volume_specs(entry, floor):
    import nibabel as nib
    prof, path = entry["profile"], entry["map"]
    if entry["family"] == "prf":
        if entry["mask"] is not None:
            img = viewer.masked_volume(path, entry["mask"], floor)
            data = np.asarray(img.dataobj)
        else:
            raw = nib.load(str(path))
            arr = np.asarray(raw.dataobj, dtype=np.float32)
            data = np.where(np.isfinite(arr), arr,
                            np.float32(viewer.MASK_SENTINEL))
            img = _nifti_like(raw, data)
        spec = {"image": img, "name": path.name, "label": entry["label"],
                "colormap": prof["colormap"], "cal_min": prof["cal_min"],
                "cal_max": prof["cal_max"], "angle_legend":
                prof.get("angle_legend", False),
                "readout": {"kind": "value", "quantity": entry["label"],
                            "unit": PRF_UNITS.get(entry["label"], ""),
                            "masked": ("below R² floor"
                                       if entry["mask"] is not None
                                       else "no fit")}}
        if spec["cal_max"] is None:
            # unthresholded R2: ceiling from the samples above the floor,
            # as the masked maps get by construction
            ref = (np.where(data > prof["floor"], data,
                            np.float32(viewer.MASK_SENTINEL))
                   if entry["label"] == "R2" and entry["mask"] is None
                   else data)
            spec["cal_max"] = _p99(ref) or _p99(data)
        return [spec]
    if prof.get("labels"):
        # embedded as-is: label values must stay integers for the lookup
        return [{"path": path, "name": path.name, "label": entry["label"],
                 "colormap": "gray", "cal_min": 0.0, "cal_max": None,
                 "opacity": prof["opacity"], "lut": label_lut(entry),
                 "readout": {"kind": "label"}}]
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    if not prof.get("tails"):
        keep = np.isfinite(data)
        out = np.where(keep, data, np.float32(viewer.MASK_SENTINEL))
        new = nib.Nifti1Image(out, img.affine, img.header)
        new.header.set_data_dtype(np.float32)
        return [{"image": new, "name": path.name, "label": entry["label"],
                 "colormap": prof.get("colormap", "viridis"),
                 "cal_min": prof.get("cal_min", 0.0),
                 "cal_max": prof.get("cal_max") or _p99(out),
                 "angle_legend": prof.get("angle_legend", False),
                 "readout": {"kind": "value",
                             "quantity": prof.get("quantity"), "unit": "",
                             "masked": "no data"}}]
    return _tail_specs(entry, data, lambda arr: _nifti_like(img, arr))


def _nifti_like(img, arr):
    import nibabel as nib
    new = nib.Nifti1Image(arr, img.affine, img.header)
    new.header.set_data_dtype(np.float32)
    return new


def _tail_specs(entry, data, wrap):
    """Positive and negative tails as two layers (|value| each)."""
    prof, path = entry["profile"], entry["map"]
    finite = np.isfinite(data)
    # ceiling = p99 of the samples that survive the floor (as the pRF
    # convention); p99 over the whole volume sits just above the floor
    # because background dominates, which saturates the map
    mag = np.abs(data)
    above = finite & (mag >= prof["cal_min"])
    absmax = (_p99(np.where(above, mag, viewer.MASK_SENTINEL))
              or _p99(np.where(finite, mag, viewer.MASK_SENTINEL)) or 1.0)
    pos = np.where(finite & (data >= 0), data, np.float32(viewer.MASK_SENTINEL))
    neg = np.where(finite & (data < 0), -data, np.float32(viewer.MASK_SENTINEL))
    thr = (f" (threshold {prof['threshold']})" if prof.get("threshold")
           else "")
    # both layers name the same source map, so the readout can report its
    # signed value whichever tail the crosshair sits on
    quantity = entry["family"].split("-", 1)[-1]

    def readout(sign):
        return {"kind": "tail", "quantity": quantity, "sign": sign,
                "group": path.name}
    specs = [{"image" if wrap else "values": wrap(pos) if wrap else pos,
              "name": path.name, "label": f"{entry['label']} +{thr}",
              "colormap": prof["pos"], "cal_min": prof["cal_min"],
              "cal_max": absmax, "readout": readout(1)}]
    if np.any(neg != viewer.MASK_SENTINEL):
        specs.append({"image" if wrap else "values": wrap(neg) if wrap else neg,
                      "name": "neg_" + path.name,
                      "label": f"{entry['label']} − (as |value|){thr}",
                      "colormap": prof["neg"], "cal_min": prof["cal_min"],
                      "cal_max": absmax, "readout": readout(-1)})
    return specs


def _surface_specs(entry, floor):
    import nibabel as nib
    prof, path = entry["profile"], entry["map"]
    if entry["family"] == "prf":
        vals = viewer.masked_shape_values(
            path, entry["mask"], floor if entry["mask"] is not None else None)
        spec = {"values": vals, "name": path.name, "label": entry["label"],
                "colormap": prof["colormap"], "cal_min": prof["cal_min"],
                "cal_max": prof["cal_max"],
                "angle_legend": prof.get("angle_legend", False)}
        if spec["cal_max"] is None:
            ref = (np.where(vals > prof["floor"], vals,
                            np.float32(viewer.MASK_SENTINEL))
                   if entry["label"] == "R2" and entry["mask"] is None
                   else vals)
            spec["cal_max"] = _p99(ref) or _p99(vals)
        return [spec]
    if not prof.get("tails"):
        vals = viewer.masked_shape_values(path)
        return [{"values": vals, "name": path.name, "label": entry["label"],
                 "colormap": prof.get("colormap", "viridis"),
                 "cal_min": prof.get("cal_min", 0.0),
                 "cal_max": prof.get("cal_max") or _p99(vals)}]
    data = nib.load(str(path)).darrays[0].data.astype(np.float32)
    return _tail_specs(entry, data, None)


def detach(path):
    """Give *path* its own copy of its bytes when it is hard-linked elsewhere.

    The collaborator share (release.share) is hard links into this tree, and
    every renderer rewrites its page in place, so without this a rebuild here
    changes the shared copy too. After it, the share keeps the old page until
    its next sync. The copy keeps its modification time: is_current reads it,
    and a failed build must not leave the old page looking fresh."""
    path = Path(path)
    if not path.is_file() or path.stat().st_nlink < 2:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(path, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _outputs(plan):
    """Every file the plan's renderer writes (psytwill's viewer writes one
    data file per film beside its page)."""
    if plan.renderer != "movies":
        return [plan.out]
    d = plan.out.parent
    return [plan.out, d / "viewer.meta.json", *sorted(d.glob("data/*.js"))]


PROGRESS_EVERY = 1.0               # seconds between updates of the live line


def run_renderer(command, progress=False):
    """Run an external renderer and return (exit code, its stderr). With
    *progress*, one line on the terminal shows the time so far and the last
    thing the renderer printed, and is cleared at the end."""
    # unbuffered: a Python renderer writing to a pipe otherwise holds its
    # output back until it has several kB of it
    proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            errors="replace",
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    last, err = ["starting"], []

    def read(stream, keep):
        for line in stream:         # text mode also splits on \r (tqdm)
            if keep is not None:
                keep.append(line)
            if line.strip():
                last[0] = line.strip()

    readers = [threading.Thread(target=read, args=a, daemon=True)
               for a in ((proc.stdout, None), (proc.stderr, err))]
    for t in readers:
        t.start()
    start = time.monotonic()
    try:
        while True:
            try:
                proc.wait(PROGRESS_EVERY if progress else None)
                break
            except subprocess.TimeoutExpired:
                s = int(time.monotonic() - start)
                text = "".join(c if c.isprintable() else " " for c in
                               f"  {s // 60}:{s % 60:02d}  {last[0]}")
                width = shutil.get_terminal_size().columns - 1
                sys.stderr.write(f"\r\x1b[K{text[:width]}")
                sys.stderr.flush()
    except BaseException:           # Ctrl-C: do not leave it running
        proc.kill()
        proc.wait()
        raise
    finally:
        if progress:
            sys.stderr.write("\r\x1b[K")
            sys.stderr.flush()
    for t in readers:
        t.join()
    proc.stdout.close()
    proc.stderr.close()
    return proc.returncode, "".join(err)


def render(plan, force=False, progress=False):
    """Build the plan's output. Returns (out_path, built) where built is
    False when an up-to-date output was reused. *progress* shows a live line
    while an external renderer runs; the server never asks for it."""
    if plan.shipped is not None and not force:
        return plan.shipped, False
    if not force and is_current(plan):
        return plan.out, False
    if _under(plan.out, cache_dir()):
        make_cache()
    plan.out.parent.mkdir(parents=True, exist_ok=True)
    for out in _outputs(plan):
        detach(out)
    if plan.renderer in ("features", "movies"):
        tool = missing_tool(plan)
        if tool:
            raise RenderError(missing_message([tool]))
        try:
            code, err = run_renderer(plan.command, progress)
        except OSError as exc:
            raise RenderError(f"cannot run {plan.command[0]}: {exc}")
        if code != 0:
            raise RenderError(f"{' '.join(shlex.quote(c) for c in plan.command)}"
                              f"\n{err.strip()}")
        if not plan.out.exists():
            raise RenderError(f"{plan.command[0]} exited 0 but wrote no "
                              f"{plan.out}")
        return plan.out, True
    if plan.renderer == "results":
        specs = [p for n, p in plan.inputs.items()
                 if n.endswith(RESULT_SPEC_EXT)]
        try:
            resultspage.build_results_page(
                specs, plan.out, title=plan.title, notes=plan.notes,
                command=" ".join(shlex.quote(c) for c in plan.command),
                header_extra=REFRESH_WIDGET)
        except Exception as exc:
            raise RenderError(f"{type(exc).__name__}: {exc}")
        return plan.out, True
    floor = _floor_from(plan)
    try:
        if plan.renderer == "volume":
            overlays = []
            for e in plan.display:
                specs = _volume_specs(e, floor)
                for s in specs:
                    s["variant"] = e.get("variant")
                overlays += specs
            for i, o in enumerate(overlays):
                o["visible"] = i == 0
            axes = plan.display[0].get("axes", (None, None)) \
                if plan.display else (None, None)
            viewer.build_volume_viewer(
                {"path": plan.inputs["underlay"], "label": "underlay"},
                overlays, plan.out, title=plan.title, notes=plan.notes,
                overlay_title=axes[0], variant_title=axes[1],
                coord_label=coord_label(parse_entities(
                    (plan.display[0]["map"] if plan.display
                     else plan.inputs["underlay"]).name)[0]))
        else:
            layers = []
            if plan.inputs.get("curv"):
                layers.append({"path": plan.inputs["curv"], "label": "curvature",
                               "shade": True, "colormap": "gray",
                               "cal_min": 0.3, "cal_max": 0.8, "opacity": 0.7})
            for e in plan.display:
                specs = _surface_specs(e, floor)
                for s in specs:
                    s["variant"] = e.get("variant")
                layers += specs
            viewer.build_surface_viewer(plan.inputs["mesh"], layers, plan.out,
                                        title=plan.title, notes=plan.notes)
    except Exception as exc:   # renderer failure, not a placement failure
        raise RenderError(f"{type(exc).__name__}: {exc}")
    return plan.out, True


def coord_label(entities):
    """What a bundle's mm coordinates mean, from its maps' entities: a
    template or standard space reads out in that space's mm; native maps
    are scanner mm, named so nobody mistakes them for MNI (converting
    would need fMRIPrep's nonlinear transform)."""
    if "tpl" in entities and "sub" not in entities:
        return f"{entities['tpl']} mm"
    space = entities.get("space")
    if space is None:
        return ("scanner mm (native func)" if entities.get("task")
                else "scanner mm (native T1w)")
    if space == "T1w":
        return "scanner mm (native T1w)"
    return f"{space} mm"


def _floor_from(plan):
    for e in plan.display:
        if "floor" in e["profile"]:
            return e["profile"]["floor"]
    return R2_FLOOR_DEFAULT


# ---------------------------------------------------------------------------
# viz-dir index — one pulldown over every bundle in the directory
# ---------------------------------------------------------------------------

# "Refresh from current data" — served pages only (workbench mmmview-browse,
# increment 7). Shared by the index header and results pages. It asks the
# server that is serving it (`mmmview serve`) whether the page is current,
# and POSTs a rebuild on request; over file:// it only says so.
FRESH_HEADER = "X-mmmview"
REFRESH_WIDGET = """<span class="mmm-fresh" id="mmm-fresh">
<span id="mmm-fresh-state" class="mmm-unknown">checking freshness…</span>
<button id="mmm-refresh" type="button" hidden>Refresh from current data</button>
<label id="mmm-force-label" hidden><input type="checkbox" id="mmm-force"> rebuild even if current</label>
</span>
<style>
  .mmm-fresh { display:inline-flex; align-items:center; gap:8px;
               flex-wrap:wrap; font-size:12px; }
  .mmm-fresh button { font:inherit; padding:3px 9px; border-radius:6px;
                      border:1px solid #44445a; background:#23232e;
                      color:#e8e8ee; cursor:pointer; }
  .mmm-fresh button:disabled { opacity:.6; cursor:progress; }
  .mmm-fresh label { color:#9a9aae; }
  .mmm-current { color:#81c995; } .mmm-stale { color:#fdd663; }
  .mmm-unknown { color:#9a9aae; } .mmm-error { color:#f28b82; }
  .mmm-spin { display:inline-block; width:10px; height:10px;
              border:2px solid #9a9aae; border-top-color:transparent;
              border-radius:50%; animation:mmmspin .8s linear infinite;
              vertical-align:-1px; margin-right:5px; }
  @keyframes mmmspin { to { transform:rotate(360deg); } }
</style>
<script>
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = $("mmm-fresh-state"), btn = $("mmm-refresh"),
        force = $("mmm-force"), forceLabel = $("mmm-force-label");
  const say = (text, cls) => { state.textContent = text;
                               state.className = "mmm-" + cls; };
  // inside an index that already carries this widget, defer to it
  try {
    if (window.parent !== window &&
        window.parent.document.getElementById("mmm-fresh")) {
      $("mmm-fresh").hidden = true;
      return;
    }
  } catch (e) { /* cross-origin parent: keep our own */ }
  if (!/^https?:$/.test(location.protocol)) {
    say("opened as a file — freshness is checked only under mmmview serve",
        "unknown");
    return;
  }
  const q = "?page=" + encodeURIComponent(location.pathname);
  const hdr = {"__HEADER__": "1"};
  const label = (items) => {
    const pick = $("pick");
    if (!pick) return;
    for (const o of pick.options) {
      if (!o.dataset.label) o.dataset.label = o.textContent;
      const it = items.find((i) => i.name === o.value);
      o.textContent = o.dataset.label +
        (it && it.state !== "current" ? " — " + it.state : "");
    }
  };
  fetch("/__status" + q, {headers: hdr})
    .then((r) => r.ok ? r.json() : Promise.reject(r.status))
    .then((s) => {
      say(s.text, s.overall);
      label(s.items || []);
      if (s.refreshable) { btn.hidden = false; forceLabel.hidden = false; }
    })
    .catch(() => say("freshness unknown (not served by mmmview serve)",
                     "unknown"));
  btn.addEventListener("click", () => {
    btn.disabled = true;
    state.className = "mmm-unknown";
    state.innerHTML = '<span class="mmm-spin"></span>rebuilding from current data…';
    fetch("/__refresh" + q + (force.checked ? "&force=1" : ""),
          {method: "POST", headers: hdr})
      .then((r) => r.json())
      .then((res) => {
        if (res.errors && res.errors.length) {
          say("refresh failed: " + res.errors.map((e) => e.name + ": " +
              e.error).join("; "), "error");
          btn.disabled = false;
          return;
        }
        const pick = $("pick");
        if (pick) location.hash = encodeURIComponent(pick.value);
        location.reload();
      })
      .catch((err) => { say("refresh failed: " + err, "error");
                        btn.disabled = false; });
  });
})();
</script>""".replace("__HEADER__", FRESH_HEADER)


_INDEX_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — mmmview</title>
<style>
  :root { --bg:#101014; --panel:#1a1a22; --ink:#e8e8ee; --edge:#2c2c38; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.45 system-ui, sans-serif;
         display:flex; flex-direction:column; height:100vh; }
  header { padding:8px 14px; border-bottom:1px solid var(--edge);
           background:var(--panel); display:flex; align-items:center;
           gap:12px; flex-wrap:wrap; }
  header h1 { font-size:15px; margin:0; font-weight:600; }
  select { background:var(--panel); color:var(--ink);
           border:1px solid var(--edge); border-radius:6px;
           padding:5px 8px; font:inherit; max-width:70vw; }
  iframe { flex:1; border:0; width:100%; }
</style>
</head>
<body>
<header><h1>__TITLE__</h1><select id="pick">
__OPTIONS__
</select>
__FRESH__
</header>
<iframe id="view" src=""></iframe>
<script>
"use strict";
const pick = document.getElementById("pick"), view = document.getElementById("view");
// #<bundle-filename> preselects a view (mmmview passes the one just built)
if (location.hash) {
  const want = decodeURIComponent(location.hash.slice(1));
  for (const o of pick.options) if (o.value === want) pick.value = want;
}
const go = () => { view.src = pick.value; };
pick.addEventListener("change", go);
go();
</script>
</body>
</html>
"""


def _index_label(name):
    """Display label for a bundle filename: its entities minus the
    constant-per-directory sub- and the desc-viewer marker."""
    if name.endswith(RESULTS_MARK + ".html"):
        return name[: -len(RESULTS_MARK + ".html")] + " (results)"
    ents, suffix, _ = parse_entities(name)
    if set(ents) == {"desc"}:
        # an entity-less feature dashboard (clap_text_chunks_desc-viewer):
        # its stem is the name; the "last dash-less token" rule would say
        # only "chunks"
        return name.split("_desc-viewer", 1)[0]
    bits = [f"{'desc' if k == 'srcdesc' else k}-{v}" for k, v in ents.items()
            if k not in ("sub", "desc")]
    if suffix:
        bits.append(suffix)
    return " ".join(bits) or name


def write_index(viz_dir):
    """(Re)generate viz_dir/index.html: a pulldown over every viewer bundle
    in the directory, shown in an iframe. Data-free — it holds filenames
    only, so it is rebuilt from the directory listing every time a bundle
    lands and stays current for bundles from earlier runs too. Returns the
    index path, or None when fewer than two bundles exist (a lone bundle
    needs no index)."""
    bundles = sorted(p.name for p in viz_dir.iterdir()
                     if p.is_file() and "_desc-viewer" in p.name
                     and p.name.endswith(".html"))
    agents = agent_artifacts(viz_dir)
    if len(bundles) + len(agents) < 2:
        return None
    options = "\n".join(f'<option value="{n}">{_index_label(n)}</option>'
                        for n in bundles)
    if agents:
        # agent-written pages are views too, but never mmmview's output —
        # kept in their own group so the distinction survives the pulldown
        options += ('\n<optgroup label="Agent-generated">\n'
                    + "\n".join(
                        f'<option value="{a["name"]}">{a["label"]} — '
                        f'{_agent_caption(a)}</option>' for a in agents)
                    + "\n</optgroup>")
    # a cached view is checked each time it is opened, and its index is not
    # beside the data the Refresh widget would look for
    cached = _under(viz_dir, cache_dir())
    title = viz_dir.name.rpartition("-")[0] if cached else viz_dir.parent.name
    html = (_INDEX_TEMPLATE.replace("__TITLE__", title)
                           .replace("__OPTIONS__", options)
                           .replace("__FRESH__",
                                    "" if cached else REFRESH_WIDGET))
    idx = viz_dir / "index.html"
    if not idx.exists() or idx.read_text() != html:
        detach(idx)
        idx.write_text(html)
    return idx


# ---------------------------------------------------------------------------
# browse pages — a directory mmmview cannot place is still navigable
# ---------------------------------------------------------------------------

AGENT_MARK = "_desc-agent"
PROV_EXT = ".prov.json"


def agent_artifacts(viz_dir):
    """Agent-written pages in *viz_dir*: `*_desc-agent_<slug>.html`, each
    described by a `<stem>.prov.json` sidecar (author, date, inputs,
    command). A page without a readable sidecar still lists — flagged
    unattributed — because hiding it would be worse than not knowing who
    wrote it. These are never mmmview's output: reap ignores them (they
    carry no mmmview-key) and the sidecar owns them."""
    out = []
    if not Path(viz_dir).is_dir():
        return out
    for p in sorted(Path(viz_dir).iterdir()):
        if not (p.is_file() and AGENT_MARK in p.name
                and p.name.endswith(".html")):
            continue
        author = date = None
        prov = p.with_name(split_name(p.name)[0] + PROV_EXT)
        if prov.exists():
            try:
                meta = json.loads(prov.read_text())
                author, date = meta.get("author"), meta.get("date")
            except (OSError, ValueError):
                pass
        out.append({"name": p.name, "path": p, "label": _index_label(p.name),
                    "author": author, "date": date,
                    "attributed": bool(author or date)})
    return out


def _agent_caption(a):
    if not a["attributed"]:
        return "unattributed"
    return " ".join(str(b) for b in (a["author"], a["date"]) if b)


BROWSE_PAGE = "browse.html"
# The reaper keys on this exact string; every generated page carries it.
BROWSE_SIGNATURE = "<!-- mmmview-browse: generated by mmmdata mmmview -->"
SOURCEDATA_DIR = "mmmsourcedata"


def sourcedata_refusal(path):
    """The refusal message when *path* is in the PII tree, else None.

    Checked on the raw AND the resolved path: the sibling layout
    (<bids>/../mmmsourcedata) puts it one typo away, and a symlink into it
    is the same leak by another name.
    """
    raw = Path(path)
    for cand in (raw, raw.resolve()):
        if SOURCEDATA_DIR in cand.parts:
            return (f"refusing {path}: {SOURCEDATA_DIR} is outside mmmview's "
                    "scope (PII tree)")
    return None


def _rel_to_root(path, roots):
    """Display path: relative to whichever configured root contains it
    (shortest wins), absolute when neither does."""
    best = str(path)
    for root in (r for r in (roots.bids, roots.deriv) if r):
        try:
            rel = str(Path(path).relative_to(Path(root)))
        except ValueError:
            continue
        if len(rel) < len(best):
            best = rel
    return best


def _child_page(child):
    """An existing page of a child directory: its own viz/browse.html or
    viz/index.html. Never built here — one page per invocation."""
    for name in (BROWSE_PAGE, "index.html"):
        cand = child / "viz" / name
        if cand.is_file():
            return cand
    return None


def _viewable_entries(child, roots, opts):
    """What mmmview could show for one child path (zero entries when it
    cannot place it). `out` is set only when the bundle already exists."""
    try:
        targets = classify(child)
    except Unplaceable:
        return []
    entries = []
    for t in targets:
        label = (f"{len(t.maps)} result chart{'s' if len(t.maps) > 1 else ''}"
                 if t.kind == "results" else
                 _label(t.entities, t.suffix, family_of(t.entities, t.suffix)))
        out = None
        try:
            plan = resolve(t, roots, opts)
        except Unplaceable:
            plan = None
        if plan is not None and plan.out.exists():
            out = plan.out
        entries.append({"name": child.name, "path": child, "kind": t.kind,
                        "label": label, "out": out})
    return entries


_ENTITY_DIR = re.compile(r"^(sub|ses)-[A-Za-z0-9]+$")
_catalog_note_sent = False


def _catalog_note(exc):
    """One stderr line per process: serve mode rebuilds pages per request,
    and a broken catalog is worth saying once, not on every click."""
    global _catalog_note_sent
    if not _catalog_note_sent:
        print(f"mmmview: catalog annotation skipped ({exc})", file=sys.stderr)
        _catalog_note_sent = True


def _catalog_relpath(directory, roots):
    """*directory* as the catalog keys it: relative to the BIDS root, where
    derivatives sit under `derivatives/`. A derivatives root configured
    outside the BIDS root (an off-cluster staging copy) is taken to mirror
    that layout. Shortest relative path wins, as in _rel_to_root. None when
    neither root contains it."""
    best = None
    for root, prefix in ((roots.bids, ""), (roots.deriv, "derivatives")):
        if not root:
            continue
        try:
            rel = Path(directory).relative_to(Path(root))
        except ValueError:
            continue
        if best is None or len(str(rel)) < len(str(best[0])):
            best = (rel, prefix)
    if best is None:
        return None
    rel, prefix = best
    parts = [x for x in (prefix, *rel.parts) if x not in ("", ".")]
    return "/".join(parts)


def catalog_counts(directory, names, roots):
    """File counts by suffix for the sub-##/ses-## children of *directory*,
    read from the Contract A catalog: ({child name: {suffix: n}}, sweep
    date). Enrichment only — a missing catalog is silently ({}, None), and
    any other failure is the same plus one stderr note. Never raises."""
    wanted = {n for n in names if _ENTITY_DIR.match(n)}
    db = roots.catalog_db
    if not wanted or not db or not Path(db).exists():
        return {}, None
    rel = _catalog_relpath(directory, roots)
    if rel is None:
        return {}, None
    prefix = f"{rel}/" if rel else ""
    try:
        from mmmget._lib import catalog
        sql = ("WITH f AS (SELECT CASE WHEN dataset_relpath IS NULL OR "
               "dataset_relpath IN ('', '.') THEN path ELSE dataset_relpath "
               "|| '/' || path END AS relpath, suffix FROM files) "
               "SELECT split_part(substr(relpath, ?), '/', 1) AS child, "
               "coalesce(suffix, '(none)') AS suffix, count(*) AS n FROM f "
               "WHERE starts_with(relpath, ?) GROUP BY ALL")
        _, rows = catalog.run_select(db, sql, [len(prefix) + 1, prefix])
        _, meta = catalog.run_select(
            db, "SELECT value FROM sweep_meta WHERE key = 'report'")
    except Exception as exc:
        _catalog_note(exc)
        return {}, None
    counts = {}
    for r in rows:
        if r["child"] in wanted:
            counts.setdefault(r["child"], {})[r["suffix"]] = int(r["n"])
    date = None
    try:
        date = json.loads(meta[0]["value"])["started_at"][:10]
    except Exception:
        pass
    return counts, date


def browse_model(directory, roots, opts=None):
    """The data behind a browse page: subdirectories, what is viewable
    here, and the bundles already in this directory's viz dir. Pure data —
    static mode and serve mode render it with different link policies, so
    the two can never drift."""
    directory = Path(directory)
    opts = opts or Opts()
    model = {"dir": directory, "rel": _rel_to_root(directory, roots),
             "date": datetime.date.today().isoformat(),
             "command": f"mmmview {directory}",
             "subdirs": [], "viewable": [], "bundles": [], "agents": [],
             "catalog_date": None}
    try:
        children = sorted(directory.iterdir())
    except OSError:
        return model
    viz_here = viz_dir_for(directory)
    for child in children:
        # the viz dir this page lives in is the "Existing bundles" section,
        # not a subdirectory row — listing it makes the page reference
        # itself and never settle (it appears only after the first write)
        if child == viz_here or not child.is_dir():
            continue
        if SOURCEDATA_DIR not in child.parts:
            model["subdirs"].append({"name": child.name, "path": child,
                                     "page": _child_page(child)})
    for child in children:
        model["viewable"] += _viewable_entries(child, roots, opts)
    viz = viz_dir_for(directory)
    if viz.is_dir():
        for p in sorted(viz.iterdir()):
            if p.is_file() and "_desc-viewer" in p.name and p.name.endswith(".html"):
                model["bundles"].append({"name": p.name, "path": p,
                                         "label": _index_label(p.name)})
    model["agents"] = agent_artifacts(viz)
    counts, model["catalog_date"] = catalog_counts(
        directory, [sd["name"] for sd in model["subdirs"]], roots)
    for sd in model["subdirs"]:
        sd["counts"] = counts.get(sd["name"])
    return model


_BROWSE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — mmmview</title>
__SIGNATURE__
<style>
  :root { --bg:#101014; --panel:#1a1a22; --ink:#e8e8ee; --edge:#2c2c38;
          --dim:#9a9aae; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.45 system-ui, sans-serif; padding:0 0 40px; }
  header { padding:10px 18px; border-bottom:1px solid var(--edge);
           background:var(--panel); }
  header h1 { font-size:15px; margin:0 0 4px; font-weight:600; }
  header p { margin:2px 0; color:var(--dim); font-size:12px; }
  main { padding:0 18px; }
  h2 { font-size:13px; text-transform:uppercase; letter-spacing:.06em;
       color:var(--dim); margin:22px 0 6px; font-weight:600; }
  ul { list-style:none; margin:0; padding:0; }
  li { padding:4px 0; border-bottom:1px solid var(--edge); }
  a { color:#8ab4f8; text-decoration:none; }
  a:hover { text-decoration:underline; }
  code { background:var(--panel); border:1px solid var(--edge);
         border-radius:4px; padding:1px 5px; color:var(--dim);
         font:12px/1.4 ui-monospace, monospace; }
  .kind { color:var(--dim); font-size:12px; margin-left:6px; }
</style>
</head>
<body>
<header>
<h1>__TITLE__</h1>
<p>__MODE__</p>
<p>generated __DATE__ by mmmview</p>
</header>
<main>
__SECTIONS__
</main>
</body>
</html>
"""


def _recipe(path):
    return f"<code>mmmview {_escape(str(path))}</code>"


_COUNTS_SHOWN = 6


def _counts_caption(counts):
    """`4 files — 2 bold · 1 events · 1 T1w`, largest first, the tail
    folded into `+k more`. Empty when there are no counts."""
    if not counts:
        return ""
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    bits = [f"{n} {suffix}" for suffix, n in ranked[:_COUNTS_SHOWN]]
    if len(ranked) > _COUNTS_SHOWN:
        bits.append(f"+{len(ranked) - _COUNTS_SHOWN} more")
    total = sum(counts.values())
    text = f"{total} file{'s' if total != 1 else ''} — " + " · ".join(bits)
    return f'<span class="kind">{_escape(text)}</span>'


def _browse_sections(model, link, build_link=None, dir_link=None):
    """HTML for the page body. `link(Path) -> href` places an existing
    file; `build_link(Path) -> href` offers to build one on demand (serve
    mode) — when it is None an unbuilt target shows its recipe instead;
    `dir_link(Path) -> href` addresses a subdirectory live (serve mode),
    which must win over any page already on disk, or serving would hand
    back yesterday's static snapshot."""
    out = []

    def section(title, rows):
        if rows:
            out.append(f"<h2>{title}</h2>\n<ul>\n"
                       + "\n".join(f"<li>{r}</li>" for r in rows) + "\n</ul>")

    rows = []
    for sd in model["subdirs"]:
        name = _escape(sd["name"])
        counts = _counts_caption(sd.get("counts"))
        if dir_link is not None:
            rows.append(f'<a href="{_escape(dir_link(sd["path"]))}">{name}/</a>'
                        f"{counts}")
        elif sd["page"] is not None:
            rows.append(f'<a href="{_escape(link(sd["page"]))}">{name}/</a>'
                        f"{counts}")
        else:
            rows.append(f"{name}/{counts} {_recipe(sd['path'])}")
    title = "Subdirectories"
    if model.get("catalog_date") and any(sd.get("counts")
                                         for sd in model["subdirs"]):
        title += (f' <span class="kind">file counts: catalog swept '
                  f'{_escape(model["catalog_date"])}</span>')
    section(title, rows)

    rows = []
    for v in model["viewable"]:
        label = _escape(f"{v['name']} — {v['label']}")
        kind = f'<span class="kind">{_escape(v["kind"])}</span>'
        if v["out"] is not None:
            rows.append(f'<a href="{_escape(link(v["out"]))}">{label}</a>{kind}')
        elif build_link is not None:
            rows.append(f'<a href="{_escape(build_link(v["path"]))}">'
                        f'{label}</a>{kind}')
        else:
            rows.append(f"{label}{kind} {_recipe(v['path'])}")
    section("Viewable here", rows)

    rows = [f'<a href="{_escape(link(b["path"]))}">{_escape(b["label"])}</a>'
            for b in model["bundles"]]
    section("Existing bundles", rows)

    rows = [f'<a href="{_escape(link(a["path"]))}">{_escape(a["label"])}</a>'
            f'<span class="kind">{_escape(_agent_caption(a))}</span>'
            for a in model.get("agents", [])]
    section("Agent-generated", rows)
    return "\n".join(out)


def render_browse(model, link, build_link=None, dir_link=None,
                  served=False):
    """Render a browse model to HTML. Data-free by construction: filenames
    and entity labels only, never imaging data or participant values.
    *served* pages are generated per request, so their header must not
    call them a snapshot that may be stale."""
    if served:
        mode = "live — generated for this request by <code>mmmview serve</code>"
    else:
        mode = ("static snapshot — may be stale; regenerate with: "
                f"<code>{_escape(model['command'])}</code>")
    return (_BROWSE_TEMPLATE
            .replace("__TITLE__", _escape(model["rel"]))
            .replace("__SIGNATURE__", BROWSE_SIGNATURE)
            .replace("__MODE__", mode)
            .replace("__DATE__", model["date"])
            .replace("__SECTIONS__",
                     _browse_sections(model, link, build_link, dir_link)))


def write_browse(directory, roots, opts=None):
    """Write <viz dir>/browse.html for *directory* and return its path. Not
    index.html (that stays the bundle pulldown) and never a *desc-viewer*
    name (the deface report globs those)."""
    directory = Path(directory)
    model = browse_model(directory, roots, opts)
    viz = viz_dir_for(directory)
    if not may_write(viz, roots):
        viz = cache_for(viz)
    html = render_browse(model, lambda p: os.path.relpath(p, viz))
    page = viz / BROWSE_PAGE
    if _under(viz, cache_dir()):
        make_cache()
    if not page.exists() or page.read_text() != html:
        page.parent.mkdir(parents=True, exist_ok=True)
        detach(page)
        page.write_text(html)
    return page


def open_view(path, fragment=None):
    """Open a local file in a browser. Returns a note, or None when nothing
    could open it (the caller prints the path and a hint)."""
    uri = Path(path).resolve().as_uri()     # helpers want a URI, not a path
    if fragment:
        uri += "#" + fragment
    return open_url(uri)


def open_url(uri):
    """Try $BROWSER, then the platform opener: `open` on macOS (a GUI is
    always there — no $DISPLAY to gate on), xdg-open under a display
    elsewhere."""
    browser = os.environ.get("BROWSER")
    if browser:
        try:
            subprocess.Popen(shlex.split(browser) + [uri],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return "opened via $BROWSER"
        except OSError:
            pass
    if sys.platform == "darwin" and shutil.which("open"):
        subprocess.Popen(["open", uri], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return "opened via open"
    if os.environ.get("DISPLAY") and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", uri], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return "opened via xdg-open"
    return None


OPEN_HINT = ("nothing here can open a browser (no $BROWSER, no $DISPLAY). "
             "The bundle is self-contained: in VS Code Remote-SSH right-click "
             "it in the Explorer and Download, then open it locally; or use "
             "the Live Preview extension on it; or port-forward a "
             "`python -m http.server` from its directory")


# ---------------------------------------------------------------------------
# what a folder page offers: decided from names and headers, never from data
# ---------------------------------------------------------------------------

#: a page embeds its maps, and a browser tab cannot hold a whole run. Bytes of
#: 32-bit voxels, for one file and for every map of a folder together.
VIEW_MAX_BYTES = 150_000_000
VIEW_MAX_FOLDER_BYTES = 200_000_000


@functools.lru_cache(maxsize=65536)
def _map_bytes(path, mtime, size):
    """What one map costs a page. A NIfTI says in its header; GIFTI has none
    and nibabel would parse all of it, so the file's own size stands in."""
    if not path.endswith(MAP_EXTS):
        return size
    import nibabel as nib
    try:
        return 4 * int(np.prod(nib.load(path).shape, dtype=np.int64))
    except Exception:       # not an image nibabel reads: let the build say so
        return 0


def view_bytes(target):
    if target.kind not in ("volume", "surface"):
        return 0
    return sum(_map_bytes(str(m), st.st_mtime_ns, st.st_size)
               for m, st in ((m, m.stat()) for m in target.maps))


def read_headers(folder):
    """Open a folder's images, tables and sidecars at once: each first read
    is a wait on the disk (40 ms on a cluster file system), and the page
    needs the start of most of them."""
    files = [p for p in Path(folder).iterdir() if p.name.endswith(
        MAP_EXTS + (".json", ".tsv", ".csv"))][:2 * folderpage.MANY]

    def read(p):
        try:
            if p.name.endswith(MAP_EXTS) and not p.name.endswith(CIFTI_EXTS):
                st = p.stat()
                _map_bytes(str(p), st.st_mtime_ns, st.st_size)
            else:
                with open(p, "rb") as f:
                    f.read(4096)
        except OSError:
            pass                    # the page says what it could not read
    if len(files) > 4:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(read, files))


def too_large(targets):
    total = [view_bytes(t) for t in targets]
    one = max((t / len(x.maps) for t, x in zip(total, targets)), default=0)
    return one > VIEW_MAX_BYTES or sum(total) > VIEW_MAX_FOLDER_BYTES


def view_targets(path):
    """The targets behind a view link: classify, plus the film timeline for
    the films' own folder."""
    try:
        return classify(path)
    except Unplaceable:
        timeline = timeline_target(path) if Path(path).is_dir() else None
        if timeline is None:
            raise
        return [timeline]


def ready_output(plan):
    """A view that exists already, as shipped or built earlier, or None."""
    if plan.shipped is not None:
        return plan.shipped
    return plan.out if plan.out.is_file() else None


#: aud2psy models whose tables `aud2psy viz browse` has no panel for. Remove
#: one when aud2psy learns to draw it.
AUD2PSY_UNDRAWN = ("conversation", "ebind_audio", "speech_rate")


def _aud2psy_draws(table):
    """aud2psy draws per-frame and transcript tables, not lists of events
    (beats, speaker turns, words)."""
    stem = split_name(Path(table).name)[0]
    model, _, grain = stem.rpartition("_")
    return (grain in ("frames", "transcript")
            and model not in AUD2PSY_UNDRAWN)


def can_build(plan):
    """Could this machine build the view? The stimulus dashboards need their
    own tools, and the film timeline's links only work beside the films."""
    if plan.renderer == "movies" and _under(plan.out, cache_dir()):
        return False
    if plan.renderer not in ("features", "movies"):
        return True
    if (Path(plan.command[0]).name == "aud2psy"
            and not _aud2psy_draws(plan.command[3])):
        return False
    return missing_tool(plan) is None


def offered_plans(path, roots, opts, lacking=None):
    """Plans for everything *path* can show, or [] when any part cannot be
    placed, is too large for a page, or needs a tool that is not here. A
    Counter given as *lacking* counts, per missing tool, the views it cost."""
    opts = dataclasses.replace(opts, hash_inputs=False)
    try:
        targets = view_targets(path)
        if too_large(targets):
            return []
        plans = [resolve(t, roots, opts) for t in targets]
    except (Unplaceable, OSError, ValueError):
        return []
    blocked = [p for p in plans if not (ready_output(p) or can_build(p))]
    if lacking is not None:
        tools = {missing_tool(p) for p in blocked} - {None}
        lacking.update(tools)
    return [] if blocked else plans


def folder_note(path, roots):
    """Why a folder of images opens as a folder page rather than as one view
    of them all, or None."""
    if is_input(path, roots):
        return "raw data and stimuli open as a folder page"
    try:
        targets = classify(path)
    except Unplaceable:
        return None
    if too_large(targets):
        return "these images are too large to show together; here is the folder"
    return None


# ---------------------------------------------------------------------------
# serve mode — folder pages (mmmview.folder) generated per request, with build
# links and Range support (Chrome media elements stall without 206s)
# ---------------------------------------------------------------------------

BUILD_PATH = "/__build"
STATUS_PATH = "/__status"
REFRESH_PATH = "/__refresh"
TABLE_PATH = "/__table"
CACHE_PATH = "/__cache"          # cache_dir(), addressed inside the server
DEFAULT_PORT = 8471
LIVE_NOTE = "<!-- generated for this request by mmmview -->"


class _BrowseHandler(SimpleHTTPRequestHandler):
    """Serves the dataset tree: directories as folder pages generated in
    memory (never written, so never stale), files with Range support."""

    # an H.264 .mov plays in every browser when it is called mp4
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".m4a": "audio/mp4", ".mov": "video/mp4",
                      **dict.fromkeys(("", ".md", ".log", ".toml", ".bval",
                                       ".bvec"), "text/plain; charset=utf-8")}

    def log_request(self, code="-", size="-"):
        if not self.server.mmm_quiet:
            super().log_request(code, size)

    def log_message(self, fmt, *args):
        line = re.sub(r"([?&]key=)[^&\s\"]+", r"\1...", fmt % args)
        sys.stderr.write(f"mmmview serve: {line}\n")

    # -- access: every method passes here before it is routed ----------------

    def parse_request(self):
        return super().parse_request() and self.admit()

    def admit(self):
        access = self.server.mmm_access
        if access is None or access.has_cookie(self.headers.get("Cookie")):
            return True
        clean = access.redeem(self.path) if self.command == "GET" else None
        if clean is not None:
            self.send_response(303)
            self.send_header("Set-Cookie", access.cookie)
            self.send_header("Location", clean)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        self.send_html(403, folderpage.message_page(
            "This page needs its link",
            "Open the full link that mmmview printed in the terminal. It "
            "changes each time mmmview starts."))
        return False

    def end_headers(self):
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        super().end_headers()

    def send_html(self, status, html):
        body = html.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # -- path validation, on every request ----------------------------------

    def safe_path(self, urlpath):
        """(Path, None) for a request inside the served tree, else
        (None, reason). Containment is checked BEFORE symlink resolution:
        the staged tree symlinks internally by design, so
        resolve-then-check would refuse its own layout."""
        rel = urllib.parse.unquote(urlpath.split("?", 1)[0]).lstrip("/")
        if ".." in Path(rel).parts:
            return None, "path traversal is refused"
        root = Path(self.server.mmm_root)
        cache = CACHE_PATH.lstrip("/") + "/"
        if rel.startswith(cache):
            root, rel = cache_dir(), rel[len(cache):]
        full = Path(os.path.normpath(str(root / rel))) if rel else root
        if full != root and root not in full.parents:
            return None, "outside the served root"
        if (SOURCEDATA_DIR in full.parts
                or SOURCEDATA_DIR in full.resolve().parts):
            return None, (f"{SOURCEDATA_DIR} is outside mmmview's scope "
                          "(PII tree)")
        return full, None

    def url_for(self, path):
        """URL path for a file inside the served tree ('' when outside)."""
        for root, top in ((Path(self.server.mmm_root), "/"),
                          (cache_dir(), CACHE_PATH + "/")):
            try:
                rel = Path(path).relative_to(root)
            except ValueError:
                continue
            return top + ("" if str(rel) == "." else
                          urllib.parse.quote(str(rel)))
        return ""

    def _query_url(self, endpoint, path):
        url = self.url_for(path)
        if not url:
            return ""               # outside the served tree
        rel = urllib.parse.unquote(url).lstrip("/") or "."
        return f"{endpoint}?path={urllib.parse.quote(rel)}"

    def build_url_for(self, path):
        return self._query_url(BUILD_PATH, path)

    def table_url_for(self, path):
        return self._query_url(TABLE_PATH, path)

    def view_url_for(self, path, lacking=None):
        """A link to one file's view, or "" when there is none to offer."""
        if not str(path).endswith(MAP_EXTS + SURF_EXTS + FEATURE_EXTS
                                  + (RESULT_SPEC_EXT,)):
            return ""
        plans = offered_plans(path, self.server.mmm_roots,
                              self.server.mmm_opts, lacking)
        return self.build_url_for(path) if plans else ""

    def folder_views_for(self, path, lacking=None):
        """[(label, URL)] for the folder as a whole: one view of all its
        maps, and the views already in its viz dir."""
        roots, out, linked = self.server.mmm_roots, [], set()
        plans = ([] if is_input(path, roots)
                 else offered_plans(path, roots, self.server.mmm_opts,
                                    lacking))
        if plans:
            kind = plans[0].renderer
            n = sum(len(p.inputs.get("maps") or ()) for p in plans)
            label = {"movies": "View the film timeline",
                     "results": "View the charts"}.get(
                         kind, f"View all {n} maps together" if n > 1
                         else "View the map")
            ready = [ready_output(p) for p in plans]
            linked |= {str(r) for r in ready if r}
            out.append((label, self.build_url_for(path)))
        viz = Path(path) / "viz"
        if viz.is_dir():
            built = sorted(p for p in viz.glob("*.html")
                           if "_desc-viewer" in p.name or AGENT_MARK in p.name)
            index = viz / "index.html"
            if index.is_file() and len(built) > 1:
                out.append((f"{len(built)} views built earlier",
                            self.url_for(index)))
            else:
                out += [(_index_label(p.name), self.url_for(p))
                        for p in built if str(p) not in linked]
        return out

    def site(self):
        """One per page: *lacking* counts the views this page could not
        offer for want of a tool, and the page says so."""
        lacking = collections.Counter()
        return folderpage.Site(
            self.server.mmm_root, self.server.mmm_roots, self.url_for,
            self.table_url_for,
            lambda p: self.view_url_for(p, lacking),
            lambda p: self.folder_views_for(p, lacking),
            self.server.mmm_totals,
            lambda: (missing_message(lacking, sum(lacking.values()))
                     if lacking else ""))

    def translate_path(self, path):
        full, _ = self.safe_path(urllib.parse.urlsplit(path).path)
        return str(full) if full else os.devnull

    # -- routing ------------------------------------------------------------

    def do_GET(self):
        split = urllib.parse.urlsplit(self.path)
        if split.path == BUILD_PATH:
            return self.serve_build(split.query)
        if split.path == TABLE_PATH:
            return self.serve_table(split.query)
        if split.path == STATUS_PATH:
            return self.serve_status(split.query)
        if split.path == REFRESH_PATH:
            return self.send_json(405, {"error": "POST to refresh"})
        path, reason = self.safe_path(split.path)
        if reason:
            return self.send_error(403, reason)
        if path.is_dir():
            return self.serve_dir(path)
        return super().do_GET()

    def do_HEAD(self):
        path, reason = self.safe_path(urllib.parse.urlsplit(self.path).path)
        if reason:
            return self.send_error(403, reason)
        if path.is_dir():
            return self.send_html(200, "")
        return super().do_HEAD()

    def serve_dir(self, path):
        try:
            read_headers(path)
            html = folderpage.folder_page(path, self.site(),
                                          BROWSE_SIGNATURE + LIVE_NOTE)
        except PermissionError:
            return self.send_html(403, folderpage.message_page(
                "You cannot read this folder",
                f"{path} is not readable from your account.",
                self.url_for(path.parent)))
        return self.send_html(200, html)

    def serve_table(self, query):
        q = urllib.parse.parse_qs(query)
        path, reason = self.safe_path("/" + urllib.parse.quote(
            (q.get("path") or [""])[0]))
        if reason:
            return self.send_error(403, reason)
        if not path.is_file() or not path.name.lower().endswith(
                folderpage.TABLES):
            return self.send_error(404, "not a table")
        try:
            start = int((q.get("start") or ["0"])[0])
            html = folderpage.table_page(path, start, self.site())
        except (OSError, ValueError, csv.Error) as exc:
            return self.send_html(422, folderpage.message_page(
                "This table could not be read", str(exc),
                self.url_for(path.parent)))
        return self.send_html(200, html)

    def serve_build(self, query):
        rel = (urllib.parse.parse_qs(query).get("path") or [""])[0]
        path, reason = self.safe_path("/" + urllib.parse.quote(rel))
        if reason:
            return self.send_error(403, reason)
        back = self.url_for(path if path.is_dir() else path.parent)
        try:
            targets = view_targets(path)
            if too_large(targets):
                raise Unplaceable(
                    "This is too large to show in a browser. Load it in "
                    "Python, or open it in a desktop viewer.")
            outs, plans = [], []
            with self.server.mmm_refresh_lock:
                for t in targets:
                    plan = resolve(t, self.server.mmm_roots,
                                   self.server.mmm_opts)
                    if not can_build(plan) and not ready_output(plan):
                        tool = Path(plan.command[0]).name
                        raise Unplaceable(
                            f"This view needs {tool}, which is not installed "
                            "here." if shutil.which(plan.command[0]) is None
                            else f"{tool} cannot draw this file here.")
                    out, _ = render(plan)
                    outs.append(out)
                    plans.append(plan)
                # an index only where several views landed: never in a copy
                # that shipped with its own
                index = None
                for d in sorted({p.out.parent for p, o in zip(plans, outs)
                                 if o == p.out and p.renderer != "movies"}):
                    index = write_index(d) or index
        except (Unplaceable, RenderError) as exc:
            # 422: the request was well formed, the thing it names cannot be
            # built. Never a traceback page.
            return self.send_html(422, folderpage.message_page(
                "This view could not be built",
                # a tool's own words come last, after the command that ran it
                str(exc).strip().splitlines()[-1], back))
        url = self.url_for(outs[0]) if outs else ""
        if len(outs) > 1 and index:
            url = f"{self.url_for(index)}#{urllib.parse.quote(outs[0].name)}"
        if not url:
            return self.send_error(422, f"{path} built outside the served "
                                        "root; open it directly")
        return self.redirect(url)

    def do_POST(self):
        split = urllib.parse.urlsplit(self.path)
        if split.path != REFRESH_PATH:
            return self.send_json(404, {"error": "no such endpoint"})
        # a cross-origin page cannot set this header without a CORS
        # preflight this server never answers — so no drive-by rebuilds
        if self.headers.get(FRESH_HEADER) != "1":
            return self.send_json(403, {"error": f"missing {FRESH_HEADER} "
                                                 "header"})
        page, err = self._page_from(split.query)
        if err:
            return self.send_json(*err)
        force = (urllib.parse.parse_qs(split.query).get("force")
                 or ["0"])[0] == "1"
        with self.server.mmm_refresh_lock:
            res = refresh_page(page, self.server.mmm_roots,
                               self.server.mmm_opts, force=force)
        return self.send_json(200, res)

    def serve_status(self, query):
        page, err = self._page_from(query)
        if err:
            return self.send_json(*err)
        return self.send_json(200, page_status(page, self.server.mmm_roots,
                                               self.server.mmm_opts))

    def _page_from(self, query):
        """(page Path, None) for a served mmmview page in a viz dir, else
        (None, (status, body))."""
        want = (urllib.parse.parse_qs(query).get("page") or [""])[0]
        path, reason = self.safe_path(want)
        if reason:
            return None, (403, {"error": reason})
        if (not path.is_file() or not path.name.endswith(".html")
                or path.parent.name not in VIZ_DIRS):
            return None, (404, {"error": "not an mmmview page in a viz dir"})
        return path, None

    def send_json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def redirect(self, url):
        self.send_response(303)
        self.send_header("Location", url)
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- files: Range, ported from the stimfeat-viewer prototype ------------

    def send_head(self):
        m = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range") or "")
        if not m:
            return super().send_head()
        path = self.translate_path(self.path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404)
            return None
        size = os.fstat(f.fileno()).st_size
        start = int(m.group(1))
        end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
        if start >= size:
            f.close()
            self.send_error(416)
            return None
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        f.seek(start)
        self._range_left = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        left = getattr(self, "_range_left", None)
        if left is None:
            return super().copyfile(source, outputfile)
        self._range_left = None
        while left > 0:
            chunk = source.read(min(65536, left))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # a browser that scrolls past an image hangs up on it: not an error
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(root, roots, opts, bind="127.0.0.1", port=DEFAULT_PORT,
                access=None, quiet=False):
    """A server over *root*. Separate from the commands so tests can drive it
    on an ephemeral port. The commands always pass an *access* key: without
    one, anyone who can reach the port can read the tree."""
    root = Path(os.path.abspath(str(root)))
    handler = functools.partial(_BrowseHandler, directory=str(root))
    srv = _Server((bind, port), handler)
    srv.mmm_root, srv.mmm_roots, srv.mmm_opts = root, roots, opts
    srv.mmm_access, srv.mmm_quiet = access, quiet
    srv.mmm_totals = folderpage.Totals(root)
    srv.mmm_refresh_lock = threading.Lock()   # one build at a time
    return srv


def _run_server(srv, bind, path="/", no_open=False):
    """Print the link, open it, and serve until Ctrl-C."""
    srv.mmm_totals.warm()
    port = srv.server_address[1]
    access = srv.mmm_access
    base = f"http://{bind}:{port}{path}"
    print(f"serving {srv.mmm_root}\n\n  {access.link(base)}\n")
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SLURM_JOB_ID"):
        print("VS Code forwards the port when you open the link. From another "
              "terminal on your own computer:\n"
              f"  ssh -N -L {port}:localhost:{port} "
              f"<user>@{socket.getfqdn()}")
    print("Only someone with this link can open it. Press Ctrl-C to stop.",
          flush=True)
    if not no_open:
        open_url(access.link(base, once=True))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nmmmview: stopped")
    finally:
        srv.server_close()
    return 0


def serving_root(directory, roots):
    """(tree to serve, *directory* as a path inside it): the whole dataset
    when the folder is in one, so its page can link upward."""
    directory = Path(os.path.abspath(directory))
    tops = [share_root(directory), roots.bids]
    tops += [d for d in reversed((directory, *directory.parents))
             if (d / "dataset_description.json").is_file()]
    for top in (Path(t) for t in tops if t):
        if not _under(directory, top):
            continue
        top = Path(os.path.abspath(top))
        try:
            return top, top / directory.relative_to(top)
        except ValueError:          # the same folder by another name
            return top, top / directory.resolve().relative_to(top.resolve())
    return directory, directory


def browse_live(directory, roots, opts):
    """`mmmview DIR`: the folder's page, live, until Ctrl-C."""
    root, start = serving_root(directory, roots)
    rel = os.path.relpath(start, root)
    path = "/" if rel == "." else "/" + urllib.parse.quote(rel)
    for port in (DEFAULT_PORT, 0):        # 0: any free port
        try:
            srv = make_server(root, roots, opts, port=port, access=Access(),
                              quiet=True)
            break
        except OSError as exc:
            if port == 0 or exc.errno != errno.EADDRINUSE:
                print(f"mmmview: cannot start a local server: {exc}",
                      file=sys.stderr)
                return EXIT_UNPLACEABLE
    return _run_server(srv, "127.0.0.1", path)


def serve_main(argv):
    ap = argparse.ArgumentParser(
        prog="mmmview serve",
        description="serve a dataset tree: a page for every folder and "
                    "table, views built when you ask for them, and "
                    "freshness checks behind the \"Refresh from current "
                    "data\" button on index and results pages. The link it "
                    "prints carries a random key; requests without it are "
                    "refused.")
    ap.add_argument("root", nargs="?", help="directory to serve "
                    "(default: the copy of the dataset you are in, else "
                    "the configured BIDS root)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    args = ap.parse_args(argv)

    try:
        root = Path(args.root) if args.root else default_root(args.deriv_root)
    except NoDataset as exc:
        print(f"mmmview: {exc}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    roots = roots_for(root, args.deriv_root)
    refusal = sourcedata_refusal(root)
    if refusal:
        print(f"mmmview: {refusal}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    if not Path(root).is_dir():
        print(f"mmmview: not a directory: {root}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    try:
        srv = make_server(root, roots, Opts(), args.bind, args.port,
                          access=Access())
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"mmmview: port {args.port} is already in use on "
                  f"{args.bind} (another mmmview serve?); pass --port N, "
                  "or --port 0 for any free port", file=sys.stderr)
        else:
            print(f"mmmview: cannot listen on {args.bind}:{args.port}: "
                  f"{exc.strerror or exc}; check --bind and --port",
                  file=sys.stderr)
        return EXIT_UNPLACEABLE
    return _run_server(srv, args.bind, no_open=args.no_open)


# ---------------------------------------------------------------------------
# reap — remove bundles whose provenance no longer matches their inputs
# ---------------------------------------------------------------------------

VIZ_DIRS = ("viz", "qc")        # qc/ is the legacy location, still swept
KEY_MARK = "mmmview-key:"


def _read_head(path, limit=1 << 20):
    """Bundles embed their provenance note near the end, but they are tens
    of MB of base64 — read the whole file the same forgiving way is_current
    does, not a slice, or a key would be missed."""
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _viz_dirs_under(path):
    path = Path(path)
    found = []
    if path.name in VIZ_DIRS and path.is_dir():
        found.append(path)
    for root, dirs, _ in os.walk(path):
        dirs.sort()
        for d in dirs:
            if d in VIZ_DIRS:
                found.append(Path(root) / d)
    return sorted(set(found))


def _data_dirs_for(viz):
    """Every directory whose bundles land in this viz dir.

    NOT just `viz.parent`: `viz_dir_for` walks UP to the nearest sub-##
    ancestor, so a subject's maps usually sit deeper (<sub>/func,
    <sub>/ses-##/func) while their bundles all land in <sub>/viz. Asking
    only the parent finds no maps there, which would mark every live
    bundle an orphan — and delete it under --yes. Matched on the anchor
    (`viz.parent`) rather than the dir name so the legacy qc/ location is
    covered by the same walk.
    """
    anchor = viz.parent
    if not anchor.is_dir():
        return []
    found = []
    for root, dirs, _ in os.walk(anchor):
        dirs[:] = sorted(d for d in dirs if d not in VIZ_DIRS)
        d = Path(root)
        if viz_dir_for(d).parent == anchor:
            found.append(d)
    return found


def _claims_for(viz, roots, opts):
    """What SHOULD be in this viz dir: {bundle name: Plan}, recomputed from
    every data directory it serves."""
    claims = {}

    def add(target):
        try:
            plan = resolve(target, roots, opts)
        except Unplaceable:
            return
        claims[plan.out.name] = plan

    for data_dir in _data_dirs_for(viz):
        try:
            for t in classify(data_dir):
                add(t)
                for narrow in glm_split(t):     # `mmmview glm` bundles
                    add(narrow)
        except Unplaceable:
            pass
        # ...and from each file on its own: `mmmview <one map>` is a
        # supported call, and the bundle it writes carries a narrower name
        # (contrast-, stat-) than the directory-level merge claims. Without
        # this pass those bundles look unclaimed and --yes would delete
        # current output.
        for child in sorted(data_dir.iterdir()):
            if not child.is_file():
                continue
            if not child.name.endswith(MAP_EXTS + SURF_EXTS + FEATURE_EXTS
                                       + (RESULT_SPEC_EXT,
                                          resultspage.TABLE_EXT)):
                continue
            try:
                for t in classify(child):
                    add(t)
            except Unplaceable:
                continue
    return claims


def reap_scan(path, roots, opts=None, paths_from=None):
    """Classify every candidate under *path*. Returns (rows, touched) where
    a row is (verdict, Path, size) and touched is the viz dirs holding at
    least one stale file. Nothing is deleted here."""
    opts = opts or Opts()
    if paths_from:
        starts = [Path(l.strip()) for l in Path(paths_from).read_text().splitlines()
                  if l.strip()]
    else:
        starts = [Path(path)]
    rows, touched = [], set()
    for start in starts:
        for viz in _viz_dirs_under(start):
            claims = _claims_for(viz, roots, opts)
            for f in sorted(viz.iterdir()):
                if not (f.is_file() and "_desc-viewer" in f.name
                        and f.name.endswith(".html")):
                    continue
                size = f.stat().st_size
                text = _read_head(f)
                if KEY_MARK not in text:
                    # not signed by mmmview. A features/movies dashboard the
                    # data still claims is ours but unverifiable (its
                    # currency is mtime-based); anything else is simply not
                    # ours — deface montages live in qc/ too — and stays
                    # invisible to this sweep.
                    plan = claims.get(f.name)
                    if plan is not None and plan.renderer in ("features",
                                                              "movies"):
                        rows.append(("unverifiable (no key sidecar)", f, size))
                    continue
                plan = claims.get(f.name)
                if plan is None:
                    rows.append(("stale-orphan", f, size))
                    touched.add(viz)
                elif f"{KEY_MARK} {plan.key}" in text:
                    rows.append(("keep", f, size))
                else:
                    rows.append(("stale-key", f, size))
                    touched.add(viz)
    return rows, touched


def _regenerate(viz, roots, opts):
    """Rewrite the pages that point at what was just removed. Only pages
    that already exist — a reap builds nothing new."""
    notes = []
    if (viz / "index.html").exists():
        if write_index(viz) is None:
            notes.append(f"note: {viz / 'index.html'} left in place; fewer "
                         "than two bundles remain, so it has no pulldown to "
                         "regenerate — delete it by hand if you want it gone")
    if (viz / BROWSE_PAGE).exists():
        write_browse(viz.parent, roots, opts)
    return notes


# ---------------------------------------------------------------------------
# freshness — "Refresh from current data" (increment 7). Same truth as reap:
# what the data claims (_claims_for) against the key the page carries.
# ---------------------------------------------------------------------------

_BUILT = re.compile(r"built (\d{4}-\d{2}-\d{2})")


def _bundle_state(f, plan):
    """(state, basis) for one output file: current | stale | orphan |
    unknown, judged by the mmmview-key or, for external dashboards, mtime."""
    text = _read_head(f)
    if plan is None:
        return ("orphan" if KEY_MARK in text else "unknown"), None
    if plan.renderer in ("features", "movies"):
        return ("current" if is_current(plan) else "stale"), "mtime"
    return ("current" if f"{KEY_MARK} {plan.key}" in text else "stale"), "key"


def _page_targets(page):
    """The output files a page answers for: every bundle in its viz dir for
    an index, the page itself otherwise."""
    page = Path(page)
    if page.name == "index.html":
        return sorted(p for p in page.parent.iterdir()
                      if p.is_file() and "_desc-viewer" in p.name
                      and p.name.endswith(".html"))
    return [page]


def page_status(page, roots, opts=None):
    """What the Refresh widget shows: per-output state and a one-line
    summary. Pure data; the server serializes it."""
    page = Path(page)
    opts = opts or Opts()
    claims = _claims_for(page.parent, roots, opts)
    items = []
    for f in _page_targets(page):
        st, basis = _bundle_state(f, claims.get(f.name))
        m = _BUILT.search(_read_head(f))
        items.append({"name": f.name, "state": st, "basis": basis,
                      "built": m.group(1) if m else None})
    counts = {}
    for it in items:
        counts[it["state"]] = counts.get(it["state"], 0) + 1
    claimed = [it for it in items if it["state"] in ("current", "stale")]
    if not items:
        overall, text = "unknown", "no mmmview outputs here"
    elif not claimed:
        overall = "unknown"
        text = ("cannot verify: no data mmmview can see claims this page "
                "(built with --out-dir, or its data moved)")
    elif counts.get("stale"):
        overall = "stale"
        n = len(items)
        built = sorted({it["built"] for it in items
                        if it["state"] == "stale" and it["built"]})
        text = (f"data changed since this was built"
                + (f" ({', '.join(built)})" if built else "")
                if n == 1 else f"{counts['stale']} of {n} outputs are stale")
    else:
        overall = "current"
        text = ("current with the data" if len(items) == 1
                else f"all {len(claimed)} checked outputs current")
    if any(it["basis"] == "mtime" for it in items):
        text += " · dashboards judged by file time, not content"
    if counts.get("orphan"):
        text += f" · {counts['orphan']} no longer claimed (mmmview reap)"
    return {"page": page.name, "overall": overall, "text": text,
            "items": items, "refreshable": bool(claimed)}


def refresh_page(page, roots, opts=None, force=False):
    """Rebuild what a page answers for from the current data: stale
    outputs, or all claimed ones with force. Orphans are reported, never
    deleted (that is reap's job). Errors are collected per output."""
    page = Path(page)
    opts = opts or Opts()
    claims = _claims_for(page.parent, roots, opts)
    out = {"rebuilt": [], "current": [], "orphans": [], "errors": []}
    for f in _page_targets(page):
        plan = claims.get(f.name)
        if plan is None:
            out["orphans"].append(f.name)
            continue
        try:
            _, built = render(plan, force=force)
        except RenderError as exc:
            out["errors"].append({"name": f.name,
                                  "error": str(exc).splitlines()[0]})
            continue
        out["rebuilt" if built else "current"].append(f.name)
    if (page.parent / "index.html").exists():
        write_index(page.parent)
    return out


def reap_main(argv):
    ap = argparse.ArgumentParser(
        prog="mmmview reap",
        description="remove viewer bundles whose provenance key no longer "
                    "matches their inputs. Dry run unless --yes.")
    ap.add_argument("path", type=Path, help="subtree to sweep")
    ap.add_argument("--yes", action="store_true",
                    help="actually delete (default: report only)")
    ap.add_argument("--paths-from", help="file of paths, one per line, to "
                    "sweep instead of walking PATH (the catalog-diff hook)")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    args = ap.parse_args(argv)

    refusal = sourcedata_refusal(args.path)
    if refusal:
        print(f"mmmview: {refusal}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    roots = load_roots(args.deriv_root)
    opts = Opts()
    rows, touched = reap_scan(args.path, roots, opts, args.paths_from)

    stale = [r for r in rows if r[0].startswith("stale")]
    for verdict, f, size in rows:
        print(f"{verdict}\t{f}\t{size}")
    freed = sum(size for _, _, size in stale)
    # phrasing hoisted out of the f-string: reusing the outer quote inside
    # an f-string expression is PEP 701 (3.12+) and this repo's CI runs 3.11
    disposition = ("deleted" if args.yes
                   else "reclaimable (dry run; --yes to delete)")
    print(f"-- {len(rows)} candidates, {len(stale)} stale, "
          f"{freed / 1e6:.1f} MB {disposition}")
    if not args.yes:
        return 0
    for _, f, _ in stale:
        f.unlink()
    for viz in sorted(touched):
        for note in _regenerate(viz, roots, opts):
            print(note)
    return 0


# ---------------------------------------------------------------------------
# glm — GLM maps by label. A fit's directory depends on whether it pooled
# sessions (BIDS: a one-session fit under ses-, a cross-session pool at
# subject level), so the tree's maps.tsv, not the path, is how to find one.
# ---------------------------------------------------------------------------

GLM_TREE = "nilearn_glm"    # = neuroimaging.glm.config.GlmConfig.output_tree
                            # (not imported: 5 s on GPFS; pinned by a test)
POOLED = "pooled"           # scope of a fit whose maps carry no ses-
GLM_DEFAULT_DESC = "AR1"    # the calibrated-z engine (glm-strategy R8)


def load_maps_index(path):
    """Rows of a GLM tree's maps.tsv, each with its absolute `file` and its
    `scope` (the session label, or POOLED)."""
    import csv
    path = Path(path)
    if not path.exists():
        raise Unplaceable(f"no maps index at {path}; a GLM tree writes one "
                          "after every fit (neuroimaging.glm.outputs."
                          "update_tree_index) — pass --maps or --tree")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        r["file"] = path.parent / r["path"]
        r["scope"] = r.get("session") or POOLED
    return rows


def match_label(value, choices, what):
    """A short label to the values it names, case-insensitively: an exact
    match, else a unique prefix, else every value containing it. `all` and
    comma lists are accepted. Raises Unplaceable listing the choices."""
    choices = sorted(set(choices))
    if value is None or value.lower() == "all":
        return choices
    got = []
    for part in value.split(","):
        p = part.strip().lower()
        exact = [c for c in choices if c.lower() == p]
        prefix = [c for c in choices if c.lower().startswith(p)]
        within = [c for c in choices if p in c.lower()]
        hit = exact or (prefix if len(prefix) == 1 else None) or within
        if not hit:
            raise Unplaceable(f"no {what} matches {part!r}; available: "
                              f"{', '.join(choices)}")
        got += [c for c in hit if c not in got]
    return got


def _glm_listing(rows):
    """One line per (subject, task, scope): what exists to view."""
    groups = {}
    for r in rows:
        groups.setdefault((r["subject"], r["task"], r["scope"]), []).append(r)

    def vals(rs, col):
        return ",".join(sorted({r[col] for r in rs if r[col]})) or "-"
    lines = []
    for (sub, task, scope), rs in sorted(groups.items()):
        scope_s = scope if scope == POOLED else f"ses-{scope}"
        lines.append(f"sub-{sub}  {task:<12} {scope_s:<8} "
                     f"{len({r['contrast'] for r in rs}):>3} contrasts  "
                     f"space {vals(rs, 'space')}  desc {vals(rs, 'desc')}  "
                     f"stat {vals(rs, 'stat')}")
    return lines


def glm_select(rows, sub, task, ses=None, space=None, desc=None, stat="z"):
    """Filter maps.tsv rows by label. Defaults: the pooled fit when there is
    one (else every session), every space, the AR(1) fit when there is a
    choice, z maps. Raises Unplaceable naming what is available."""
    sub = sub[4:] if sub.startswith("sub-") else sub
    rs = [r for r in rows if r["subject"] == sub]
    if not rs:
        raise Unplaceable(f"no maps for sub-{sub}; subjects: " + ", ".join(
            f"sub-{s}" for s in sorted({r['subject'] for r in rows})))
    tasks = match_label(task, [r["task"] for r in rs], f"task for sub-{sub}")
    rs = [r for r in rs if r["task"] in tasks]
    scopes = {r["scope"] for r in rs}
    if ses is None:
        want = [POOLED] if POOLED in scopes else sorted(scopes)
    else:
        want = match_label(ses[4:] if ses.startswith("ses-") else ses,
                           scopes, "session scope")
    rs = [r for r in rs if r["scope"] in want]
    spaces = match_label(space, [r["space"] for r in rs], "space")
    rs = [r for r in rs if r["space"] in spaces]
    descs = sorted({r["desc"] for r in rs})
    if desc is None and len(descs) > 1:
        desc = GLM_DEFAULT_DESC
    descs = match_label(desc, descs, "desc")
    rs = [r for r in rs if r["desc"] in descs]
    stats = match_label(stat, [r["stat"] for r in rs], "stat")
    return [r for r in rs if r["stat"] in stats]


def glm_targets(selected):
    """The bundles covering a selection, taken from the directory classifier
    (whole groups, or their glm_split pieces) so reap and Refresh claim
    every one. Only groups the selection covers entirely are kept."""
    chosen = {Path(r["file"]) for r in selected}
    out = []
    for d in sorted({f.parent for f in chosen}):
        for t in classify(d):
            for cand in (glm_split(t) or [t]):
                if set(cand.maps) <= chosen:
                    out.append(cand)
    return out


def glm_main(argv):
    ap = argparse.ArgumentParser(
        prog="mmmview glm",
        description="find GLM maps by label through the tree's maps.tsv "
                    "and open them: one bundle per (scope, space, hemi, "
                    "desc, stat), contrasts as layers, all in <sub-##>/viz/ "
                    "under one index. Without SUB and TASK, list what exists.",
        epilog="labels match case-insensitively by exact name, unique "
               "prefix or substring (tb -> TBencoding, mni -> "
               "MNI152NLin2009cAsym, ols -> referenceOLS); `all` and comma "
               "lists work for --ses/--space/--desc/--stat.")
    ap.add_argument("sub", nargs="?", help="subject, ## or sub-##")
    ap.add_argument("task", nargs="?", help="task label (tb, floc, motor, ...)")
    ap.add_argument("--ses", help=f"session scope: ## or {POOLED} (default "
                    f"{POOLED} when a pooled fit exists, else every session)")
    ap.add_argument("--space", help="default: every space")
    ap.add_argument("--desc", help=f"fit variant (default: the {GLM_DEFAULT_DESC}"
                    " fit when there is more than one)")
    ap.add_argument("--stat", default="z", help="z, t, effect, variance "
                    "(default z)")
    ap.add_argument("--list", action="store_true",
                    help="list the matching maps' groups; build nothing")
    ap.add_argument("--tree", default=GLM_TREE,
                    help=f"GLM tree under the derivatives root (default "
                         f"{GLM_TREE})")
    ap.add_argument("--maps", help="explicit maps.tsv (overrides --tree)")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--surf", default="inflated")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    args = ap.parse_args(argv)

    # run inside a shared copy (or given its maps.tsv), it reads that copy
    roots = roots_for(Path(args.maps) if args.maps else Path.cwd(),
                      args.deriv_root)
    maps = Path(args.maps) if args.maps else roots.deriv / args.tree / "maps.tsv"
    try:
        rows = load_maps_index(maps)
        if not (args.sub and args.task):
            if args.sub:
                sub = args.sub[4:] if args.sub.startswith("sub-") else args.sub
                rows = [r for r in rows if r["subject"] == sub]
            lines = _glm_listing(rows)
            print("\n".join(lines) if lines else f"no maps in {maps}")
            if lines:
                print(f"-- open one: mmmview glm SUB TASK  (source {maps})")
            return 0 if lines else EXIT_UNPLACEABLE
        selected = glm_select(rows, args.sub, args.task, args.ses,
                              args.space, args.desc, args.stat)
        if args.list:
            print("\n".join(_glm_listing(selected)))
            return 0
        opts = Opts(surf=args.surf, force=args.force)
        plans = [resolve(t, roots, opts) for t in glm_targets(selected)]
    except Unplaceable as exc:
        print(f"mmmview glm: {exc}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    if not plans:
        print("mmmview glm: the selection covers no whole bundle",
              file=sys.stderr)
        return EXIT_UNPLACEABLE
    return _render_and_open(plans, opts, args.no_open)


# ---------------------------------------------------------------------------
# prf — a subject's pRF maps by label (derivatives/prf is flat per subject;
# the prf/negprf/... fit variants merge into one bundle per space and hemi)
# ---------------------------------------------------------------------------

PRF_TREE = "prf"            # derivatives/prf, the pooled product (public-
                            # release B16); no config key names it


def _bare_sub(sub):
    return sub[4:] if sub.startswith("sub-") else sub


def _prf_listing(tree, subs):
    lines = []
    for sub in subs:
        spaces, variants, params = set(), set(), set()
        for p in (tree / f"sub-{sub}").iterdir():
            if not (p.is_file() and p.name.endswith(MAP_EXTS + SURF_EXTS)):
                continue
            ents, sfx, _ = parse_entities(p.name)
            spaces.add(ents.get("space", "-"))
            variants.add(sfx)
            params.add(ents.get("desc", "-"))
        lines.append(f"sub-{sub}  space {','.join(sorted(spaces))}  "
                     f"variants {','.join(sorted(variants, key=_variant_rank))}"
                     f"  params {','.join(sorted(params))}")
    return lines


def prf_main(argv):
    ap = argparse.ArgumentParser(
        prog="mmmview prf",
        description="a subject's pRF maps: one bundle per space (and hemi) "
                    "with every fit variant (prf, negprf, ...) as a "
                    "selector, in <sub-##>/viz/ under one index. Without "
                    "SUB, list what exists.")
    ap.add_argument("sub", nargs="?", help="subject, ## or sub-##")
    ap.add_argument("--space", help="T1w, fsnative, or all (default all)")
    ap.add_argument("--r2-floor", type=float, default=R2_FLOOR_DEFAULT,
                    help="maps are masked to R2 > this (percent)")
    ap.add_argument("--tree", default=PRF_TREE,
                    help=f"tree under the derivatives root (default "
                         f"{PRF_TREE})")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--surf", default="inflated")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    args = ap.parse_args(argv)

    roots = roots_for(Path.cwd(), args.deriv_root)   # inside a copy: that copy
    tree = roots.deriv / args.tree
    subs = sorted(p.name[4:] for p in tree.glob("sub-*") if p.is_dir())
    if not subs:
        print(f"mmmview prf: no sub-* directories under {tree}; pass --tree "
              "or --deriv-root", file=sys.stderr)
        return EXIT_UNPLACEABLE
    if not args.sub:
        print("\n".join(_prf_listing(tree, subs)))
        print(f"-- open one: mmmview prf SUB  (source {tree})")
        return 0
    opts = Opts(r2_floor=args.r2_floor, surf=args.surf, force=args.force)
    try:
        sub = _bare_sub(args.sub)
        if sub not in subs:
            raise Unplaceable(f"no pRF maps for sub-{sub}; subjects: "
                              + ", ".join(f"sub-{s}" for s in subs))
        targets = classify(tree / f"sub-{sub}")
        spaces = match_label(args.space, {t.entities.get("space") or "-"
                                          for t in targets}, "space")
        plans = [resolve(t, roots, opts) for t in targets
                 if (t.entities.get("space") or "-") in spaces]
    except Unplaceable as exc:
        print(f"mmmview prf: {exc}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    return _render_and_open(plans, opts, args.no_open)


# ---------------------------------------------------------------------------
# stimfeat — Contract B feature tables by set and model label. A model is a
# sidecar stem (<model>.meta.json); its tables are the feature files that
# resolve to it (clap_text -> clap_text_chunks.csv + clap_text_words.csv).
# ---------------------------------------------------------------------------

STIMFEAT_TREE = "stimuli_features"
TIMELINE = "timeline"               # the model label for psytwill's viewer
TIMELINE_TABLES = {"movies": "psytwill"}   # set -> dir of movies_* tables
ALL_MODELS = "allmodels"            # an image set's page over every model
TB_SET = "tb"                       # composed TB runs (workbench tb-timelines)
_STIMFEAT_NOT_SETS = ("figures", "psytwill", TB_SET)


def feature_models(d):
    """{model: [tables]} for one directory of Contract B feature tables."""
    models = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.name.endswith(FEATURE_EXTS):
            sc = find_sidecar(p)
            if sc is not None:
                models.setdefault(sc.name[: -len(".meta.json")], []).append(p)
    return models


def _extractor_of(d, model):
    try:
        return json.loads((d / f"{model}.meta.json").read_text()).get(
            "extractor") or "?"
    except (OSError, ValueError):
        return "?"


def stimfeat_sets(tree):
    """{set: directory} — every directory of feature tables under the tree
    (not _-prefixed staging, not the psytwill aggregates or figures), plus
    the composed TB tree."""
    sets = {}
    for d in sorted(p for p in tree.iterdir() if p.is_dir()):
        if d.name.startswith("_") or d.name in _STIMFEAT_NOT_SETS:
            continue
        if feature_models(d):
            sets[d.name] = d
    if (tree / TB_SET).is_dir():
        sets[TB_SET] = tree / TB_SET
    return sets


def _films(d):
    return sorted(p.name for p in d.iterdir()
                  if p.is_dir() and p.name != "viz" and feature_models(p))


def _stimfeat_listing(tree, sets):
    lines = []
    for name, d in sets.items():
        if name == TB_SET:
            subs = sorted(p.name for p in d.glob("sub-*") if p.is_dir())
            runs = sum(1 for _ in d.glob("sub-*/ses-*/*/features"))
            lines.append(f"{name:<12} composed runs: {len(subs)} subjects, "
                         f"{runs} runs  (mmmview stimfeat tb SUB SES RUN)")
            continue
        n = len(feature_models(d))
        extra = []
        films = _films(d)
        if films:
            extra.append(f"{len(films)} films (--film)")
        if name in TIMELINE_TABLES:
            extra.append(f"model '{TIMELINE}'")
        lines.append(f"{name:<12} {n} models"
                     + (f"  + {', '.join(extra)}" if extra else ""))
    return lines


def _model_listing(d, models=None):
    by = {}
    for m in feature_models(d) if models is None else models:
        by.setdefault(_extractor_of(d, m), []).append(m)
    return [f"{ex:<9} {' '.join(ms)}" for ex, ms in sorted(by.items())]


def _tb_label(run_dir):
    ents = parse_entities(run_dir.name)[0]
    return f"{ents.get('task', '?')}_run-{ents.get('run', '?')}"


def _stimfeat_tb(tb, rest, roots, opts, no_open):
    """tb [SUB [SES [RUN]]]: list down to the runs, then open the matched
    runs' timelines (RUN matches like any label: `enc` = every encoding
    run of the session, `encoding_run-02` = one)."""
    if len(rest) > 3:
        raise Unplaceable("tb takes SUB SES RUN at most")
    subs = sorted(p.name[4:] for p in tb.glob("sub-*") if p.is_dir())
    if not rest:
        for s in subs:
            n = sum(1 for _ in (tb / f"sub-{s}").glob("ses-*/*/features"))
            print(f"sub-{s}  {len(list((tb / f'sub-{s}').glob('ses-*')))} "
                  f"sessions, {n} runs")
        return 0
    sub = _bare_sub(rest[0])
    if sub not in subs:
        raise Unplaceable(f"no composed runs for sub-{sub}; subjects: "
                          + ", ".join(f"sub-{s}" for s in subs))
    sdir = tb / f"sub-{sub}"
    sess = sorted(p.name[4:] for p in sdir.glob("ses-*") if p.is_dir())
    if len(rest) == 1:
        for s in sess:
            runs = sorted(_tb_label(p) for p in (sdir / f"ses-{s}").iterdir()
                          if (p / "features").is_dir())
            print(f"sub-{sub} ses-{s}  {' '.join(runs)}")
        return 0
    ses = rest[1][4:] if rest[1].startswith("ses-") else rest[1]
    if ses not in sess:
        raise Unplaceable(f"no ses-{ses} for sub-{sub}; sessions: "
                          + ", ".join(sess))
    runs = {_tb_label(p): p for p in sorted((sdir / f"ses-{ses}").iterdir())
            if (p / "features").is_dir()}
    if len(rest) == 2:
        print(f"sub-{sub} ses-{ses}  {' '.join(runs)}")
        print(f"-- open: mmmview stimfeat tb {sub} {ses} RUN  (e.g. "
              f"{next(iter(runs), 'RUN')}, or a fragment such as enc)")
        return 0
    picked = match_label(rest[2], runs, "run")
    plans = [resolve(t, roots, opts) for r in picked
             for t in classify(runs[r])]
    return _render_and_open(plans, opts, no_open)


def stimfeat_main(argv):
    ap = argparse.ArgumentParser(
        prog="mmmview stimfeat",
        description="stimulus feature tables by set and model label: "
                    "list the sets, a set's models (by extractor), or open "
                    "a model's dashboard(s). `movies timeline` opens "
                    "psytwill's movies viewer; `tb SUB SES RUN` a composed "
                    "TB run's timeline.",
        epilog="labels match like mmmview glm's: exact, unique prefix, or "
               "substring (shared -> shared1000, clap -> every model "
               "containing clap); `all` and comma lists work.")
    ap.add_argument("set", nargs="?", help="stimulus set (shared1000, "
                    "twp1000, movie_cues, movies, tb, ...)")
    ap.add_argument("rest", nargs="*", help="MODEL; for tb: SUB SES RUN")
    ap.add_argument("--film", help="movies: a film's own tables")
    ap.add_argument("--grain", help="only tables whose name contains this "
                    "(chunks, words, frames, ...)")
    ap.add_argument("--tree", default=STIMFEAT_TREE,
                    help=f"tree under the derivatives root (default "
                         f"{STIMFEAT_TREE})")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    args = ap.parse_args(argv)

    # run inside a shared copy, it reads that copy, as a path argument does
    roots = roots_for(Path.cwd(), args.deriv_root)
    tree = roots.deriv / args.tree
    opts = Opts(force=args.force)
    try:
        if not tree.is_dir():
            raise Unplaceable(f"no feature tree at {tree}; pass --tree or "
                              "--deriv-root")
        sets = stimfeat_sets(tree)
        if not args.set:
            print("\n".join(_stimfeat_listing(tree, sets)))
            print(f"-- list a set's models: mmmview stimfeat SET  "
                  f"(source {tree})")
            return 0
        picked = match_label(args.set, sets, "stimulus set")
        if len(picked) != 1:
            raise Unplaceable(f"{args.set!r} names several sets "
                              f"({', '.join(picked)}); be more specific")
        name, d = picked[0], sets[picked[0]]
        if name == TB_SET:
            return _stimfeat_tb(d, args.rest, roots, opts, args.no_open)
        if len(args.rest) > 1:
            raise Unplaceable("one MODEL label per call (a comma list, a "
                              "fragment, or `all` selects several)")
        if args.film:
            films = match_label(args.film, _films(d), "film")
            if len(films) != 1:
                raise Unplaceable(f"{args.film!r} names several films "
                                  f"({', '.join(films)})")
            d = d / films[0]
        if not args.rest:
            print("\n".join(_model_listing(d)))
            if d == sets[name] and _films(d):
                print(f"-- {len(_films(d))} films carry their own tables: "
                      f"--film NAME")
            if d == sets[name] and name in TIMELINE_TABLES:
                print(f"-- the whole set in one viewer: mmmview stimfeat "
                      f"{name} {TIMELINE}")
            if image_set_target(d) is not None:
                print(f"-- every image model in one viewer: mmmview {d}")
            print(f"-- open one: mmmview stimfeat {name} MODEL")
            return 0
        if args.rest[0].lower() == TIMELINE and name in TIMELINE_TABLES:
            src = tree / TIMELINE_TABLES[name]
            plans = [resolve(_movies_target(src, source=src), roots, opts)]
            return _render_and_open(plans, opts, args.no_open)
        models = feature_models(d)
        try:
            chosen = match_label(args.rest[0], models, "model")
        except Unplaceable:
            films = _films(d) if d == sets[name] else []
            per_film = (sorted(feature_models(d / films[0])) if films
                        else [])
            if any(args.rest[0].lower() in m.lower() for m in per_film):
                raise Unplaceable(f"{args.rest[0]!r} is a per-film model in "
                                  f"{name}: add --film NAME (films: "
                                  f"mmmview stimfeat {name} --film ?)")
            raise
        tables = [p for m in chosen for p in models[m]]
        if args.grain:
            tables = [p for p in tables
                      if args.grain.lower() in p.name.lower()]
            if not tables:
                raise Unplaceable(f"no {args.rest[0]} table matches grain "
                                  f"{args.grain!r}")
        plans = [resolve(t, roots, opts) for p in tables
                 for t in classify(p)]
    except Unplaceable as exc:
        print(f"mmmview stimfeat: {exc}", file=sys.stderr)
        return EXIT_UNPLACEABLE
    return _render_and_open(plans, opts, args.no_open, index_features=True)


def timeline_target(path):
    """The film timeline for a stimulus set's own directory (movies/), whose
    tables are in a sibling directory, or None. Only `mmmview PATH` asks:
    under `mmmview serve` the directory stays a page of its films."""
    path = Path(os.path.abspath(path))
    if path.name not in TIMELINE_TABLES:
        return None
    src = path.parent / TIMELINE_TABLES[path.name]
    if not src.is_dir():
        return None
    target = _movies_target(src, source=path)
    return target if target.maps else None


def image_set_target(d):
    """Every viz2psy table of an image set as one dashboard (a model menu,
    and an image viewer with every model's panels), or None when *d* is not
    an image set with at least two. Like timeline_target, `mmmview serve`
    does not use it: the images are file:// links, which a served page
    cannot load."""
    d, tables = Path(d), []
    for m, found in feature_models(d).items():
        try:
            meta = json.loads((d / f"{m}.meta.json").read_text())
        except (OSError, ValueError):
            continue
        if (meta.get("extractor") == "viz2psy"
                and (meta.get("input") or {}).get("type") == "image_folder"):
            tables += found
    if len(tables) < 2:
        return None
    return Target("features", tables, {}, None, sidecar=find_sidecar(tables[0]),
                  extractor="viz2psy", source=d)


def ask_models(d):
    """List a directory's feature models, ask for one on the terminal, and
    return the chosen tables. [] when there are none or nothing is chosen."""
    models = {m: tables for m, tables in feature_models(d).items()
              if _extractor_of(d, m) in FEATURE_EXTRACTORS}
    if not models:
        return []
    for line in _model_listing(d, models):
        print(line)
    while True:
        try:
            answer = input("model to open (a name, part of one, or a comma "
                           "list; Enter for the file list): ").strip()
        except EOFError:
            print()
            return []
        if not answer:
            return []
        try:
            return [p for m in match_label(answer, models, "model")
                    for p in models[m]]
        except Unplaceable as exc:
            print(f"mmmview: {exc}", file=sys.stderr)


def check_main(argv):
    from resultsview import check as resultscheck
    return resultscheck.main(argv)


VERBS = {"serve": serve_main, "reap": reap_main, "glm": glm_main,
         "prf": prf_main, "stimfeat": stimfeat_main, "check": check_main}


def main(argv=None):
    # verb dispatch BEFORE argparse: `mmmview PATH` must keep parsing
    # exactly as it does today, so the parser never becomes subcommands
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in VERBS:
        return VERBS[argv[0]](argv[1:])

    ap = argparse.ArgumentParser(
        prog="mmmview", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, nargs="?",
                    help="a file or folder in the dataset (default: the "
                         "copy of the dataset you are in, else the "
                         "configured dataset)")
    ap.add_argument("--no-open", action="store_true",
                    help="build only; print the output path")
    ap.add_argument("--out-dir", help="override <sub-##>/viz/")
    ap.add_argument("--underlay", help="explicit NIfTI underlay (volume maps)")
    ap.add_argument("--mesh", help="explicit FreeSurfer mesh (surface maps)")
    ap.add_argument("--surf", default="inflated",
                    help="FreeSurfer mesh flavor when resolving by hemi- "
                         "(inflated, pial, white)")
    ap.add_argument("--r2-floor", type=float, default=R2_FLOOR_DEFAULT,
                    help="pRF maps are masked to R2 > this (percent)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even when the output is current")
    ap.add_argument("--deriv-root", help="override config derivatives root")
    ap.add_argument("--films-dir", help="movies tables: per-film media tree "
                    "(default: the movies/ directory beside the tables)")
    args = ap.parse_args(argv)

    live = not args.no_open and sys.stdin.isatty()
    if args.path is None:
        if not live:
            ap.error("a path is needed when there is no terminal or with "
                     "--no-open")
        try:
            args.path = default_root(args.deriv_root)
        except NoDataset as exc:
            print(f"mmmview: {exc}", file=sys.stderr)
            return EXIT_UNPLACEABLE
    refusal = sourcedata_refusal(args.path)
    if refusal:
        print(f"mmmview: {refusal}", file=sys.stderr)
        return EXIT_UNPLACEABLE

    opts = Opts(args.underlay, args.mesh, args.surf, args.r2_floor,
                args.out_dir, args.force, args.films_dir)
    roots = roots_for(args.path, args.deriv_root)
    try:
        why = (folder_note(args.path, roots) if args.path.is_dir()
               and not (args.underlay or args.mesh) else None)
        if why:
            raise Unplaceable(why)
        targets = classify(args.path)
        plans = [resolve(t, roots, opts) for t in targets]
    except Unplaceable as exc:
        # a FILE keeps the strict contract: exit 2, message naming the flag.
        # a DIRECTORY is total — what cannot be viewed is browsed instead.
        if not Path(args.path).is_dir():
            print(f"mmmview: cannot place {args.path}: {exc}", file=sys.stderr)
            return EXIT_UNPLACEABLE
        try:
            timeline = timeline_target(args.path)
            if timeline is not None:
                print("mmmview: the film timeline; for one model's tables: "
                      "mmmview stimfeat " + timeline.source.name)
                return _render_and_open([resolve(timeline, roots, opts)],
                                        opts, args.no_open)
            images = image_set_target(args.path)
            if images is not None:
                print(f"mmmview: all {len(images.maps)} image models; for one "
                      "model, or the text models: mmmview stimfeat "
                      + Path(os.path.abspath(args.path)).name + " MODEL")
                return _render_and_open([resolve(images, roots, opts)],
                                        opts, args.no_open)
            if not args.no_open and sys.stdin.isatty():
                tables = ask_models(Path(args.path))
                if tables:
                    plans = [resolve(t, roots, opts) for p in tables
                             for t in classify(p)]
                    return _render_and_open(plans, opts, args.no_open,
                                            index_features=True)
        except Unplaceable as why:
            exc = why
        except KeyboardInterrupt:
            print()
            return 130
        if live:
            return browse_live(args.path, roots, opts)
        print(f"mmmview: note: {exc}", file=sys.stderr)
        page = write_browse(Path(args.path), roots, opts)
        print(f"browse {page}")
        if not args.no_open:
            note = open_view(page)
            print(note if note else OPEN_HINT)
        return 0
    return _render_and_open(plans, opts, args.no_open)


def _render_and_open(plans, opts, no_open, index_features=False):
    """Build each plan, index the viz dirs they landed in, open the result.
    `index_features` also indexes feature dashboards (`mmmview stimfeat`
    collects a set's dashboards under one pulldown)."""
    outs = []
    for plan in plans:
        for m in plan.messages:
            print(f"mmmview: note: {m}", file=sys.stderr)
        if (plan.renderer in ("features", "movies")
                and (opts.force or (plan.shipped is None
                                    and not is_current(plan)))):
            print(f"building {plan.out}"
                  + (" (the full film set takes about 8 minutes on 4 cores)"
                     if plan.renderer == "movies" else ""), flush=True)
        try:
            out, built = render(plan, force=opts.force,
                                progress=sys.stderr.isatty())
        except RenderError as exc:
            print(f"mmmview: renderer failed for {plan.out.name}:\n{exc}",
                  file=sys.stderr)
            return EXIT_RENDER
        mb = out.stat().st_size / 1e6
        print(f"{'wrote' if built else 'current'} {out}  ({mb:.1f} MB, "
              f"{plan.renderer})")
        outs.append(out)

    # a viz dir holding several bundles gets a pulldown index; open that
    # (preselecting this run's first bundle) instead of "the first of N"
    index = None
    indexed = ("volume", "surface", "results") + (
        ("features",) if index_features else ())
    bundle_outs = [o for p, o in zip(plans, outs) if p.renderer in indexed]
    # a shipped view is opened where it is, and its folder is not written to
    for d in sorted({o.parent for p, o in zip(plans, outs)
                     if p.renderer in indexed and o == p.out}):
        got = write_index(d)
        if got:
            index = got
            print(f"index {got}")

    if not no_open and outs:
        if index:
            note = open_view(index, fragment=bundle_outs[0].name)
        else:
            if len(outs) > 1:
                print(f"opening the first of {len(outs)} outputs")
            note = open_view(outs[0])
        print(note if note else OPEN_HINT)
    return 0


# Bundles are rebuilt in place in the shared derivatives tree by whoever runs
# mmmview next; under the common umask 022 a rebuilt file is read-only to every
# other project member and their next rebuild fails with PermissionError.
GROUP_WRITABLE_UMASK = 0o002


def cli():
    """The installed ``mmmview`` command (pyproject ``[project.scripts]``).

    Sets the group-writable umask that bin/mmmview sets in the shell, then
    runs main(). Kept out of main() so tests calling main() leave the test
    process's umask alone.
    """
    os.umask(GROUP_WRITABLE_UMASK)
    return main()

