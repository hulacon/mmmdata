#!/usr/bin/env python3
"""MMMData registers for braintwill's encoding harness (``braintwill.encoding``).

braintwill must not know this dataset exists, so everything that resolves a path, a film
window or a session lives here, and braintwill is imported as a library. The harness scores
any feature set against a register's fixed responses by nested grouped CV and caches the
result by (feature-set content, register spec, subject); see braintwill's
``braintwill/encoding/`` for the method.

Registers:

  films   each subject's 46-film alignment pool from ``functional_space/films.py``: the
          cleaned grayordinate series (89,820 columns) over each film's window, z-scored per
          window; FIR delays, α grid, fold rule and band-weight search are functional-space's
          (``functional_space/encoding.py``), so the film path is a refactor of those
          encoders, not a redesign. Groups are films. **ses-23 and ses-26 never enter**: only
          ``role == "alignment"`` rows are read, and a row from a held-out session is an
          error even if a later table change gave it that role. Each showing's volumes (run,
          window, cleaned series) are read through mmmget (``film_volumes``: ``runs()``,
          ``select(trial_type="movie", buffer_s=6).windows()``, ``file()``) and must equal the
          window table's, which keeps the roles and showings and is what the key hashes.
          A film's frames are placed on the run as mmmget places them: its onset snaps to the
          nearest 0.5 s bin (``placed_onset``), and the register's key names the rule.
  tb-enc  each subject's TBencoding trials (ses-04–18) as GLMsingle TYPED betas on the same
          89,820 grayordinates, read through ``mmmget.betas(space="fsaverage6")``: fsaverage6
          cortex from the surface refit, subcortex from the MNI fit; the hippocampus has no TB
          betas, so its columns are invalid here.
          Betas are z-scored per column within each session; the six super-repeat images
          (shown in every session) are averaged within each session and the session's rows
          re-centred, so each contributes one
          row per session rather than the weight of ~14 ordinary items. Groups: an image, or
          a whole triplet for triplet mates (enCon 3), because TYPED leaks ~28 % of each
          neighbour into a beta and a leaked neighbour must not sit across a fold. Features
          are per image (one-frame stimuli): shared1000 EBind, or psytwill-space V + VL.
  tb-enc-ts  each subject's cleaned TBencoding time series (ses-04–18) on the films' grid,
          FIR delays and α grid, so TB and NAT are fitted the same way. Each run loses its
          first 7 volumes (their delay spans start before the run) and is z-scored per column;
          groups are sessions (repeats and triplet mates cross runs, not sessions). Features
          come from the run's composed tables under ``stimuli_features/tb/`` (run time,
          0.5 s grid): an ``onoff`` band (visual-on, audio-on, from the tables' NaN pattern)
          in every fit, then each band as a modulator — the feature minus its mean over the
          run's on-bins, times on, so off-bins are 0 by design.

Model spaces (``model-<name>``, tb-nat-encoding read (b)): one *2psy model of the films'
and the TB runs' shared visual and audio tables as one band, on films and on tb-enc-ts
alike. Features are modulators on both registers: each minus its mean over the run's (TB)
or the film window's (films) on-bins. A feature its store declares ``undefined`` in some
bins (a content gate: no face, unvoiced, near-black) is a nested gate: its value centred over
the bins where it is defined and 0 elsewhere, plus a ``<feature>:defined`` indicator, itself a
modulator of on; indicators that are zero or repeat another across the register's stimuli
are dropped (DECIDED 2026-10-15). ``undefinable`` values (a clip's trailing window) stay
undefined and ``binned`` averages the defined frames. TB fits also carry the ``onoff`` band; film fits do
not, because every film bin is on in both streams, so on/off is zero once centred. Both
registers fit model spaces in float64 with ``eigh`` (``MODEL_DTYPE``), so read (b) has one
solver on both sides.

Text model spaces (word2psy, the second pass; DECIDED 2026-10-19): the transcript words table
is stamped by word onset, not on the grid. A word belongs to the bin holding its onset, a bin's
value is the mean of its words' defined values, and word-on marks the bins holding a word
(``word_grid``). On TB the word is the trial's spoken word, so word-on is audio-on (checked per
run) and ``onoff`` already carries it. Speech comes and goes within a film, so films text fits
carry ``onoff`` = word-on, and so does the films ``onoff`` space, the baseline a films text
score is read above. Film tokens take their onsets from the ASR words (``film_word_onsets``).
Text models have no nested gates: at word grain their values are only ever missing (a word out
of a model's vocabulary), and a missing value stays undefined.

Joint spaces (``joint-<extractor>[+<extractor>]``, tb-nat-encoding read (c)): the model
spaces of each named extractor (``EXTRACTORS``; ``joint-top-…`` takes ``TOP_MODELS``, one model
per extractor), built per model exactly as above, fitted as
one kernel band per extractor (braintwill ``RidgeSpec.merge``): every model's columns are
weighted so it contributes the same kernel trace to its band whatever its width. TB fits also
carry ``onoff``, and films fits carry word-on whichever extractors they hold, so leaving
word2psy out removes word content, not speech presence. Leave-one-out spaces give each
extractor's unique R² by difference.

Rescue spaces (``rescue-<B>`` and ``rescue-<B>+<member>``, psytwill-space-next settle 2): a
reduced psytwill block's scores as band ``base``, alone or beside one member's model space
as a second band, so one member's unique variance is the difference of two cached scores.
``<B>`` is a block letter or a named projection ``<letter>.<tag>`` (``rescue-A.interp``), so
several fits of one block's stream are scored side by side (``rescue.py compare``).
The base is ``rescue.py project``'s projection of the reduced block's manifest; the member
must be one of the block's stream's ``MODEL_TABLES`` (V, A) or ``CHUNK_MODELS`` (L). On films
V and A's bands are window-centred modulators (as model spaces); L's base and member are
chunk-level, placed on the word grid beside a word-on band (``film_rescue_chunk_features``).
On tb-enc (V only, image-keyed as ``TB_SPACES``) both bands are raw per-image values. Their spec keeps per-group sums (``RESCUE_SPEC``), so ``rescue.py read``
bootstraps over groups without refitting.

Commonality spaces (``common-<arm>.<g>[+<g>...]``, mmmdata-agents model-readout settle 2b):
each non-empty subset of a declared arm's groups (``COMMON_ARMS``: an opaque model, named
members, timing/nuisance features), films only, one kernel band per group, per-group sums
kept. ``commonality.py`` reads the 2^k - 1 cached scores into unique and shared terms.

Stacked spaces (``stack-<arm>.<g>[+<g>...]`` and ``stack-<arm>.<g>/<band>``, the same arms
through braintwill's stacking engine, ``encoding.stack``, Lin et al. 2024): every source of
the arm is one member with its own one-band ridge (read (b)'s), and a space is a union of
members combined per column by convex weights. A group subset is the union of its groups'
sources; ``<g>/<band>`` is one source of a several-source group alone (its solo score, for
the dilution ratio). One ``stack`` job per subject fits every member once and scores every
uncached union from those fits, and each union is cached as its own unit, keyed by its own
members' content: a union's score depends on nothing else, so arms share the units they have
in common. The out-of-fold route (``--oof reuse|nested``) is part of the key and has no
default. Stacked fits score **only the films reliability mask's columns** (the columns
``commonality.py read`` reads): every column is fitted and weighted on its own, so the
restriction changes memory, not a column's score, and the mask's content is in the key, so
a cached score never covers fewer columns than the mask a read asks for.

Direction spaces (``dir-<B>.c<NNN>``, model-readout settle 3): component NNN of a psytwill
block's films projection (a ``block:<B>`` source's one column, placed and centred as that
source is), fitted alone as one band at read (b)'s spec by the **primal** route (braintwill
``RidgeSpec.primal``: the same estimator as the kernel fit, ``O(n p²)`` for its five FIR
columns). Films only; the films reliability mask's columns only, as stacked fits; no per-group
sums (settle 3 reads per-column R², and its null permutes labels without a refit). One
``directions`` job per subject and block builds the block's design and responses once and
caches each direction as its own unit, keyed by its own column's content.

Subspace spaces (``sub-<B>/<object>``, model-readout settle 3): one psytwill subspace object
of a block (``S``, ``U``, ``U:<member>`` or a draw, ``psytwill space subspaces``) on the films,
from ``rescue.py project --subspaces``'s table: its orthonormal coordinates (orthonormal on the
block's fit rows), placed as the block's own source is, fitted alone as one band by the
primal route at read (b)'s spec, keeping per-group sums (its read is a paired film
bootstrap). Films only; the films reliability mask's columns only. One ``subspaces`` job per subject and block loads the responses once and
caches each object as its own unit, keyed by its own columns' content, so a draw equal to
its parent (a side with exactly d dimensions) is one cached unit. The harness never
projects: every object's coordinates come from the table psytwill wrote.

Feature sets: for films, the per-stimulus caches ``functional_space/encoding.py cache``
writes (``<derivatives>/functional_space/features/<space>/``), only the register's films;
for tb-enc, the shared1000 image tables under ``<derivatives>/stimuli_features/``. Either
way their content hash is the cache key's feature half.

Scores go to ``<derivatives>/encoding_harness/register-<name>/spec-<hash>/features-<hash>/
sub-##/`` (``scores.npz`` + ``encoding.json``). A cached score is read back, never refit.

Verbs:

  plan         build one subject's register and report sizes, key and cache state
  score        nested-CV scores for one subject (cached)
  stack        one arm's stacked spaces for one subject, in one job (every uncached union)
  directions   one block's direction spaces for one subject, in one job (every uncached one)
  subspaces    one block's subspace objects for one subject, in one job (every uncached one)
  equivalence  refit one functional-space stimulus-route job's encoders through braintwill on
               that job's films and compare the fit diagnostics with the job's sidecar; also
               checks the design and responses equal ``encoding.film_design``'s exactly

Usage:
    python harness.py plan --space ebind --sub ##
    python harness.py score --space psytwill --sub ## --backend torch_cuda
    python harness.py score --register tb-enc --space psytwill --sub ##
    python harness.py plan --register tb-enc-ts --space ebind --sub ##
    python harness.py score --register films --space model-clip --sub ##
    python harness.py score --register tb-ret-ts --space model-fasttext --sub ##
    python harness.py score --register films --space rescue-V+clip --sub ##
    python harness.py stack --arm <arm> [<arm> ...] --sub ## --oof reuse
    python harness.py plan --space stack-<arm>.<group> --sub ## --oof reuse
    python harness.py directions --block L --sub ## [--components 0:64] --backend numpy
    python harness.py subspaces --block L.<tag> --sub ## [--objects S,U] --backend numpy
    python harness.py equivalence --space ebind --scenario primary --pct 0 --draw 0 --target ##
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# every Request reads the catalog, so a nightly rebuild's lock would end a long read (core.catalog)
os.environ.setdefault("MMMDATA_CATALOG_WAIT_S", "3600")

_REPO = Path(__file__).resolve().parents[2]
_FS = _REPO / "scripts" / "functional_space"
for _p in (_REPO / "src" / "python", _FS, Path(__file__).resolve().parent):  # film_events, control_draws
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _import_braintwill():
    """braintwill from the env, the sibling checkout, or ``$BRAINTWILL_SRC``; loud otherwise."""
    try:
        import braintwill.encoding  # noqa: F401
        return
    except ImportError:
        pass
    src = Path(os.environ.get("BRAINTWILL_SRC", _REPO.parent / "braintwill"))
    if not (src / "braintwill" / "encoding" / "__init__.py").exists():
        raise ImportError(f"braintwill.encoding not importable and no checkout at {src}; "
                          "set BRAINTWILL_SRC to the braintwill repository root")
    sys.path.insert(0, str(src))


_import_braintwill()

import encoding as fs_enc  # noqa: E402  functional_space/encoding.py: feature cache, settings
import films as fm  # noqa: E402
from encoding import FRAME_PLACEMENT, placed_end, placed_onset, placed_volume_starts  # noqa: E402,F401
from films import check_film_volumes, film_volumes  # noqa: E402,F401
from film_events import (CUT_CORPUS, CUT_RULE, CUT_SPACE, CUT_TABLE, FILM_ASR_WORDS,  # noqa: E402,F401
                         FILM_CHUNKS, FILM_TOKENS, _chars, event_bins, film_word_chunks,
                         film_word_onsets, film_wordless_chunks, load_cuts)
import grayordinates as go  # noqa: E402
from neuroimaging.constants import DEFAULT_VARIANT  # noqa: E402
from braintwill.encoding import (BandedRidge, EncodingSpec, FrameFeatures, RidgeSpec,  # noqa: E402
                                 ScoreCache, StackSpec, cache_key, feature_set_hash, fir_design,
                                 item_design, score, stack_score)

TREE = "encoding_harness"
#: Outer folds of the nested CV (DECIDED 2026-10-12, encoding-harness settle 1).
OUTER_FOLDS = 5


def film_spec(solver: str = "random_search", n_iter: int | None = None,
              solver_params: dict | None = None, dtype: str = "float32",
              group_sums: bool = False, merge: dict | None = None) -> EncodingSpec:
    """functional-space's encoder settings, wrapped in the outer CV.

    ``random_search`` with functional-space's ``N_ITER_BANDS`` is the default and the only
    setting the equivalence covers; ``hyper_gradient`` is opt-in for fits with many bands.
    ``solver_params`` go to himalaya verbatim (``TB_TS_SOLVER_PARAMS`` for tb-enc-ts);
    ``dtype`` is the fit's precision (``MODEL_DTYPE`` for model spaces); ``group_sums`` keeps
    per-held-out-group sums (rescue spaces); ``merge`` builds kernel bands from several design
    bands (joint spaces; braintwill ``RidgeSpec.merge``).
    """
    ridge = RidgeSpec(alphas=tuple(fs_enc.ALPHAS), inner_folds=fs_enc.N_FOLDS, solver=solver,
                      n_iter=fs_enc.N_ITER_BANDS if n_iter is None else n_iter, random_state=0,
                      solver_params=dict(solver_params or {}), dtype=dtype,
                      **({"merge": merge} if merge else {}))
    return EncodingSpec(ridge=ridge, outer_folds=OUTER_FOLDS, group_sums=group_sums)


class Paths:
    def __init__(self) -> None:
        p = fs_enc.Paths()
        self.derivatives = p.derivatives
        self.features = p.cache
        self.cleaned = go.tree_root(p.derivatives)
        self.stimfeat = p.derivatives / "stimuli_features"
        self.fit_corpora = p.fit_corpora
        self.out = p.derivatives / TREE
        self.controls = self.out / "controls"


# ---------------------------------------------------------------------------
# the films register
# ---------------------------------------------------------------------------

def alignment_rows(windows: pd.DataFrame, sub: str, films: list[str] | None = None) -> pd.DataFrame:
    """One subject's alignment-pool window rows (all of them, or the named films).

    The held-out sessions are refused here, not just filtered: a held-out row that reached
    this point with an alignment role would mean the role table changed under the harness.
    """
    rows = windows[(windows["sub"] == sub) & (windows["role"] == "alignment")]
    leaked = rows[rows["ses"].isin(fm.HELDOUT_SESSIONS)]
    if len(leaked):
        raise RuntimeError(f"sub-{sub}: {len(leaked)} alignment rows come from held-out sessions "
                           f"{sorted(set(leaked['ses']))}; the films register must never read them")
    if rows["stimulus_id"].duplicated().any():
        raise RuntimeError(f"sub-{sub}: an alignment film appears twice")
    if films is None:
        if rows["stimulus_id"].nunique() != fm.N_POOL:
            raise RuntimeError(f"sub-{sub}: {rows['stimulus_id'].nunique()} alignment films, "
                               f"expected the pool of {fm.N_POOL}")
        return rows
    missing = sorted(set(films) - set(rows["stimulus_id"]))
    if missing:
        raise RuntimeError(f"sub-{sub}: films not in the alignment pool: {missing}")
    return rows[rows["stimulus_id"].isin(films)]


#: The fMRIPrep tree the TB run handles come from: the default (``films.VARIANT`` for the films).
VARIANT = DEFAULT_VARIANT
#: mmmget.betas()'s key for the TB fits read. It names a GLMsingle tree, not an fMRIPrep one.
BETAS_VARIANT = "fmriprep"


def film_rows(windows: pd.DataFrame, sub: str, cleaned: Path, films: list[str] | None = None) -> pd.DataFrame:
    """One subject's alignment rows (``alignment_rows``) with their volumes through mmmget."""
    return film_volumes(alignment_rows(windows, sub, films), cleaned)


def trim_lead(rows: pd.DataFrame, lead_s: float, delays=fs_enc.DELAYS_TR) -> pd.DataFrame:
    """Each film window without its leading volumes whose FIR reads reach film time < ``lead_s``.

    A volume at film time ``a`` reads bins from ``a - max(delays) * TR`` (``window_bins``), so
    the volumes kept are those with ``a - max(delays) * TR >= lead_s``. Used when a source is
    undefined at each film's start by construction (a causal projection masks the first w/2 of
    each film), so every arm of a read drops the same volumes and stays paired. ``lead_s = 0``
    returns ``rows`` unchanged. A film left with no volume is an error.
    """
    if lead_s < 0:
        raise ValueError(f"lead trim {lead_s} s: must be >= 0")
    if lead_s == 0:
        return rows
    out = rows.copy()
    for i, r in zip(out.index, out.itertuples(index=False)):
        tr = float(r.repetition_time)
        reach = placed_volume_starts(r, tr) - max(delays) * tr
        k = int(np.searchsorted(reach, lead_s - 1e-6))
        if k >= int(r.n):
            raise RuntimeError(f"{r.stimulus_id}: a lead trim of {lead_s} s leaves no volume")
        out.at[i, "start"], out.at[i, "n"] = int(r.start) + k, int(r.n) - k
    return out


def trim_final_frame(rows: pd.DataFrame, delays=fs_enc.DELAYS_TR) -> pd.DataFrame:
    """Each film window without its trailing volumes whose FIR reads reach the film's final frame.

    The final frame is the bin holding the end of playback, from ``floor(play_s / FRAME_S) * FRAME_S``:
    usually a partial frame, which a block can leave unplaced (a projection's last row). A volume at
    film time ``a`` reads up to ``a - min(delays) * TR + TR`` (``window_bins``), so the volumes kept
    are those whose reads end at or before that bin's start. Like ``trim_lead`` it is applied to
    every arm of a read, so the arms stay paired. A film left with no volume is an error.
    """
    out = rows.copy()
    for i, r in zip(out.index, out.itertuples(index=False)):
        tr = float(r.repetition_time)
        last = np.floor(float(r.play_s) / fs_enc.FRAME_S - 1e-9) * fs_enc.FRAME_S
        reach = placed_volume_starts(r, tr) - min(delays) * tr + tr
        n = int(np.searchsorted(reach, last + 1e-6, side="right"))
        if n <= 0:
            raise RuntimeError(f"{r.stimulus_id}: trimming the final frame leaves no volume")
        out.at[i, "n"] = n
    return out


def frame_features(features_root: Path, space: str, ids) -> list[FrameFeatures]:
    out = []
    for sid in ids:
        f = fs_enc.load_features(fs_enc.cache_path(features_root, space, sid))
        out.append(FrameFeatures(f.stimulus_id, f.times, f.x, fs_enc.FRAME_S, f.bands))
    return out


def film_design(rows: pd.DataFrame, feats: dict[str, FrameFeatures], cleaned: Path, placed: bool = True):
    """FIR design, per-window z-scored responses and film groups, in row order."""
    x, bands = film_fir(rows, feats, placed)
    y, groups = film_responses(rows, cleaned)
    return x, y, groups, bands


def film_fir(rows: pd.DataFrame, feats: dict[str, FrameFeatures], placed: bool = True
             ) -> tuple[np.ndarray, dict]:
    """The FIR design alone, in row order (``film_design``'s x and bands).

    ``placed=False`` is the exact onset (``encoding.EXACT_ONSET``), the rule functional-space's routes
    were built with before 2026-12-16. Only the ``equivalence`` verb reads it; no score does.
    """
    xs, bands = [], None
    for r in rows.itertuples(index=False):
        tr = float(r.repetition_time)
        if placed:
            starts, end = placed_volume_starts(r, tr), placed_end(r.play_s)
        else:
            starts, end = fs_enc.film_volume_starts(r.onset, r.start, r.n, tr), r.play_s
        x, bands = fir_design(feats[r.stimulus_id], starts, tr, fs_enc.DELAYS_TR, end=end)
        xs.append(x)
    return np.concatenate(xs), bands


def film_responses(rows: pd.DataFrame, cleaned: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per-window z-scored responses and film groups, in row order (``film_design``'s y and groups)."""
    ys, groups, runs = [], [], {}
    for r in rows.itertuples(index=False):
        ys.append(fm.film_series(r, cleaned, runs))
        groups += [r.stimulus_id] * int(r.n)
    groups = np.array(groups)
    return fs_enc._zscore_film_windows(np.concatenate(ys), groups), groups


def response_provenance(windows: pd.DataFrame, cleaned: Path) -> dict:
    """What fixes the films register's responses, hashed.

    Every subject's alignment window rows (so one spec serves all subjects) and the cleaned
    series manifest rows they read (regime version, code version, creation time).
    """
    rows = windows[windows["role"] == "alignment"].sort_values(["sub", "stimulus_id"])
    cols = ["sub", "ses", "run", "stimulus_id", "onset", "play_s", "repetition_time", "start", "n",
            "series"]
    manifest = pd.read_csv(Path(cleaned) / "manifest.tsv", sep="\t", dtype=str)
    used = manifest[manifest["path"].isin(set(rows["series"]))]
    if len(used) != rows["series"].nunique():
        raise RuntimeError(f"{len(used)} manifest rows for {rows['series'].nunique()} series")
    used = used.sort_values("path")[["path", "regime", "regime_version", "code_version", "created"]]
    h = hashlib.sha256(rows[cols].to_csv(index=False).encode() + used.to_csv(index=False).encode())
    return {"windows_sha256": h.hexdigest(), "n_series": int(len(used)),
            "regime_versions": sorted(set(used["regime_version"])),
            "code_versions": sorted(set(used["code_version"]))}


def edge_trimmed(rows: pd.DataFrame, lead_s: float, final_frame: bool) -> pd.DataFrame:
    """``rows`` after the films edge trims (``trim_lead``, then ``trim_final_frame`` when set)."""
    rows = trim_lead(rows, lead_s)
    return trim_final_frame(rows) if final_frame else rows


def mark_edge_trims(register: dict, lead_s: float, final_frame: bool) -> dict:
    """``register`` recording the edge trims, only when set, so every untrimmed key is unchanged.
    ``Request`` (score) and ``cmd_stack`` both key through it, so the readers find a stacked unit."""
    register = dict(register)
    if lead_s > 0:
        register["lead_trim_s"] = lead_s
    if final_frame:
        register["trim_final_frame"] = True
    return register


def film_register(windows: pd.DataFrame, cleaned: Path, films: list[str]) -> dict:
    trs = sorted(set(windows.loc[windows["role"] == "alignment", "repetition_time"].astype(float)))
    if len(trs) != 1:
        raise RuntimeError(f"alignment windows have several TRs {trs}")
    n_columns = len(pd.read_csv(go.grayordinates_path(cleaned), sep="\t"))
    return {
        "name": "films", "design": "fir", "tr": trs[0], "frame_s": fs_enc.FRAME_S,
        "frame_placement": FRAME_PLACEMENT,
        "delays_tr": list(fs_enc.DELAYS_TR), "groups": "film",
        "responses": {"tree": str(Path(cleaned).name), "columns": "grayordinates",
                      "n_columns": n_columns, "standardize": "z-score per film window",
                      **response_provenance(windows, cleaned)},
        "heldout_sessions_excluded": list(fm.HELDOUT_SESSIONS),
        "films": sorted(films),
    }


def _git(repo: Path, paths: tuple[str, ...]) -> dict:
    """HEAD, and whether the paths this code runs from have uncommitted changes.

    Scoped to those paths: the checkouts are shared with other sessions, whose unrelated
    uncommitted files would otherwise mark every run dirty and make the flag meaningless.
    """
    def run(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    return {"head": run("rev-parse", "--short", "HEAD"), "dirty_paths": list(paths),
            "dirty": bool(run("status", "--porcelain", "--", *paths))}


def provenance(backend: str, seconds: dict) -> dict:
    import braintwill

    bt = Path(braintwill.__file__).resolve().parents[1]
    mmm = ("scripts/braintwill_encoding", "scripts/functional_space", "src/python/core",
           "src/python/mmmget",  # betas, film windows, series and *2psy stores are read through it
           "src/python/stimuli/film_words.py")  # film word timing, shared with mmmget
    return {"backend": backend, "seconds": seconds, "mmmdata": _git(_REPO, mmm),
            "braintwill": _git(bt, ("braintwill/encoding", "braintwill/ledger.py", "pyproject.toml")),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}


def _ensure_root(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dd = root / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({
            "Name": "encoding harness scores", "BIDSVersion": "1.10.0", "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "braintwill.encoding",
                             "Description": "nested grouped-CV banded ridge, per-column held-out R²; "
                                            "driver mmmdata scripts/braintwill_encoding/harness.py"}],
        }, indent=2) + "\n")


# ---------------------------------------------------------------------------
# the tb-enc register
# ---------------------------------------------------------------------------

TB_TREE = Path("functional_space") / "glmsingle_tb_fsaverage6"
TB_SESSIONS = tuple(f"{s:02d}" for s in range(4, 19))  # trial-based sessions (study design)
#: Image feature sets for tb-enc: Contract B tables for the shared1000 set, by band.
#: Image-keyed only, on purpose: the tb-enc mask (reliability.py tb, pair repeats) does not
#: cover auditory cortex, and which mask a word- or audio-keyed TB feature set should be read
#: through is an open decision (mmmdata-agents project-todos, "TB register: a mask for
#: auditory / word-keyed encoding questions"). Settle it before adding such a set here.
#: ``group`` sets are read through mmmget (``features(grain="item")``; mmmget-features settle 9A).
#: ``psytwill`` is a derived psytwill space, which mmmget does not serve (its decision F5,
#: 2026-12-03): it stays a direct read of the psytwill store.
TB_SPACES = {
    "ebind": {"group": "shared1000_ebind", "model": "ebind", "bands": {"ebind": r"^ebind_\d{4}$"}},
    "psytwill": {"parquet": "psytwill/shared1000_psytwill_space_features.parquet",
                 "bands": {"V": "pspace_v", "VL": "pspace_vl"}},
}


def tb_trials(derivatives: Path, bids_root: Path, sub: str) -> pd.DataFrame:
    """The subject's TBencoding trials in beta order, with each trial's shared1000 ``stimulus_id``."""
    d = Path(derivatives) / TB_TREE / f"sub-{sub}" / "enc"
    t = pd.read_csv(d / "trial_info.csv", dtype={"mmmId": str})
    ses = t["session"].str.removeprefix("ses-")
    if not ses.isin(TB_SESSIONS).all() or ses.isin(fm.HELDOUT_SESSIONS).any():
        raise RuntimeError(f"sub-{sub}: trials outside the trial-based sessions: {sorted(set(ses) - set(TB_SESSIONS))}")
    if not t.groupby(["session", "run"], sort=False)["onset"].apply(lambda o: o.is_monotonic_increasing).all():
        raise RuntimeError(f"sub-{sub}: trial_info is not in time order within runs")
    # Each trial's image by mmmget's registry rule for an ``image`` event (one registry row per
    # mmmId, loud otherwise; mmmget-features settle 9A).
    from mmmget.stimulus_features import resolve_events

    ids = resolve_events(t.assign(trial_type="image"), Path(bids_root), f"sub-{sub} {TB_TREE}/trial_info.csv")
    if not np.array_equal(ids["event_row"].to_numpy(), np.arange(len(t))):
        raise RuntimeError(f"sub-{sub}: {len(t) - len(ids)} trials have no shared1000 image")
    return t.assign(stimulus_id=ids["stimulus_id"].to_numpy())


def _same_trials(fit: pd.DataFrame, got: pd.DataFrame) -> bool:
    """The fit's trial table and mmmget's, column by column (numbers to 1e-9, text exactly)."""
    if list(got.columns) != list(fit.columns) or len(got) != len(fit):
        return False
    for c in fit.columns:
        a, b = fit[c].to_numpy(), got[c].to_numpy()
        if pd.api.types.is_numeric_dtype(fit[c]) and pd.api.types.is_numeric_dtype(got[c]):
            if not np.allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True):
                return False
        elif not (pd.Series(a).astype(str).to_numpy() == pd.Series(b).astype(str).to_numpy()).all():
            return False
    return True


def tb_betas(sub: str, trials: pd.DataFrame, table: pd.DataFrame, bids_root: Path | None = None) -> np.ndarray:
    """``(n_trials, n_grayordinates)`` TYPED betas through ``mmmget.betas(space="fsaverage6")``.

    The fsaverage6 betas are the grayordinates of ``table``: cortex from the surface refit,
    subcortex from the volume fit, hippocampus NaN (no TB fit). The runs are the trials'
    (session, run)s as ``mmmget.runs()`` handles, a QC-excluded one refused rather than dropped;
    the betas are the ``enc`` arm's, read on ``BETAS_VARIANT``, which mmmget records as non-standard
    until the nordic fit exists (its decision F8). mmmget's trial table must be ``trials``
    (``tb_trials``, from the fit's own ``trial_info.csv``, which ``tb_register`` hashes) row
    for row, so the key still names what is read.
    """
    import mmmget

    root = mmmget._config.bids_root(bids_root)
    handles = {(f"ses-{r.session}", f"run-{int(r.run):02d}"): r
               for r in mmmget.runs(subject=sub, task="TBencoding", variant=VARIANT,
                                    include_excluded=True, bids_root=root)}
    picked = []
    for ses, run in dict.fromkeys(zip(trials["session"], trials["run"])):
        h = handles.get((ses, run))
        if h is None:
            raise RuntimeError(f"sub-{sub} {ses} {run}: a fitted run that mmmget.runs() does not list")
        if h.excluded:
            raise RuntimeError(f"sub-{sub} {ses} {run} is QC-excluded ({h.qc_decision}); "
                               "tb-enc reads it, so decide before any score moves")
        picked.append(h)
    b = mmmget.betas(picked, space="fsaverage6", variant=BETAS_VARIANT, arm="enc", bids_root=root)
    if b.data.shape != (len(trials), len(table)):
        raise RuntimeError(f"sub-{sub}: betas {b.data.shape} for {len(trials)} trials x {len(table)} grayordinates")
    if not np.array_equal(b.trials["fit_trial"].to_numpy(), np.arange(len(trials))):
        raise RuntimeError(f"sub-{sub}: mmmget's betas are not in fit order")
    if not _same_trials(trials.reset_index(drop=True), b.trials[list(trials.columns)].reset_index(drop=True)):
        raise RuntimeError(f"sub-{sub}: mmmget's trial table differs from the fit's trial_info.csv")
    return b.data


def zscore_sessions(trials: pd.DataFrame, betas: np.ndarray) -> np.ndarray:
    """Each column z-scored over each session's trials (all of them, super repeats included)."""
    y = np.empty_like(betas)
    for _, idx in trials.groupby("session", sort=False).indices.items():
        blk = betas[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            y[idx] = (blk - blk.mean(0)) / blk.std(0)
    return y


def super_repeats(trials: pd.DataFrame) -> set:
    """The images shown in more than one session (the super repeats)."""
    n_ses = trials.groupby("stimulus_id")["session"].nunique()
    return set(n_ses[n_ses > 1].index)


def tb_rows(trials: pd.DataFrame, betas: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows, responses and groups for tb-enc (z-score per session, super repeats averaged per session)."""
    y = zscore_sessions(trials, betas)
    super_ids = super_repeats(trials)
    if trials.loc[~trials["stimulus_id"].isin(super_ids)].groupby("stimulus_id")["session"].nunique().max() != 1:
        raise RuntimeError("an ordinary item spans sessions")
    con = trials.groupby("stimulus_id")["enCon"].nunique()
    if (con > 1).any():
        raise RuntimeError(f"items with mixed enCon: {sorted(con[con > 1].index)[:3]}")
    group = trials["stimulus_id"].to_numpy(dtype=object).copy()
    trip = (trials["enCon"] == 3).to_numpy()
    sup = trials["stimulus_id"].isin(super_ids).to_numpy()
    group[trip & ~sup] = ("triplet:" + trials["session"] + ":"
                          + ((trials["pairId"] - 1) // 3).astype(int).astype(str))[trip & ~sup]
    group[trip & sup] = "triplet:super"
    sizes = pd.Series(trials.loc[trip & ~sup, "stimulus_id"].to_numpy()).groupby(group[trip & ~sup]).nunique()
    if not (sizes == 3).all():
        raise RuntimeError(f"triplet groups without exactly 3 images: {sizes[sizes != 3].to_dict()}")
    keep, ys, seen = [], [], {}
    for i, r in enumerate(trials.itertuples(index=False)):
        if r.stimulus_id not in super_ids:
            keep.append({"stimulus_id": r.stimulus_id, "session": r.session, "group": group[i], "n_trials": 1})
            ys.append(y[i])
        elif (r.stimulus_id, r.session) not in seen:
            sel = np.flatnonzero((trials["stimulus_id"] == r.stimulus_id).to_numpy()
                                 & (trials["session"] == r.session).to_numpy())
            seen[(r.stimulus_id, r.session)] = len(keep)
            keep.append({"stimulus_id": r.stimulus_id, "session": r.session, "group": group[i],
                         "n_trials": int(sel.size)})
            ys.append(y[sel].mean(axis=0))
    rows, out = pd.DataFrame(keep), np.stack(ys).astype(np.float64)
    # Averaging a session's super-repeat trials into one row each leaves that session's rows
    # off zero mean (by ~0.05–0.08 SD); re-centre them, so responses are zero-mean as the
    # no-intercept ridge and the band split assume. The per-session scale is kept.
    for _, idx in rows.groupby("session", sort=False).indices.items():
        out[idx] -= out[idx].mean(axis=0)
    return rows, out.astype(np.float32)


def image_features(stimfeat: Path, space: str) -> dict[str, FrameFeatures]:
    """One-frame features per shared1000 image, bands in ``TB_SPACES`` order."""
    import re

    spec = TB_SPACES[space]
    if "group" in spec:
        import mmmget

        _mmmget_store(stimfeat)
        df = mmmget.features(None, model=spec["model"], grain="item", stimulus_set="shared1000",
                             group=spec["group"]).reset_index()
        cols, bands = [], {}
        for band, pattern in spec["bands"].items():
            got = [c for c in df.columns if re.match(pattern, c)]
            if not got:
                raise KeyError(f"no column matches band {band!r}")
            bands[band] = slice(len(cols), len(cols) + len(got))
            cols += got
        wide = df.set_index("stimulus_id")[cols]
    else:
        long = pd.read_parquet(Path(stimfeat) / spec["parquet"], columns=["stimulus_id", "model", "feature", "value"])
        parts, bands, at = [], {}, 0
        for band, model in spec["bands"].items():
            w = long[long["model"] == model].pivot(index="stimulus_id", columns="feature", values="value")
            w = w[sorted(w.columns)]
            if w.empty:
                raise KeyError(f"no rows for model {model!r}")
            parts.append(w)
            bands[band] = slice(at, at + w.shape[1])
            at += w.shape[1]
        wide = pd.concat(parts, axis=1, join="outer")
    if wide.index.duplicated().any():
        raise RuntimeError(f"{space}: an image appears twice")
    x = wide.to_numpy(np.float32)
    return {sid: FrameFeatures(sid, [0.0], x[i:i + 1], 1.0, bands) for i, sid in enumerate(wide.index)}


def tb_register(derivatives: Path, subs=fm.SUBJECTS) -> dict:
    h = hashlib.sha256()
    for s in subs:
        d = Path(derivatives) / TB_TREE / f"sub-{s}" / "enc"
        for f in (d / "trial_info.csv", d / "run_metadata.json",
                  Path(derivatives) / "functional_space" / "glmsingle_tb_subcortex" / f"sub-{s}" / "enc"
                  / "subcortex_betas.json"):
            h.update(f.read_bytes())
    return {
        "name": "tb-enc", "design": "item", "rows": "TBencoding trials; super repeats averaged per session",
        "groups": "image; triplet mates (enCon 3) as one group",
        "standardize": "z-score per column per session over trials; rows re-centred per session after super averaging",
        "responses": {"betas": "GLMsingle TYPED betasmd", "columns": "grayordinates",
                      "cortex": str(TB_TREE), "subcortex": "functional_space/glmsingle_tb_subcortex",
                      "hippocampus": "none (invalid)", "metadata_sha256": h.hexdigest()},
        "sessions": list(TB_SESSIONS),
    }


# ---------------------------------------------------------------------------
# the tb-enc-ts register
# ---------------------------------------------------------------------------

TB_TS_TASK = "TBencoding"
#: Leading volumes dropped from every TB run: the longest delay's span of volume ``i`` starts
#: at ``(i - 7) * TR``, so the first 7 volumes have spans before the run started.
TB_TS_DROP = max(fs_enc.DELAYS_TR)
#: The on/off band's streams: each column is "this stream has a value in the bin", read from
#: the run's composed generic table (any model defined), so every feature space gets the same
#: on/off band.
TB_TS_ON = {"visual": "movies_frames", "audio": "movies_audio_frames"}
#: tb-ret-ts: the word-cued TBretrieval runs, where the TTS word plays alone (no image), so the
#: on/off band is audio-only and only audio spaces apply. No noise ceiling: a cue is one 4.5 s
#: slot and almost no word repeats (tb-nat-encoding log, 2026-10-18).
TB_RET_TASK = "TBretrieval"
TB_RET_CUE = "auditory"
TB_RET_ON = {"audio": "movies_audio_frames"}
#: Time-series TB registers: name -> (task, on/off streams, cue modality kept or None).
TS_REGISTERS = {"tb-enc-ts": (TB_TS_TASK, TB_TS_ON, None), "tb-ret-ts": (TB_RET_TASK, TB_RET_ON, TB_RET_CUE)}
#: Feature spaces for tb-enc-ts: band -> (composed table, model). A band's stream (and so the
#: on column it is modulated by) is the table's: ``audio`` in the name means audio.
#: himalaya's kernel decomposition for tb-enc-ts fits. float32 ``eigh`` on the GPU fails to
#: converge on every outer fold of a TB fit: a feature band's TB kernel is itself highly
#: rank-deficient (plausibly few distinct items per run held over several bins; unchecked), leaving thousands of
#: near-zero eigenvalues. SVD of the same PSD kernel is the same decomposition, computed more
#: stably, at ~40x the cost (a fit is ~25 min rather than ~1 on an A100).
TB_TS_SOLVER_PARAMS = {"diagonalize_method": "svd"}
TB_TS_SPACES = {
    "ebind": {"ebind": ("movies_frames", "ebind")},
    "psytwill": {"V": ("movies_psytwill_space_frames", "pspace_v"),
                 "A": ("movies_psytwill_space_audio_frames", "pspace_a"),
                 "VL": ("movies_psytwill_space_frames", "pspace_vl")},
}


# ---------------------------------------------------------------------------
# model spaces: one *2psy model per space, on films and tb-enc-ts (tb-nat-encoding read (b))
# ---------------------------------------------------------------------------

MODEL_PREFIX = "model-"
#: The read-(b) models: numeric models in both the films' and the TB runs' composed visual
#: and audio tables. Left out: film-only models (motion, conversation, speech_rate), the
#: string ``caption``, and ``speech_emotion`` (no comparable TB counterpart). The text
#: models are the second pass (module docstring).
TEXT_TABLE = "movies_transcript_words"
#: A text table's stamp: rows carry a word's ``onset``, not a grid time.
WORD_STAMP = "onset"
#: Text features left out on every register. ``wordform_n_phonemes`` is undefined for a word
#: missing from the pronouncing dictionary; on films such words can hold every on-bin of a
#: volume/delay span, which ``binned`` refuses. Length and syllables carry nearly the same.
TEXT_DROPPED = frozenset({"wordform_n_phonemes"})
MODEL_TABLES = {
    "movies_frames": ("aesthetics", "clip", "depth", "dinov2", "ebind", "emonet", "faces", "gist",
                      "llstat", "places", "resmem", "saliency", "yolo"),
    "movies_audio_frames": ("clap", "ebind_audio", "egemaps", "loudness", "music_emotion", "onsets",
                            "pitch", "psychoacoustic", "rhythm", "sound_events", "spectral", "speech",
                            "timbre", "tonal"),
    TEXT_TABLE: ("fasttext", "gpt2_surprisal", "lexical_norms", "word2vec", "wordform"),
}
MODEL_SPACES = {f"{MODEL_PREFIX}{m}": (t, m) for t, ms in MODEL_TABLES.items() for m in ms}
TB_TS_SPACES.update({name: {m: (t, m)} for name, (t, m) in MODEL_SPACES.items()})
#: The model whose films table gives each film's grid length (a text table has no grid).
FILM_GRID_MODEL = ("movies_frames", "llstat")
#: Read (a): the ``onoff`` band alone. On tb-enc-ts it is visual-on and audio-on; on films it is
#: word-on (every film bin is on in both streams, so those columns are zero once centred, but
#: speech is not), the baseline a films text score is read above. Fitted at read (b)'s spec,
#: so a model's R² above on/off compares two fits of one solver.
ONOFF_SPACE = "onoff"
TB_TS_SPACES[ONOFF_SPACE] = {}
#: The TTS voice of each TB word as its own band: one column per voice, a centred modulator
#: of audio-on, read from the run's events (``voice``). A word's audio-on bin is the 0.5 s bin
#: holding its ``onset_actual``; a run where the two disagree is refused.
VOICE_SPACE = "voice"
VOICES = ("echo", "nova", "onyx", "shimmer")
TB_TS_SPACES[VOICE_SPACE] = {}
#: tb-ret-ts's spaces: onoff, voice, and the audio and text model spaces.
RET_SPACES = {ONOFF_SPACE, VOICE_SPACE} | {n for n, (t, _) in MODEL_SPACES.items()
                                           if t in ("movies_audio_frames", TEXT_TABLE)}
#: Read (c)'s extractor bands: each extractor's read-(b) models as one kernel band. places is
#: left out of viz2psy on both registers (its films fits carry a one-film artifact; DECIDED in
#: tb-nat-encoding, 2026-10-18).
EXTRACTORS = {"viz2psy": tuple(m for m in MODEL_TABLES["movies_frames"] if m != "places"),
              "aud2psy": MODEL_TABLES["movies_audio_frames"],
              "word2psy": MODEL_TABLES[TEXT_TABLE]}
JOINT_PREFIX = "joint-"
#: The reduced read (c) (tb-nat-encoding DECIDED 2026-10-20): each extractor's one model with the
#: highest whole-brain films R² (99th percentile) in read (b) and the text pass. One model per
#: band, so the band weights the random search tunes are per model, not shared by an extractor.
TOP_MODELS = {"viz2psy": ("ebind",), "aud2psy": ("ebind_audio",), "word2psy": ("fasttext",)}
TOP_PREFIX = f"{JOINT_PREFIX}top-"
_THREE = ("viz2psy", "aud2psy", "word2psy")
_LEAVE_ONE_OUT = tuple(tuple(e for e in _THREE if e != x) for x in reversed(_THREE))
#: A joint space's kernel bands, extractor → its models. The first read (c) (viz2psy + aud2psy,
#: and each alone); the text pass's three-extractor fit and its two leave-one-outs that hold
#: word2psy (leaving word2psy out is the first fit); the reduced fit and its leave-one-outs.
JOINT_SPACES = {f"{JOINT_PREFIX}{'+'.join(c)}": {e: EXTRACTORS[e] for e in c} for c in (
    ("viz2psy", "aud2psy"), ("viz2psy",), ("aud2psy",),
    _THREE, ("viz2psy", "word2psy"), ("aud2psy", "word2psy"))}
JOINT_SPACES.update({f"{TOP_PREFIX}{'+'.join(c)}": {e: TOP_MODELS[e] for e in c}
                     for c in (_THREE, *_LEAVE_ONE_OUT)})
TB_TS_SPACES.update({name: {m: MODEL_SPACES[f"{MODEL_PREFIX}{m}"] for ms in bands.values() for m in ms}
                     for name, bands in JOINT_SPACES.items()})


JOINT_WEIGHTING = "each model's columns 1/sqrt(width) after standardization (equal kernel trace per model)"


def joint_merge(space: str) -> dict[str, tuple[str, ...]]:
    """A joint space's kernel bands: extractor → its models, in band order."""
    return dict(JOINT_SPACES[space])


def film_word_on_space(space: str) -> bool:
    """Films spaces that carry word-on as band ``onoff``: the onoff space, the text model
    spaces, and every joint space (tb-nat-encoding DECIDED 2026-10-19)."""
    return (space == ONOFF_SPACE or space in JOINT_SPACES
            or (space in MODEL_SPACES and MODEL_SPACES[space][0] == TEXT_TABLE))


#: Model-space fits on both registers: float64 ``eigh``. TB kernels defeat float32 ``eigh``
#: (``TB_TS_SOLVER_PARAMS``); float64 ``eigh`` is the same decomposition at ~1/30 the cost of
#: SVD (DECIDED 2026-10-15, so read (b) is one solver on both registers).
MODEL_DTYPE = "float64"
#: Alphas scored per batch: float64 over all ~83k columns and the 25-α grid at once asks the
#: GPU for ~28 GB per block. Batching changes memory, not results (columns and alphas are
#: scored independently).
MODEL_SOLVER_PARAMS = {"n_alphas_batch": 5}


def model_spec(solver: str = "random_search", n_iter: int | None = None,
               group_sums: bool = False, merge: dict | None = None) -> EncodingSpec:
    """The read-(b) spec: one for both registers (a one-band film fit uses the same
    eigenvalue solver settings). Joint spaces add their ``merge``."""
    return film_spec(solver, n_iter, MODEL_SOLVER_PARAMS, dtype=MODEL_DTYPE, group_sums=group_sums,
                     merge=merge)


def declared_undefined(stimfeat: Path) -> dict[str, set[str]]:
    """Features each model's store declares ``undefined`` (a content gate), from the films'
    store metadata; the TB tables are composed from the same extractors' stores. The text
    table is skipped: its ``undefined`` declarations are about chunk aggregates, and a word
    row's nulls are all ``missing``."""
    mf = _mmmget_store(stimfeat)
    out: dict[str, set[str]] = {}
    for table in MODEL_TABLES:
        if table == TEXT_TABLE:
            continue
        meta, _ = mf.sidecar(table)
        for model, nulls in meta["model_nulls"].items():
            out[model] = {f for f, v in nulls.items() if v.get("means") == "undefined"}
    return out


def gated_modulators(w: pd.DataFrame, on: np.ndarray, gated: set[str], name: str = ""
                     ) -> tuple[np.ndarray, list[str]]:
    """Modulators of one model, gated features nested (module docstring).

    Columns: every feature in ``w``'s order (ungated: ``modulators``; gated: value minus its
    mean over the on-bins where it is defined, 0 elsewhere), then one ``<feature>:defined``
    indicator per gated feature (defined minus its mean over on-bins, 0 where off). A gated
    feature defined nowhere in this stimulus gives a 0 value column.
    """
    f = w.to_numpy(np.float64)
    cols = list(w.columns)
    g = np.array([c in gated for c in cols], bool)
    out = np.zeros_like(f)
    if (~g).any():
        out[:, ~g] = modulators(f[:, ~g], on, name)
    if not g.any():
        return out, cols
    fg = f[:, g]
    if np.isfinite(fg[~on]).any():
        raise RuntimeError(f"{name}: defined values in bins where its stream is off")
    d = np.isfinite(fg) & on[:, None]
    n = d.sum(axis=0)
    mean = np.where(n > 0, np.where(d, fg, 0.0).sum(axis=0) / np.maximum(n, 1), 0.0)
    out[:, g] = np.where(d, fg - mean, 0.0)
    ind = np.where(on[:, None], d - d[on].mean(axis=0), 0.0)
    return np.concatenate([out, ind], axis=1), cols + [f"{c}:defined" for c, k in zip(cols, g) if k]


def prune_indicators(feats: dict[str, FrameFeatures], band: str, names: list[str]
                     ) -> tuple[dict[str, FrameFeatures], dict]:
    """Drop ``:defined`` columns of ``band`` that are 0, or equal an earlier one, on every stimulus."""
    sl = next(iter(feats.values())).bands[band]
    x = np.concatenate([f.x[:, sl] for f in feats.values()])
    keep, kept, dropped = np.ones(len(names), bool), [], {"zero": [], "duplicate": {}}
    for j, nm in enumerate(names):
        if not nm.endswith(":defined"):
            continue
        col = x[:, j]
        if not np.any(col):
            keep[j] = False
            dropped["zero"].append(nm)
            continue
        twin = next((k for k in kept if np.array_equal(x[:, k], col)), None)
        if twin is not None:
            keep[j] = False
            dropped["duplicate"][nm] = names[twin]
        else:
            kept.append(j)
    if keep.all():
        return feats, {"indicators": [names[k] for k in kept], "dropped": dropped}
    out = {}
    for sid, f in feats.items():
        full = np.ones(f.x.shape[1], bool)
        full[sl] = keep
        bands, at = {}, 0
        for b, s_ in f.bands.items():
            w_ = int(full[s_].sum())
            bands[b] = slice(at, at + w_)
            at += w_
        out[sid] = FrameFeatures(f.stimulus_id, f.times, f.x[:, full], f.frame_s, bands)
    return out, {"indicators": [names[k] for k in kept], "dropped": dropped}


def infer_stamp(times: np.ndarray, window: float = fs_enc.FRAME_S) -> str:
    """``start`` or ``center``: which point of its bin a store's grid time stamps."""
    frac = np.round(np.mod(np.asarray(times, float), window) / window, 6) % 1.0
    if np.all(frac == 0.0):
        return "start"
    if np.all(frac == 0.5):
        return "center"
    raise RuntimeError(f"times are neither bin starts nor bin centres on the {window} s grid")


def window_bins(volume_starts: np.ndarray, tr: float, n_bins: int, delays=fs_enc.DELAYS_TR) -> np.ndarray:
    """Bins (by start) that a window's FIR spans read: ``[first − max(d)·TR, last − min(d)·TR + TR)``."""
    lo = volume_starts[0] - max(delays) * tr
    hi = volume_starts[-1] - min(delays) * tr + tr
    t = np.arange(n_bins) * fs_enc.FRAME_S
    return (t >= lo - 1e-6) & (t < hi - 1e-6)


def film_model_features(long: pd.DataFrame, rows: pd.DataFrame, model: str, gated: set[str]
                        ) -> tuple[dict[str, FrameFeatures], list[str]]:
    """One model's frames per window film, each feature centred over the window's bins.

    ``long`` is the store table's rows for ``model`` and the window films. A film's grid is
    its own (bins ``0 … max``); the window's bins are the ones its FIR spans read, and every
    film bin is on (both streams, every film), so the modulator is the feature minus its
    window mean; gated features are nested (``gated_modulators``). Other undefined values stay
    undefined (``binned`` averages defined frames).
    """
    stamp = infer_stamp(long["time"].to_numpy())
    out, names = {}, None
    for r in rows.itertuples(index=False):
        d = long[long["stimulus_id"] == r.stimulus_id]
        if d.empty:
            raise RuntimeError(f"{model}: no rows for film {r.stimulus_id}")
        start = d["time"].to_numpy(float) - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)
        n_bins = int(np.rint(start.max() / fs_enc.FRAME_S)) + 1
        w = grid_wide(d, model, stamp, n_bins)
        present = np.unique(np.rint(start / fs_enc.FRAME_S).astype(int))
        if present.size != n_bins:  # a bin may hold only NaN values, but it must have rows
            raise RuntimeError(f"{model} {r.stimulus_id}: {n_bins - present.size} grid bins with no row")
        tr = float(r.repetition_time)
        on = window_bins(placed_volume_starts(r, tr), tr, n_bins)
        x, nm = gated_modulators(w.where(pd.Series(on, index=w.index), np.nan), on, gated,
                                 f"{r.stimulus_id} {model}")
        if names is not None and nm != names:
            raise RuntimeError(f"{model} {r.stimulus_id}: features differ from the first film's")
        names = nm
        out[r.stimulus_id] = FrameFeatures(r.stimulus_id, np.arange(n_bins) * fs_enc.FRAME_S,
                                           x, fs_enc.FRAME_S, {model: slice(0, x.shape[1])})
    return out, names


def _mmmget_store(stimfeat: Path):
    """mmmget's feature-store module, once its store is checked to be ``<stimfeat>/psytwill``.

    The harness reads the *2psy stores through mmmget (mmmget-features settle 9A), which finds
    its store from the mmmdata config; ``stimfeat`` still locates what mmmget does not serve
    (derived psytwill spaces, composed run tables, cuts, ASR words). Two different stores
    would mix sources silently, so that is an error.
    """
    from mmmget import stimulus_features as mf

    want, have = (Path(stimfeat) / "psytwill").resolve(), mf.store_dir().resolve()
    if have != want:
        raise RuntimeError(f"mmmget's feature store is {have}, but the harness reads {want}; set "
                           "[mmmget] stimulus_features_dir (or paths.output_dir) to match")
    return mf


def store_long(stimfeat: Path, table: str, model: str, ids=None, coords=("time",)) -> pd.DataFrame:
    """One model's rows of store group ``table`` (for ``ids``, or every stimulus):
    ``stimulus_id``, ``coords``, ``model``, ``feature``, ``value``.

    Read through ``mmmget.features(grain="item", layout="long")``: the store's own rows, so a
    row the store does not hold stays absent (``word_grid`` reads row presence as word-on). A
    model the group does not carry is an error; so is a repeated (stimulus, coordinate,
    feature) row, which the old direct read let ``grid_wide`` pool when the copies agreed.
    """
    import mmmget

    _mmmget_store(stimfeat)
    try:
        long = mmmget.features(None if ids is None else sorted(set(ids)), model=model, grain="item",
                               stimulus_set=table.split("_", 1)[0], group=table, layout="long")
    except LookupError as exc:
        raise RuntimeError(f"{table}: no rows for model {model!r} ({exc})") from None
    except ValueError as exc:
        if "more than one row" in str(exc):
            raise RuntimeError(f"{model}: a stimulus repeats a feature in {table} ({exc})") from None
        raise
    cols = ["stimulus_id", *coords, "model", "feature", "value"]
    missing = [c for c in coords if c not in long.columns]
    if missing and not long.empty:
        raise RuntimeError(f"{table} {model}: the store rows carry no coordinate {missing}")
    return long.assign(model=model).reindex(columns=cols)


def load_model_long(stimfeat: Path, table: str, model: str, rows: pd.DataFrame) -> pd.DataFrame:
    """One model's store rows for the window films."""
    return store_long(stimfeat, table, model, rows["stimulus_id"])


def load_film_model(stimfeat: Path, rows: pd.DataFrame, space: str
                    ) -> tuple[dict[str, FrameFeatures], list[str]]:
    table, model = MODEL_SPACES[space]
    long = load_model_long(stimfeat, table, model, rows)
    return film_model_features(long, rows, model, declared_undefined(stimfeat).get(model, set()))


def load_film_source(stimfeat: Path, rows: pd.DataFrame, model: str, feature: str | None = None
                     ) -> tuple[dict[str, FrameFeatures], list[str]]:
    """An arm's model source per window film: a read-(b) or film-only model, all its features
    or ``feature`` alone, under band ``<model>`` or ``<model>.<feature>``."""
    long = load_model_long(stimfeat, source_model_table(model, model), model, rows)
    band = model
    if feature is not None:
        have = sorted(long["feature"].unique())
        if feature not in have:
            raise ValueError(f"{model}: no feature {feature!r} in the store (features: {have})")
        long, band = long[long["feature"] == feature], f"{model}.{feature}"
    feats, names = film_model_features(long, rows, model, declared_undefined(stimfeat).get(model, set()))
    if band != model:
        feats = {sid: FrameFeatures(f.stimulus_id, f.times, f.x, f.frame_s, {band: f.bands[model]})
                 for sid, f in feats.items()}
    return feats, names


def fit_corpus_long(fit_corpora: Path, model: str, ids) -> tuple[pd.DataFrame, set[str], str]:
    """A fit-corpus model's rows for films ``ids`` (long: ``stimulus_id``, ``time``, ``model``,
    ``feature``, ``value``), the features its sidecars declare ``undefined``, and its dir.
    Every film's file and sidecar must exist, and every sidecar must declare the same nulls."""
    spec = FIT_CORPUS_FILM_MODELS[model]
    root = Path(fit_corpora) / spec["dir"]
    parts, gated = [], None
    for sid in sorted(set(ids)):
        csv, meta = root / sid / f"{model}_frames.csv", root / sid / f"{model}.meta.json"
        if not csv.exists() or not meta.exists():
            raise FileNotFoundError(f"{model}: {csv if not csv.exists() else meta} is missing")
        nulls = json.loads(meta.read_text())["models"][model].get("nulls", {})
        g = {f for f, v in nulls.items() if v.get("means") == "undefined"}
        if gated is not None and g != gated:
            raise RuntimeError(f"{model} {sid}: declares other undefined features than the first film")
        gated = g
        w = pd.read_csv(csv)
        if set(w["stimulus_id"].astype(str)) != {sid}:
            raise RuntimeError(f"{csv}: holds other stimuli than {sid!r}")
        parts.append(w.melt(id_vars=["stimulus_id", "time"], var_name="feature", value_name="value"))
    long = pd.concat(parts, ignore_index=True).assign(model=model)
    return long[["stimulus_id", "time", "model", "feature", "value"]], gated, str(root)


def load_fit_corpus_source(fit_corpora: Path, rows: pd.DataFrame, model: str, band: str | None
                           ) -> tuple[dict[str, FrameFeatures], dict]:
    """A fit-corpus model's arm source per window film (``FIT_CORPUS_FILM_MODELS``): its gated
    values without indicators (``band`` None) or its one gate indicator (``band`` ``gate``)."""
    spec = FIT_CORPUS_FILM_MODELS[model]
    if band not in (None, FIT_CORPUS_GATE):
        raise ValueError(f"model:{model}.{band}: a fit-corpus model offers model:{model} or "
                         f"model:{model}.{FIT_CORPUS_GATE}")
    long, gated, root = fit_corpus_long(fit_corpora, model, rows["stimulus_id"])
    if spec["gate"] not in gated:
        raise RuntimeError(f"{model}: gate feature {spec['gate']!r} is not declared undefined")
    feats, names = film_model_features(long, rows, model, gated)
    if band is None:
        keep = [j for j, n in enumerate(names) if not n.endswith(":defined")]
        name = model
    else:
        keep = [names.index(f"{spec['gate']}:defined")]
        name = f"{model}.{FIT_CORPUS_GATE}"
    out = {sid: FrameFeatures(f.stimulus_id, f.times, f.x[:, keep], f.frame_s, {name: slice(0, len(keep))})
           for sid, f in feats.items()}
    return out, {"source": root, "features": [names[j] for j in keep], "gate": spec["gate"]}


def film_text_source(stimfeat: Path, rows: pd.DataFrame, model: str, feature: str | None,
                     onsets: pd.DataFrame, grid: dict[str, int]) -> tuple[dict[str, FrameFeatures], dict]:
    """A text model's arm source per window film (``load_film_text``'s placement), all its
    features or ``feature`` alone, under band ``<model>`` or ``<model>.<feature>``."""
    feats, names = load_film_text(stimfeat, rows, model, onsets, grid)
    if feature is None:
        return feats, {"placement": "word grid at token onsets, centred over word-on bins", "features": names}
    if feature not in names:
        raise ValueError(f"{model}: no feature {feature!r} in the store (features: {names})")
    j, band = names.index(feature), f"{model}.{feature}"
    out = {sid: FrameFeatures(f.stimulus_id, f.times, f.x[:, [j]], f.frame_s, {band: slice(0, 1)})
           for sid, f in feats.items()}
    return out, {"placement": "word grid at token onsets, centred over word-on bins", "features": [feature]}


def stack_bands(parts: list[dict[str, FrameFeatures]]) -> dict[str, FrameFeatures]:
    """Per stimulus, several feature sets' bands side by side, in ``parts`` order.

    Every part must hold the same stimuli on the same frame grid; band names must not repeat.
    """
    out = {}
    for sid in parts[0]:
        fs = [p.get(sid) for p in parts]
        if any(f is None for f in fs):
            raise RuntimeError(f"{sid}: missing from some of the stacked feature sets")
        if any(f.times.shape != fs[0].times.shape or not np.allclose(f.times, fs[0].times) for f in fs):
            raise RuntimeError(f"{sid}: stacked feature sets are on different frame grids "
                               f"({sorted({f.times.size for f in fs})} frames)")
        bands, at = {}, 0
        for f in fs:
            for b, sl in f.bands.items():
                if b in bands:
                    raise RuntimeError(f"{sid}: band {b!r} appears twice")
                bands[b] = slice(at + sl.start, at + sl.stop)
            at += f.x.shape[1]
        out[sid] = FrameFeatures(sid, fs[0].times, np.concatenate([f.x for f in fs], axis=1),
                                 fs[0].frame_s, bands)
    if any(set(p) != set(out) for p in parts):
        raise RuntimeError("stacked feature sets hold different stimuli")
    return out


def film_grid(stimfeat: Path, rows: pd.DataFrame) -> dict[str, int]:
    """Each window film's grid length in bins, from ``FILM_GRID_MODEL``'s films table (the grid
    every films model space of the film is on; ``stack_bands`` refuses any other)."""
    table, model = FILM_GRID_MODEL
    long = store_long(stimfeat, table, model, rows["stimulus_id"])
    stamp = infer_stamp(long["time"].to_numpy())
    start = long["time"].to_numpy(float) - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)
    last = pd.Series(start).groupby(long["stimulus_id"].to_numpy()).max()
    missing = sorted(set(rows["stimulus_id"]) - set(last.index))
    if missing:
        raise RuntimeError(f"{model}: no rows for films {missing}")
    return {sid: int(np.rint(v / fs_enc.FRAME_S)) + 1 for sid, v in last.items()}


def _window_on(r, n_bins: int) -> np.ndarray:
    tr = float(r.repetition_time)
    return window_bins(placed_volume_starts(r, tr), tr, n_bins)


def film_word_on(onsets: pd.DataFrame, rows: pd.DataFrame, grid: dict[str, int]
                 ) -> dict[str, FrameFeatures]:
    """Band ``onoff`` of a films text, onoff or joint fit: one column, word-on (1 in the
    window's bins holding a word onset, 0 elsewhere; a film with no speech is all 0)."""
    out = {}
    for r in rows.itertuples(index=False):
        n = grid[r.stimulus_id]
        on = event_bins(onsets.loc[onsets["stimulus_id"] == r.stimulus_id, "onset"].to_numpy(float),
                        n, fs_enc.FRAME_S, f"{r.stimulus_id} word onsets")
        on &= _window_on(r, n)
        out[r.stimulus_id] = FrameFeatures(r.stimulus_id, np.arange(n) * fs_enc.FRAME_S,
                                           on[:, None].astype(np.float64), fs_enc.FRAME_S,
                                           {ONOFF_SPACE: slice(0, 1)})
    return out


def film_cuts(cuts: pd.DataFrame, rows: pd.DataFrame, grid: dict[str, int]) -> dict[str, FrameFeatures]:
    """Band ``cuts``: one column, 1 in the window's bins holding an accepted shot cut, 0
    elsewhere. A window film absent from the cut table is an error, not a film without cuts:
    the table lists every film its detectors read (all 60), so absence means a different set."""
    have = set(cuts["stimulus_id"])
    missing = sorted(set(rows["stimulus_id"]) - have)
    if missing:
        raise RuntimeError(f"cut table holds no cuts for films {missing}")
    out = {}
    for r in rows.itertuples(index=False):
        n = grid[r.stimulus_id]
        b = cuts.loc[cuts["stimulus_id"] == r.stimulus_id, "bin"].to_numpy(int)
        if b.min() < 0 or b.max() >= n:
            raise RuntimeError(f"{r.stimulus_id}: cuts outside the film's {n} bins")
        on = np.zeros(n, bool)
        on[b] = True
        on &= _window_on(r, n)
        out[r.stimulus_id] = FrameFeatures(r.stimulus_id, np.arange(n) * fs_enc.FRAME_S,
                                           on[:, None].astype(np.float64), fs_enc.FRAME_S,
                                           {CUT_SPACE: slice(0, 1)})
    return out


def text_modulators(f: np.ndarray, on: np.ndarray) -> np.ndarray:
    """A films text band: each feature minus its mean over the on-bins where it is defined,
    0 off; a missing value stays undefined, so does a feature defined at no on-bin of the
    film. No on-bin (no word in the window) is all 0: the stream is off."""
    out = np.zeros_like(f, dtype=np.float64)
    if not on.any():
        return out
    with warnings.catch_warnings():  # a feature defined at no on-bin: its mean is NaN, by design
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(f[on], axis=0)
    out[on] = f[on] - mean
    return out


def film_text_features(long: pd.DataFrame, onsets: pd.DataFrame, rows: pd.DataFrame, model: str,
                       grid: dict[str, int]) -> tuple[dict[str, FrameFeatures], list[str]]:
    """One text model's frames per window film (``word_grid`` on the token onsets), centred
    over the window's word-on bins (``text_modulators``)."""
    long = long.merge(onsets[["stimulus_id", "word_idx", "onset"]], on=["stimulus_id", "word_idx"],
                      how="left", validate="many_to_one")
    if long["onset"].isna().any():
        raise RuntimeError(f"{model}: {int(long['onset'].isna().sum())} rows match no film token")
    names = sorted(long["feature"].unique())
    out = {}
    for r in rows.itertuples(index=False):
        n = grid[r.stimulus_id]
        w, word_on = word_grid(long[long["stimulus_id"] == r.stimulus_id], model, n, names)
        on = word_on & _window_on(r, n)
        x = text_modulators(w.to_numpy(np.float64), on)
        out[r.stimulus_id] = FrameFeatures(r.stimulus_id, np.arange(n) * fs_enc.FRAME_S, x,
                                           fs_enc.FRAME_S, {model: slice(0, x.shape[1])})
    return out, names


def load_film_text(stimfeat: Path, rows: pd.DataFrame, model: str, onsets: pd.DataFrame,
                   grid: dict[str, int]) -> tuple[dict[str, FrameFeatures], list[str]]:
    # Every film's rows, then the window's: a film with no speech has none, which an id-filtered
    # mmmget read refuses.
    long = store_long(stimfeat, TEXT_TABLE, model, coords=("chunk_idx", "word_idx"))
    long = long[long["stimulus_id"].isin(set(rows["stimulus_id"])) & ~long["feature"].isin(TEXT_DROPPED)]
    for sid in rows["stimulus_id"]:  # a film with no speech has no rows; one with speech has them all
        if long["stimulus_id"].eq(sid).any() != onsets["stimulus_id"].eq(sid).any():
            raise RuntimeError(f"{model} {sid}: store rows and film tokens disagree on whether it has words")
    return film_text_features(long, onsets, rows, model, grid)


# ---------------------------------------------------------------------------
# rescue spaces: a reduced block alone, or beside one member (psytwill-space-next settle 2)
# ---------------------------------------------------------------------------

RESCUE_PREFIX = "rescue-"
#: A block's members' film stream: the composed table its member models come from. L's is the
#: chunk table (its fit rows are transcript chunks), so an L rescue is placed on the word grid
#: (``film_rescue_chunk_features``).
RESCUE_FILM_TABLE = {"V": "movies_frames", "A": "movies_audio_frames", "L": "movies_transcript_chunks"}
#: A chunk table's models an L rescue may add, each at the grain the block was fit at: release
#: 0.1.0's L_v0.4 members. They are not ``MODEL_TABLES`` models: read (b)'s text spaces are the
#: word table's word-grain models, a different feature of the same name.
CHUNK_MODELS = {"movies_transcript_chunks": (
    "clap_text", "clip_text", "ebind_text", "emotion", "fasttext", "gpt2_surprisal", "interaction",
    "lexical_norms", "minilm", "readability", "sentiment", "word2vec", "wordform")}
#: Store features that are bookkeeping, never a model's feature (psytwill ``store``'s
#: ``RESERVED_FEATURE_SUFFIXES``): e.g. ``fasttext_n_pooled``, the tokens a chunk mean pooled.
BOOKKEEPING_SUFFIXES = ("_n_pooled",)
#: Blocks scored on tb-enc: image-keyed only, for the reason at ``TB_SPACES``.
RESCUE_TB_BLOCKS = ("V",)
#: The shared1000 image table a V member is read from on tb-enc.
RESCUE_TB_TABLE = "shared1000_image"
#: Where ``rescue.py project`` writes a reduced block's scores, under the harness tree.
RESCUE_PROJECTION = Path("rescue") / "projection"
#: Register corpus -> the projection's corpus label (``rescue.py project --corpus``).
RESCUE_CORPUS = {"films": "movies", "tb-enc": "shared1000"}
#: A named projection of a block: ``<B>.<tag>``, so several fits of one block's stream (e.g.
#: label-selected arms) are scored side by side. The tag names the projection file only.
RESCUE_TAG = re.compile(r"[a-z0-9][a-z0-9_-]*")
#: Blocks ``rescue.py project`` can project onto the films, and the films store table each
#: one's members come from. Every block here is a rescue block and a ``block:<B>`` arm source
#: (model-readout R12). L's fit rows are transcript chunks (key ``stimulus_id,chunk_idx``), so
#: its projection is chunk-keyed and is placed on the word grid (``film_block_words``); V's and
#: A's are frame-keyed (``film_block_frames``).
#: D (motion) is projectable and scored as a block source, frame-keyed like V, but no rescue test
#: reads its members, so it is not in ``RESCUE_FILM_TABLE``.
BLOCK_FILM_TABLE = {**RESCUE_FILM_TABLE, "D": "movies_frames"}
#: Blocks whose projection rows are transcript chunks, not frames.
CHUNK_BLOCKS = ("L",)


def rescue_stream(block: str, streams=RESCUE_FILM_TABLE) -> str:
    """A rescue block name's stream letter: ``V`` -> ``V``, ``A.interp`` -> ``A``. Loud on a bad
    name. ``streams`` names the blocks allowed (``block_stream``: every projectable block)."""
    stream, dot, tag = block.partition(".")
    if stream not in streams:
        raise ValueError(f"block {block!r}: {stream!r} is not one of {sorted(streams)}")
    if dot and not RESCUE_TAG.fullmatch(tag):
        raise ValueError(f"block {block!r}: tag {tag!r} must match {RESCUE_TAG.pattern}")
    return stream


def block_stream(block: str) -> str:
    """``rescue_stream`` over every block a films projection exists for (``BLOCK_FILM_TABLE``)."""
    return rescue_stream(block, BLOCK_FILM_TABLE)


def parse_rescue(space: str) -> tuple[str, str | None]:
    """``rescue-<B>`` -> (B, None); ``rescue-<B>+<member>`` -> (B, member), where B is a block
    letter or a named projection ``<letter>.<tag>``. Loud on anything else."""
    if not space.startswith(RESCUE_PREFIX):
        raise ValueError(f"{space!r} is not a rescue space")
    block, _, member = space[len(RESCUE_PREFIX):].partition("+")
    try:
        table = RESCUE_FILM_TABLE[rescue_stream(block)]
    except ValueError as exc:
        raise ValueError(f"{space}: {exc}") from None
    if not member:
        if "+" in space:
            raise ValueError(f"{space}: no member after '+'")
        return block, None
    models = rescue_models(table)
    if member not in models:
        raise ValueError(f"{space}: {member!r} is not a model of {table} ({', '.join(models)})")
    return block, member


def rescue_models(table: str) -> tuple[str, ...]:
    """The models a rescue on ``table`` may add: a chunk table's L members, or a frame table's
    read-(b) models."""
    return CHUNK_MODELS.get(table) or MODEL_TABLES[table]


def load_chunk_member(stimfeat: Path, table: str, member: str, rows: pd.DataFrame) -> pd.DataFrame:
    """One chunk-level model's films rows, wide: ``stimulus_id``, ``chunk_idx`` and its features
    (bookkeeping features dropped), one row per chunk. A repeated chunk/feature row, or a
    window film with no rows while the projection has some, is an error downstream
    (``film_block_words``)."""
    src = Path(stimfeat) / "psytwill" / f"{table}_features.parquet"
    long = store_long(stimfeat, table, member, coords=("chunk_idx",))
    long = long[long["stimulus_id"].isin(set(rows["stimulus_id"]))]
    if long.empty:
        raise RuntimeError(f"{src}: no rows for model {member!r} in the window films")
    long = long[~long["feature"].str.endswith(BOOKKEEPING_SUFFIXES)]
    if long.duplicated(["stimulus_id", "chunk_idx", "feature"]).any():
        raise RuntimeError(f"{member}: a chunk repeats a feature in {src}")
    wide = long.pivot(index=["stimulus_id", "chunk_idx"], columns="feature", values="value")
    wide = wide[sorted(wide.columns)].reset_index()
    return wide.assign(chunk_idx=wide["chunk_idx"].astype(np.int64))


def rescue_projection(out: Path, block: str, corpus: str) -> Path:
    return Path(out) / RESCUE_PROJECTION / f"{corpus}_{block}.parquet"


def read_projection(path: Path) -> pd.DataFrame:
    """A ``rescue.py project`` table; missing is an error naming the verb that writes it."""
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing; run rescue.py project (or released) for this block and corpus")
    side = Path(path).with_suffix(".json")
    if not side.exists():
        raise SystemExit(f"{side} is missing: a projection without its sidecar has no provenance")
    w = pd.read_parquet(path)
    if "time" in w.columns:  # `psytwill space project` writes its keys as strings
        w = w.assign(time=w["time"].astype(np.float64))
    if "chunk_idx" in w.columns:
        w = w.assign(chunk_idx=w["chunk_idx"].astype(np.int64))
    return w


def film_rescue_features(base: pd.DataFrame, rows: pd.DataFrame, member_long: pd.DataFrame | None,
                         member: str | None, gated: set[str]) -> tuple[dict[str, FrameFeatures], list[str]]:
    """Per window film: band ``base`` (the projection), then the member's band if any.

    Each band is centred over the film window's bins and 0 outside them (``gated_modulators``),
    on the base table's grid, so the base band is identical with or without a member. Every
    window bin must have a row in each table; a member's rows past the base grid are outside
    every window and are dropped.
    """
    comps = [c for c in base.columns if c not in ("stimulus_id", "time")]
    out, names = {}, None
    for r in rows.itertuples(index=False):
        b = base[base["stimulus_id"] == r.stimulus_id]
        if b.empty:
            raise RuntimeError(f"base: no rows for film {r.stimulus_id}")
        bins = np.rint(b["time"].to_numpy(float) / fs_enc.FRAME_S).astype(int)
        if np.abs(bins * fs_enc.FRAME_S - b["time"].to_numpy(float)).max() > 1e-6:
            raise RuntimeError(f"base {r.stimulus_id}: times are not bin starts on the {fs_enc.FRAME_S} s grid")
        n_bins = int(bins.max()) + 1
        tr = float(r.repetition_time)
        on = window_bins(placed_volume_starts(r, tr), tr, n_bins)
        lost = sorted(set(np.flatnonzero(on)) - set(bins))
        if lost:
            raise RuntimeError(f"base {r.stimulus_id}: {len(lost)} window bins have no row")
        wb = pd.DataFrame(b[comps].to_numpy(np.float64), index=bins, columns=comps).reindex(range(n_bins))
        xb, _ = gated_modulators(wb.where(pd.Series(on, index=wb.index), np.nan), on, set(),
                                 f"{r.stimulus_id} base")
        blocks, bands = [xb], {"base": slice(0, xb.shape[1])}
        nm = []
        if member is not None:
            d = member_long[member_long["stimulus_id"] == r.stimulus_id]
            if d.empty:
                raise RuntimeError(f"{member}: no rows for film {r.stimulus_id}")
            stamp = infer_stamp(d["time"].to_numpy())
            start = d["time"].to_numpy(float) - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)
            mb = np.rint(start / fs_enc.FRAME_S).astype(int)
            lost = sorted(set(np.flatnonzero(on)) - set(mb))
            if lost:
                raise RuntimeError(f"{member} {r.stimulus_id}: {len(lost)} window bins have no row")
            w = grid_wide(d[mb < n_bins], member, stamp, n_bins)
            xm, nm = gated_modulators(w.where(pd.Series(on, index=w.index), np.nan), on, gated,
                                      f"{r.stimulus_id} {member}")
            blocks.append(xm)
            bands[member] = slice(xb.shape[1], xb.shape[1] + xm.shape[1])
        if names is not None and nm != names:
            raise RuntimeError(f"{member} {r.stimulus_id}: features differ from the first film's")
        names = nm
        out[r.stimulus_id] = FrameFeatures(r.stimulus_id, np.arange(n_bins) * fs_enc.FRAME_S,
                                           np.concatenate(blocks, axis=1), fs_enc.FRAME_S, bands)
    return out, names


def image_rescue_features(base: pd.DataFrame, member_long: pd.DataFrame | None, member: str | None
                          ) -> dict[str, FrameFeatures]:
    """Per image: band ``base`` (raw projection scores), then the member's raw features, as
    ``image_features`` does for ``TB_SPACES``. An undefined value or an unmatched image is an
    error: a one-frame stimulus has no defined frame to average over."""
    if base["stimulus_id"].duplicated().any():
        raise RuntimeError("base: an image appears twice")
    comps = [c for c in base.columns if c != "stimulus_id"]
    wide, bands = base.set_index("stimulus_id")[comps], {"base": slice(0, len(comps))}
    if member is not None:
        w = member_long[member_long["model"] == member].pivot(index="stimulus_id", columns="feature",
                                                              values="value")
        if w.empty:
            raise KeyError(f"no rows for model {member!r}")
        if set(w.index) != set(wide.index):
            raise RuntimeError(f"{member}: {len(set(w.index) ^ set(wide.index))} images differ from the base's")
        wide = wide.join(w[sorted(w.columns)], how="inner")
        bands[member] = slice(len(comps), wide.shape[1])
    x = wide.to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise RuntimeError(f"rescue {member or 'base'}: {int((~np.isfinite(x)).sum())} undefined image values")
    return {sid: FrameFeatures(sid, [0.0], x[i:i + 1], 1.0, bands) for i, sid in enumerate(wide.index)}


def film_rescue_chunk_features(base: pd.DataFrame, tokens: pd.DataFrame, rows: pd.DataFrame,
                               grid: dict[str, int], member_wide: pd.DataFrame | None = None,
                               member: str | None = None, wordless: pd.DataFrame | None = None
                               ) -> tuple[dict[str, FrameFeatures], list[str]]:
    """A chunk-keyed block's rescue (L) per window film: band ``onoff`` (word-on), band
    ``base`` (the projection), then the member's band if any (psytwill-space-next DECIDED
    2026-10-23: L enters film encoding as centred modulators × a speech-on band).

    The base and the member are placed alike, on the word grid (``film_block_words``: each
    token takes its chunk's values, centred over the window's word-on bins, 0 elsewhere), so
    the ``onoff`` and ``base`` bands are identical with or without a member, and ΔR² is the
    member's modulators alone. Word-on marks the bins holding a token onset, the same bins
    the modulators are defined on. ``tokens`` is ``film_word_chunks``'s table; ``wordless``
    (``film_wordless_chunks``) drops the chunks no token can place, from both tables.
    """
    parts = [film_word_on(tokens, rows, grid),
             film_block_words(base, tokens, rows, grid, "base", wordless)]
    names: list[str] = []
    if member is not None:
        if member in ("base", ONOFF_SPACE):
            raise ValueError(f"member {member!r} collides with a fixed band name")
        parts.append(film_block_words(member_wide, tokens, rows, grid, member, wordless))
        names = [c for c in member_wide.columns if c not in ("stimulus_id", "chunk_idx")]
    return stack_bands(parts), names


# ---------------------------------------------------------------------------
# commonality arms (mmmdata-agents model-readout settle 2b)
# ---------------------------------------------------------------------------

COMMON_PREFIX = "common-"
COMMON_ARM_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
COMMON_GROUP_NAME = re.compile(r"[a-z][a-z0-9_]*")
#: A commonality arm: named groups of sources, in group order. Every non-empty subset of an
#: arm's groups is its own films space, ``common-<arm>.<g>+<g>`` (groups in arm order), fitted
#: at read (b)'s solver with per-group sums and **one kernel band per group** (braintwill
#: ``RidgeSpec.merge``: each source in a group contributes the same kernel trace, as in joint
#: spaces). A group's columns are built the same way in every subset that holds it, so the
#: subsets differ only in which groups enter. ``commonality.py`` reads the 2^k - 1 cached scores
#: into commonality terms; the harness fits each subset on its own and partitions nothing.
#:
#: Sources:
#:
#: - ``model:<m>`` a read-(b) model space (``MODEL_TABLES``; a text model is placed on the word
#:   grid, as films text spaces are), a film-only model (``FILM_ONLY_MODELS``,
#:   ``FILM_TEXT_ONLY_MODELS``), or a fit-corpus model (``FIT_CORPUS_FILM_MODELS``);
#: - ``model:<m>.<feature>`` one feature of such a model, alone (e.g. word rate,
#:   ``speech_rate.speech_rate_words``);
#: - ``cache:<space>.<band>`` one band of a functional-space feature cache
#:   (``encoding.FEATURE_SPACES``, e.g. ``vgg19.conv4_3``);
#: - ``word-on`` the films' word-on band (``film_word_on``);
#: - ``cuts`` the films' shot-cut band (``film_cuts``);
#: - ``ctrl:<pool>.<set>`` a control set as one member, and ``ctrl:<pool>.<set>.d<NNN>`` draw NNN
#:   of its matched-subspace control (``control_draws.py`` writes both; ``film_ctrl_features``);
#: - ``block:<B>`` a psytwill block's scores on the films, ``rescue.py project --corpus movies``'s
#:   (or, for a released block, ``rescue.py released``'s) table for block ``<B>`` (a letter of ``BLOCK_FILM_TABLE`` or ``<letter>.<tag>``), every
#:   component. V and A are frame-keyed (``film_block_frames``); L is chunk-keyed and placed on
#:   the word grid (``film_block_words``).
#:
#: An arm named ``<arm>@d<NNN>`` is ``<arm>`` with its one ``ctrl:<pool>.<set>`` source replaced
#: by draw NNN, so each draw's unions are spaces of their own (``harness.py stack --draws``).
#:
#: Model, cache and V/A block sources are centred modulators over the film window's bins, 0
#: outside them, as model spaces are; an L block source is one over the window's word-on bins,
#: as films text spaces are. ``word-on`` and ``cuts`` are event indicators (1 in the window's bins
#: holding an event, 0 elsewhere).
#:
#: ``dev`` arms exist to build and check designs before the real groups are fixed. Their group
#: membership is a placeholder, not a decision, and their scores are not results.
#: Film-only models offered as arm sources, never as read-(b) spaces (they have no TB
#: counterpart; ``MODEL_TABLES``): model -> its films store table.
FILM_ONLY_MODELS = {"motion": "movies_frames", "moten": "movies_frames",
                    "conversation": "movies_audio_frames", "speech_rate": "movies_audio_frames"}
#: Film models an arm reads from a psytwill fit-corpus screen, not the store: candidates a
#: release did not take, so the store does not carry them (mmmdata-agents space-query step 2).
#: model -> ``dir`` (under the fit corpora, holding ``<film>/<model>_frames.csv`` and
#: ``<model>.meta.json`` per film, the extractor's own run output) and ``gate`` (the feature
#: whose ``undefined`` rows are exactly the run's content gate, e.g. not speech).
#:
#: Their gate is a band of its own. ``model:<m>`` is the gated values, nested as in model
#: spaces but **without** ``:defined`` indicators; ``model:<m>.gate`` is one column, the gate
#: feature's indicator. So presence and content can sit in different groups: a speech-on band
#: in a shared baseline, and the phone shares above it. Twenty-one near-copies of one gate would
#: otherwise ride in with the content.
FIT_CORPUS_FILM_MODELS = {"phonetics": {"dir": "c2-screen/films", "gate": "phonetics_rate"}}
FIT_CORPUS_GATE = "gate"
#: Word-table models an arm may name that are not read-(b) text spaces (no TB counterpart).
#: Every text source (these and ``MODEL_TABLES[TEXT_TABLE]``) is placed as films text spaces
#: are: on the word grid at token onsets, centred over the window's word-on bins, 0 off, a
#: missing value left undefined, no indicators (word-on is its own source, ``word-on``).
FILM_TEXT_ONLY_MODELS = ("lexical_norms_experiential",)
CTRL_SOURCE = re.compile(r"ctrl:([a-z0-9][a-z0-9_-]*)\.([a-z0-9][a-z0-9_-]*)(?:\.d(\d{3}))?")
#: ``<arm>@d<NNN>``: the arm with its control set replaced by draw NNN.
DRAW_ARM = re.compile(r"(.+)@d(\d{3})")

COMMON_ARMS: dict[str, dict[str, tuple[str, ...]]] = {
    # model-readout pilot shape (opaque / named / timing), membership provisional until
    # psytwill-space 0.2.0 fixes its members and the strict/learned split.
    "dev-vgg19": {
        "opaque": ("cache:vgg19.conv4_3",),
        "named": ("model:faces", "model:depth"),
        "timing": ("word-on", "model:onsets", "model:loudness", "model:llstat"),
    },
    # model-readout 2(b)'s decisive shape: the nameable set as one member (control_draws.py's
    # dev pool on release 0.1.0); `stack --draws` reads its matched-subspace control.
    "dev-vgg19-ctrl": {
        "opaque": ("cache:vgg19.conv4_3",),
        "nameable": ("ctrl:dev-v010.nameable",),
    },
    # psytwill-space brain floor (psytwill-space-next step-5 spec §2, S3 (a)): psytwill V + A
    # against the modality-matched EBind pair, one kernel band per group, so the floor's two
    # arms are the subsets common-pspace-floor.v+a and .ebind+ebind_audio of one arm, scored on
    # one spec and paired in one bootstrap. The blocks are release 0.2.1's V and A projected by
    # `rescue.py project --block V.f021` and `--block A.f021 --causal` (S1: causal A on brain reads).
    "pspace-floor": {
        "v": ("block:V.f021",),
        "a": ("block:A.f021",),
        "ebind": ("model:ebind",),
        "ebind_audio": ("model:ebind_audio",),
    },
    # psytwill-space-next step-5 spec §3 (frontier arms) and §6 (banding), on release 0.2.1, read
    # through the stacking engine (S4). Every A source is store-centred here: the block is
    # `rescue.py project --block A.f021-centred` (no --causal), so P, P-interp, P-embed, E+ and
    # the draws share one alignment. P vs E+ vs P-embed in one arm:
    "pspace-frontier": {
        "p": ("block:V.f021", "block:A.f021-centred"),
        "e": ("model:ebind", "model:ebind_audio"),
        "embed": ("ctrl:r021.fr-embed",),
    },
    # P-interp (one control set: `stack --draws` reads its matched-subspace draws) against E+,
    # one arm per sibling set of control_draws.py's r021 pool.
    **{f"pspace-fr-{s}": {"e": ("model:ebind", "model:ebind_audio"), "n": (f"ctrl:r021.fr-{s}",)}
       for s in ("nameable", "noprobe", "strict")},
    # Banding: P's blocks against the same members as separately stacked sources, each in its
    # fit-time coordinates (r021's one-member sets).
    "pspace-banding": {
        "blocks": ("block:V.f021", "block:A.f021-centred"),
        "members": tuple(f"ctrl:r021.m-{m}" for m in (
            "clip", "depth", "dinov2", "ebind", "emonet", "faces_extent", "faces_layout", "gist", "llstat",
            "resmem", "saliency", "clap", "conversation", "ebind_audio", "egemaps", "loudness",
            "music_emotion", "onsets", "pitch", "psychoacoustic", "rhythm", "speech", "speech_emotion",
            "speech_rate", "timbre", "tonal")),
    },
}

#: The 0.3.0 frontier and banding arms (psytwill-space-0.3.0-build, the E3 standard reads): the
#: ``pspace-`` arms' shapes on release 0.3.0. The blocks are the released store tables at the film
#: grain's K (``rescue.py released``), so an arm reads the coordinates a store user gets. D (motion)
#: enters two arms only: the P blocks with D beside them, and the nameable set with D's two
#: nameable members (``r030``'s ``fr-nameable-d``).
PSPACE030_P = ("block:V.f030", "block:A.f030-centred")
PSPACE030_MEMBERS = ("clip", "depth", "dinov2", "ebind", "emonet", "gist", "llstat", "saliency",
                     "clap", "conversation", "ebind_audio", "egemaps", "music_emotion", "onsets", "pitch",
                     "psychoacoustic", "rhythm", "speech", "speech_rate", "timbre", "tonal")
COMMON_ARMS.update({
    "pspace030-frontier": {"p": PSPACE030_P, "e": ("model:ebind", "model:ebind_audio"),
                           "embed": ("ctrl:r030.fr-embed",)},
    **{f"pspace030-fr-{s}": {"e": ("model:ebind", "model:ebind_audio"), "n": (f"ctrl:r030.fr-{s}",)}
       for s in ("nameable", "noprobe", "strict", "nameable-d")},
    "pspace030-banding": {"blocks": PSPACE030_P,
                          "members": tuple(f"ctrl:r030.m-{m}" for m in PSPACE030_MEMBERS)},
    "pspace030-pd": {"p": PSPACE030_P, "d": ("block:D.f030",)},
})

#: model-readout settle 2(b) (mmmdata-agents readout-prereg §2.2–§4), one arm family per release
#: control pool. Opaque = one VGG19 block of the framed functional-space cache. Decisive arms
#: ``mr-<pool>-vgg19-<block>-<set>`` enter a nameable set as ONE member (``control_draws.py``'s
#: ``mr-<set>``, so ``stack --draws`` reads its matched-subspace control); attribution arms
#: ``mr-<pool>-vgg19-<block>-members`` enter N_full's members as separately stacked sources: the V
#: members in their fit-time coordinates (the pool's one-member sets ``m-<m>``), E as its harness
#: sources (raw Contract B columns, prereg §2.2). ``READOUT_POOLS`` gives each pool's V and E
#: members, which must match its ``mr-full`` declaration (``tests/test_braintwill_commonality.py``
#: checks it).
READOUT_BLOCKS = ("conv1_2", "conv2_2", "conv3_3", "conv4_3")
READOUT_SETS = {"full": "mr-full", "strict": "mr-strict", "no-e": "mr-no-e"}
_READOUT_E = ("word-on", CUT_SPACE, "model:speech_rate.speech_rate_words", "model:onsets", "model:loudness",
              "model:motion")
READOUT_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "r021": {"v": ("saliency", "emonet", "gist", "llstat", "depth", "faces_extent", "faces_layout", "resmem"),
             "e": _READOUT_E},
    "r030mr": {"v": ("saliency", "emonet", "gist", "llstat", "depth"), "e": _READOUT_E + ("model:moten",)},
}


def readout_arms(pool: str) -> dict[str, dict[str, tuple[str, ...]]]:
    """The settle-2(b) arms of one release control pool: 4 blocks x (3 sets + attribution)."""
    arms, named = {}, READOUT_POOLS[pool]
    for b in READOUT_BLOCKS:
        opaque = (f"cache:vgg19.{b}",)
        for tag, name in READOUT_SETS.items():
            arms[f"mr-{pool}-vgg19-{b}-{tag}"] = {"opaque": opaque, "nameable": (f"ctrl:{pool}.{name}",)}
        arms[f"mr-{pool}-vgg19-{b}-members"] = {
            "opaque": opaque, "members": tuple(f"ctrl:{pool}.m-{m}" for m in named["v"]) + named["e"]}
    return arms


COMMON_ARMS.update({a: d for pool in READOUT_POOLS for a, d in readout_arms(pool).items()})

#: mmmdata-agents space-query step 2: is the acoustics-to-speech gradient in the films with the
#: concept features themselves (de Heer et al. 2017's spectral and articulatory levels)? Speech
#: presence is the shared baseline (word onsets and the phonetics run's diarize speech gate), so
#: the speech group's unique share is which speech sounds, not whether someone is talking.
#: Acoustics keeps level (``loudness``; spectral flux is level-dependent too).
COMMON_ARMS["sq-gradient"] = {
    "onoff": ("word-on", "model:phonetics.gate"),
    "acoustic": ("model:spectral", "model:loudness"),
    "speech": ("model:phonetics",),
}
#: space-query step 2, option 2 (Ben, 2026-12-17): the speech end moved up to word content, de
#: Heer's semantic level. The same baseline and acoustics; the content group is a word embedding
#: (``fasttext``, de Heer's level) or nameable experiential semantic norms. Neither is a
#: psytwill-space 0.3.0 member.
for _tag, _src in (("fasttext", "model:fasttext"), ("experiential", "model:lexical_norms_experiential")):
    COMMON_ARMS[f"sq-semantic-{_tag}"] = {"onoff": COMMON_ARMS["sq-gradient"]["onoff"],
                                          "acoustic": COMMON_ARMS["sq-gradient"]["acoustic"],
                                          "semantic": (_src,)}


def source_model_table(model: str, src: str = "") -> str:
    """The films store table of a model an arm may name; ``ValueError`` otherwise. A fit-corpus
    model (``FIT_CORPUS_FILM_MODELS``) has no store table: its fit-corpus dir is returned."""
    if model in FIT_CORPUS_FILM_MODELS:
        return FIT_CORPUS_FILM_MODELS[model]["dir"]
    if model in FILM_ONLY_MODELS:
        return FILM_ONLY_MODELS[model]
    if model in FILM_TEXT_ONLY_MODELS:
        return TEXT_TABLE
    space = f"{MODEL_PREFIX}{model}"
    if space not in MODEL_SPACES:
        raise ValueError(f"source {src!r}: no read-(b) or film-only model {model!r}")
    return MODEL_SPACES[space][0]


def common_source(src: str) -> tuple[str, str, str | None]:
    """``(kind, name, band)`` of one arm source; ``ValueError`` names what is wrong. A model
    source's ``band`` is the one feature it keeps (None: all of them)."""
    if src == "word-on":
        return "word-on", ONOFF_SPACE, None
    if src == CUT_SPACE:
        return "cuts", CUT_SPACE, None
    if src.startswith("ctrl:"):
        m = CTRL_SOURCE.fullmatch(src)
        if not m:
            raise ValueError(f"source {src!r}: expected ctrl:<pool>.<set> or ctrl:<pool>.<set>.d<NNN>")
        return "ctrl", f"ctrl-{m.group(1)}.{m.group(2)}", (f"d{m.group(3)}" if m.group(3) else None)
    kind, sep, rest = src.partition(":")
    if kind == "block" and sep:
        try:
            block_stream(rest)
        except ValueError as exc:
            raise ValueError(f"source {src!r}: {exc}") from None
        return "block", f"block-{rest}", None
    if kind == "model" and sep:
        model, dot, feature = rest.partition(".")
        if dot and not feature:
            raise ValueError(f"source {src!r}: expected model:<m> or model:<m>.<feature>")
        source_model_table(model, src)
        return "model", model, feature or None
    if kind == "cache" and sep:
        space, dot, band = rest.partition(".")
        spec = fs_enc.FEATURE_SPACES.get(space, {})
        if not dot or band not in spec.get("bands", {}):
            raise ValueError(f"source {src!r}: expected cache:<space>.<band> with a band of a feature-cache "
                             f"space ({', '.join(s for s, v in fs_enc.FEATURE_SPACES.items() if 'bands' in v)})")
        return "cache", space, band
    raise ValueError(f"source {src!r}: expected model:<m>[.<feature>], cache:<space>.<band>, "
                     f"block:<B>, word-on, {CUT_SPACE} or ctrl:<pool>.<set>[.d<NNN>]")


def source_band(src: str) -> str:
    """The design band a source's columns are stacked under."""
    kind, name, band = common_source(src)
    return f"{name}.{band}" if band else name


def check_arm(arm: str) -> dict[str, tuple[str, ...]]:
    """An arm's declaration, checked: groups named, at least two, sources valid, bands unique.
    ``<arm>@d<NNN>`` is the arm with its one control set replaced by draw NNN."""
    m = DRAW_ARM.fullmatch(arm)
    if m:
        base, draw = m.group(1), m.group(2)
        decl = check_arm(base)
        sets = [(g, s) for g, srcs in decl.items() for s in srcs
                if common_source(s)[0] == "ctrl" and common_source(s)[2] is None]
        if len(sets) != 1:
            raise ValueError(f"arm {arm!r}: a draw needs exactly one ctrl:<pool>.<set> source in {base!r}, "
                             f"found {len(sets)}")
        g0, s0 = sets[0]
        return {g: tuple(f"{s}.d{draw}" if (g, s) == (g0, s0) else s for s in srcs) for g, srcs in decl.items()}
    if arm not in COMMON_ARMS:
        raise ValueError(f"unknown commonality arm {arm!r}: one of {sorted(COMMON_ARMS)}")
    if not COMMON_ARM_NAME.fullmatch(arm):
        raise ValueError(f"arm name {arm!r} must match {COMMON_ARM_NAME.pattern}")
    groups = COMMON_ARMS[arm]
    if len(groups) < 2:
        raise ValueError(f"arm {arm!r}: a partition needs at least two groups")
    seen: dict[str, str] = {}
    for g, srcs in groups.items():
        if not COMMON_GROUP_NAME.fullmatch(g):
            raise ValueError(f"arm {arm!r}: group name {g!r} must match {COMMON_GROUP_NAME.pattern}")
        if not srcs:
            raise ValueError(f"arm {arm!r}: group {g!r} has no sources")
        for s in srcs:
            b = source_band(s)
            if b in seen:
                raise ValueError(f"arm {arm!r}: band {b!r} is in groups {seen[b]!r} and {g!r}")
            seen[b] = g
    return groups


def parse_common(space: str) -> tuple[str, tuple[str, ...]]:
    """``common-<arm>.<g>+<g>`` -> (arm, groups); the groups a non-empty subset in arm order."""
    return _arm_subset(space, COMMON_PREFIX)


def _arm_subset(space: str, prefix: str) -> tuple[str, tuple[str, ...]]:
    body = space[len(prefix):]
    arm, dot, rest = body.partition(".")
    if not dot or not rest:
        raise ValueError(f"{space!r}: expected {prefix}<arm>.<group>[+<group>...]")
    declared = list(check_arm(arm))
    groups = tuple(rest.split("+"))
    unknown = [g for g in groups if g not in declared]
    if unknown:
        raise ValueError(f"{space!r}: arm {arm!r} has no group(s) {unknown}; its groups: {declared}")
    if len(set(groups)) != len(groups) or list(groups) != [g for g in declared if g in groups]:
        raise ValueError(f"{space!r}: name each group once, in arm order ({'+'.join(declared)})")
    return arm, groups


def common_spaces(arm: str) -> list[str]:
    """Every subset space of an arm, smallest subsets first, arm order within a size."""
    import itertools

    groups = list(check_arm(arm))
    return [f"{COMMON_PREFIX}{arm}.{'+'.join(c)}" for k in range(1, len(groups) + 1)
            for c in itertools.combinations(groups, k)]


def common_merge(arm: str, groups: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """One kernel band per group: group -> its sources' design bands."""
    decl = check_arm(arm)
    return {g: tuple(source_band(s) for s in decl[g]) for g in groups}


def film_cache_features(features_root: Path, space: str, band: str, rows: pd.DataFrame,
                        grid: dict[str, int]) -> dict[str, FrameFeatures]:
    """One band of a feature cache per window film, on the film's model grid, centred over the
    window's bins and 0 outside them (``gated_modulators``, nothing gated).

    Cache frames are placed by their grid time; every window bin must hold one, and frames past
    the film's grid are outside every window and dropped.
    """
    out, name = {}, f"{space}.{band}"
    for r in rows.itertuples(index=False):
        f = fs_enc.load_features(fs_enc.cache_path(features_root, space, r.stimulus_id))
        if band not in f.bands:
            raise KeyError(f"{name}: cache for {r.stimulus_id} has bands {sorted(f.bands)}")
        out[r.stimulus_id] = window_cache_frames(name, r, grid[r.stimulus_id], f.times, f.x[:, f.bands[band]])
    return out


def window_cache_frames(name: str, r, n: int, times: np.ndarray, x: np.ndarray) -> FrameFeatures:
    """One film's cache frames ``x`` (at ``times``) placed on its ``n``-bin model grid, centred
    over the window's bins and 0 outside them (``gated_modulators``, nothing gated). Every window
    bin must hold a frame; frames past the grid are outside every window and dropped."""
    t = np.asarray(times, float)
    stamp = infer_stamp(t)
    bins = np.rint((t - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)) / fs_enc.FRAME_S).astype(int)
    if np.unique(bins).size != bins.size:
        raise RuntimeError(f"{name} {r.stimulus_id}: two cache frames in one grid bin")
    on = _window_on(r, n)
    inside = bins < n
    lost = sorted(set(np.flatnonzero(on)) - set(bins[inside]))
    if lost:
        raise RuntimeError(f"{name} {r.stimulus_id}: {len(lost)} window bins have no cache frame")
    cols = [f"{name}_{i:04d}" for i in range(x.shape[1])]
    w = pd.DataFrame(np.asarray(x[inside], np.float64), index=bins[inside], columns=cols).reindex(range(n))
    xm, _ = gated_modulators(w.where(pd.Series(on, index=w.index), np.nan), on, set(), f"{r.stimulus_id} {name}")
    return FrameFeatures(r.stimulus_id, np.arange(n) * fs_enc.FRAME_S, xm, fs_enc.FRAME_S, {name: slice(0, xm.shape[1])})


def ctrl_set(controls: Path, pool: str, name: str) -> dict:
    """A control set written by ``control_draws.py``: its pool columns and its n bases."""
    path = Path(controls) / pool / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"control set {path} is missing; run `control_draws.py build --pool {pool}` "
                                "(stimfeat env)")
    z = np.load(path)
    return {"columns": z["columns"].astype(int), "bases": z["bases"], "k": int(z["k"]), "path": path}


def film_ctrl_features(controls: Path, pool: str, name: str, draw: int | None, rows: pd.DataFrame,
                       grid: dict[str, int]) -> dict[str, FrameFeatures]:
    """A control source per window film: the set's pool columns (``draw`` None) or draw ``draw``'s
    written features (``control_draws.py``), placed and centred as a cache band
    (``window_cache_frames``)."""
    from control_draws import draw_features_path

    cs = ctrl_set(controls, pool, name)
    n_draws, k = cs["bases"].shape[0], cs["bases"].shape[2]
    if draw is not None and not 0 <= draw < n_draws:
        raise ValueError(f"ctrl:{pool}.{name}: draw {draw} outside the {n_draws} written")
    band = source_band(f"ctrl:{pool}.{name}" + ("" if draw is None else f".d{draw:03d}"))
    out = {}
    for r in rows.itertuples(index=False):
        f = fs_enc.load_features(Path(controls) / pool / "pool" / f"{r.stimulus_id}.npz")
        if draw is None:
            x = f.x[:, cs["columns"]]
        else:  # written by control_draws.py, never projected here (a product's bits vary by machine)
            path = draw_features_path(controls, pool, name, r.stimulus_id)
            if not path.exists():
                raise FileNotFoundError(f"draw features {path} are missing; run `control_draws.py draws "
                                        f"--pool {pool}` (stimfeat env)")
            d = np.load(path, mmap_mode="r")
            if d.shape != (n_draws, len(f.times), k):
                raise RuntimeError(f"{path}: shape {d.shape}, expected {(n_draws, len(f.times), k)} "
                                   f"from the set's bases and the pool film; rerun `control_draws.py draws`")
            x = np.array(d[draw])
        out[r.stimulus_id] = window_cache_frames(band, r, grid[r.stimulus_id], f.times, x)
    return out


def _block_columns(base: pd.DataFrame, keys: tuple[str, ...], band: str) -> list[str]:
    comps = [c for c in base.columns if c not in keys]
    if not comps:
        raise RuntimeError(f"{band}: the projection has no component columns")
    if base.duplicated(list(keys)).any():
        raise RuntimeError(f"{band}: the projection repeats a {'/'.join(keys)} row")
    return comps


def film_block_frames(base: pd.DataFrame, rows: pd.DataFrame, grid: dict[str, int], band: str
                      ) -> dict[str, FrameFeatures]:
    """A frame-keyed block's scores (V, A) per window film, placed and centred as a cache band
    (``window_cache_frames``): every window bin must hold a row. A row the block could not
    place stays undefined (``modulators``)."""
    comps = _block_columns(base, ("stimulus_id", "time"), band)
    out = {}
    for r in rows.itertuples(index=False):
        b = base[base["stimulus_id"] == r.stimulus_id]
        if b.empty:
            raise RuntimeError(f"{band}: no projection rows for film {r.stimulus_id}")
        out[r.stimulus_id] = window_cache_frames(band, r, grid[r.stimulus_id], b["time"].to_numpy(float),
                                                 b[comps].to_numpy(np.float64))
    return out


def words_on_grid(b: pd.DataFrame, tk: pd.DataFrame, n: int, where: str) -> tuple[np.ndarray, np.ndarray]:
    """One film's chunk rows ``b`` (indexed by ``chunk_idx``) on its ``n`` bins, through its tokens
    ``tk``: each bin's mean over its tokens' defined chunk values (undefined where no token is), and
    which bins hold a token. The chunks with a row and the chunks with a token must be the same."""
    missing = sorted(set(tk["chunk_idx"]) - set(b.index))
    if missing:
        raise RuntimeError(f"{where}: chunks {missing[:5]} hold words but have no projection row")
    extra = sorted(set(b.index) - set(tk["chunk_idx"]))
    if extra:
        raise RuntimeError(f"{where}: projection chunks {extra[:5]} hold no word")
    bins = np.floor(tk["onset"].to_numpy(float) / fs_enc.FRAME_S + 1e-9).astype(int)
    if bins.min() < 0 or bins.max() >= n:
        raise RuntimeError(f"{where}: word onsets outside the {n} bins")
    v = b.loc[tk["chunk_idx"].to_numpy()].to_numpy(np.float64)
    mean = pd.DataFrame(v).groupby(bins).mean()  # skips undefined values per column
    w = np.full((n, b.shape[1]), np.nan)
    w[mean.index.to_numpy()] = mean.to_numpy()
    on = np.zeros(n, bool)
    on[bins] = True
    return w, on


def film_block_words(base: pd.DataFrame, tokens: pd.DataFrame, rows: pd.DataFrame,
                     grid: dict[str, int], band: str, wordless: pd.DataFrame | None = None
                     ) -> dict[str, FrameFeatures]:
    """A chunk-keyed block's scores (L) per window film on the word grid (model-readout R12).

    Each film token takes its chunk's scores, so a chunk-level value is placed at its words'
    onsets and never across the silence inside a chunk's span. A bin's value is the mean of
    its tokens' defined scores (``word_grid``'s rule, tokens counted as words), and the band
    is centred over the window's word-on bins, 0 elsewhere (``text_modulators``). A chunk the
    block could not place stays undefined. ``tokens`` is ``film_word_chunks``'s table.

    A film with words must have a projection row for every chunk its tokens name. A projection
    chunk with no token is dropped only when ``wordless`` (``film_wordless_chunks``) declares
    it: it has no onset to be placed at, and word-on does not mark it either. Any other chunk
    without a token, or a declared-wordless chunk that holds one, is an error. A film with no
    words is all 0 (off).
    """
    wl = (set() if wordless is None
          else set(zip(wordless["stimulus_id"], wordless["chunk_idx"].astype(int))))
    comps = _block_columns(base, ("stimulus_id", "chunk_idx"), band)
    out = {}
    for r in rows.itertuples(index=False):
        n, sid = grid[r.stimulus_id], r.stimulus_id
        tk = tokens[tokens["stimulus_id"] == sid]
        b = base[base["stimulus_id"] == sid].set_index("chunk_idx")[comps]
        held = sorted(c for c in set(tk["chunk_idx"]) if (sid, c) in wl)
        if held:
            raise RuntimeError(f"{band} {sid}: chunks {held[:5]} are declared wordless but hold words")
        b = b[[(sid, c) not in wl for c in b.index]]
        if tk.empty:
            if len(b):
                raise RuntimeError(f"{band} {sid}: {len(b)} projection rows for a film with no words")
            x = np.zeros((n, len(comps)))
        else:
            w, on = words_on_grid(b, tk, n, f"{band} {sid}")
            x = text_modulators(w, on & _window_on(r, n))
        out[sid] = FrameFeatures(sid, np.arange(n) * fs_enc.FRAME_S, x, fs_enc.FRAME_S,
                                 {band: slice(0, x.shape[1])})
    return out


def film_block_features(paths: "Paths", block: str, rows: pd.DataFrame, grid: dict[str, int],
                        tokens: pd.DataFrame | None, wordless: pd.DataFrame | None = None
                        ) -> dict[str, FrameFeatures]:
    """A ``block:<B>`` source per window film from ``rescue.py project``'s films table."""
    base = read_projection(rescue_projection(paths.out, block, RESCUE_CORPUS["films"]))
    band = source_band(f"block:{block}")
    if block_stream(block) in CHUNK_BLOCKS:
        return film_block_words(base, tokens, rows, grid, band, wordless)
    return film_block_frames(base, rows, grid, band)


def film_sources(paths: "Paths", rows: pd.DataFrame, srcs: list[str]
                 ) -> tuple[dict[str, dict[str, FrameFeatures]], dict[str, list]]:
    """Each arm source's band per window film (a centred modulator, as model spaces), keyed by
    source, and the indicator gates prune_indicators kept for each model source."""
    kinds = [common_source(s)[0] for s in srcs]
    text = any(k == "model" and source_model_table(common_source(s)[1], s) == TEXT_TABLE for k, s in zip(kinds, srcs))
    onsets = film_word_onsets(paths.stimfeat) if "word-on" in kinds or text else None
    words = any(k == "block" and block_stream(common_source(s)[1][len("block-"):]) in CHUNK_BLOCKS
                for k, s in zip(kinds, srcs))
    tokens = film_word_chunks(paths.stimfeat) if words else None
    wordless = film_wordless_chunks(paths.stimfeat) if words else None
    grid = (film_grid(paths.stimfeat, rows) if text or {"word-on", "cuts", "cache", "ctrl", "block"} & set(kinds)
            else None)
    per, gates = {}, {}
    for s in srcs:
        kind, name, band = common_source(s)
        if kind == "word-on":
            per[s] = film_word_on(onsets, rows, grid)
        elif kind == "cuts":
            per[s] = film_cuts(load_cuts(paths.fit_corpora), rows, grid)
        elif kind == "ctrl":
            pool, _, set_name = name[len("ctrl-"):].partition(".")
            per[s] = film_ctrl_features(paths.controls, pool, set_name, None if band is None else int(band[1:]),
                                        rows, grid)
        elif kind == "block":
            per[s] = film_block_features(paths, name[len("block-"):], rows, grid, tokens, wordless)
        elif kind == "model" and source_model_table(name, s) == TEXT_TABLE:
            per[s], gates[source_band(s)] = film_text_source(paths.stimfeat, rows, name, band, onsets, grid)
        elif kind == "model" and name in FIT_CORPUS_FILM_MODELS:
            per[s], gates[source_band(s)] = load_fit_corpus_source(paths.fit_corpora, rows, name, band)
        elif kind == "model":
            b = source_band(s)
            feats, names = load_film_source(paths.stimfeat, rows, name, band)
            per[s], gates[b] = prune_indicators(feats, b, names)
        else:
            per[s] = film_cache_features(paths.features, name, band, rows, grid)
    return per, gates


def combine_sources(per: dict[str, dict[str, FrameFeatures]], srcs: list[str]) -> dict[str, FrameFeatures]:
    """The named sources' bands side by side, in ``srcs`` order (one source: its own features)."""
    parts = [per[s] for s in srcs]
    return stack_bands(parts) if len(parts) > 1 else parts[0]


def film_common_features(paths: "Paths", rows: pd.DataFrame, arm: str, groups: tuple[str, ...]
                         ) -> tuple[dict[str, FrameFeatures], dict]:
    """A commonality subset's design bands (sources of each group, in arm order) and its label."""
    decl = check_arm(arm)
    srcs = [s for g in groups for s in decl[g]]
    per, gates = film_sources(paths, rows, srcs)
    feats = combine_sources(per, srcs)
    label = {"space": f"{COMMON_PREFIX}{arm}.{'+'.join(groups)}", "arm": arm,
             "arm_groups": {g: list(v) for g, v in decl.items()}, "groups": list(groups),
             "kernel_bands": {g: list(v) for g, v in common_merge(arm, groups).items()},
             "weighting": "within a group, each source's columns 1/sqrt(width) after standardization "
                          "(equal kernel trace per source); one kernel band per group",
             "modulators": "every source minus its mean over the film window's bins, 0 outside",
             "gates": gates, "source": str(paths.stimfeat / "psytwill"), "cache": str(paths.features),
             "development_arm": arm.startswith("dev")}
    return feats, label


# ---------------------------------------------------------------------------
# stacked arms (model-readout settle 2b, the stacking engine; module docstring)
# ---------------------------------------------------------------------------

STACK_PREFIX = "stack-"
#: Out-of-fold routes of the second level (braintwill ``StackSpec.oof``). No default: which
#: route a read uses is a design call (model-readout prereg R2), so every stacked request
#: names one, and it is part of the key.
STACK_OOF = ("reuse", "nested")
#: Ridge on each column's unit-scaled QP diagonal (braintwill ``simplex_qp``), so members with
#: the same errors still give a factorable problem. The solve is certified on the unjittered
#: problem (``qp_max_gap`` in every summary), so the jitter is not trusted, only used.
STACK_QP_JITTER = 1e-10
#: The films columns a stacked fit scores: the register's reliability mask (``reliability.py
#: films``), the columns ``commonality.py read`` reads.
STACK_MASK = Path("reliability") / "register-films"


def parse_stack(space: str) -> tuple[str, tuple[str, ...], str | None]:
    """``stack-<arm>.<g>+<g>`` -> (arm, groups, None): the union of those groups' sources.
    ``stack-<arm>.<g>/<band>`` -> (arm, (g,), band): that one source of group g alone."""
    body = space[len(STACK_PREFIX):]
    arm, dot, rest = body.partition(".")
    if "/" not in rest:
        return (*_arm_subset(space, STACK_PREFIX), None)
    group, _, band = rest.partition("/")
    decl = check_arm(arm)
    if group not in decl:
        raise ValueError(f"{space!r}: arm {arm!r} has no group {group!r}; its groups: {list(decl)}")
    bands = [source_band(s) for s in decl[group]]
    if band not in bands:
        raise ValueError(f"{space!r}: group {group!r} has no source band {band!r}; its bands: {bands}")
    return arm, (group,), band


def stack_spaces(arm: str, solo: bool = True) -> list[str]:
    """The arm's stacked spaces: every group subset (as ``common_spaces``), then, with ``solo``,
    each source of a group that has several (a one-source group's solo score is its subset's)."""
    decl = check_arm(arm)
    out = [STACK_PREFIX + s[len(COMMON_PREFIX):] for s in common_spaces(arm)]
    if solo:
        out += [f"{STACK_PREFIX}{arm}.{g}/{source_band(s)}" for g, srcs in decl.items() if len(srcs) > 1
                for s in srcs]
    return out


def stack_sources(arm: str, groups: tuple[str, ...], band: str | None) -> list[str]:
    """A stacked space's sources (its members), in arm order."""
    decl = check_arm(arm)
    if band is not None:
        return [s for s in decl[groups[0]] if source_band(s) == band]
    return [s for g in groups for s in decl[g]]


def stack_spec(oof: str) -> StackSpec:
    """Every member's first level is read (b)'s one-band fit (``model_spec``'s ridge, so a
    one-member union is that source's read-(b) score, under its own key); per-group sums kept
    for ``commonality.py read``."""
    if oof not in STACK_OOF:
        raise ValueError(f"--oof must be one of {STACK_OOF}; got {oof!r}")
    return StackSpec(ridge=model_spec().ridge, outer_folds=OUTER_FOLDS, oof=oof,
                     qp_jitter=STACK_QP_JITTER, group_sums=True)


def stack_mask(out: Path, sub: str) -> tuple[np.ndarray, Path]:
    """The subject's films reliability mask (columns a stacked fit scores) and its path."""
    path = out / STACK_MASK / f"sub-{sub}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: stacked fits score the films reliability mask's columns only; "
                         f"run reliability.py films --sub {sub}")
    with np.load(path) as z:
        return np.asarray(z["mask"], bool), path


def masked_register(register: dict, mask: np.ndarray) -> dict:
    """``register`` scoring only ``mask``'s columns. The mask's content joins the key, so a
    regenerated mask never reads a score fitted on other columns."""
    digest = hashlib.sha256(str(mask.size).encode() + np.packbits(mask).tobytes()).hexdigest()
    return {**register, "scored_columns": {"rule": "films reliability mask (reliability.py films)",
                                           "n": int(mask.sum()), "sha256": digest}}


def stack_label(paths: "Paths", space: str, srcs: list[str], gates: dict, mask_path: Path) -> dict:
    arm, groups, band = parse_stack(space)
    decl = check_arm(arm)
    return {"space": space, "arm": arm, "arm_groups": {g: list(v) for g, v in decl.items()},
            "groups": list(groups), "solo_band": band, "sources": list(srcs),
            "members": [source_band(s) for s in srcs],
            "engine": "stacking (braintwill.encoding.stack; Lin, Naselaris, Kay & Wehbe 2024)",
            "weighting": "each member (source) its own one-band ridge; per column, convex weights over "
                         "the union's members from their out-of-fold training errors",
            "modulators": "every source minus its mean over the film window's bins, 0 outside",
            "gates": {k: v for k, v in gates.items() if k in {source_band(s) for s in srcs}},
            "scored_columns": str(mask_path), "source": str(paths.stimfeat / "psytwill"),
            "cache": str(paths.features), "development_arm": arm.startswith("dev")}


def fit_stack(x: np.ndarray, y: np.ndarray, groups: np.ndarray, bands: dict[str, slice], mask: np.ndarray,
              unions: dict[str, list[str]], spec: StackSpec, backend: str) -> dict:
    """``stack_score`` over the design's bands as members, scoring ``mask``'s columns only.

    ``unions`` maps a union's name to its members' band names; only bands some union names
    are fitted. Columns outside ``mask`` are set non-finite, so they come back invalid.
    """
    mask = np.asarray(mask, bool)
    if mask.shape != (y.shape[1],):
        raise ValueError(f"mask has {mask.shape} entries; responses have {y.shape[1]} columns")
    unknown = sorted({b for u in unions.values() for b in u} - set(bands))
    if unknown:
        raise ValueError(f"unions name bands the design lacks: {unknown}; design bands: {list(bands)}")
    y = np.array(y, dtype=np.float32, copy=True)
    y[:, ~mask] = np.nan
    used = [b for b in bands if any(b in u for u in unions.values())]
    members = {b: x[:, bands[b]] for b in used}
    return stack_score(members, y, groups, unions, spec, backend)


def table_stream(table: str) -> str:
    """The on/off column a TB table's modulators ride on: a TB word is the spoken word."""
    return "audio" if "audio" in table or table == TEXT_TABLE else "visual"


def tb_ts_runs(manifest: pd.DataFrame, sub: str, task: str = TB_TS_TASK) -> pd.DataFrame:
    """The subject's cleaned ``task`` runs in (session, run) order; held-out sessions refused."""
    m = manifest[(manifest["sub"] == sub) & (manifest["task"] == task)].copy()
    if m.empty:
        raise RuntimeError(f"sub-{sub}: no cleaned {task} runs in the manifest")
    if m["ses"].isin(fm.HELDOUT_SESSIONS).any() or not m["ses"].isin(TB_SESSIONS).all():
        raise RuntimeError(f"sub-{sub}: {task} runs outside the trial-based sessions: "
                           f"{sorted(set(m['ses']) - set(TB_SESSIONS))}")
    if m.duplicated(["ses", "run"]).any():
        raise RuntimeError(f"sub-{sub}: a (session, run) appears twice in the manifest")
    bad = m[m["n_nss"].astype(int) >= TB_TS_DROP]
    if len(bad):
        raise RuntimeError(f"sub-{sub}: runs with >= {TB_TS_DROP} non-steady-state volumes: {list(bad['path'])}")
    m["stem"] = m["path"].map(lambda p: Path(p).name.split("_space-")[0])
    return m.sort_values(["ses", "run"]).reset_index(drop=True)


def run_cue(bids: Path, sub: str, ses: str, stem: str) -> str:
    """A retrieval run's cue modality: the events' ``modality`` on its trials (one per run)."""
    ev = pd.read_csv(Path(bids) / f"sub-{sub}" / f"ses-{ses}" / "func" / f"{stem}_events.tsv", sep="\t")
    mods = set(ev.loc[ev["trial_type"] != "rest", "modality"])
    if len(mods) != 1:
        raise RuntimeError(f"{stem}: cue modalities {sorted(mods)}; expected one per run")
    return mods.pop()


def cue_paths(manifest: pd.DataFrame, bids: Path, task: str, cue: str) -> set[str]:
    """Manifest paths of every subject's ``task`` runs whose cue modality is ``cue``."""
    m = manifest[manifest["task"] == task]
    return {r.path for r in m.itertuples(index=False)
            if run_cue(bids, r.sub, r.ses, Path(r.path).name.split("_space-")[0]) == cue}


def grid_wide(long: pd.DataFrame, model: str, stamp: str, n_bins: int) -> pd.DataFrame:
    """One model's ``(n_bins, n_features)`` table on bin starts ``0, FRAME_S, …``; undefined = NaN."""
    d = long[long["model"] == model]
    if d.empty:
        raise KeyError(f"no rows for model {model!r}")
    start = d["time"].to_numpy(dtype=float) - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)
    b = np.rint(start / fs_enc.FRAME_S).astype(int)
    if np.abs(b * fs_enc.FRAME_S - start).max() > 1e-6 or b.min() < 0 or b.max() >= n_bins:
        raise RuntimeError(f"{model}: times are not on the {fs_enc.FRAME_S} s grid of {n_bins} bins")
    d = d.assign(bin=b)[["bin", "feature", "value"]]
    dup = d.duplicated(["bin", "feature"], keep=False)
    if dup.any():
        # Some composed tables repeat every row under two extractor_version labels. Copies
        # with one value are one value; copies that disagree are not ours to pool.
        n_val = d[dup].groupby(["bin", "feature"])["value"].nunique(dropna=False)
        if (n_val > 1).any():
            raise RuntimeError(f"{model}: {int((n_val > 1).sum())} (bin, feature) cells have "
                               "copies with different values")
        d = d.drop_duplicates(["bin", "feature"])
    w = d.pivot(index="bin", columns="feature", values="value")
    return w.reindex(index=range(n_bins), columns=sorted(w.columns))


def word_grid(long: pd.DataFrame, model: str, n_bins: int, features: list[str] | None = None
              ) -> tuple[pd.DataFrame, np.ndarray]:
    """One text model's ``(n_bins, n_features)`` table on bin starts, and word-on.

    A word (``chunk_idx``, ``word_idx``) belongs to the bin holding its ``onset``; a bin's value
    is the mean of its words' defined values (NaN where it has none: no word, or every word
    missing the feature); word-on marks the bins holding a word. ``features`` fixes the columns
    (a stimulus with no words is all NaN). Copies of a word's row with one value are one row;
    copies that disagree are an error.
    """
    d = long[long["model"] == model]
    if d.empty and features is None:
        raise KeyError(f"no rows for model {model!r}")
    if d["onset"].isna().any():
        raise RuntimeError(f"{model}: {int(d['onset'].isna().sum())} rows have no word onset")
    b = np.floor(d["onset"].to_numpy(float) / fs_enc.FRAME_S + 1e-9).astype(int)
    if b.size and (b.min() < 0 or b.max() >= n_bins):
        raise RuntimeError(f"{model}: word onsets outside the {n_bins} bins")
    key = ["chunk_idx", "word_idx", "feature"]
    d = d.assign(bin=b)[key + ["bin", "value"]]
    dup = d.duplicated(key, keep=False)
    if dup.any():
        n_val = d[dup].groupby(key)["value"].nunique(dropna=False)
        if (n_val > 1).any():
            raise RuntimeError(f"{model}: {int((n_val > 1).sum())} word features have copies with different values")
        d = d.drop_duplicates(key)
    on = np.zeros(n_bins, bool)
    on[d["bin"].to_numpy()] = True
    w = d.groupby(["bin", "feature"])["value"].mean().unstack("feature") if len(d) else pd.DataFrame()
    cols = sorted(w.columns) if features is None else list(features)
    extra = set(w.columns) - set(cols)
    if extra:
        raise RuntimeError(f"{model}: features {sorted(extra)[:3]} outside the expected {len(cols)}")
    return w.reindex(index=range(n_bins), columns=cols).astype(np.float64), on


def model_wide(long: pd.DataFrame, model: str, stamp: str, n_bins: int) -> pd.DataFrame:
    """``grid_wide``, or ``word_grid``'s table for a word-stamped (text) table."""
    return word_grid(long, model, n_bins)[0] if stamp == WORD_STAMP else grid_wide(long, model, stamp, n_bins)


def stream_on(long: pd.DataFrame, stamp: str, n_bins: int) -> np.ndarray:
    """Bins where any model of the table has a value."""
    start = long["time"].to_numpy(dtype=float) - (fs_enc.FRAME_S / 2 if stamp == "center" else 0.0)
    b = np.rint(start / fs_enc.FRAME_S).astype(int)
    on = np.zeros(n_bins, bool)
    on[b[long["value"].notna().to_numpy()]] = True
    return on


def modulators(f: np.ndarray, on: np.ndarray, name: str = "") -> np.ndarray:
    """``(f - mean of f over on-bins) * on``: centred within the run, 0 where the stream is off.

    The 0 is the design, not a fill (tb-nat-encoding DECIDED 2026-10-13): off-bins are outside
    the feature space and would be dropped but for the delays. A value present while the
    stream is off is an error; an undefined value at an on-bin stays undefined.
    """
    f = np.asarray(f, dtype=np.float64)
    if np.isfinite(f[~on]).any():
        raise RuntimeError(f"{name}: defined values in bins where its stream is off")
    if not on.any():
        raise RuntimeError(f"{name}: the stream is never on")
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(f[on], axis=0)
    if np.isnan(mean).any():
        raise RuntimeError(f"{name}: {int(np.isnan(mean).sum())} features undefined at every on-bin")
    out = np.zeros_like(f)
    out[on] = f[on] - mean
    return out


def run_features(stem: str, tables: dict[str, tuple[pd.DataFrame, str]], space: str,
                 n_bins: int, gated: dict[str, set[str]] | None = None,
                 on_tables: dict[str, str] = TB_TS_ON) -> FrameFeatures:
    """One TB run as one frame stimulus: band ``onoff`` (visual-on, audio-on), then the space's
    bands as centred modulators of their stream's on column.

    ``tables`` maps a composed table name to ``(long rows, stamp)``. With ``gated`` (model
    spaces), each model's declared-undefined features are nested gates (``gated_modulators``).
    A text band's word-on must equal audio-on: one spoken word per audio-on bin.
    """
    on = {s: stream_on(*tables[t], n_bins) for s, t in on_tables.items()}
    blocks = [np.stack([on[s] for s in on_tables], axis=1).astype(np.float64)]
    bands, at = {"onoff": slice(0, len(on_tables))}, len(on_tables)
    for band, (table, model) in TB_TS_SPACES[space].items():
        long, stamp = tables[table]
        if stamp == WORD_STAMP:
            wide, word_on = word_grid(long, model, n_bins)
            if not np.array_equal(word_on, on[table_stream(table)]):
                raise RuntimeError(f"{stem} {band}: {int(word_on.sum())} word bins are not the "
                                   f"{int(on[table_stream(table)].sum())} audio-on bins")
        else:
            wide = grid_wide(long, model, stamp, n_bins)
        if gated is None:
            w = wide.to_numpy()
            blocks.append(modulators(w, on[table_stream(table)], f"{stem} {band}"))
        else:
            w, _ = gated_modulators(wide, on[table_stream(table)], gated.get(model, set()), f"{stem} {band}")
            blocks.append(w)
        bands[band] = slice(at, at + w.shape[1])
        at += w.shape[1]
    return FrameFeatures(stem, np.arange(n_bins) * fs_enc.FRAME_S, np.concatenate(blocks, axis=1),
                         fs_enc.FRAME_S, bands)


def voice_features(f: FrameFeatures, words: pd.DataFrame, streams: tuple = tuple(TB_TS_ON)) -> FrameFeatures:
    """``f`` (an onoff-only run) plus band ``voice``: per voice, (is that voice − its mean over
    the run's audio-on bins) × audio-on. ``words`` are the run's word events; ``streams`` the
    on/off band's column order."""
    audio_on = f.x[:, f.bands["onoff"]][:, list(streams).index("audio")] > 0
    on = np.flatnonzero(audio_on)
    w = words.sort_values("onset_actual")
    bins = np.floor(w["onset_actual"].to_numpy(float) / fs_enc.FRAME_S + 1e-9).astype(int)
    if not np.array_equal(bins, on):
        raise RuntimeError(f"{f.stimulus_id}: {len(w)} word events do not land on the {on.size} audio-on bins")
    unknown = set(w["voice"]) - set(VOICES)
    if unknown:
        raise RuntimeError(f"{f.stimulus_id}: voices {sorted(unknown)} outside {VOICES}")
    v = np.full((audio_on.size, len(VOICES)), np.nan)
    v[on] = (w["voice"].to_numpy()[:, None] == np.array(VOICES)[None, :]).astype(float)
    x = np.concatenate([f.x, modulators(v, audio_on, f"{f.stimulus_id} voice")], axis=1)
    return FrameFeatures(f.stimulus_id, f.times, x, f.frame_s,
                         {**f.bands, VOICE_SPACE: slice(f.x.shape[1], x.shape[1])})


def tb_run_dir(stimfeat: Path, sub: str, ses: str, stem: str) -> Path:
    return Path(stimfeat) / "tb" / f"sub-{sub}" / f"ses-{ses}" / stem / "features"


def load_run_features(stimfeat: Path, run, space: str, n_bins: int,
                      gated: dict[str, set[str]] | None = None,
                      on_tables: dict[str, str] = TB_TS_ON) -> FrameFeatures:
    """Read a run's composed tables (only the models the space and the on/off band need)."""
    d = tb_run_dir(stimfeat, run.sub, run.ses, run.stem)
    need = {t: None for t in on_tables.values()}
    for table, model in TB_TS_SPACES[space].values():
        if table not in on_tables.values():
            need[table] = need.get(table) or set()
            need[table].add(model)
    tables = {table: read_run_table(d, table, models) for table, models in need.items()}
    return run_features(run.stem, tables, space, n_bins, gated, on_tables)


def read_run_table(d: Path, table: str, models: set[str] | None = None) -> tuple[pd.DataFrame, str]:
    """A run's composed table rows (``models`` only, if given) and stamp: the grid's for a
    gridded table, ``WORD_STAMP`` for the text table (stamped by word onset, no grid)."""
    filters = None if models is None else [("model", "in", sorted(models))]
    if table == TEXT_TABLE:
        cols = ["onset", "chunk_idx", "word_idx", "model", "feature", "value"]
        long = pd.read_parquet(d / f"{table}_features.parquet", columns=cols, filters=filters)
        return long[~long["feature"].isin(TEXT_DROPPED)], WORD_STAMP
    meta = json.loads((d / f"{table}_features.meta.json").read_text())
    if abs(float(meta["grid"]["window"]) - fs_enc.FRAME_S) > 1e-9:
        raise RuntimeError(f"{d / table}: grid window {meta['grid']['window']} is not {fs_enc.FRAME_S}")
    cols = ["time", "model", "feature", "value"]
    return pd.read_parquet(d / f"{table}_features.parquet", columns=cols, filters=filters), meta["grid"]["stamp"]


def _first_table(stimfeat: Path, run, table: str) -> tuple[pd.DataFrame, str]:
    """A run's composed table rows and stamp (for its feature names)."""
    return read_run_table(tb_run_dir(stimfeat, run.sub, run.ses, run.stem), table)


def tb_ts_design(runs: pd.DataFrame, feats: dict[str, FrameFeatures], cleaned: Path):
    """FIR design over each run minus its first ``TB_TS_DROP`` volumes, responses z-scored per
    run, groups = session; rows in run order."""
    xs, ys, groups, bands = [], [], [], None
    for r in runs.itertuples(index=False):
        tr = float(r.RepetitionTime)
        n_vol = int(r.n_vol)
        starts = np.arange(TB_TS_DROP, n_vol) * tr
        x, bands = fir_design(feats[r.stem], starts, tr, fs_enc.DELAYS_TR, end=n_vol * tr)
        y = go.load_run(Path(cleaned) / r.path, cleaned).data[TB_TS_DROP:]
        if np.isnan(y).all(axis=1).any():
            raise RuntimeError(f"{r.stem}: a non-steady-state row survives the drop")
        with np.errstate(invalid="ignore", divide="ignore"):
            y = (y - y.mean(0)) / y.std(0)
        xs.append(x)
        ys.append(y.astype(np.float32))
        groups += [f"ses-{r.ses}"] * len(starts)
    return np.concatenate(xs), np.concatenate(ys), np.array(groups), bands


def tb_ts_register(manifest: pd.DataFrame, cleaned: Path, name: str = "tb-enc-ts",
                   keep: set[str] | None = None) -> dict:
    """What fixes a time-series TB register's responses, hashed over every subject's manifest
    rows of its task (``keep``: only these paths, e.g. one cue modality). tb-enc-ts's record is
    unchanged by the other registers' keys."""
    task, on_tables, cue = TS_REGISTERS[name]
    m = manifest[manifest["task"] == task].sort_values("path")
    if keep is not None:
        m = m[m["path"].isin(keep)]
    trs = sorted(set(m["RepetitionTime"].astype(float)))
    if len(trs) != 1:
        raise RuntimeError(f"{task} runs have several TRs {trs}")
    cols = ["path", "n_vol", "n_nss", "regime", "regime_version", "code_version", "created"]
    n_columns = len(pd.read_csv(go.grayordinates_path(cleaned), sep="\t"))
    extra = {} if cue is None else {"task": task, "cue_modality": cue,
                                    "ceiling": "none: a cue is one 4.5 s slot and almost no word repeats"}
    return {
        "name": name, "design": "fir", "tr": trs[0], "frame_s": fs_enc.FRAME_S,
        "delays_tr": list(fs_enc.DELAYS_TR), "groups": "session", "drop_leading_volumes": TB_TS_DROP,
        "onoff": {"band": "onoff", "columns": list(on_tables), "source": "composed table NaN pattern"}, **extra,
        "modulators": "feature minus its mean over the run's on-bins of its stream, times on",
        "responses": {"tree": str(Path(cleaned).name), "columns": "grayordinates", "n_columns": n_columns,
                      "standardize": "z-score per run after the drop",
                      "manifest_sha256": hashlib.sha256(m[cols].to_csv(index=False).encode()).hexdigest(),
                      "n_series": int(len(m)), "regime_versions": sorted(set(m["regime_version"])),
                      "code_versions": sorted(set(m["code_version"]))},
        "sessions": list(TB_SESSIONS), "heldout_sessions_excluded": list(fm.HELDOUT_SESSIONS),
    }


# ---------------------------------------------------------------------------
# requests: one register, one feature set, one subject
# ---------------------------------------------------------------------------

class Request:
    """A resolved request: the key, and how to build the design and responses when it misses."""

    def __init__(self, args, paths: Paths):
        from core.config import load_config

        self.paths = paths
        if args.space.startswith(DIR_PREFIX):
            raise SystemExit(f"{DIR_PREFIX} spaces are fitted together, one job per subject and block: "
                             "harness.py directions --block <B> --sub ##")
        model_space = args.space in MODEL_SPACES
        joint = args.space in JOINT_SPACES
        rescue = common = stack = None
        if args.space.startswith(STACK_PREFIX):
            try:
                stack = parse_stack(args.space)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if args.register != "films":
                raise SystemExit(f"{STACK_PREFIX} spaces run on films only (model-readout settle 2 pilot)")
            if getattr(args, "oof", None) not in STACK_OOF:
                raise SystemExit(f"{STACK_PREFIX} spaces need --oof, one of {STACK_OOF}: the second level's "
                                 "route is part of the key and has no default (model-readout prereg R2)")
            if getattr(args, "films", None):
                raise SystemExit(f"{STACK_PREFIX} spaces score the whole alignment pool; --films is not offered")
        elif args.space.startswith(COMMON_PREFIX):
            try:
                common = parse_common(args.space)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if args.register != "films":
                raise SystemExit(f"{COMMON_PREFIX} spaces run on films only (model-readout settle 2 pilot)")
        elif args.space.startswith(RESCUE_PREFIX):
            try:
                rescue = parse_rescue(args.space)
            except ValueError as exc:
                raise SystemExit(str(exc))
            stream = rescue_stream(rescue[0])
            if args.register in TS_REGISTERS or (args.register == "tb-enc" and stream not in RESCUE_TB_BLOCKS):
                raise SystemExit(f"rescue-{rescue[0]} runs on films"
                                 + (" and tb-enc" if stream in RESCUE_TB_BLOCKS else ""))
        elif args.space not in KNOWN_SPACES:
            raise SystemExit(f"unknown space {args.space!r}: one of {sorted(KNOWN_SPACES)}, or "
                             f"{RESCUE_PREFIX}<block>[+<member>]")
        if (model_space or joint) and args.register == "tb-enc":
            raise SystemExit("model and joint spaces run on the films and tb-enc-ts registers")
        if args.space == VOICE_SPACE and args.register not in TS_REGISTERS:
            raise SystemExit(f"{args.space} runs on the time-series TB registers only: it rides on a TB "
                             "word's audio-on bin")
        if args.space == ONOFF_SPACE and args.register == "tb-enc":
            raise SystemExit(f"{args.space} needs a time course: tb-enc has none")
        if args.register == "tb-ret-ts" and args.space not in RET_SPACES:
            raise SystemExit(f"tb-ret-ts plays the word alone, so its spaces are audio: {sorted(RET_SPACES)}")
        if stack:  # one member per source, read (b)'s one-band first level
            self.spec = stack_spec(args.oof)
        elif common:  # read (b)'s solver, one kernel band per group, per-group sums for the read
            self.spec = model_spec(args.solver, args.n_iter, group_sums=True, merge=common_merge(*common))
        elif rescue:  # two bands at read (b)'s solver, with per-group sums for the bootstrap
            self.spec = model_spec(args.solver, args.n_iter, group_sums=True)
        elif joint:  # read (c): read (b)'s solver, one kernel band per extractor
            self.spec = model_spec(args.solver, args.n_iter, group_sums=getattr(args, "group_sums", False),
                                   merge=joint_merge(args.space))
        elif model_space or args.space in (ONOFF_SPACE, VOICE_SPACE):  # reads (a) and (b): one solver
            self.spec = model_spec(args.solver, args.n_iter, group_sums=getattr(args, "group_sums", False))
        else:  # tb registers share the film grid and folds
            self.spec = film_spec(args.solver, args.n_iter,
                                  TB_TS_SOLVER_PARAMS if args.register == "tb-enc-ts" else None)
        self.register_name = args.register
        if args.register == "films":
            windows = fm.load_windows(paths.derivatives)
            films = args.films.split(",") if getattr(args, "films", None) else None
            self.rows = film_rows(windows, args.sub, paths.cleaned, films)
            lead = float(getattr(args, "lead_trim_s", 0.0) or 0.0)
            tail = bool(getattr(args, "trim_final_frame", False))
            self.rows = edge_trimmed(self.rows, lead, tail)
            if stack:
                mask, mask_path = stack_mask(paths.out, args.sub)
                srcs = stack_sources(*stack)
                per, gates = film_sources(paths, self.rows, srcs)
                self.feats = combine_sources(per, srcs)
                self.label = stack_label(paths, args.space, srcs, gates, mask_path)
            elif common:
                self.feats, self.label = film_common_features(paths, self.rows, *common)
            elif rescue:
                block, member = rescue
                stream = rescue_stream(block)
                src = rescue_projection(paths.out, block, RESCUE_CORPUS["films"])
                base = read_projection(src)
                gates = None
                if stream in CHUNK_BLOCKS:  # word grid: word-on + base + member (DECIDED 2026-10-23)
                    wide = (load_chunk_member(paths.stimfeat, RESCUE_FILM_TABLE[stream], member, self.rows)
                            if member is not None else None)
                    feats, _ = film_rescue_chunk_features(
                        base, film_word_chunks(paths.stimfeat), self.rows, film_grid(paths.stimfeat, self.rows),
                        wide, member, film_wordless_chunks(paths.stimfeat))
                    modulators = ("band onoff = word-on (bins holding a token onset); base and member: each "
                                  "token takes its chunk's values, each band minus its mean over the window's "
                                  "word-on bins, 0 elsewhere")
                else:
                    long, gated = None, set()
                    if member is not None:
                        long = load_model_long(paths.stimfeat, RESCUE_FILM_TABLE[stream], member, self.rows)
                        gated = declared_undefined(paths.stimfeat).get(member, set())
                    feats, names = film_rescue_features(base, self.rows, long, member, gated)
                    if member is not None:
                        feats, gates = prune_indicators(feats, member, names)
                    modulators = "each band minus its mean over the film window's bins"
                self.feats = feats
                self.label = {"space": args.space, "base": str(src),
                              "base_sidecar": json.loads(src.with_suffix(".json").read_text()),
                              "member": member, "modulators": modulators,
                              **({"member_source": str(paths.stimfeat / "psytwill"
                                                       / f"{RESCUE_FILM_TABLE[stream]}_features.parquet"),
                                  "gates": gates} if member else {})}
            elif joint or model_space or args.space == ONOFF_SPACE:
                models = list(TB_TS_SPACES[args.space])
                text = [m for m in models if MODEL_SPACES[f"{MODEL_PREFIX}{m}"][0] == TEXT_TABLE]
                word_on = film_word_on_space(args.space)
                parts, gates = [], {}
                if word_on or text:
                    onsets = film_word_onsets(paths.stimfeat)
                    grid = film_grid(paths.stimfeat, self.rows)
                if word_on:
                    parts.append(film_word_on(onsets, self.rows, grid))
                for m in models:
                    if m in text:
                        feats, _ = load_film_text(paths.stimfeat, self.rows, m, onsets, grid)
                    else:
                        feats, names = load_film_model(paths.stimfeat, self.rows, f"{MODEL_PREFIX}{m}")
                        feats, gates[m] = prune_indicators(feats, m, names)
                    parts.append(feats)
                self.feats = stack_bands(parts) if len(parts) > 1 else parts[0]
                onoff = ("word-on: the window's bins holding a word onset (speech comes and goes "
                         "within a film; every film bin is on in both other streams)" if word_on else
                         "none: every film bin is on in both streams (zero once centred)")
                self.label = {"space": args.space, "onoff": onoff}
                if word_on or text:
                    self.label["word_onsets"] = (f"{paths.stimfeat / FILM_TOKENS} tokens aligned to "
                                                 f"movies/<film>/{FILM_ASR_WORDS} (film_word_onsets)")
                if text:
                    self.label["text"] = ("per bin, the mean of its words' defined values, minus its mean "
                                          "over the window's word-on bins; missing stays undefined")
                if joint:
                    self.label.update(source=str(paths.stimfeat / "psytwill"),
                                      extractors={e: list(v) for e, v in joint_merge(args.space).items()},
                                      weighting=JOINT_WEIGHTING,
                                      modulators="feature minus its mean over the film window's bins",
                                      gates=gates)
                elif model_space:
                    table, model = MODEL_SPACES[args.space]
                    self.label.update(source=str(paths.stimfeat / "psytwill" / f"{table}_features.parquet"),
                                      model=model, gates=gates.get(model))
                    if not text:
                        self.label["modulators"] = "feature minus its mean over the film window's bins"
            else:
                feats = frame_features(paths.features, args.space, self.rows["stimulus_id"])
                self.feats = {f.stimulus_id: f for f in feats}
                self.label = _label(paths, args.space)
            self.register = mark_edge_trims(film_register(windows, paths.cleaned, list(self.rows["stimulus_id"])),
                                            lead, tail)
            if stack:
                self.register = masked_register(self.register, mask)
        elif args.register in TS_REGISTERS:
            if getattr(args, "films", None):
                raise SystemExit("--films applies to the films register only")
            if args.space not in TB_TS_SPACES:
                raise SystemExit(f"{args.register} spaces: {sorted(TB_TS_SPACES)}")
            task, on_tables, cue = TS_REGISTERS[args.register]
            manifest = pd.read_csv(Path(paths.cleaned) / "manifest.tsv", sep="\t", dtype=str)
            self.runs = tb_ts_runs(manifest, args.sub, task)
            keep = None
            if cue is not None:
                keep = cue_paths(manifest, Path(load_config()["paths"]["bids_project_dir"]), task, cue)
                self.runs = self.runs[self.runs["path"].isin(keep)].reset_index(drop=True)
                if self.runs.empty:
                    raise RuntimeError(f"sub-{args.sub}: no cleaned {task} runs cued by {cue}")
            n_bins = {int(round(int(r.n_vol) * float(r.RepetitionTime) / fs_enc.FRAME_S))
                      for r in self.runs.itertuples(index=False)}
            if len(n_bins) != 1:
                raise RuntimeError(f"sub-{args.sub}: runs of different lengths {sorted(n_bins)}")
            (n,) = n_bins
            gated = declared_undefined(paths.stimfeat) if model_space or joint else None
            self.feats = {r.stem: load_run_features(paths.stimfeat, r, args.space, n, gated, on_tables)
                          for r in self.runs.itertuples(index=False)}
            if args.space == VOICE_SPACE:
                bids = Path(load_config()["paths"]["bids_project_dir"])
                for r in self.runs.itertuples(index=False):
                    ev = pd.read_csv(bids / f"sub-{r.sub}" / f"ses-{r.ses}" / "func" / f"{r.stem}_events.tsv", sep="\t")
                    self.feats[r.stem] = voice_features(self.feats[r.stem], ev[ev["trial_type"] == "word"],
                                                        tuple(on_tables))
            self.register = tb_ts_register(manifest, paths.cleaned, args.register, keep)
            self.label = {"space": args.space, "source": str(paths.stimfeat / "tb"),
                          "bands": {b: list(v) for b, v in TB_TS_SPACES[args.space].items()}}
            if args.space == VOICE_SPACE:
                self.label.update(voices=list(VOICES), voice_source="events `voice`, word rows")
            if model_space or joint:
                first, tables, gates = next(self.runs.itertuples(index=False)), {}, {}
                for band, (table, model) in TB_TS_SPACES[args.space].items():
                    if table not in tables:
                        tables[table] = _first_table(paths.stimfeat, first, table)
                    long, stamp = tables[table]
                    names = list(model_wide(long, model, stamp, n).columns)
                    names += [f"{c}:defined" for c in names if c in gated.get(model, set())]
                    self.feats, gates[model] = prune_indicators(self.feats, band, names)
                self.label["gates"] = gates if joint else gates[model]
            if joint:
                self.label.update(extractors={e: list(v) for e, v in joint_merge(args.space).items()},
                                  weighting=JOINT_WEIGHTING)
        else:
            if getattr(args, "films", None):
                raise SystemExit("--films applies to the films register only")
            self.bids_root = Path(load_config()["paths"]["bids_project_dir"])
            self.trials = tb_trials(paths.derivatives, self.bids_root, args.sub)
            if rescue:
                block, member = rescue
                src = rescue_projection(paths.out, block, RESCUE_CORPUS["tb-enc"])
                long = None
                if member is not None:
                    long = store_long(paths.stimfeat, RESCUE_TB_TABLE, member, coords=())
                images = image_rescue_features(read_projection(src), long, member)
            else:
                images = image_features(paths.stimfeat, args.space)
            used = sorted(set(self.trials["stimulus_id"]))
            missing = sorted(set(used) - set(images))
            if missing:
                raise RuntimeError(f"{args.space}: {len(missing)} TB images have no features, e.g. {missing[0]}")
            self.feats = {sid: images[sid] for sid in used}
            self.register = tb_register(paths.derivatives)
            if rescue:
                self.label = {"space": args.space, "base": str(src),
                              "base_sidecar": json.loads(src.with_suffix(".json").read_text()),
                              "member": member, "values": "raw per image, as TB_SPACES",
                              **({"member_source": str(paths.stimfeat / "psytwill" / f"{RESCUE_TB_TABLE}_features.parquet")}
                                 if member else {})}
            else:
                spec = TB_SPACES[args.space]
                self.label = {"space": args.space, "source": str(
                    paths.stimfeat / "psytwill" / f"{spec['group']}_features.parquet" if "group" in spec
                    else paths.stimfeat / spec["parquet"])}
                if "group" in spec:
                    self.label["read"] = "mmmget.features(grain='item')"
        self.sub = args.sub
        self.key = cache_key(feature_set_hash(self.feats.values()), self.register, self.spec, f"sub-{args.sub}")

    def design(self):
        if self.register_name == "films":
            return film_design(self.rows, self.feats, self.paths.cleaned)
        if self.register_name in TS_REGISTERS:
            return tb_ts_design(self.runs, self.feats, self.paths.cleaned)
        table = pd.read_csv(go.grayordinates_path(self.paths.cleaned), sep="\t")
        rows, y = tb_rows(self.trials, tb_betas(self.sub, self.trials, table, self.bids_root))
        x, bands = item_design(self.feats, rows["stimulus_id"])
        return x, y, rows["group"].to_numpy(), bands

    def summary(self) -> dict:
        first = next(iter(self.feats.values()))
        width = 1 if self.register_name == "tb-enc" else len(fs_enc.DELAYS_TR)
        out = {"register": self.register_name, "sub": self.sub,
               "bands": {b: (sl.stop - sl.start) * width for b, sl in first.bands.items()}}
        if self.register_name == "films":
            out.update(films=len(self.rows), volumes=int(self.rows["n"].sum()))
        elif self.register_name in TS_REGISTERS:
            out.update(runs=len(self.runs), sessions=int(self.runs["ses"].nunique()),
                       volumes=int((self.runs["n_vol"].astype(int) - TB_TS_DROP).sum()))
        else:
            out.update(trials=len(self.trials), images=len(self.feats))
        return out


def _label(paths: Paths, space: str) -> dict:
    side = paths.features / space / "cache.json"
    return {"space": space, "cache": str(paths.features / space),
            "cache_json": json.loads(side.read_text()) if side.exists() else None}


def cmd_plan(args) -> None:
    paths = Paths()
    req = Request(args, paths)
    cache = ScoreCache(paths.out)
    print(json.dumps({**req.summary(), "space": args.space, "spec_hash": req.key["spec_hash"],
                      "feature_hash": req.key["feature_hash"], "path": str(cache.path(req.key)),
                      "cached": cache.get(req.key) is not None,
                      **({"gates": req.label["gates"]} if "gates" in req.label else {})}, indent=2))


def cmd_score(args) -> None:
    if args.space.startswith(STACK_PREFIX):
        raise SystemExit(f"{STACK_PREFIX} spaces are fitted together, one job per subject: "
                         "harness.py stack --arm <arm> --sub ## --oof <route>")
    paths = Paths()
    req = Request(args, paths)
    cache = ScoreCache(paths.out)
    hit = cache.get(req.key)
    if hit is not None:
        print(f"cached: {cache.path(req.key)}\n{json.dumps(hit.summary)}")
        return
    t0 = time.time()
    x, y, groups, bands = req.design()
    t_load = time.time() - t0
    result = score(x, y, groups, bands, req.spec, backend=args.backend)
    seconds = {"load": round(t_load, 1), "score": round(time.time() - t0 - t_load, 1)}
    _ensure_root(paths.out)
    dest = cache.put(req.key, result, provenance(args.backend, seconds), req.label)
    print(f"wrote {dest}\n{json.dumps(result.summary)}\nfull fit {json.dumps(result.full_fit)}")


def stack_units(paths: Paths, rows: pd.DataFrame, register: dict, spec: StackSpec, sub: str,
                spaces: list[str], mask_path: Path) -> tuple[dict, dict]:
    """Every stacked space's sources, key and label (``Request`` builds the same key for one
    space), with each source's features loaded once."""
    srcs_of = {s: stack_sources(*parse_stack(s)) for s in spaces}
    order = list(dict.fromkeys(src for srcs in srcs_of.values() for src in srcs))
    per, gates = film_sources(paths, rows, order)
    units = {}
    for s, srcs in srcs_of.items():
        feats = combine_sources(per, srcs)
        units[s] = {"sources": srcs, "label": stack_label(paths, s, srcs, gates, mask_path),
                    "key": cache_key(feature_set_hash(feats.values()), register, spec, f"sub-{sub}")}
    return units, per


def draw_range(text: str) -> range:
    """``A:B`` -> draws A … B-1 (``--draws``)."""
    a, sep, b = text.partition(":")
    if not sep or not a.isdigit() or not b.isdigit() or not int(a) < int(b) <= 1000:
        raise ValueError(f"--draws {text!r}: expected A:B with 0 <= A < B <= 1000")
    return range(int(a), int(b))


def stack_job_spaces(arms: str | list[str], draws: str | None = None) -> list[str]:
    """A stack job's spaces: each arm's, then (``draws``) each draw arm's, once each in order.
    A draw arm's spaces without its draw (the opaque block alone) are the base arm's units.

    Several arms in one job fit each member once for all of them: a member's first-level fit
    is not cached (only unions are), so arms sharing a member (one control set's draws against
    four opaque blocks) would otherwise refit it in every job. A union's stack reads only its
    own members' out-of-fold predictions, so its score does not depend on which job fitted it."""
    arms = [arms] if isinstance(arms, str) else list(arms)
    if not arms:
        raise ValueError("a stack job needs at least one arm")
    spaces = [s for arm in arms for s in stack_spaces(arm)]
    if draws is not None:
        for arm in arms:
            if DRAW_ARM.fullmatch(arm):
                raise ValueError(f"--draws takes the base arm, not a draw arm ({arm!r})")
        for i in draw_range(draws):
            spaces += [s for arm in arms for s in stack_spaces(f"{arm}@d{i:03d}")]
    return list(dict.fromkeys(spaces))


def cmd_stack(args) -> None:
    try:
        spaces = stack_job_spaces(args.arm, args.draws)
        spec = stack_spec(args.oof)
    except ValueError as exc:
        raise SystemExit(str(exc))
    paths = Paths()
    cache = ScoreCache(paths.out)
    t0 = time.time()
    windows = fm.load_windows(paths.derivatives)
    rows = edge_trimmed(film_rows(windows, args.sub, paths.cleaned), args.lead_trim_s, args.trim_final_frame)
    mask, mask_path = stack_mask(paths.out, args.sub)
    register = masked_register(mark_edge_trims(film_register(windows, paths.cleaned, list(rows["stimulus_id"])),
                                               args.lead_trim_s, args.trim_final_frame), mask)
    units, per = stack_units(paths, rows, register, spec, args.sub, spaces, mask_path)
    todo, seen = {}, {}
    for s, u in units.items():
        ident = (u["key"]["spec_hash"], u["key"]["feature_hash"])
        if ident in seen:  # the same members as an earlier space: one unit
            print(f"{s}: same unit as {seen[ident]}")
            continue
        seen[ident] = s
        if cache.get(u["key"]) is not None:
            print(f"{s}: cached {cache.path(u['key'])}")
            continue
        todo[s] = u
    if not todo:
        print(f"every {' '.join(args.arm)} stacked unit is cached for sub-{args.sub}")
        return
    need = [src for src in per if any(src in u["sources"] for u in todo.values())]
    x, y, groups, bands = film_design(rows, combine_sources(per, need), paths.cleaned)
    t_load = time.time() - t0
    unions = {s: [source_band(src) for src in u["sources"]] for s, u in todo.items()}
    print(f"sub-{args.sub}: {len(todo)} unions over {len(need)} members, {int(mask.sum())} of "
          f"{mask.size} columns, design {x.shape}", flush=True)
    result = fit_stack(x, y, groups, bands, mask, unions, spec, args.backend)
    seconds = {"load": round(t_load, 1), "stack": round(time.time() - t0 - t_load, 1),
               "unions_in_job": len(todo), "members_in_job": len(need)}
    _ensure_root(paths.out)
    put_units(cache, todo, result, provenance(args.backend, seconds))


def put_units(cache, todo: dict, result: dict, prov: dict) -> dict:
    """Write each stacked unit; one a concurrent job wrote first is kept, not overwritten.

    Jobs check the cache only when they start, so two jobs can fit the same unit (arms sharing
    a group, draw jobs sharing their arm's base units). Its key is its sources' content, the
    spec and the register, so the first record stands and this job's copy is dropped.
    Returns {space: "wrote" | "kept"}."""
    from braintwill.ledger import Refusal

    done = {}
    for s, u in todo.items():
        try:
            dest = cache.put(u["key"], result[s], prov, u["label"])
        except Refusal:
            print(f"{s}: {cache.path(u['key'])} was written by a concurrent job meanwhile; kept it")
            done[s] = "kept"
            continue
        print(f"{s}: wrote {dest}\n  {json.dumps(result[s].summary)}")
        done[s] = "wrote"
    return done


# ---------------------------------------------------------------------------
# direction spaces (model-readout settle 3; module docstring)
# ---------------------------------------------------------------------------

DIR_PREFIX = "dir-"
DIR_COMPONENT = re.compile(r"c(\d{3,4})")


def parse_direction(space: str) -> tuple[str, int]:
    """``dir-<B>.c<NNN>`` -> (B, NNN); B a projectable block or ``<letter>.<tag>``. Loud otherwise."""
    if not space.startswith(DIR_PREFIX):
        raise ValueError(f"{space!r} is not a direction space")
    block, dot, comp = space[len(DIR_PREFIX):].rpartition(".")
    m = DIR_COMPONENT.fullmatch(comp)
    if not dot or not m:
        raise ValueError(f"{space!r}: expected {DIR_PREFIX}<block>.c<NNN>")
    try:
        block_stream(block)
    except ValueError as exc:
        raise ValueError(f"{space}: {exc}") from None
    return block, int(m.group(1))


def direction_space(block: str, c: int) -> str:
    return f"{DIR_PREFIX}{block}.c{c:03d}"


def direction_spec() -> EncodingSpec:
    """Read (b)'s one-band ridge by the primal route; no per-group sums (module docstring)."""
    from dataclasses import replace

    return EncodingSpec(ridge=replace(model_spec().ridge, primal=True), outer_folds=OUTER_FOLDS)


def direction_features(block_feats: dict[str, FrameFeatures], band: str, c: int, space: str
                       ) -> dict[str, FrameFeatures]:
    """Column ``c`` of a block source's band, alone, under band ``space``."""
    out = {}
    for sid, f in block_feats.items():
        sl = f.bands[band]
        if not 0 <= c < sl.stop - sl.start:
            raise ValueError(f"{space}: component {c} outside the block's {sl.stop - sl.start}")
        out[sid] = FrameFeatures(sid, f.times, f.x[:, sl.start + c:sl.start + c + 1].copy(), f.frame_s,
                                 {space: slice(0, 1)})
    return out


def direction_columns(sl: slice, k: int, c: int, n_delays: int) -> np.ndarray:
    """Component ``c``'s columns in a ``k``-wide band's FIR design (``fir_design``: a band's
    columns run delay by delay, all ``k`` features at each)."""
    if sl.stop - sl.start != k * n_delays:
        raise ValueError(f"band spans {sl.stop - sl.start} columns, not {k} x {n_delays} delays")
    return sl.start + np.arange(n_delays) * k + c


def component_range(text: str | None, k: int) -> range:
    """``A:B`` -> components A … B-1 of a k-wide block (default: all of them)."""
    if text is None:
        return range(k)
    a, sep, b = text.partition(":")
    if not sep or not a.isdigit() or not b.isdigit() or not int(a) < int(b) <= k:
        raise ValueError(f"--components {text!r}: expected A:B with 0 <= A < B <= {k}")
    return range(int(a), int(b))


def direction_label(paths: "Paths", block: str, c: int, mask_path: Path) -> dict:
    proj = rescue_projection(paths.out, block, RESCUE_CORPUS["films"])
    return {"space": direction_space(block, c), "block": block, "component": c, "source": f"block:{block}",
            "projection": str(proj), "projection_sidecar": json.loads(proj.with_suffix(".json").read_text()),
            "engine": "one band, primal ridge (himalaya RidgeCV; braintwill RidgeSpec.primal), read (b)'s spec",
            "modulators": ("the block source's placement (film_block_words for chunk-keyed blocks, "
                           "film_block_frames otherwise)"),
            "scored_columns": str(mask_path), "development": "." in block and block.partition(".")[2].startswith("dev")}


def direction_setup(paths: "Paths", block: str, sub: str) -> dict:
    """What every direction of ``block`` shares for ``sub``: the pool's rows, the reliability
    mask, the masked register, the block source's features (band ``block-<B>``) and its k."""
    try:
        block_stream(block)
    except ValueError as exc:
        raise SystemExit(str(exc))
    windows = fm.load_windows(paths.derivatives)
    rows = film_rows(windows, sub, paths.cleaned)
    mask, mask_path = stack_mask(paths.out, sub)
    register = masked_register(film_register(windows, paths.cleaned, list(rows["stimulus_id"])), mask)
    src = f"block:{block}"
    band = source_band(src)
    feats = film_sources(paths, rows, [src])[0][src]
    first = next(iter(feats.values())).bands[band]
    return {"rows": rows, "mask": mask, "mask_path": mask_path, "register": register, "feats": feats,
            "band": band, "k": first.stop - first.start}


def direction_key(setup: dict, block: str, c: int, sub: str) -> dict:
    """The cache key of direction ``c`` of ``block`` for ``sub`` (``directions`` writes it)."""
    feats = direction_features(setup["feats"], setup["band"], c, direction_space(block, c))
    return cache_key(feature_set_hash(feats.values()), setup["register"], direction_spec(), f"sub-{sub}")


def cmd_directions(args) -> None:
    paths = Paths()
    cache = ScoreCache(paths.out)
    spec = direction_spec()
    t0 = time.time()
    setup = direction_setup(paths, args.block, args.sub)
    rows, mask, mask_path, feats, band, k = (setup[n] for n in ("rows", "mask", "mask_path", "feats", "band", "k"))
    try:
        comps = component_range(args.components, k)
    except ValueError as exc:
        raise SystemExit(str(exc))
    todo = {}
    for c in comps:
        space = direction_space(args.block, c)
        key = direction_key(setup, args.block, c, args.sub)
        if cache.get(key) is not None:
            print(f"{space}: cached {cache.path(key)}")
            continue
        todo[space] = (c, key)
    if not todo:
        print(f"every {args.block} direction asked for is cached for sub-{args.sub}")
        return
    x, y, groups, bands = film_design(rows, feats, paths.cleaned)
    y = np.array(y, dtype=np.float32, copy=True)
    y[:, ~mask] = np.nan  # fitted columns: the mask's (as fit_stack)
    n_delays = len(fs_enc.DELAYS_TR)
    t_load = time.time() - t0
    print(f"sub-{args.sub}: {len(todo)} of {len(comps)} directions of {args.block} (k {k}) to fit, "
          f"{int(mask.sum())} of {mask.size} columns, design {x.shape}", flush=True)
    _ensure_root(paths.out)
    for space, (c, key) in todo.items():
        t1 = time.time()
        result = score(x[:, direction_columns(bands[band], k, c, n_delays)], y, groups,
                       {space: slice(0, n_delays)}, spec, backend=args.backend)
        seconds = {"load": round(t_load, 1), "score": round(time.time() - t1, 1)}
        dest = cache.put(key, result, provenance(args.backend, seconds), direction_label(paths, args.block, c,
                                                                                         mask_path))
        print(f"{space}: wrote {dest} ({seconds['score']} s)", flush=True)


# ---------------------------------------------------------------------------
# subspace spaces (model-readout settle 3; module docstring)
# ---------------------------------------------------------------------------

SUB_PREFIX = "sub-"
#: Where ``rescue.py project --subspaces`` writes a block's subspace coordinates on a corpus.
SUBSPACE_PROJECTION = Path("subspaces") / "projection"
#: A subspace object's name as psytwill ``space subspaces`` writes it: ``S``, ``U``, ``U:<m>``,
#: and draws ``S@dNNN``, ``U@dNNN``, ``ref@dNNN``, ``S@<m>.dNNN``; ``speed_draws.py`` adds ``U@slow.dNNN``.
SUB_OBJECT = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?::[A-Za-z0-9_.-]+)?(?:@(?:[A-Za-z0-9_.-]+\.)?d\d{3})?")


def subspace_spec() -> EncodingSpec:
    """``direction_spec`` keeping per-group sums: settle 3's read is a paired film bootstrap
    over objects (``braintwill.encoding.combination_stats``)."""
    from dataclasses import replace

    return replace(direction_spec(), group_sums=True)


def subspace_projection(out: Path, block: str, corpus: str) -> Path:
    return Path(out) / SUBSPACE_PROJECTION / f"{corpus}_{block}.parquet"


def subspace_space(block: str, obj: str) -> str:
    """``sub-<B>/<object>``; B a projectable block or ``<letter>.<tag>``. Loud otherwise."""
    block_stream(block)
    if not SUB_OBJECT.fullmatch(obj):
        raise ValueError(f"subspace object {obj!r} does not match {SUB_OBJECT.pattern}")
    return f"{SUB_PREFIX}{block}/{obj}"


def parse_subspace(space: str) -> tuple[str, str]:
    """``sub-<B>/<object>`` -> (B, object). Loud on anything else."""
    if not space.startswith(SUB_PREFIX) or "/" not in space:
        raise ValueError(f"{space!r}: expected {SUB_PREFIX}<block>/<object>")
    block, _, obj = space[len(SUB_PREFIX):].partition("/")
    try:
        subspace_space(block, obj)
    except ValueError as exc:
        raise ValueError(f"{space}: {exc}") from None
    return block, obj


def read_subspace_projection(path: Path) -> tuple[pd.DataFrame, dict]:
    """``rescue.py project --subspaces``'s table and psytwill's meta (its objects); loud if missing."""
    w = read_projection(path)  # also requires rescue.py's own sidecar
    meta_path = Path(path).with_name(Path(path).name.removesuffix(".parquet") + ".meta.json")
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} is missing: psytwill's meta lists the subspace objects")
    meta = json.loads(meta_path.read_text())
    if "subspaces" not in meta:
        raise SystemExit(f"{meta_path} is a block projection's meta, not a subspace projection's")
    return w, meta


def projection_keys(base: pd.DataFrame) -> list[str]:
    """A projection's row keys: film and transcript chunk (L), or film and time (V, A)."""
    return ["stimulus_id", "chunk_idx" if "chunk_idx" in base.columns else "time"]


def speed_draws_path(proj: Path) -> Path:
    """Where ``speed_draws.py`` writes a subspace projection's speed-matched draws."""
    return Path(proj).with_name(Path(proj).name.removesuffix(".parquet") + ".speed.parquet")


def projection_stamp(proj: Path) -> dict:
    s = Path(proj).stat()
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def add_speed_draws(base: pd.DataFrame, meta: dict, proj: Path) -> tuple[pd.DataFrame, dict]:
    """The projection with ``speed_draws.py``'s draws as further objects. Loud when the draws are
    missing, were made from another version of the projection, or have other rows."""
    path = speed_draws_path(proj)
    if not path.exists():
        raise SystemExit(f"{path} is missing; run speed_draws.py for this block")
    side = json.loads(path.with_suffix(".json").read_text())
    if side["projection_stamp"] != projection_stamp(proj):
        raise SystemExit(f"{path} was made from another version of {proj}; rerun speed_draws.py")
    extra = pd.read_parquet(path)
    keys = projection_keys(base)
    if projection_keys(extra) != keys or not extra[keys].reset_index(drop=True).equals(base[keys].reset_index(drop=True)):
        raise SystemExit(f"{path}: its rows are not {proj}'s")
    merged = pd.concat([base.reset_index(drop=True), extra.drop(columns=keys)], axis=1)
    sub = meta["subspaces"]
    return merged, {**meta, "subspaces": {**sub, "objects": {**sub["objects"], **side["objects"]}}}


def subspace_columns(base: pd.DataFrame, obj: str, dim: int) -> list[str]:
    """Object ``obj``'s ``<obj>__<jjj>`` columns; loud if the table lacks any."""
    cols = [f"{obj}__{j:03d}" for j in range(dim)]
    missing = [c for c in cols if c not in base.columns]
    if missing:
        raise RuntimeError(f"subspace {obj}: the projection lacks {len(missing)} of its {dim} columns "
                           f"(e.g. {missing[0]})")
    return cols


def subspace_features(base: pd.DataFrame, block: str, obj: str, dim: int, rows: pd.DataFrame,
                      grid: dict[str, int], tokens: pd.DataFrame | None, wordless: pd.DataFrame | None
                      ) -> dict[str, FrameFeatures]:
    """One object's coordinates per window film under band ``sub-<B>/<object>``, placed as the
    block's own source is (``film_block_words`` for a chunk-keyed block, else ``film_block_frames``)."""
    space = subspace_space(block, obj)
    chunked = block_stream(block) in CHUNK_BLOCKS
    keys = ["stimulus_id", "chunk_idx"] if chunked else ["stimulus_id", "time"]
    one = base[keys + subspace_columns(base, obj, dim)]
    if chunked:
        return film_block_words(one, tokens, rows, grid, space, wordless)
    return film_block_frames(one, rows, grid, space)


def subspace_objects(meta: dict, names: list[str] | None) -> dict[str, dict]:
    """The objects to score: every one with a dimension (default) or the named ones."""
    objs = meta["subspaces"]["objects"]
    if names:
        missing = [n for n in names if n not in objs]
        if missing:
            raise SystemExit(f"--objects: {', '.join(missing)} not in the projection ({len(objs)} objects)")
        empty = [n for n in names if not objs[n]["dim"]]
        if empty:
            raise SystemExit(f"--objects: {', '.join(empty)} have no dimensions")
        return {n: objs[n] for n in names}
    return {n: o for n, o in objs.items() if o["dim"]}


def spans_parent(objs: dict[str, dict], obj: str) -> str:
    """``obj``, or the subspace it was drawn in when the draw has all its dimensions.

    psytwill draws such a span as the parent itself (same coordinates, another name), so it is
    the parent's fit: ``subspaces`` fits it once and the reader looks it up there.
    """
    parent = objs[obj].get("draw_of")
    return parent if parent in objs and objs[parent]["dim"] == objs[obj]["dim"] else obj


def scored_subspaces(objs: dict[str, dict], draws: int | None) -> dict[str, dict]:
    """``objs`` cut to its first ``draws`` draws of each kind (None: all), each span once."""
    keep = {}
    for n in objs:
        m = re.fullmatch(r".*[@.]d(\d{3})", n) if "@" in n else None
        if m is None or draws is None or int(m.group(1)) < draws:
            p = spans_parent(objs, n)
            keep[p] = objs[p]
    return keep


def mask_incomplete(base: pd.DataFrame) -> pd.DataFrame:
    """``base`` with a row undefined for every object where it is undefined for any.

    Objects read different members, so a row one member cannot describe (an image statistic that
    is 0/0 on a black frame) places some objects and not others. Compared objects must average the
    same frames.
    """
    cols = [c for c in base.columns if "__" in c]
    bad = base[cols].isna().any(axis=1).to_numpy()
    if not bad.any():
        return base
    out = base.copy()
    out.loc[bad, cols] = np.nan
    return out


def defined_volumes(f: FrameFeatures, starts: np.ndarray, tr: float, delays=fs_enc.DELAYS_TR) -> np.ndarray:
    """Which volumes have a fully defined frame in every FIR span (``binned`` refuses the others)."""
    ok = np.r_[0, np.cumsum(np.isfinite(f.x).all(axis=1))]
    keep = np.ones(len(starts), bool)
    for d in delays:
        a = np.asarray(starts, float) - d * tr
        lo, hi = (np.searchsorted(f.times, a + w - 1e-6, side="left") for w in (0.0, tr))
        keep &= ok[hi] > ok[lo]
    return keep


def keep_volumes(rows: pd.DataFrame, keep: dict[str, np.ndarray]) -> pd.DataFrame:
    """``rows`` cut to the volumes ``keep`` marks, one row per run of consecutive kept volumes.
    A film left with no volume is an error."""
    out = []
    for r in rows.to_dict("records"):
        k = np.asarray(keep[r["stimulus_id"]], bool)
        if k.size != int(r["n"]):
            raise ValueError(f"{r['stimulus_id']}: {k.size} flags for {r['n']} volumes")
        if not k.any():
            raise RuntimeError(f"{r['stimulus_id']}: no volume is left after dropping undefined ones")
        edge = np.flatnonzero(np.diff(np.r_[0, k.astype(int), 0]))
        out += [{**r, "start": int(r["start"]) + int(a), "n": int(b - a)} for a, b in zip(edge[::2], edge[1::2])]
    return pd.DataFrame(out, columns=rows.columns)


def mark_dropped_volumes(register: dict, rows: pd.DataFrame, keep: dict[str, np.ndarray]) -> dict:
    """``register`` recording which volumes were dropped, so a score is keyed on the volumes it used."""
    h = hashlib.sha256()
    for r in rows.itertuples(index=False):
        h.update(f"{r.stimulus_id}:{int(r.start)}:".encode() + np.packbits(keep[r.stimulus_id]).tobytes())
    return {**register, "undefined_volumes_dropped": {
        "rule": "a volume with an FIR span holding no frame every object is defined on",
        "n": int(sum((~k).sum() for k in keep.values())), "sha256": h.hexdigest()}}


def subspace_label(paths: "Paths", block: str, obj: str, info: dict, proj: Path, mask_path: Path) -> dict:
    return {"space": subspace_space(block, obj), "block": block, "object": obj, "kind": info["kind"],
            "dim": info["dim"], "gate_passed": info.get("gate_passed"), "draw_of": info.get("draw_of"),
            **({"speed_draws": str(speed_draws_path(proj)), "speed": info["speed"], "tilt": info["tilt"]}
               if "tilt" in info else {}),
            "projection": str(proj), "projection_sidecar": json.loads(proj.with_suffix(".json").read_text()),
            "engine": "one band, primal ridge (himalaya RidgeCV; braintwill RidgeSpec.primal), read (b)'s spec",
            "modulators": ("the block source's placement (film_block_words for chunk-keyed blocks, "
                           "film_block_frames otherwise)"),
            "scored_columns": str(mask_path), "development": "." in block and block.partition(".")[2].startswith("dev")}


def subspace_setup(paths: "Paths", block: str, sub: str, lead_trim_s: float = 0.0,
                   trim_final: bool = False, drop_undefined: bool = False, speed_draws: bool = False) -> dict:
    """What every subspace object of ``block`` shares for ``sub``: the pool's rows after the films
    edge trims, the reliability mask, the masked register, the projection and its objects, and the
    film grid. A causal projection is undefined at each film's start, so it needs the lead trim.

    ``drop_undefined``: a frame undefined for any object is undefined for all (``mask_incomplete``),
    and volumes that read only such frames are dropped (``fit_rows``). ``rows`` keeps whole windows,
    which the features are centred over.

    ``speed_draws``: also the speed-matched draws ``speed_draws.py`` wrote beside the projection."""
    try:
        block_stream(block)
    except ValueError as exc:
        raise SystemExit(str(exc))
    proj = subspace_projection(paths.out, block, RESCUE_CORPUS["films"])
    base, meta = read_subspace_projection(proj)
    if speed_draws:
        base, meta = add_speed_draws(base, meta, proj)
    windows = fm.load_windows(paths.derivatives)
    rows = edge_trimmed(film_rows(windows, sub, paths.cleaned), lead_trim_s, trim_final)
    mask, mask_path = stack_mask(paths.out, sub)
    register = masked_register(mark_edge_trims(film_register(windows, paths.cleaned, list(rows["stimulus_id"])),
                                               lead_trim_s, trim_final), mask)
    chunked = block_stream(block) in CHUNK_BLOCKS
    st = {"rows": rows, "fit_rows": rows, "mask": mask, "mask_path": mask_path, "register": register, "base": base,
            "meta": meta, "proj": proj, "grid": film_grid(paths.stimfeat, rows),
            "tokens": film_word_chunks(paths.stimfeat) if chunked else None,
            "wordless": film_wordless_chunks(paths.stimfeat) if chunked else None}
    if drop_undefined:
        st["base"] = mask_incomplete(base)
        probe = next(n for n, o in meta["subspaces"]["objects"].items() if o["dim"])  # every object shares the mask
        feats = subspace_features(st["base"], block, probe, 1, rows, st["grid"], st["tokens"], st["wordless"])
        keep = {r.stimulus_id: defined_volumes(feats[r.stimulus_id], placed_volume_starts(r, float(r.repetition_time)),
                                               float(r.repetition_time)) for r in rows.itertuples(index=False)}
        st["fit_rows"] = keep_volumes(rows, keep)
        st["register"] = mark_dropped_volumes(register, rows, keep)
    return st


def subspace_key(st: dict, block: str, obj: str, info: dict, sub: str) -> tuple[dict[str, FrameFeatures], dict]:
    """Object ``obj``'s features and cache key for ``sub`` (``subspaces`` writes it; a reader looks it up)."""
    feats = subspace_features(st["base"], block, obj, info["dim"], st["rows"], st["grid"], st["tokens"],
                              st["wordless"])
    return feats, cache_key(feature_set_hash(feats.values()), st["register"], subspace_spec(), f"sub-{sub}")


def cmd_subspaces(args) -> None:
    paths = Paths()
    cache = ScoreCache(paths.out)
    spec = subspace_spec()
    t0 = time.time()
    st = subspace_setup(paths, args.block, args.sub, args.lead_trim_s, args.trim_final_frame, args.drop_undefined,
                        args.speed_draws)
    every = st["meta"]["subspaces"]["objects"]
    named = [spans_parent(every, x) if x in every else x for x in (args.objects or "").split(",") if x]
    objs = subspace_objects(st["meta"], named or None)
    if not named:
        objs = scored_subspaces(objs, args.draws)
    todo = {}
    for obj, info in objs.items():
        space = subspace_space(args.block, obj)
        feats, key = subspace_key(st, args.block, obj, info, args.sub)
        if cache.get(key) is not None:
            print(f"{space}: cached {cache.path(key)}")
            continue
        todo[space] = (obj, info, feats, key)
    if not todo:
        print(f"every {args.block} subspace object asked for is cached for sub-{args.sub}")
        return
    y, groups = film_responses(st["fit_rows"], paths.cleaned)
    y = np.array(y, dtype=np.float32, copy=True)
    y[:, ~st["mask"]] = np.nan  # fitted columns: the mask's (as fit_stack)
    t_load = time.time() - t0
    print(f"sub-{args.sub}: {len(todo)} of {len(objs)} subspace objects of {args.block} to fit, "
          f"{int(st['mask'].sum())} of {st['mask'].size} columns, "
          f"{int(st['fit_rows']['n'].sum())} of {int(st['rows']['n'].sum())} volumes", flush=True)
    _ensure_root(paths.out)
    for space, (obj, info, feats, key) in todo.items():
        t1 = time.time()
        x, bands = film_fir(st["fit_rows"], feats)
        result = score(x, y, groups, {space: bands[space]}, spec, backend=args.backend)
        seconds = {"load": round(t_load, 1), "score": round(time.time() - t1, 1)}
        dest = cache.put(key, result, provenance(args.backend, seconds),
                         subspace_label(paths, args.block, obj, info, st["proj"], st["mask_path"]))
        print(f"{space}: wrote {dest} ({info['dim']} dims, {seconds['score']} s)", flush=True)


# ---------------------------------------------------------------------------
# equivalence with functional-space's encoders (settle 2)
# ---------------------------------------------------------------------------

#: How close a braintwill full-data fit must come to a functional-space job's recorded
#: encoder diagnostics. Counts are exact. The sidecar rounds CV quantiles to 4 dp, so they
#: may differ by one unit there. Fractions of columns at a grid edge may differ by GPU
#: float noise flipping a column's chosen α between neighbours: ≤ 0.001 (~80 columns).
TOLERANCE = {"exact": ("n_samples", "n_features", "n_targets", "alpha_median"),
             "cv_quantile_abs": 1e-4, "edge_fraction_abs": 1e-3, "cv_neg_mse_median_abs": 1e-5}


def compare(ours: dict, ref: dict) -> dict:
    out, ok = {}, True
    for k in TOLERANCE["exact"]:
        out[k] = {"ours": ours[k], "ref": ref[k], "pass": ours[k] == ref[k]}
    for k in ("alpha_at_grid_edge", "alpha_at_low_edge", "alpha_at_high_edge"):
        d = abs(ours[k] - ref[k])
        out[k] = {"ours": ours[k], "ref": ref[k], "abs_diff": d, "pass": d <= TOLERANCE["edge_fraction_abs"]}
    d = abs(ours["cv_neg_mse_median"] - ref["cv_neg_mse_median"])
    out["cv_neg_mse_median"] = {"ours": ours["cv_neg_mse_median"], "ref": ref["cv_neg_mse_median"],
                                "abs_diff": d, "pass": d <= TOLERANCE["cv_neg_mse_median_abs"]}
    q = np.abs(np.subtract(ours["cv_1_plus_score_q50_q95_q99"], ref["cv_1_plus_score_q50_q95_q99"]))
    out["cv_1_plus_score_q50_q95_q99"] = {"ours": ours["cv_1_plus_score_q50_q95_q99"],
                                          "ref": ref["cv_1_plus_score_q50_q95_q99"],
                                          "abs_diff": q.tolist(),
                                          "pass": bool(np.all(q <= TOLERANCE["cv_quantile_abs"] + 1e-9))}
    ok = all(v["pass"] for v in out.values())
    return {"pass": bool(ok), "fields": out}


def cmd_equivalence(args) -> None:
    import partitions as pt
    import stimulus_route as sr

    paths = Paths()
    job_dir = sr.out_dir(paths.derivatives, args.space, args.scenario, args.pct, args.draw, args.target)
    side = json.loads((job_dir / "stimulus.json").read_text())
    placed = sr.route_placement(job_dir) == FRAME_PLACEMENT  # the rule the fits compared with used
    windows = fm.load_windows(paths.derivatives)
    rows = sr.job_films(pt.load_partitions(paths.derivatives), windows, args.scenario, args.pct, args.draw,
                        args.target)
    spec = film_spec()
    record = {"space": args.space, "job": side["job"], "job_code_version": side["code_version"],
              "job_backend": side["backend"], "tolerance": TOLERANCE,
              "frame_placement": FRAME_PLACEMENT if placed else fs_enc.EXACT_ONSET, "subjects": {}}
    for s in sorted(rows):
        r = film_rows(windows, s, paths.cleaned, list(rows[s]["stimulus_id"]))  # the held-out guard, same row order
        feats = {f.stimulus_id: f for f in frame_features(paths.features, args.space, r["stimulus_id"])}
        x, y, groups, bands = film_design(r, feats, paths.cleaned, placed=placed)
        # the design and responses are functional-space's, bit for bit
        x0, y0, g0, b0 = fs_enc.film_design(r, paths.features, args.space, paths.cleaned, placed=placed)
        y0 = fs_enc._zscore_film_windows(y0, g0)
        same = {"x": bool(np.array_equal(x, x0)), "y": bool(np.array_equal(y, y0, equal_nan=True)),
                "groups": bool(np.array_equal(groups, g0)), "bands": bands == b0}
        t0 = time.time()
        fit = BandedRidge(bands, spec.ridge, args.backend).fit(x, y, groups)
        ours = fit.diagnostics(x.shape[0], x.shape[1])
        cmp = compare(ours, side["encoders"][f"sub-{s}"])
        cmp["design_identical"] = same
        cmp["pass"] = cmp["pass"] and all(same.values())
        cmp["seconds"] = round(time.time() - t0, 1)
        record["subjects"][f"sub-{s}"] = cmp
        print(f"sub-{s}: pass={cmp['pass']} design={same} "
              f"cv q={ours['cv_1_plus_score_q50_q95_q99']} vs {side['encoders'][f'sub-{s}']['cv_1_plus_score_q50_q95_q99']}",
              flush=True)
    record["pass"] = all(v["pass"] for v in record["subjects"].values())
    record["provenance"] = provenance(args.backend, {})
    _ensure_root(paths.out)
    dest = paths.out / "equivalence" / (f"{args.space}_{args.scenario}_pct-{args.pct:03d}_draw-{args.draw:02d}"
                                        f"_target-{args.target}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{'PASS' if record['pass'] else 'FAIL'} -> {dest}")


KNOWN_SPACES = set(fs_enc.FEATURE_SPACES) | set(TB_SPACES) | set(TB_TS_SPACES)


def add_edge_trim_args(p: argparse.ArgumentParser) -> None:
    """The films edge trims (``score``, ``stack``, and the readers that rebuild their keys)."""
    p.add_argument("--lead-trim-s", type=float, default=0.0,
                   help="films: drop each window's leading volumes whose FIR reads reach film time below "
                        "this (trim_lead), e.g. a causal projection's w/2; recorded in the register key")
    p.add_argument("--trim-final-frame", action="store_true",
                   help="films: drop each window's trailing volumes whose FIR reads reach the film's final "
                        "(partial) frame (trim_final_frame); recorded in the register key")


def add_drop_undefined_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--drop-undefined", action="store_true",
                   help="leave a film frame undefined for every object when any is undefined on it (a black "
                        "frame), and drop the volumes that read only such frames; recorded in the register key")


def add_speed_draws_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--speed-draws", action="store_true",
                   help="include the speed-matched draws of U that speed_draws.py wrote beside the projection")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    for name in ("plan", "score"):
        p = sub.add_parser(name)
        p.add_argument("--register", choices=("films", "tb-enc", *TS_REGISTERS), default="films")
        p.add_argument("--space", required=True,
                       help=f"one of {', '.join(sorted(KNOWN_SPACES))}, {RESCUE_PREFIX}<block>[+<member>], "
                            f"or {COMMON_PREFIX}<arm>.<group>[+<group>...] (commonality.py spaces lists them)")
        p.add_argument("--sub", required=True)
        p.add_argument("--films", help="comma-separated subset of the alignment pool (default: all of it)")
        p.add_argument("--solver", choices=("random_search", "hyper_gradient"), default="random_search")
        p.add_argument("--n-iter", type=int, default=None)
        p.add_argument("--backend", default="torch_cuda")
        p.add_argument("--group-sums", action="store_true",
                       help="model and onoff spaces: keep per-group sums (a separate spec hash), e.g. to "
                            "check how much of the held-out loss one group carries")
        p.add_argument("--oof", choices=STACK_OOF, help=f"{STACK_PREFIX} spaces: the stacking route (required)")
        add_edge_trim_args(p)
    k = sub.add_parser("stack")
    add_edge_trim_args(k)
    k.add_argument("--arm", required=True, nargs="+",
                   help="one or more arms; their members are fitted once for all of them")
    k.add_argument("--sub", required=True)
    k.add_argument("--oof", choices=STACK_OOF, required=True)
    k.add_argument("--draws", help="A:B: also stack draws A..B-1 of each arm's control set (arm@dNNN)")
    k.add_argument("--backend", default="torch_cuda")
    d = sub.add_parser("directions")
    d.add_argument("--block", required=True, help="a projectable block (V, A, L) or <letter>.<tag>")
    d.add_argument("--sub", required=True)
    d.add_argument("--components", help="A:B: components A..B-1 only (default: every component)")
    d.add_argument("--backend", default="numpy", help="the primal route is cheap on CPU")
    u = sub.add_parser("subspaces")
    u.add_argument("--block", required=True, help="a projectable block (V, A, L) or <letter>.<tag>")
    u.add_argument("--sub", required=True)
    u.add_argument("--objects", help="comma-separated objects (default: every object with a dimension)")
    u.add_argument("--draws", type=int, help="without --objects: the first N draws of each kind only (default: all)")
    add_edge_trim_args(u)
    add_drop_undefined_arg(u)
    add_speed_draws_arg(u)
    u.add_argument("--backend", default="numpy", help="the primal route runs on numpy only")
    e = sub.add_parser("equivalence")
    e.add_argument("--space", choices=list(fs_enc.FEATURE_SPACES), required=True)
    e.add_argument("--scenario", default="primary")
    e.add_argument("--pct", type=int, default=0)
    e.add_argument("--draw", type=int, default=0)
    e.add_argument("--target", required=True)
    e.add_argument("--backend", default="torch_cuda")
    args = ap.parse_args()
    {"plan": cmd_plan, "score": cmd_score, "stack": cmd_stack, "directions": cmd_directions,
     "subspaces": cmd_subspaces, "equivalence": cmd_equivalence}[args.verb](args)


if __name__ == "__main__":
    main()
