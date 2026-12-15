#!/usr/bin/env python3
"""Brain rescue test for psytwill-space members (psytwill-space-next settle 2).

A member the rest of its block covers is pruned unless it adds unique brain variance. The
test (mmmdata-agents psytwill-space-next, DECIDED 2026-10-16) is an add-one ΔR²: per subject
and register, the reduced block's scores alone (``rescue-<B>``) against the reduced block
plus the member (``rescue-<B>+<m>``), both scored by the harness (``harness.py score``) with
per-group sums kept. This driver writes the reduced block's projection the harness reads and
applies the rule to the cached scores. It fits nothing itself.

Verbs:

  project  the reduced block's fit (a ``psytwill space fit`` manifest) projected onto one
           corpus: ``movies`` (the films' frames, 0.5 s grid; block L: the films' transcript
           chunks, which the harness places on the word grid) or ``shared1000`` (images, V
           only) -> ``<derivatives>/encoding_harness/rescue/projection/<corpus>_<B>.parquet``
           plus a ``.json`` sidecar pinning the manifest and weights by sha256. ``--k``
           projects through fewer components than the fit's k: a row is placed only where
           its present members span k directions, so a block with gated (often absent)
           members needs k at or below its always-present members' whitened rank to place
           every frame. Every projected block is a rescue block and a ``block:<B>``
           commonality-arm source (``harness.film_block_features``). ``--subspaces`` writes a
           ``psytwill space subspaces`` result's objects instead (films only), to
           ``<derivatives>/encoding_harness/subspaces/projection/movies_<B>.parquet``: the
           harness's ``subspaces`` verb scores each one
  released a released block's film scores as the stimulus feature store holds them, written where
           ``project`` writes (films; V, A or D). ``--k`` keeps the first K components. This is
           not ``project --k``: a release places a row with absent members at the largest k its
           pattern solves stably and a reader takes the first K, while ``project --k`` re-solves
           at K, so the two differ on every such row. A row placed below K is undefined past its
           own k, as in the store
  read     one register's rule over every subject for a block and its members -> JSON + CSV
  compare  descriptive, no rule: named arms (any harness spaces with per-group sums) side by
           side per ROI, with paired bootstrap intervals for each arm and each named contrast
           (arm minus arm) -> JSON + CSV + a median-over-subjects CSV

The rule (``RULE``): per subject and ROI (HCP-MMP1's 22 sections, ``families.familyD``), the
mean ΔR² over columns in the ROI and in the register's reliability mask; a one-sided
bootstrap p over the register's CV groups (films; items or whole triplets on tb-enc),
paired (one draw of counts per subject, used for the base and every member), Holm-adjusted
across the ROIs scored for that member and subject. A member is rescued on the register if
one ROI has adjusted p < ``alpha`` in at least ``min_subjects`` subjects **and** the median
over subjects of its ROI-mean ΔR² is at least ``floor``. An ROI with fewer than ``min_cols``
masked columns in a subject is not scored for that subject.

Usage:
    python rescue.py project --block V --corpus movies --manifest <fit>.json
    python rescue.py released --block A.<tag> --release <version> [--k <k>]
    python rescue.py read --block V --members m1,m2 --register films --out <dir>
    python rescue.py project --block A.<tag> --corpus movies --manifest <fit>.json [--k <k>]
    python rescue.py project --block L.<tag> --corpus movies --manifest <fit>.json --subspaces <sub>.json
    python rescue.py compare --name <name> --register films --out <dir> \
        --arms E=model-ebind_audio,P=rescue-A.<tag> --contrasts P-E
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harness as h  # noqa: E402  (puts functional_space and src/python on sys.path)
from braintwill.encoding import combination_stats, draw_counts, restrict_columns  # noqa: E402, F401

#: The decided rule (psytwill-space-next DECIDED 2026-10-16). A different cut is a different
#: read, recorded as such; these are not tuning knobs.
RULE = {"family": "familyD", "alpha": 0.025, "min_subjects": 2, "floor": 0.002,
        "min_cols": 20, "n_boot": 2000, "seed": 0, "holm": "across scored ROIs, per member x subject"}
#: Draws resampled at once: bounds memory at ~draws x masked columns x 8 bytes per sum.
DRAW_CHUNK = 200
#: The film window grid ``harness`` builds bands on.
WINDOW_S = h.fs_enc.FRAME_S


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def _block(block: str) -> str:
    """argparse type: a block letter or a named projection ``<letter>.<tag>``."""
    try:
        h.rescue_stream(block)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))
    return block


def _projectable(block: str) -> str:
    """argparse type for ``project``: ``_block`` over every block a films projection exists for."""
    try:
        h.block_stream(block)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))
    return block


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------

def projection_inputs(stimfeat: Path, block: str, corpus: str) -> tuple[Path, list[str]]:
    """The store table a block's members are read from on ``corpus``, and the key flags."""
    try:
        stream = h.block_stream(block)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if corpus == "movies":
        src = Path(stimfeat) / "psytwill" / f"{h.BLOCK_FILM_TABLE[stream]}_features.parquet"
        if stream in h.CHUNK_BLOCKS:  # the fit's own key: one row per transcript chunk
            return src, ["--key", "stimulus_id,chunk_idx"]
        return src, ["--key", "stimulus_id,time", "--window", str(WINDOW_S)]
    if corpus == "shared1000":
        if stream not in h.RESCUE_TB_BLOCKS:
            raise SystemExit(f"block {block} is not scored on tb-enc (image-keyed only)")
        return Path(stimfeat) / "psytwill" / f"{h.RESCUE_TB_TABLE}_features.parquet", ["--key", "stimulus_id"]
    raise SystemExit(f"corpus {corpus!r}: one of {sorted(h.RESCUE_CORPUS.values())}")


def causal_flags(key: list[str], causal: bool) -> list[str]:
    """``space project``'s ``--causal`` for a time-keyed projection: each windowed column (the fit's
    Contract B 1.4 window labels) is relabelled from centred to trailing, so a brain read never sees
    audio after the volume (psytwill-space-next E4, DECIDED 2026-11-08; applied to brain reads only,
    step-5 S1, DECIDED 2026-11-18). psytwill refuses a fit without window labels. Loud on a key
    without time (chunks, images): there is nothing to shift."""
    if not causal:
        return []
    if "--window" not in key or "time" not in key[key.index("--key") + 1].split(","):
        raise SystemExit("--causal shifts windows along time: this block's films rows are not time-keyed")
    return ["--causal"]


def projection_k(manifest: dict, k: int | None) -> int:
    """The k a projection runs at: the fit's own k, or a smaller one (a projection only drops components)."""
    k_fit = int(manifest["k"])
    if k is None:
        return k_fit
    if not 1 <= k <= k_fit:
        raise SystemExit(f"--k {k} is outside this fit's 1..{k_fit}; a projection can only drop components")
    return int(k)


def cmd_project(args) -> None:
    from core.config import load_config

    paths = h.Paths()
    psytwill = Path(load_config()["paths"]["stimfeat_env"]) / "bin" / "psytwill"
    manifest = Path(args.manifest).resolve()
    m = json.loads(manifest.read_text())
    if m.get("block") != h.block_stream(args.block):
        raise SystemExit(f"{manifest} is block {m.get('block')!r}, not {h.block_stream(args.block)}")
    if m.get("key") and h.block_stream(args.block) in h.CHUNK_BLOCKS and m["key"] != "stimulus_id,chunk_idx":
        raise SystemExit(f"{manifest} is keyed {m['key']!r}; a chunk-keyed block's films rows are stimulus_id,chunk_idx")
    k = projection_k(m, args.k)
    subspaces = Path(args.subspaces).resolve() if args.subspaces else None
    if subspaces is not None:
        if args.k is not None:
            raise SystemExit("--subspaces writes each object's own coordinates: drop --k")
        if args.corpus != h.RESCUE_CORPUS["films"]:
            raise SystemExit("subspace spaces are scored on the films only")
        if not subspaces.exists():
            raise SystemExit(f"{subspaces} is missing; run `psytwill space subspaces --like {manifest}`")
    weights = manifest.with_name(m["weights"])
    if not weights.exists():
        raise SystemExit(f"{weights} (the manifest's weights) is missing")
    features, key = projection_inputs(paths.stimfeat, args.block, args.corpus)
    causal = causal_flags(key, args.causal)
    if not features.exists():
        raise SystemExit(f"{features} is missing")
    out = (h.rescue_projection(paths.out, args.block, args.corpus) if subspaces is None
           else h.subspace_projection(paths.out, args.block, args.corpus))
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; a projection is replaced only with --force")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(psytwill), "space", "project", "--features", str(features), *key, *causal, "--space", str(manifest),
           "--chunk-size", str(args.chunk_size),
           *(["--k", str(k)] if subspaces is None else ["--subspaces", str(subspaces)]), "-o", str(out)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    version = subprocess.run([str(psytwill), "--version"], check=True, capture_output=True, text=True).stdout.strip()
    side = {
        "block": args.block, "corpus": args.corpus, "k": k, "k_fit": m["k"], "members": m["members"],
        "outside_targets": m.get("outside_targets"), "selection": m.get("selection"),
        "manifest": {"path": str(manifest), "sha256": sha256(manifest)},
        "weights": {"path": str(weights), "sha256": sha256(weights)},
        "features": {"path": str(features), "bytes": features.stat().st_size,
                     "mtime": _dt.datetime.fromtimestamp(features.stat().st_mtime, _dt.timezone.utc).isoformat()},
        "view": ("covariance (psytwill space project default)" if subspaces is None
                 else "subspace objects' orthonormal coordinates (psytwill space project --subspaces)"),
        "causal": bool(causal),
        **({"subspaces": {"path": str(subspaces), "sha256": sha256(subspaces)}} if subspaces is not None else {}),
        "psytwill_version": version, "command": cmd,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=2) + "\n")
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# released
# ---------------------------------------------------------------------------

#: Block -> the films store table that holds a release's scores of it (frame-keyed blocks only).
RELEASED_FILM_TABLE = {"V": "movies_psytwill_space_frames", "A": "movies_psytwill_space_audio_frames",
                       "D": "movies_psytwill_space_motion_frames"}


def released_wide(long: pd.DataFrame, model: str, k_block: int, k: int) -> pd.DataFrame:
    """One row per (stimulus_id, time), the block's first ``k`` components in order, from the
    store's long rows of ``model``. The table must hold exactly the block's ``k_block`` components:
    fewer or more means it is another release's."""
    want = [f"{model}_{i:03d}" for i in range(k_block)]
    got = set(long["feature"])
    if got != set(want):
        raise SystemExit(f"the store table holds {len(got)} {model} components, the release declares {k_block} "
                         f"(first difference: {sorted(got ^ set(want))[:3]})")
    if long.duplicated(["stimulus_id", "time", "feature"]).any():
        raise SystemExit(f"{model}: the store table repeats a (stimulus_id, time, feature) row")
    wide = long.pivot(index=["stimulus_id", "time"], columns="feature", values="value")[want[:k]]
    wide.columns.name = None
    return wide.reset_index()


def cmd_released(args) -> None:
    import pyarrow.parquet as pq
    from core.config import load_config

    paths = h.Paths()
    stream = h.block_stream(args.block)
    if stream not in RELEASED_FILM_TABLE:
        raise SystemExit(f"block {args.block}: released scores are read for {sorted(RELEASED_FILM_TABLE)} only")
    rel_path = (Path(load_config()["paths"]["fit_corpora_dir"]) / "space" / "releases"
                / f"psytwill-space_{args.release}.json")
    rel = json.loads(rel_path.read_text())
    if stream not in rel["blocks"]:
        raise SystemExit(f"{rel_path} has no block {stream}")
    k_block = int(rel["blocks"][stream]["k"])
    k = projection_k(rel["blocks"][stream], args.k)
    model = f"{rel['model_prefix']}_{stream.lower()}"
    table = Path(paths.stimfeat) / "psytwill" / f"{RELEASED_FILM_TABLE[stream]}_features.parquet"
    # the table names the per-grain sidecar its rows came from; that sidecar pins the release
    source = Path(json.loads(table.with_suffix(".meta.json").read_text())["model_labels_from"][model]["path"])
    pinned, rel_sha = json.loads(source.read_text())["input"]["release_sha256"], sha256(rel_path)
    if pinned != rel_sha:
        raise SystemExit(f"{table} was projected from another release ({source}: {pinned[:12]}, "
                         f"{rel_path.name}: {rel_sha[:12]})")
    out = h.rescue_projection(paths.out, args.block, h.RESCUE_CORPUS["films"])
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; a projection is replaced only with --force")
    long = pq.read_table(table, columns=["stimulus_id", "time", "feature", "value"],
                         filters=[("model", "==", model)]).to_pandas()
    wide = released_wide(long, model, k_block, k)
    short = int(wide.iloc[:, 2:].isna().any(axis=1).sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out, index=False)
    side = {
        "block": args.block, "corpus": h.RESCUE_CORPUS["films"], "k": k, "k_fit": k_block,
        "members": rel["blocks"][stream]["members"],
        "release": {"path": str(rel_path), "version": rel["version"], "sha256": rel_sha},
        "features": {"path": str(table), "sha256": sha256(table)},
        "view": "the released store table's scores, first k components",
        "causal": False, "rows": len(wide), "rows_undefined_within_k": short,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=2) + "\n")
    print(f"wrote {out}: {len(wide)} rows x {k} of {k_block} components, {short} rows undefined within them")


# ---------------------------------------------------------------------------
# the rule (pure: synthetic group sums test it)
# ---------------------------------------------------------------------------

#: ``draw_counts`` (bootstrap counts over groups; one draw serves every fit) and the column
#: restriction of per-group sums are braintwill's (``braintwill.encoding.resample``).
_restrict = restrict_columns


def roi_deltas(base: dict, member: dict, rois: dict[str, np.ndarray], counts: np.ndarray
               ) -> dict[str, dict]:
    """Per ROI (column indices): observed mean ΔR² and its one-sided bootstrap p.

    ``base`` and ``member`` are ``EncodingScore.groups`` of the same responses; their group
    labels must agree, in order, so one row of ``counts`` resamples both alike.
    """
    from braintwill.encoding import resampled_r2

    if list(base["labels"]) != list(member["labels"]):
        raise RuntimeError("base and member scores hold different CV groups")
    if not rois:
        return {}
    cols = np.unique(np.concatenate(list(rois.values())))
    at = {c: i for i, c in enumerate(cols)}
    idx = {r: np.array([at[c] for c in v]) for r, v in rois.items()}
    b, m = _restrict(base, cols), _restrict(member, cols)
    ones = np.ones(len(base["labels"]))
    obs = resampled_r2(m, ones) - resampled_r2(b, ones)
    boot = {r: [] for r in rois}
    for s in range(0, counts.shape[0], DRAW_CHUNK):
        c = counts[s:s + DRAW_CHUNK]
        d = resampled_r2(m, c) - resampled_r2(b, c)
        for r, ix in idx.items():
            boot[r].append(d[:, ix].mean(axis=1))
    out = {}
    for r, ix in idx.items():
        bt = np.concatenate(boot[r])
        out[r] = {"delta": float(obs[ix].mean()), "p": float((1 + np.sum(bt <= 0)) / (bt.size + 1)),
                  "n_cols": int(ix.size)}
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values (monotone, capped at 1)."""
    keys = sorted(p, key=lambda k: p[k])
    n, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (n - i) * p[k]))
        out[k] = run
    return out


def verdict(per_subject: dict[str, dict[str, dict]], rule: dict = RULE) -> dict:
    """Combine one member's per-subject ROI results (each already Holm-adjusted, key
    ``p_holm``) into the rule's verdict: per ROI the passing subjects and the median ΔR²."""
    rois = sorted({r for d in per_subject.values() for r in d})
    table, rescued_by = {}, []
    for r in rois:
        got = {s: d[r] for s, d in per_subject.items() if r in d}
        passing = sorted(s for s, v in got.items() if v["p_holm"] < rule["alpha"])
        med = float(np.median([v["delta"] for v in got.values()]))
        ok = len(passing) >= rule["min_subjects"] and med >= rule["floor"]
        table[r] = {"subjects_passing": passing, "n_subjects_scored": len(got), "median_delta": med,
                    "pass": ok}
        if ok:
            rescued_by.append(r)
    return {"rescued": bool(rescued_by), "rescued_by": rescued_by, "rois": table}


def roi_columns(labels: np.ndarray, mask: np.ndarray, valid: np.ndarray, min_cols: int) -> dict[str, np.ndarray]:
    """Column indices per ROI label inside ``mask`` and ``valid``; ROIs below ``min_cols`` dropped."""
    keep = np.asarray(mask, bool) & np.asarray(valid, bool)
    out = {}
    for r in sorted(set(labels.tolist()) - {""}):
        ix = np.flatnonzero((labels == r) & keep)
        if ix.size >= min_cols:
            out[r] = ix
    return out


# ---------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------

def _cached(paths, cache, register: str, space: str, sub: str, group_sums: bool = False,
            oof: str | None = None, lead_trim_s: float = 0.0,
            trim_final_frame: bool = False):
    """A cached score with per-group sums. ``group_sums`` selects the group-sums spec for a model
    space (rescue spaces always keep them); ``oof`` is a stacked space's route; ``lead_trim_s``
    and ``trim_final_frame`` the films edge trims it was scored with
    (``harness.trim_lead``, ``harness.trim_final_frame``)."""
    req = h.Request(argparse.Namespace(register=register, space=space, sub=sub, films=None,
                                       solver="random_search", n_iter=None, group_sums=group_sums,
                                       oof=oof, lead_trim_s=lead_trim_s,
                                       trim_final_frame=trim_final_frame), paths)
    got = cache.get(req.key)
    if got is None:
        if space.startswith(h.STACK_PREFIX):
            arm = h.parse_stack(space)[0]
            raise SystemExit(f"{space} sub-{sub} ({oof}) is not scored: {cache.path(req.key)}; "
                             f"run harness.py stack --arm {arm} --sub {sub} --oof {oof}")
        raise SystemExit(f"{space} sub-{sub} on {register} is not scored: {cache.path(req.key)}; "
                         f"run harness.py score --register {register} --space {space} --sub {sub}"
                         + (f" --lead-trim-s {lead_trim_s}" if lead_trim_s else "")
                         + (" --trim-final-frame" if trim_final_frame else ""))
    if got.groups is None:
        raise SystemExit(f"{cache.path(req.key)} has no per-group sums")
    return req.key, got


def cmd_read(args) -> None:
    import families as fam
    import grayordinates as go
    from braintwill.encoding import ScoreCache, resampled_r2

    import cha

    paths = h.Paths()
    cache = ScoreCache(paths.out)
    members = [m for m in args.members.split(",") if m]
    for m in members:
        h.parse_rescue(f"{h.RESCUE_PREFIX}{args.block}+{m}")
    table = pd.read_csv(go.grayordinates_path(paths.cleaned), sep="\t")
    labels = np.asarray(fam.family_labels(table, cha.Paths().atlases)[RULE["family"]])
    subs = args.subs.split(",") if args.subs else list(h.fm.SUBJECTS)
    rel = paths.out / "reliability" / f"register-{args.register}"
    per = {m: {} for m in members}
    keys, checks = {}, {}
    for sub in subs:
        mask_path = rel / f"sub-{sub}.npz"
        if not mask_path.exists():
            raise SystemExit(f"{mask_path} is missing; run reliability.py for this register")
        with np.load(mask_path) as z:
            mask = z["mask"]
        bkey, base = _cached(paths, cache, args.register, f"{h.RESCUE_PREFIX}{args.block}", sub)
        keys[f"sub-{sub}"] = {"base": bkey["feature_hash"], "spec": bkey["spec_hash"]}
        # the stored per-group sums must give the stored score back before any resample is read
        v = base.valid
        back = resampled_r2(_restrict(base.groups, np.flatnonzero(v)), np.ones(len(base.groups["labels"])))
        checks[f"sub-{sub}"] = float(np.nanmax(np.abs(back - base.r2[v])))
        if checks[f"sub-{sub}"] > 1e-4:
            raise RuntimeError(f"sub-{sub}: per-group sums miss the stored R² by {checks[f'sub-{sub}']:.2g}")
        rois = roi_columns(labels, mask, v, RULE["min_cols"])
        counts = draw_counts(len(base.groups["labels"]), RULE["n_boot"], RULE["seed"])
        for m in members:
            mkey, got = _cached(paths, cache, args.register, f"{h.RESCUE_PREFIX}{args.block}+{m}", sub)
            keys[f"sub-{sub}"][m] = mkey["feature_hash"]
            if not np.array_equal(got.valid, v):
                raise RuntimeError(f"sub-{sub} {m}: valid columns differ from the base's")
            d = roi_deltas(base.groups, got.groups, rois, counts)
            adj = holm({r: x["p"] for r, x in d.items()})
            per[m][sub] = {r: {**x, "p_holm": adj[r]} for r, x in d.items()}
            print(f"sub-{sub} {m}: {len(d)} ROIs; best ΔR² "
                  f"{max((x['delta'] for x in d.values()), default=float('nan')):.4f}", flush=True)
    out = {"block": args.block, "register": args.register, "subjects": subs, "rule": RULE,
           "members": {m: {**verdict(per[m]), "per_subject": per[m]} for m in members},
           "keys": keys, "group_sums_check_max_abs": checks,
           "provenance": h.provenance("read", {}),
           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / f"rescue_{args.block}_{args.register}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    rows = [{"member": m, "sub": s, "roi": r, **x} for m in members for s, d in per[m].items() for r, x in d.items()]
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    for m in members:
        v = out["members"][m]
        print(f"{m}: {'RESCUED by ' + ', '.join(v['rescued_by']) if v['rescued'] else 'not rescued'}")
    print(f"wrote {stem}.json, {stem}.csv")


# ---------------------------------------------------------------------------
# compare: arm vs arm, descriptive (no rule)
# ---------------------------------------------------------------------------

#: The whole register mask as one more "ROI" in ``compare``.
ALL_ROI = "(mask)"
#: Interval level of ``compare``'s percentile bootstrap intervals.
CI = 0.95


def parse_arms(text: str) -> dict[str, str]:
    """``name=space,name=space`` -> {name: space}, in order; names unique, spaces harness spaces."""
    arms = {}
    for part in (p for p in text.split(",") if p):
        name, eq, space = part.partition("=")
        if not eq or not name or not space:
            raise SystemExit(f"--arms entry {part!r}: expected name=space")
        if name in arms:
            raise SystemExit(f"--arms: {name!r} given twice")
        arms[name] = space
    if len(arms) < 2:
        raise SystemExit("--arms: at least two arms")
    return arms


def parse_contrasts(text: str, arms: dict[str, str]) -> list[tuple[str, str]]:
    """``a-b,c-d`` -> [(a, b), (c, d)]: each is arm a's R² minus arm b's."""
    out = []
    for part in (p for p in text.split(",") if p):
        a, sep, b = part.partition("-")
        if not sep or a not in arms or b not in arms or a == b:
            raise SystemExit(f"--contrasts entry {part!r}: expected <arm>-<arm> with two different "
                             f"arms from --arms ({', '.join(arms)})")
        out.append((a, b))
    if not out:
        raise SystemExit("--contrasts: at least one")
    return out


def compare_stats(groups: dict[str, dict], rois: dict[str, np.ndarray], counts: np.ndarray,
                  contrasts: list[tuple[str, str]], ci: float = CI) -> dict:
    """Per arm and per contrast, per ROI (column indices): the observed ROI-mean R² (or ΔR²), a
    percentile bootstrap interval, and for a contrast the two-sided bootstrap p of ΔR² = 0.

    ``groups`` maps arm -> ``EncodingScore.groups`` of the same responses; every arm must hold
    the same CV groups in the same order, so one row of ``counts`` resamples all arms alike.
    A thin reader over braintwill's ``combination_stats``: an arm is the combination {arm: 1},
    a contrast {a: 1, b: -1}, formed per column before the ROI mean.
    """
    if not rois:
        return {"arms": {}, "contrasts": {}}
    combos = {("arm", a): {a: 1} for a in groups}
    combos.update({("contrast", f"{a}-{b}"): {a: 1, b: -1} for a, b in contrasts})
    named = {f"{kind}:{name}": w for (kind, name), w in combos.items()}
    got = combination_stats(groups, rois, counts, named, ci=ci, chunk=DRAW_CHUNK)
    arm_keys, con_keys = ("value", "lo", "hi", "n_cols"), ("value", "lo", "hi", "p_two_sided", "n_cols")
    return {"arms": {a: {r: {k: d[k] for k in arm_keys} for r, d in got[f"arm:{a}"].items()} for a in groups},
            "contrasts": {f"{a}-{b}": {r: {k: d[k] for k in con_keys} for r, d in got[f"contrast:{a}-{b}"].items()}
                          for a, b in contrasts}}


def cmd_compare(args) -> None:
    import families as fam
    import grayordinates as go
    from braintwill.encoding import ScoreCache, resampled_r2

    import cha

    paths = h.Paths()
    cache = ScoreCache(paths.out)
    arms = parse_arms(args.arms)
    contrasts = parse_contrasts(args.contrasts, arms)
    table = pd.read_csv(go.grayordinates_path(paths.cleaned), sep="\t")
    labels = np.asarray(fam.family_labels(table, cha.Paths().atlases)[RULE["family"]])
    subs = args.subs.split(",") if args.subs else list(h.fm.SUBJECTS)
    rel = paths.out / "reliability" / f"register-{args.register}"
    per, keys, checks = {}, {}, {}
    for sub in subs:
        mask_path = rel / f"sub-{sub}.npz"
        if not mask_path.exists():
            raise SystemExit(f"{mask_path} is missing; run reliability.py for this register")
        with np.load(mask_path) as z:
            mask = z["mask"]
        got, valid = {}, None
        keys[f"sub-{sub}"], checks[f"sub-{sub}"] = {}, {}
        for name, space in arms.items():
            k, s = _cached(paths, cache, args.register, space, sub, group_sums=True, oof=args.oof,
                           lead_trim_s=args.lead_trim_s, trim_final_frame=args.trim_final_frame)
            keys[f"sub-{sub}"][name] = {"space": space, "features": k["feature_hash"], "spec": k["spec_hash"]}
            if valid is None:
                valid = s.valid
            elif not np.array_equal(s.valid, valid):
                raise RuntimeError(f"sub-{sub} {name}: valid columns differ from the first arm's")
            back = resampled_r2(_restrict(s.groups, np.flatnonzero(s.valid)), np.ones(len(s.groups["labels"])))
            err = float(np.nanmax(np.abs(back - s.r2[s.valid])))
            checks[f"sub-{sub}"][name] = err
            if err > 1e-4:
                raise RuntimeError(f"sub-{sub} {name}: per-group sums miss the stored R² by {err:.2g}")
            got[name] = s.groups
        rois = roi_columns(labels, mask, valid, RULE["min_cols"])
        rois[ALL_ROI] = np.flatnonzero(np.asarray(mask, bool) & np.asarray(valid, bool))
        counts = draw_counts(len(got[next(iter(arms))]["labels"]), RULE["n_boot"], RULE["seed"])
        per[sub] = compare_stats(got, rois, counts, contrasts)
        print(f"sub-{sub}: {len(rois)} ROIs, {len(arms)} arms, {len(contrasts)} contrasts", flush=True)
    rows = []
    for sub, d in per.items():
        for kind in ("arms", "contrasts"):
            for name, rs in d[kind].items():
                for roi, x in rs.items():
                    rows.append({"kind": kind[:-1], "name": name, "sub": sub, "roi": roi, **x})
    df = pd.DataFrame(rows)
    med = (df.groupby(["kind", "name", "roi"])["value"].agg(["median", "count"]).reset_index()
           .rename(columns={"median": "median_over_subjects", "count": "n_subjects"}))
    out = {"register": args.register, "subjects": subs, "arms": arms, "contrasts": [f"{a}-{b}" for a, b in contrasts],
           "read": {"family": RULE["family"], "min_cols": RULE["min_cols"], "n_boot": RULE["n_boot"],
                    "seed": RULE["seed"], "interval": f"{CI:.0%} percentile bootstrap over CV groups, "
                    "one draw of counts per subject shared by every arm (paired)",
                    "whole_mask_roi": ALL_ROI, "verdict": "none: descriptive"},
           "per_subject": per, "keys": keys, "group_sums_check_max_abs": checks,
           "provenance": h.provenance("compare", {}),
           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / f"compare_{args.name}_{args.register}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    df.to_csv(stem.with_suffix(".csv"), index=False)
    med.to_csv(dest / f"compare_{args.name}_{args.register}_median.csv", index=False)
    print(f"wrote {stem}.json, {stem}.csv, {stem}_median.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("project")
    p.add_argument("--block", required=True, type=_projectable,
                   help="a block letter (V, A, L, D), or a named projection <letter>.<tag> (e.g. A.interp)")
    p.add_argument("--corpus", required=True, choices=sorted(h.RESCUE_CORPUS.values()))
    p.add_argument("--manifest", required=True, help="the reduced block's `psytwill space fit` manifest")
    p.add_argument("--chunk-size", type=int, default=10, help="stimulus_ids per projection chunk")
    p.add_argument("--k", type=int, help="project through the first K block components (default: the fit's k); "
                   "a row is placed only where its present members span K directions")
    p.add_argument("--subspaces", help="a `psytwill space subspaces` .json for this manifest: write its objects' "
                   "coordinates (films only) to the subspace projection the harness's `subspaces` verb reads")
    p.add_argument("--causal", action="store_true",
                   help="read windowed columns as trailing windows (`space project --causal`; time-keyed blocks "
                        "only, and the fit must carry window labels). Brain reads of A use it (step-5 S1)")
    p.add_argument("--force", action="store_true")
    d = sub.add_parser("released")
    d.add_argument("--block", required=True, type=_projectable, help="the projection's name, <letter>.<tag>")
    d.add_argument("--release", required=True, help="the psytwill-space version the store table must be from")
    d.add_argument("--k", type=int, help="keep the first K components (default: the block's k)")
    d.add_argument("--force", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("--block", required=True, type=_block, help="a block letter or <letter>.<tag>")
    r.add_argument("--members", required=True, help="comma-separated members scored as rescue-<B>+<m>")
    r.add_argument("--register", required=True, choices=sorted(h.RESCUE_CORPUS))
    r.add_argument("--subs", help="comma-separated subjects (default: the harness's)")
    r.add_argument("--out", required=True, help="directory for rescue_<B>_<register>.{json,csv}")
    c = sub.add_parser("compare")
    c.add_argument("--name", required=True, help="output stem: compare_<name>_<register>")
    c.add_argument("--arms", required=True,
                   help="comma-separated name=space, e.g. E=model-ebind_audio,P=rescue-A.all (model spaces "
                        "are read at their --group-sums spec)")
    c.add_argument("--contrasts", required=True, help="comma-separated <arm>-<arm>, e.g. P-E,interp-E")
    c.add_argument("--register", required=True, choices=sorted(h.RESCUE_CORPUS))
    c.add_argument("--subs", help="comma-separated subjects (default: the harness's)")
    c.add_argument("--out", required=True, help="output directory")
    c.add_argument("--oof", choices=h.STACK_OOF,
                   help=f"{h.STACK_PREFIX} spaces: the stacking route they were fitted with (harness.py stack --oof)")
    c.add_argument("--lead-trim-s", type=float, default=0.0,
                   help="films: read the scores fitted with this lead trim (harness.py score --lead-trim-s)")
    c.add_argument("--trim-final-frame", action="store_true",
                   help="films: read the scores fitted with the final-frame trim (harness.py score --trim-final-frame)")
    args = ap.parse_args()
    {"project": cmd_project, "released": cmd_released, "read": cmd_read, "compare": cmd_compare}[args.verb](args)


if __name__ == "__main__":
    main()
