"""The settle-3 subspace reader (``subspaces.py``): its plan, gate, contrasts and pooling."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding"


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_subspaces", HERE / "subspaces.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


def _objects(n=3, members=("a", "b"), empty=("c",)):
    o = {"S": {"kind": "shared", "dim": 4}, "U": {"kind": "unique-union", "dim": 3}}
    for m in members:
        o[f"U:{m}"] = {"kind": "unique", "dim": 2}
    for m in empty:
        o[f"U:{m}"] = {"kind": "unique", "dim": 0}
    for r in range(n):
        for k in ("S", "U", "ref"):
            o[f"{k}@d{r:03d}"] = {"kind": "shared", "dim": 3}
        for m in members:
            o[f"S@{m}.d{r:03d}"] = {"kind": "shared", "dim": 2}
    return o


def test_plan_finds_draws_by_index_and_members_with_a_unique_subspace(ss):
    p = ss.plan(_objects())
    assert p["draw_idx"] == [0, 1, 2] and p["members"] == ["a", "b"]
    assert p["draws"]["ref"][2] == "ref@d002" and p["member_draws"]["b"][1] == "S@b.d001"
    bad = _objects()
    del bad["U@d001"]
    with pytest.raises(SystemExit, match="do not share their indices"):
        ss.plan(bad)
    bad = _objects()
    del bad["S@a.d000"]
    with pytest.raises(SystemExit, match="member a"):
        ss.plan(bad)


def test_combinations_follow_the_gate(ss):
    p = ss.plan(_objects())
    gate = {"S": True, "U": True, "U:a": True, "U:b": False}
    combos, skipped = ss.combinations(p, gate)
    assert combos["delta"] == {**{f"S@d{r:03d}": pytest.approx(1 / 3) for r in range(3)},
                               **{f"U@d{r:03d}": pytest.approx(-1 / 3) for r in range(3)}}
    assert combos["U:a_vs_S"]["U:a"] == 1.0 and combos["U:a_vs_S"]["S@a.d002"] == pytest.approx(-1 / 3)
    assert "U:b" not in combos and skipped == {"U:b": "gate: False"}
    combos, skipped = ss.combinations(p, {"S": True, "U": False, "U:a": True})
    assert "delta" not in combos and "block" in skipped and "U:a" in combos


def _sums(rng, y, signal, n_groups):
    p = signal * y + rng.standard_normal(y.shape) * np.sqrt(1 - signal ** 2)
    yg, pg = np.split(y, n_groups), np.split(p, n_groups)
    return {"labels": [f"film-{i}" for i in range(n_groups)], "n": np.array([len(a) for a in yg]),
            "sy": np.array([a.sum(0) for a in yg]), "syy": np.array([(a ** 2).sum(0) for a in yg]),
            "res": np.array([((a - b) ** 2).sum(0) for a, b in zip(yg, pg)])}


def test_cells_read_the_contrast_and_the_draws_and_pooling_finds_a_planted_roi(ss):
    from braintwill.encoding import draw_counts, resampled_r2

    rng = np.random.default_rng(0)
    n_groups, per, cols = 30, 40, 60
    objs = _objects(n=4, members=(), empty=())
    p = ss.plan(objs)
    combos, _ = ss.combinations(p, {"S": True, "U": True})
    rois = {"r1": np.arange(0, 20), "r2": np.arange(20, 40), "r3": np.arange(40, 60)}
    cells = []
    for sub in ("03", "04", "05"):
        y = rng.standard_normal((n_groups * per, cols))
        strength = np.r_[np.full(20, 0.6), np.full(40, 0.3)]  # S beats U in r1 only
        groups = {}
        for name in objs:
            s = strength if name.startswith("S") else np.full(cols, 0.3)
            groups[name] = _sums(rng, y, s, n_groups)
        counts = draw_counts(n_groups, 300, 0)
        got = ss.cell_stats(groups, rois, counts, combos, 0.95)
        by = {(r["read"], r["roi"]): r for r in got}
        ones = np.ones(n_groups)
        hand = np.mean([np.nanmean(resampled_r2(groups[f"S@d{i:03d}"], ones)[rois["r1"]])
                        - np.nanmean(resampled_r2(groups[f"U@d{i:03d}"], ones)[rois["r1"]]) for i in range(4)])
        assert by[("delta", "r1")]["value"] == pytest.approx(hand, abs=1e-12)
        assert by[("delta", "r1")]["lo"] > 0 and by[("delta", "r1")]["sd"] > 0
        d = pd.DataFrame(ss.draw_deltas(groups, rois, p))
        assert d.groupby("roi")["delta"].mean()["r1"] == pytest.approx(hand, abs=1e-12)
        cells += [{"block": "L.x", "sub": sub, **r} for r in got]
    pooled = ss.pool(pd.DataFrame(cells), 0.90).set_index("roi")
    assert bool(pooled.loc["r1", "above_zero"]) and not bool(pooled.loc["r2", "above_zero"])
    assert "(mean over ROIs)" in pooled.index


def test_a_draw_of_the_whole_span_is_its_parents_fit_and_draws_can_be_cut(ss):
    objs = _objects(n=3)
    for r in range(3):  # S has the matched dimension itself; each U draw is a smaller span
        objs[f"S@d{r:03d}"].update(dim=4, draw_of="S")
        objs[f"U@d{r:03d}"].update(dim=2, draw_of="U")
        objs[f"S@a.d{r:03d}"].update(draw_of="S")
    assert ss.h.spans_parent(objs, "S@d001") == "S" and ss.h.spans_parent(objs, "U@d001") == "U@d001"
    assert ss.h.spans_parent(objs, "ref@d000") == "ref@d000" and ss.h.spans_parent(objs, "U:a") == "U:a"
    scored = ss.h.scored_subspaces(objs, 2)
    assert "S" in scored and not any(n.startswith("S@d0") for n in scored)
    assert {"U@d000", "U@d001", "ref@d001", "S@a.d001", "S@b.d000"} <= set(scored)
    assert not any(n.endswith("d002") for n in scored)
    assert len(ss.h.scored_subspaces(objs, None)) == len(objs) - 3


def test_plan_reads_the_first_draws_and_the_every_member_shared_space(ss):
    objs = {**_objects(), "S:all": {"kind": "shared", "dim": 4}}
    p = ss.plan(objs, 2)
    assert p["draw_idx"] == [0, 1] and p["shared_all"]
    combos, _ = ss.combinations(p, {"S": True, "U": True})
    assert combos["S_draws"] == {"S@d000": 0.5, "S@d001": 0.5}
    assert combos["S:all_vs_S"] == {"S:all": 1.0, "S": -1.0}
    assert "S:all" not in ss.combinations(ss.plan(_objects()), {"S": True, "U": True})[0]
    with pytest.raises(SystemExit, match="holds 3 draws"):
        ss.plan(objs, 4)


def test_the_union_can_be_gated_on_its_members(ss):
    gate = {"S": True, "U": False, "U:a": True, "U:b": True, "U:c": None}
    assert ss.union_gate(gate, ["a", "b"])
    assert not ss.union_gate({**gate, "U:b": False}, ["a", "b"]) and not ss.union_gate(gate, [])


def test_volumes_reading_only_undefined_frames_are_dropped_and_windows_split(ss):
    h = ss.h
    cols = ["S__000", "U__000"]
    base = pd.DataFrame({"stimulus_id": "f", "time": np.arange(80) * 0.5, "S__000": 1.0, "U__000": 2.0})
    base.loc[30:37, "U__000"] = np.nan  # U unplaced from 15 to 19 s, S placed there
    masked = h.mask_incomplete(base)
    assert masked.loc[30:37, cols].isna().all().all() and masked[cols].notna().all(axis=1).sum() == 72
    assert h.mask_incomplete(base.fillna(0)).equals(base.fillna(0)) and base["S__000"].notna().all()
    from braintwill.encoding.design import FrameFeatures, Refusal, binned

    f = FrameFeatures("f", np.arange(80) * 0.5, masked[cols].to_numpy(float), 0.5, {"x": slice(0, 2)})
    tr, delays, starts = 1.5, [3, 4], 6.0 + np.arange(20) * 1.5
    keep = h.defined_volumes(f, starts, tr, delays)
    for s, k in zip(starts, keep):  # exactly the volumes braintwill's binning refuses
        try:
            for d in delays:
                binned(f, np.array([s - d * tr]), tr)
            assert k, s
        except Refusal:
            assert not k, s
    assert 0 < (~keep).sum() < 5
    rows = pd.DataFrame([{"stimulus_id": "f", "start": 10, "n": 20, "series": "x"}])
    cut = h.keep_volumes(rows, {"f": keep})
    assert len(cut) == 2 and cut["n"].sum() == keep.sum() and list(cut.columns) == list(rows.columns)
    vols = np.concatenate([np.arange(r.start, r.start + r.n) for r in cut.itertuples()])
    np.testing.assert_array_equal(vols, 10 + np.flatnonzero(keep))
    reg = h.mark_dropped_volumes({"name": "films"}, rows, {"f": keep})["undefined_volumes_dropped"]
    assert reg["n"] == (~keep).sum()
    assert reg != h.mark_dropped_volumes({}, rows, {"f": np.roll(keep, 1)})["undefined_volumes_dropped"]
    with pytest.raises(RuntimeError, match="no volume is left"):
        h.keep_volumes(rows, {"f": np.zeros(20, bool)})


def _ar(rng, n, phi):
    """Coordinates with their own AR(1) coefficient: larger is slower."""
    e = rng.standard_normal((n, len(phi)))
    for i in range(1, n):
        e[i] = phi * e[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return e


def _slow_table(rng, films=6, n=400):
    """S (3 slow coordinates) and U (12, mostly faster) on films of a half-second grid."""
    parts = []
    for f in range(films):
        x = np.hstack([_ar(rng, n, np.full(3, 0.85)), _ar(rng, n, np.linspace(0.3, 0.98, 12))])
        cols = [f"S__{j:03d}" for j in range(3)] + [f"U__{j:03d}" for j in range(12)]
        parts.append(pd.DataFrame(x, columns=cols).assign(stimulus_id=f"film-{f}", time=np.arange(n) * 0.5))
    return pd.concat(parts, ignore_index=True)


def _speed(x, ss, sd):
    return sd.span_speed(*sd.speed_moments(x, np.repeat("f", len(x)), np.arange(len(x)) * 0.5, 0.5))


@pytest.fixture(scope="module")
def sd(ss):
    import speed_draws

    return speed_draws


def test_speed_is_the_variance_an_hrf_leaves_and_ignores_the_basis(ss, sd):
    rng = np.random.default_rng(1)
    slow, fast = _ar(rng, 2000, np.full(4, 0.98)), _ar(rng, 2000, np.full(4, 0.2))
    assert _speed(slow, ss, sd) > 0.6 > 0.2 > _speed(fast, ss, sd)
    mix = np.hstack([slow, fast])
    q = np.linalg.qr(rng.standard_normal((8, 8)))[0]
    assert _speed(mix @ q, ss, sd) == pytest.approx(_speed(mix, ss, sd), abs=1e-10)
    assert _speed(mix + 5.0, ss, sd) == pytest.approx(_speed(mix, ss, sd), abs=1e-10)  # film means do not count


def test_speed_fills_no_undefined_frame_and_applies_the_trims(ss, sd):
    rng = np.random.default_rng(2)
    x = _ar(rng, 600, np.full(2, 0.9))
    film, t = np.repeat("f", 600), np.arange(600) * 0.5
    y = x.copy()
    y[300] = np.nan
    k = len(sd.hrf(0.5))
    C, _ = sd.speed_moments(y, film, t, 0.5)
    kept = np.r_[x[k - 1:300], x[301 + k - 1:]]
    assert C == pytest.approx(np.cov(kept.T, bias=True))
    y = x.copy()
    y[:10], y[-1] = 1e6, 1e6
    C, H = sd.speed_moments(y, film, t, 0.5, lead_s=5.0, trim_final=True)
    ref = sd.speed_moments(x[10:-1], film[10:-1], t[10:-1], 0.5)
    assert C == pytest.approx(ref[0]) and H == pytest.approx(ref[1])


def test_draws_are_orthonormal_spans_of_u_at_s_speed(ss, sd):
    base = _slow_table(np.random.default_rng(3))
    base.loc[5, "U__000"] = np.nan
    objs = {"S": {"kind": "shared", "dim": 3}, "U": {"kind": "unique-union", "dim": 12}}
    table, out, speeds = sd.build(base, objs, 4, 5.0, True)
    assert list(out) == [f"U@slow.d{r:03d}" for r in range(4)] and speeds["speed_S"] > speeds["speed_U"]
    u = base[[f"U__{j:03d}" for j in range(12)]].to_numpy()
    ok = np.isfinite(u).all(1)
    seen = []
    for name, o in out.items():
        assert o["dim"] == 3 and o["draw_of"] == "U" and o["tilt"] > 0
        assert o["speed"] == pytest.approx(speeds["speed_S"], abs=1e-3)
        x = table[[f"{name}__{j:03d}" for j in range(3)]].to_numpy()
        assert np.isnan(x[5]).all() and np.isfinite(x[ok]).all()
        w = np.linalg.lstsq(u[ok], x[ok], rcond=None)[0]
        assert u[ok] @ w == pytest.approx(x[ok]) and w.T @ w == pytest.approx(np.eye(3), abs=1e-8)
        seen.append(w)
        assert ss.h.SUB_OBJECT.fullmatch(name)
    assert np.linalg.norm(seen[0].T @ seen[1], 2) < 0.9999
    again = sd.build(base, objs, 1, 5.0, True)[0]
    pd.testing.assert_frame_equal(again, table[again.columns])


def test_a_speed_u_cannot_reach_is_an_error(ss, sd):
    C, H = np.eye(4), np.diag([0.1, 0.2, 0.3, 0.4])
    with pytest.raises(SystemExit, match="reaches speed"):
        sd.matched_span(C, H, 2, 0.6, 0)
    with pytest.raises(SystemExit, match="no span is left"):
        sd.matched_span(C, H, 4, 0.25, 0)
    w, b = sd.matched_span(C, H, 2, 0.2, 0)  # a faster target tilts the other way
    assert sd.span_speed(C, H, w) == pytest.approx(0.2, abs=1e-3)


def test_speed_draws_join_the_projection_they_were_made_from(ss, sd, tmp_path):
    import json

    proj = tmp_path / "movies_V.x.parquet"
    base = _slow_table(np.random.default_rng(4), films=2)
    base.to_parquet(proj)
    meta = {"subspaces": {"objects": {"S": {"kind": "shared", "dim": 3}, "U": {"kind": "unique-union", "dim": 12}}}}
    with pytest.raises(SystemExit, match="run speed_draws.py"):
        ss.h.add_speed_draws(base, meta, proj)
    table, out, _ = sd.build(base, meta["subspaces"]["objects"], 2, 0.0, False)
    path = ss.h.speed_draws_path(proj)
    table.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({"projection_stamp": ss.h.projection_stamp(proj), "objects": out}))
    merged, m2 = ss.h.add_speed_draws(base, meta, proj)
    assert set(m2["subspaces"]["objects"]) == {"S", "U", "U@slow.d000", "U@slow.d001"}
    assert len(meta["subspaces"]["objects"]) == 2
    pd.testing.assert_frame_equal(merged[base.columns], base)
    assert ss.h.subspace_columns(merged, "U@slow.d001", 3)
    with pytest.raises(SystemExit, match="its rows are not"):
        ss.h.add_speed_draws(base.iloc[::-1], meta, proj)
    path.with_suffix(".json").write_text(json.dumps({"projection_stamp": {"bytes": 1, "mtime_ns": 1}, "objects": out}))
    with pytest.raises(SystemExit, match="another version"):
        ss.h.add_speed_draws(base, meta, proj)


def _spoken(rng, films=4, n=400, chunk=4):
    """A chunk-keyed S (3 slow) and U (12): one word every second, ``chunk`` words a chunk, plus one
    chunk per film that no token can place."""
    per = n // 2 // chunk
    base, tokens, wordless = [], [], []
    for f in range(films):
        x = np.hstack([_ar(rng, per + 1, np.full(3, 0.5)), _ar(rng, per + 1, np.linspace(-0.6, 0.98, 12))])
        cols = [f"S__{j:03d}" for j in range(3)] + [f"U__{j:03d}" for j in range(12)]
        base.append(pd.DataFrame(x, columns=cols).assign(stimulus_id=f"film-{f}", chunk_idx=np.arange(per + 1)))
        tokens.append(pd.DataFrame({"stimulus_id": f"film-{f}", "chunk_idx": np.repeat(np.arange(per), chunk),
                                    "onset": np.arange(per * chunk) * 1.0 + 0.2}))
        wordless.append({"stimulus_id": f"film-{f}", "chunk_idx": per})
    words = {"tokens": pd.concat(tokens, ignore_index=True), "wordless": pd.DataFrame(wordless),
             "grid": {f"film-{f}": n for f in range(films)}}
    return pd.concat(base, ignore_index=True), words


def test_a_chunk_keyed_blocks_speed_is_read_where_the_harness_places_its_words(ss, sd):
    h = ss.h
    base, words = _spoken(np.random.default_rng(6), films=2)
    cols = [f"U__{j:03d}" for j in range(12)]
    x, film, time = sd.placed_words(base[cols].to_numpy(), base, words["tokens"], words["wordless"], words["grid"])
    rows = pd.DataFrame({"stimulus_id": ["film-0", "film-1"]})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(h, "_window_on", lambda r, n: np.ones(n, bool))  # a window over the whole film
        seen = h.film_block_words(base[["stimulus_id", "chunk_idx"] + cols], words["tokens"], rows, words["grid"],
                                  "U", words["wordless"])
    for f in ("film-0", "film-1"):
        np.testing.assert_allclose(x[film == f], seen[f].x, atol=1e-6)  # the harness keeps float32
        np.testing.assert_array_equal(time[film == f], seen[f].times)
    assert not x[1::2].any() and x[::2].any()  # words on even bins, silence between them
    w = np.linalg.qr(np.random.default_rng(0).standard_normal((12, 3)))[0]
    mixed = sd.placed_words(base[cols].to_numpy() @ w, base, words["tokens"], words["wordless"], words["grid"])[0]
    np.testing.assert_allclose(mixed, x @ w, atol=1e-12)  # placing a draw is drawing from the placed
    trimmed = sd.placed_words(base[cols].to_numpy(), base, words["tokens"], words["wordless"], words["grid"], 5.0, True)[0]
    assert not trimmed[film == "film-0"][:10].any()
    np.testing.assert_allclose(trimmed[film == "film-0"].sum(axis=0), 0, atol=1e-9)  # centred over the words kept


def test_chunk_keyed_draws_reach_s_speed_and_join_their_projection(ss, sd, tmp_path):
    import json

    base, words = _spoken(np.random.default_rng(7))
    objs = {"S": {"kind": "shared", "dim": 3}, "U": {"kind": "unique-union", "dim": 12}}
    table, out, speeds = sd.build(base, objs, 2, 5.0, True, words)
    assert list(table.columns[:2]) == ["stimulus_id", "chunk_idx"] and len(table) == len(base)
    assert speeds["speed_S"] > speeds["speed_U"]
    for name, o in out.items():
        x = table[[f"{name}__{j:03d}" for j in range(3)]].to_numpy()
        got = sd.span_speed(*sd.speed_moments(*sd.placed_words(x, base, words["tokens"], words["wordless"], words["grid"],
                                                               5.0, True), 0.5, 5.0, True))
        assert got == pytest.approx(speeds["speed_S"], abs=1e-3) and o["speed"] == pytest.approx(got)
    proj = tmp_path / "movies_L.x.parquet"
    base.to_parquet(proj)
    path = ss.h.speed_draws_path(proj)
    table.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({"projection_stamp": ss.h.projection_stamp(proj), "objects": out}))
    merged, _ = ss.h.add_speed_draws(base, {"subspaces": {"objects": objs}}, proj)
    assert ss.h.subspace_columns(merged, "U@slow.d001", 3) and "chunk_idx" in merged
    with pytest.raises(SystemExit, match="its rows are not"):
        ss.h.add_speed_draws(base.iloc[::-1], {"subspaces": {"objects": objs}}, proj)
    with pytest.raises(SystemExit, match="films' words"):
        sd.build(base, objs, 1, 5.0, True)


def test_the_speed_matched_contrast_is_read_and_pooled_beside_the_first(ss):
    from braintwill.encoding import draw_counts

    rng = np.random.default_rng(5)
    objs = _objects(n=3, members=(), empty=())
    assert "delta_slow" not in ss.combinations(ss.plan(objs), {"S": True, "U": True})[0]
    for r in range(2):
        objs[f"U@slow.d{r:03d}"] = {"kind": "unique-union", "dim": 3, "draw_of": "U"}
    with pytest.raises(SystemExit, match="2 speed-matched draws for 3"):
        ss.plan(objs)
    p = ss.plan(objs, 2)
    combos, _ = ss.combinations(p, {"S": True, "U": True})
    assert combos["delta_slow"] == {"S@d000": 0.5, "S@d001": 0.5, "U@slow.d000": -0.5, "U@slow.d001": -0.5}
    assert combos["slow_vs_U"]["U@slow.d001"] == 0.5 and combos["slow_vs_U"]["U@d001"] == -0.5
    rois = {"r1": np.arange(0, 20), "r2": np.arange(20, 40)}
    cells = []
    for sub in ("03", "04", "05"):
        y = rng.standard_normal((1200, 40))
        level = {"S": 0.6, "U@slow": 0.45, "U": 0.3, "ref": 0.3}
        groups = {n: _sums(rng, y, np.full(40, level[n.split(".")[0] if "slow" in n else n.split("@")[0]]), 30) for n in objs}
        got = ss.cell_stats(groups, rois, draw_counts(30, 200, 0), combos, 0.95)
        v = {(g["read"], g["roi"]): g["value"] for g in got}
        assert v[("delta_slow", "r1")] + v[("slow_vs_U", "r1")] == pytest.approx(v[("delta", "r1")])
        d = pd.DataFrame(ss.draw_deltas(groups, rois, p))
        assert d.groupby("roi")["delta_slow"].mean()["r1"] == pytest.approx(v[("delta_slow", "r1")])
        cells += [{"block": "V.x", "sub": sub, **g} for g in got]
    pooled = ss.pool(pd.DataFrame(cells), 0.90)
    assert set(pooled["read"]) == {"delta", "delta_slow", "slow_vs_U"}
    one = pooled[(pooled["read"] == "delta_slow") & (pooled["roi"] == "r1")].iloc[0]
    assert one["above_zero"] and one["mean"] < pooled[(pooled["read"] == "delta") & (pooled["roi"] == "r1")]["mean"].iloc[0]
