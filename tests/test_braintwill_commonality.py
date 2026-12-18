"""Commonality arms in the encoding harness and their reader (``commonality.py``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


@pytest.fixture(scope="module")
def harness():
    return _load("braintwill_encoding_harness_common", "harness.py")


@pytest.fixture(scope="module")
def cm():
    return _load("braintwill_encoding_commonality", "commonality.py")


# --- the reader (the algebra and the bootstrap are braintwill's; tested there) ---------------

def _sums(y, p, n_groups):
    yg, pg = np.split(y, n_groups), np.split(p, n_groups)
    return {"labels": [f"film-{i}" for i in range(n_groups)], "n": np.array([len(a) for a in yg]),
            "sy": np.array([a.sum(0) for a in yg]), "syy": np.array([(a ** 2).sum(0) for a in yg]),
            "res": np.array([((a - b) ** 2).sum(0) for a, b in zip(yg, pg)])}


def test_term_stats_reads_every_term_and_the_total(cm):
    from braintwill.encoding import combine, commonality_weights, draw_counts, resampled_r2

    rng = np.random.default_rng(1)
    n_groups, per = 25, 40
    y = rng.standard_normal((n_groups * per, 8))
    got = {k: _sums(y, c * y + 0.1 * rng.standard_normal(y.shape), n_groups)
           for k, c in {"a": 0.5, "b": 0.4, "a+b": 0.6}.items()}
    w = commonality_weights(["a", "b"])
    rois = {"left": np.arange(4), "right": np.arange(4, 8)}
    out = cm.term_stats(got, rois, draw_counts(n_groups, 200, 0), w)
    assert set(out) == {"a", "b", "a&b", "total"}
    direct = combine({k: resampled_r2(v, np.ones(n_groups)) for k, v in got.items()}, w)
    for t in w:
        assert out[t]["left"]["value"] == pytest.approx(direct[t][:4].mean(), abs=1e-12)
    assert out["total"]["right"]["value"] == pytest.approx(sum(out[t]["right"]["value"] for t in w), abs=1e-12)
    assert cm.term_stats(got, {}, draw_counts(n_groups, 5, 0), w) == {}


def test_draw_rank_places_a_value_among_draws(cm):
    d = np.arange(100, dtype=float)  # 0 … 99
    top = cm.draw_rank(150.0, d)
    assert top["percentile"] == 100.0 and top["exceeds_q95"] and top["p_draws"] == pytest.approx(1 / 101)
    assert top["draw_q95"] == pytest.approx(np.quantile(d, 0.95)) and top["n_draws"] == 100
    mid = cm.draw_rank(50.0, d)  # 50 below, one tie
    assert mid["percentile"] == pytest.approx(50.5) and not mid["exceeds_q95"]
    assert mid["p_draws"] == pytest.approx((1 + 50) / 101)
    # at the 95th percentile is not above it
    assert not cm.draw_rank(float(np.quantile(d, 0.95)), d)["exceeds_q95"]
    with pytest.raises(ValueError, match="finite"):
        cm.draw_rank(1.0, np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="draw"):
        cm.draw_rank(1.0, np.array([]))


def test_draw_read_ranks_draw_dependent_terms_and_reports_the_share(cm):
    real = {"opaque": {"r": 0.06, "z": -0.01}, "nameable": {"r": 0.01, "z": 0.0},
            "opaque&nameable": {"r": 0.04, "z": 0.005}, "total": {"r": 0.11, "z": -0.005}}
    draws = [{"opaque": {"r": 0.1 - s, "z": -0.005 - s}, "nameable": {"r": 0.0, "z": 0.0},
              "opaque&nameable": {"r": s, "z": s}, "total": {"r": 0.1, "z": -0.005}}
             for s in np.linspace(0.0, 0.02, 21)]
    out = cm.draw_read(real, draws, ctrl="nameable", other="opaque")
    assert set(out) == {"nameable", "opaque&nameable", "total"}  # C(opaque) moves only with the draw's split
    sh = out["opaque&nameable"]["r"]
    assert sh["percentile"] == 100.0 and sh["exceeds_q95"]
    assert sh["r2_other"] == pytest.approx(0.10) and sh["share"] == pytest.approx(0.4)
    assert sh["share_draw_median"] == pytest.approx(0.01 / 0.10)
    z = out["opaque&nameable"]["z"]  # R²(opaque) = -0.005: no share, the term is still ranked
    assert z["share"] is None and z["share_draw_q95"] is None and z["n_draws"] == 21


def test_draw_groups_names_the_control_set_group(cm, harness, monkeypatch):
    assert cm.draw_groups("dev-vgg19-ctrl") == ("nameable", "opaque")
    with pytest.raises(ValueError, match="two groups"):
        cm.draw_groups("dev-vgg19")
    monkeypatch.setitem(harness.COMMON_ARMS, "dev-noctrl", {"opaque": ("cache:vgg19.conv4_3",),
                                                            "named": ("model:faces",)})
    monkeypatch.setattr(cm, "h", harness)
    with pytest.raises(ValueError, match="ctrl"):
        cm.draw_groups("dev-noctrl")


def test_read_draws_reuses_the_base_units_and_reads_each_draw(cm, monkeypatch):
    import argparse

    from braintwill.encoding import combination_stats, commonality_weights, draw_counts

    rng = np.random.default_rng(3)
    n_groups, per = 10, 20
    y = rng.standard_normal((n_groups * per, 4))
    fit = lambda c: _sums(y, c * y + 0.3 * rng.standard_normal(y.shape), n_groups)  # noqa: E731
    got = {"opaque": fit(0.5), "nameable": fit(0.4), "opaque+nameable": fit(0.6)}
    valid = np.ones(4, bool)
    keys = {s: {"space": f"stack-dev-vgg19-ctrl.{s}", "features": f"real-{s}", "spec": "x"} for s in got}
    asked = []

    def fake_load(paths, cache, register, spaces, sub, oof, engine, lead_trim_s=0.0, trim_final_frame=False):
        assert (lead_trim_s, trim_final_frame) == (5.0, True)  # each draw keys on the real read's edge trims
        asked.append(list(spaces))
        draw = int(spaces[0].split("@d")[1][:3])
        c = 0.05 * draw
        g = {"nameable": fit(c), "opaque+nameable": fit(0.5 + c / 2)}
        k = {s: {"space": sp, "features": f"draw{draw}-{s}", "spec": "x"}
             for s, sp in zip(g, spaces)}
        return g, valid, k, {}, {s: {"qp_max_gap": 1e-12 * (draw + 1)} for s in g}

    monkeypatch.setattr(cm, "load_subsets", fake_load)
    args = argparse.Namespace(arm="dev-vgg19-ctrl", engine="stack", register="films", oof="reuse",
                              lead_trim_s=5.0, trim_final_frame=True)
    rois = {"all": np.arange(4)}
    w = commonality_weights(["opaque", "nameable"])
    counts = draw_counts(n_groups, 50, 0)
    out = cm.read_draws(None, None, args, "##", range(0, 3), "nameable", "opaque", got, valid, keys, rois, w, counts)
    assert asked == [[f"stack-dev-vgg19-ctrl@d{i:03d}.nameable", f"stack-dev-vgg19-ctrl@d{i:03d}.opaque+nameable"]
                     for i in range(3)]  # the opaque unit is never reloaded
    assert set(out["read"]) == {"nameable", "opaque&nameable", "total"}  # total from the arm, not the weights
    assert out["read"]["opaque&nameable"]["all"]["n_draws"] == 3
    assert out["qp_max_gap_max"] == pytest.approx(3e-12)
    ex = out["excess"]["all"]
    assert set(ex) == {"mean", "q95"} and ex["mean"]["se"] > 0
    real = combination_stats(got, rois, counts, w, ci=0.95)["opaque&nameable"]["all"]["value"]
    vals = out["values"]["opaque&nameable"]["all"]
    assert len(vals) == 3 and ex["mean"]["value"] == pytest.approx(real - np.mean(vals), abs=1e-12)
    assert out["_boot"]["all"]["q95"].shape == (50,)
    assert set(out["values"]) == {"nameable", "opaque&nameable", "total"}

    def stale_load(*a, **k):
        g, v, kk, c, st = fake_load(*a, **k)
        return g, v, {s: {**x, "features": f"real-{s}"} for s, x in kk.items()}, c, st

    monkeypatch.setattr(cm, "load_subsets", stale_load)
    with pytest.raises(RuntimeError, match="base arm's features"):
        cm.read_draws(None, None, args, "##", range(0, 1), "nameable", "opaque", got, valid, keys, rois, w, counts)


def test_edge_trims_key_only_when_set(harness):
    reg = {"grid": "x"}
    assert harness.mark_edge_trims(reg, 0.0, False) == reg  # untrimmed keys never move
    marked = harness.mark_edge_trims(reg, 5.0, True)
    assert marked == {"grid": "x", "lead_trim_s": 5.0, "trim_final_frame": True} and reg == {"grid": "x"}
    rows = pd.DataFrame({"stimulus_id": ["a"]})
    assert harness.edge_trimmed(rows, 0.0, False) is rows


def test_a_unit_a_concurrent_job_wrote_first_is_kept_and_the_rest_still_written(harness):
    from braintwill.ledger import Refusal

    class Cache:
        def __init__(self):
            self.held = {"k-shared": "first"}

        def path(self, key):
            return f"/cache/{key}"

        def put(self, key, result, prov, label):
            if key in self.held:
                raise Refusal(f"{key} already holds a score")
            self.held[key] = result
            return self.path(key)

    class Score:
        summary = {}

    cache = Cache()
    todo = {"stack-a.e": {"key": "k-shared", "label": {}}, "stack-a.n": {"key": "k-own", "label": {}}}
    done = harness.put_units(cache, todo, {"stack-a.e": Score(), "stack-a.n": Score()}, {})
    assert done == {"stack-a.e": "kept", "stack-a.n": "wrote"}
    assert cache.held["k-shared"] == "first" and "k-own" in cache.held


def test_stack_takes_the_edge_trims(harness, monkeypatch):
    import sys

    seen = {}
    monkeypatch.setattr(harness, "cmd_stack", lambda a: seen.update(vars(a)))
    monkeypatch.setattr(sys, "argv", ["harness.py", "stack", "--arm", "a", "--sub", "##", "--oof", "reuse",
                                      "--lead-trim-s", "5.0", "--trim-final-frame"])
    harness.main()
    assert seen["lead_trim_s"] == 5.0 and seen["trim_final_frame"] is True


def test_excess_stats_are_paired_over_the_same_bootstrap_draws(cm):
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(400)  # shared brain noise: the real set and every draw move with it
    real_boot = 0.05 + 0.01 * noise
    draws = np.linspace(0.0, 0.02, 20)
    draws_boot = draws[:, None] + 0.01 * noise[None, :]
    ex = cm.excess_stats(0.05, real_boot, draws, draws_boot)
    assert ex["mean"]["value"] == pytest.approx(0.05 - draws.mean())
    assert ex["q95"]["value"] == pytest.approx(0.05 - np.quantile(draws, 0.95))
    assert ex["mean"]["se"] < 1e-12  # the shared noise cancels in a paired excess
    with pytest.raises(ValueError, match="does not match"):
        cm.excess_stats(0.05, real_boot, draws, draws_boot[:, :10])


def test_pooled_read_pools_rois_over_subjects_and_leaves_the_mask_out(cm):
    rng = np.random.default_rng(6)
    excess = {}
    for sub in ("03", "04", "05"):
        excess[sub] = {}
        for j in range(8):
            v = (0.02 if j == 0 else 0.0) + 0.001 * rng.standard_normal()
            excess[sub][f"roi-{j}"] = {k: {"value": v - (0.005 if k == "q95" else 0.0), "se": 0.002}
                                       for k in ("mean", "q95")}
        excess[sub][cm.rs.ALL_ROI] = {k: {"value": 1.0, "se": 0.001} for k in ("mean", "q95")}
    out = cm.pooled_read(excess)
    assert set(out["excess_q95"]["units"]) == {f"roi-{j}" for j in range(8)}
    assert out["excess_q95"]["n_cells"] == 24 and out["selected"] == ["roi-0"]
    assert out["excess_mean"]["ci"] == cm.POOL_CI


# --- arms in the harness ----------------------------------------------------------------------

def test_parse_common_names_an_arm_and_a_subset_in_arm_order(harness):
    assert harness.parse_common("common-dev-vgg19.opaque+timing") == ("dev-vgg19", ("opaque", "timing"))
    assert harness.parse_common("common-dev-vgg19.named") == ("dev-vgg19", ("named",))


@pytest.mark.parametrize("space, msg", [
    ("common-dev-vgg19.timing+opaque", "arm order"),
    ("common-dev-vgg19.opaque+opaque", "arm order"),
    ("common-dev-vgg19.opaque+brain", "no group"),
    ("common-nope.opaque", "unknown commonality arm"),
    ("common-dev-vgg19", "expected common-"),
])
def test_parse_common_refuses_malformed_names(harness, space, msg):
    with pytest.raises(ValueError, match=msg):
        harness.parse_common(space)


def test_an_arm_lists_every_subset_once_smallest_first(harness):
    spaces = harness.common_spaces("dev-vgg19")
    assert len(spaces) == 7 and len(set(spaces)) == 7
    assert spaces[:3] == ["common-dev-vgg19.opaque", "common-dev-vgg19.named", "common-dev-vgg19.timing"]
    assert spaces[-1] == "common-dev-vgg19.opaque+named+timing"
    assert all(harness.parse_common(s)[0] == "dev-vgg19" for s in spaces)


def test_common_merge_is_one_kernel_band_per_group(harness):
    m = harness.common_merge("dev-vgg19", ("opaque", "timing"))
    assert m == {"opaque": ("vgg19.conv4_3",), "timing": ("onoff", "onsets", "loudness", "llstat")}


def test_a_group_shares_its_columns_spec_across_subsets(harness):
    """The merge for a group is the same whichever subset holds it, so a group enters every fit alike."""
    for g in harness.COMMON_ARMS["dev-vgg19"]:
        seen = {tuple(harness.common_merge("dev-vgg19", harness.parse_common(s)[1])[g])
                for s in harness.common_spaces("dev-vgg19") if g in harness.parse_common(s)[1]}
        assert len(seen) == 1


@pytest.mark.parametrize("arm, msg", [
    ({"a": ("cache:vgg19.conv9_9",), "b": ("word-on",)}, "cache:<space>.<band>"),
    ({"a": ("model:nope",), "b": ("word-on",)}, "no read-\\(b\\) or film-only model"),
    ({"a": ("model:motion.",), "b": ("word-on",)}, "model:<m>.<feature>"),
    ({"a": ("model:faces",), "b": ("model:faces",)}, "is in groups"),
    ({"a": ("model:faces",)}, "at least two groups"),
    ({"a": ("model:faces",), "b": ()}, "no sources"),
    ({"a": ("model:faces",), "B": ("word-on",)}, "group name"),
    ({"a": ("faces",), "b": ("word-on",)}, "expected model:"),
])
def test_check_arm_refuses_bad_declarations(harness, monkeypatch, arm, msg):
    monkeypatch.setitem(harness.COMMON_ARMS, "test-arm", arm)
    with pytest.raises(ValueError, match=msg):
        harness.check_arm("test-arm")


@pytest.mark.parametrize("src, parsed, band", [
    ("model:motion", ("model", "motion", None), "motion"),
    ("model:faces", ("model", "faces", None), "faces"),
    ("model:speech_rate.speech_rate_words", ("model", "speech_rate", "speech_rate_words"),
     "speech_rate.speech_rate_words"),
    ("cuts", ("cuts", "cuts", None), "cuts"),
    ("word-on", ("word-on", "onoff", None), "onoff"),
    ("cache:vgg19.conv4_3", ("cache", "vgg19", "conv4_3"), "vgg19.conv4_3"),
])
def test_common_source_parses_every_kind_and_names_its_band(harness, src, parsed, band):
    assert harness.common_source(src) == parsed
    assert harness.source_band(src) == band


def test_film_only_models_are_arm_sources_and_never_read_b_spaces(harness):
    for m, table in harness.FILM_ONLY_MODELS.items():
        assert f"{harness.MODEL_PREFIX}{m}" not in harness.MODEL_SPACES
        assert harness.source_model_table(m) == table


def _film_row(sid="film-a", start=7, n=2, tr=1.5):
    return pd.DataFrame([{"stimulus_id": sid, "onset": 0.0, "start": start, "n": n, "repetition_time": tr}])


def test_film_cuts_mark_window_cut_bins_only(harness):
    n, rows = 30, _film_row()
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, n)
    inside, outside = int(np.flatnonzero(on)[1]), int(np.flatnonzero(~on)[-1])
    cuts = pd.DataFrame({"stimulus_id": ["film-a"] * 2, "bin": [inside, outside]})
    f = harness.film_cuts(cuts, rows, {"film-a": n})["film-a"]
    assert f.bands == {"cuts": slice(0, 1)} and f.x.shape == (n, 1)
    assert np.flatnonzero(f.x[:, 0]).tolist() == [inside]


def test_film_cuts_refuse_a_film_the_table_lacks_and_a_cut_past_the_grid(harness):
    rows = _film_row()
    with pytest.raises(RuntimeError, match="no cuts for films \\['film-a'\\]"):
        harness.film_cuts(pd.DataFrame({"stimulus_id": ["film-z"], "bin": [3]}), rows, {"film-a": 30})
    with pytest.raises(RuntimeError, match="outside the film's 30 bins"):
        harness.film_cuts(pd.DataFrame({"stimulus_id": ["film-a"], "bin": [30]}), rows, {"film-a": 30})


def test_load_cuts_keeps_accepted_cuts_of_the_dataset_corpus_and_names_a_missing_table(harness, tmp_path):
    with pytest.raises(FileNotFoundError, match="cut_schema_v1.parquet"):
        harness.load_cuts(tmp_path)
    dest = tmp_path / harness.CUT_TABLE
    dest.parent.mkdir(parents=True)
    pd.DataFrame({"corpus": ["mmmdata", "mmmdata", "friends"], "id": ["film-a", "film-a", "film-a"],
                  "bin": [4, 9, 2], harness.CUT_RULE: [True, False, True]}).to_parquet(dest)
    got = harness.load_cuts(tmp_path)
    assert got.to_dict("list") == {"stimulus_id": ["film-a"], "bin": [4]}


def _store_rows(n=30):
    t = np.arange(n) * 0.5
    return pd.concat([pd.DataFrame({"stimulus_id": "film-a", "time": t, "model": "speech_rate",
                                    "feature": f, "value": v})
                      for f, v in [("speech_rate_words", np.arange(n, dtype=float)),
                                   ("speech_rate_pauses", np.ones(n))]], ignore_index=True)


def test_a_one_feature_model_source_keeps_that_feature_under_its_own_band(harness, monkeypatch):
    monkeypatch.setattr(harness, "load_model_long", lambda stimfeat, table, model, rows: _store_rows())
    monkeypatch.setattr(harness, "declared_undefined", lambda stimfeat: {})
    rows = _film_row()
    feats, names = harness.load_film_source(Path("."), rows, "speech_rate", "speech_rate_words")
    f = feats["film-a"]
    assert names == ["speech_rate_words"] and f.bands == {"speech_rate.speech_rate_words": slice(0, 1)}
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, 30)
    v = np.arange(30, dtype=float)
    np.testing.assert_allclose(f.x[on, 0], v[on] - v[on].mean())
    whole, names = harness.load_film_source(Path("."), rows, "speech_rate")
    assert names == ["speech_rate_pauses", "speech_rate_words"] and whole["film-a"].bands == {"speech_rate": slice(0, 2)}
    with pytest.raises(ValueError, match="no feature 'speech_rate_nope'"):
        harness.load_film_source(Path("."), rows, "speech_rate", "speech_rate_nope")


def _fit_corpus_film(root: Path, sid="film-a", n=30, speech=range(10, 20)):
    """A phonetics-like fit-corpus run: centre-stamped, ``phonetics_rate`` defined only on speech
    bins, ``phonetics_vowel`` also missing on one speech bin (no phone mass there)."""
    import json

    d = root / "c2-screen" / "films" / sid
    d.mkdir(parents=True, exist_ok=True)
    sp = np.zeros(n, bool)
    sp[list(speech)] = True
    rate = np.where(sp, np.arange(n, dtype=float), np.nan)
    vowel = np.where(sp, np.linspace(0, 1, n), np.nan)
    vowel[speech[0]] = np.nan
    pd.DataFrame({"stimulus_id": sid, "time": np.arange(n) * 0.5 + 0.25, "phonetics_vowel": vowel,
                  "phonetics_rate": rate}).to_csv(d / "phonetics_frames.csv", index=False)
    nulls = {f: {"means": "undefined", "when": "not speech"} for f in ("phonetics_vowel", "phonetics_rate")}
    (d / "phonetics.meta.json").write_text(json.dumps({"models": {"phonetics": {"nulls": nulls}}}))
    return sp


def test_a_fit_corpus_model_splits_its_gate_from_its_values(harness, tmp_path):
    sp = _fit_corpus_film(tmp_path)
    rows = _film_row()
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, 30)
    vals, lab = harness.load_fit_corpus_source(tmp_path, rows, "phonetics", None)
    f = vals["film-a"]
    assert f.bands == {"phonetics": slice(0, 2)} and lab["features"] == ["phonetics_rate", "phonetics_vowel"]
    assert not np.any(f.x[~on]) and not np.any(f.x[~sp])  # 0 off the window and off speech
    gate, lab = harness.load_fit_corpus_source(tmp_path, rows, "phonetics", "gate")
    g = gate["film-a"]
    assert g.bands == {"phonetics.gate": slice(0, 1)} and lab["features"] == ["phonetics_rate:defined"]
    w = sp & on
    np.testing.assert_allclose(g.x[on, 0], w[on] - w[on].mean())
    assert not np.any(g.x[~on])


def test_a_fit_corpus_model_refuses_a_missing_film_another_band_and_an_undeclared_gate(harness, tmp_path):
    import json

    _fit_corpus_film(tmp_path)
    with pytest.raises(FileNotFoundError, match="film-b"):
        harness.load_fit_corpus_source(tmp_path, _film_row("film-b"), "phonetics", None)
    with pytest.raises(ValueError, match="offers model:phonetics or model:phonetics.gate"):
        harness.load_fit_corpus_source(tmp_path, _film_row(), "phonetics", "phonetics_vowel")
    meta = tmp_path / "c2-screen" / "films" / "film-a" / "phonetics.meta.json"
    meta.write_text(json.dumps({"models": {"phonetics": {"nulls": {}}}}))
    with pytest.raises(RuntimeError, match="gate feature 'phonetics_rate' is not declared undefined"):
        harness.load_fit_corpus_source(tmp_path, _film_row(), "phonetics", None)


def test_the_gradient_arm_puts_speech_presence_in_the_baseline(harness):
    decl = harness.check_arm("sq-gradient")
    assert list(decl) == ["onoff", "acoustic", "speech"]
    assert harness.common_merge("sq-gradient", ("onoff", "speech")) == {
        "onoff": ("onoff", "phonetics.gate"), "speech": ("phonetics",)}
    assert harness.source_model_table("phonetics") == "c2-screen/films"


def test_text_models_are_arm_sources_on_the_word_table(harness):
    for m in harness.MODEL_TABLES[harness.TEXT_TABLE] + harness.FILM_TEXT_ONLY_MODELS:
        assert harness.source_model_table(m) == harness.TEXT_TABLE
    assert f"{harness.MODEL_PREFIX}lexical_norms_experiential" not in harness.MODEL_SPACES
    for tag, src in (("fasttext", "model:fasttext"), ("experiential", "model:lexical_norms_experiential")):
        decl = harness.check_arm(f"sq-semantic-{tag}")
        assert decl["semantic"] == (src,) and decl["onoff"] == harness.COMMON_ARMS["sq-gradient"]["onoff"]


def test_a_text_source_keeps_one_feature_under_its_own_band(harness, monkeypatch):
    x = np.arange(12, dtype=float).reshape(6, 2)
    f = harness.FrameFeatures("film-a", np.arange(6) * 0.5, x, 0.5, {"lexical_norms": slice(0, 2)})
    monkeypatch.setattr(harness, "load_film_text",
                        lambda stimfeat, rows, model, onsets, grid: ({"film-a": f}, ["lexical_norms_a", "lexical_norms_b"]))
    one, lab = harness.film_text_source(Path("."), None, "lexical_norms", "lexical_norms_b", None, None)
    assert one["film-a"].bands == {"lexical_norms.lexical_norms_b": slice(0, 1)} and lab["features"] == ["lexical_norms_b"]
    np.testing.assert_array_equal(one["film-a"].x[:, 0], x[:, 1])
    whole, _ = harness.film_text_source(Path("."), None, "lexical_norms", None, None, None)
    assert whole["film-a"] is f
    with pytest.raises(ValueError, match="no feature 'lexical_norms_z'"):
        harness.film_text_source(Path("."), None, "lexical_norms", "lexical_norms_z", None, None)


def _cache(root: Path, sid: str, n_frames: int, width: int = 3, stamp_offset: float = 0.0):
    d = root / "vgg19"
    d.mkdir(parents=True, exist_ok=True)
    x = np.arange(n_frames * (2 + width), dtype=np.float32).reshape(n_frames, 2 + width)
    np.savez(d / f"{sid}.npz", stimulus_id=sid, times=np.arange(n_frames) * 0.5 + stamp_offset, x=x,
             band_names=np.array(["conv1_2", "conv4_3"]), band_bounds=np.array([[0, 2], [2, 2 + width]]))
    return x


def test_film_cache_features_centre_one_band_over_the_window_on_the_model_grid(harness, tmp_path):
    n, tr = 30, 1.5
    x = _cache(tmp_path, "film-a", n_frames=34)  # four frames past the film's grid: dropped
    rows = pd.DataFrame([{"stimulus_id": "film-a", "onset": 0.0, "start": 7, "n": 2, "repetition_time": tr}])
    feats = harness.film_cache_features(tmp_path, "vgg19", "conv4_3", rows, {"film-a": n})
    f = feats["film-a"]
    on = harness.window_bins(np.array([7, 8]) * tr, tr, n)
    assert f.bands == {"vgg19.conv4_3": slice(0, 3)} and f.x.shape == (n, 3)
    band = x[:n, 2:].astype(float)
    np.testing.assert_allclose(f.x[on], band[on] - band[on].mean(0))
    assert not f.x[~on].any()


def test_film_cache_features_take_centre_stamps_and_refuse_a_short_cache(harness, tmp_path):
    n, tr = 30, 1.5
    rows = pd.DataFrame([{"stimulus_id": "film-b", "onset": 0.0, "start": 7, "n": 2, "repetition_time": tr}])
    _cache(tmp_path, "film-b", n_frames=n, stamp_offset=0.25)
    f = harness.film_cache_features(tmp_path, "vgg19", "conv1_2", rows, {"film-b": n})["film-b"]
    assert f.x.shape == (n, 2)
    _cache(tmp_path, "film-b", n_frames=10)  # ends before the window does
    with pytest.raises(RuntimeError, match="window bins have no cache frame"):
        harness.film_cache_features(tmp_path, "vgg19", "conv1_2", rows, {"film-b": n})


def test_arms_differing_only_in_the_opaque_source_share_the_subsets_without_it(harness, monkeypatch):
    other = dict(harness.COMMON_ARMS["dev-vgg19"], opaque=("cache:vgg19.conv3_3",))
    monkeypatch.setitem(harness.COMMON_ARMS, "dev-other", other)
    for groups in [("named",), ("timing",), ("named", "timing")]:
        a, b = (harness.model_spec(group_sums=True, merge=harness.common_merge(arm, groups))
                for arm in ("dev-vgg19", "dev-other"))
        assert a == b
    a, b = (harness.common_merge(arm, ("opaque", "named")) for arm in ("dev-vgg19", "dev-other"))
    assert a != b


# --- stacked arms (the stacking engine) -------------------------------------------------------

def test_parse_stack_names_a_subset_or_one_source_of_a_group(harness):
    assert harness.parse_stack("stack-dev-vgg19.opaque+timing") == ("dev-vgg19", ("opaque", "timing"), None)
    assert harness.parse_stack("stack-dev-vgg19.timing/onsets") == ("dev-vgg19", ("timing",), "onsets")
    assert harness.stack_sources("dev-vgg19", ("timing",), "onsets") == ["model:onsets"]
    assert harness.stack_sources("dev-vgg19", ("opaque", "named"), None) == \
        ["cache:vgg19.conv4_3", "model:faces", "model:depth"]


@pytest.mark.parametrize("space, msg", [
    ("stack-dev-vgg19.timing+opaque", "arm order"),
    ("stack-dev-vgg19.timing/faces", "no source band"),
    ("stack-dev-vgg19.brain/faces", "no group"),
    ("stack-nope.opaque", "unknown commonality arm"),
])
def test_parse_stack_refuses_malformed_names(harness, space, msg):
    with pytest.raises(ValueError, match=msg):
        harness.parse_stack(space)


def test_an_arm_stacks_every_subset_and_each_source_of_a_several_source_group(harness):
    spaces = harness.stack_spaces("dev-vgg19")
    subsets = [s.replace("common-", "stack-", 1) for s in harness.common_spaces("dev-vgg19")]
    assert spaces[:7] == subsets
    solo = spaces[7:]
    assert len(solo) == 2 + 4 and len(set(spaces)) == len(spaces)
    assert not any(s.startswith("stack-dev-vgg19.opaque/") for s in solo)  # one source: its subset is its solo
    assert harness.stack_spaces("dev-vgg19", solo=False) == subsets
    # every space's sources are distinct lists, so no two spaces are one unit by construction
    srcs = [tuple(harness.stack_sources(*harness.parse_stack(s))) for s in spaces]
    assert len(set(srcs)) == len(srcs)


def test_stack_spec_keys_the_route_and_uses_read_b_first_level(harness):
    from braintwill.encoding import cache_key

    a, b = harness.stack_spec("reuse"), harness.stack_spec("nested")
    assert a.ridge == harness.model_spec().ridge and a.group_sums
    reg = {"name": "films"}
    assert cache_key("f" * 64, reg, a, "sub-01")["spec_hash"] != cache_key("f" * 64, reg, b, "sub-01")["spec_hash"]
    with pytest.raises(ValueError, match="--oof"):
        harness.stack_spec("cheap")


def test_masked_register_keys_the_mask_content(harness):
    m = np.zeros(50, bool)
    m[:20] = True
    a = harness.masked_register({"name": "films"}, m)
    assert a == harness.masked_register({"name": "films"}, m.copy())
    m2 = m.copy()
    m2[30] = True
    assert a["scored_columns"]["sha256"] != harness.masked_register({"name": "films"}, m2)["scored_columns"]["sha256"]
    assert a["scored_columns"]["n"] == 20 and a["name"] == "films"


def test_stack_mask_missing_names_the_verb_that_writes_it(harness, tmp_path):
    with pytest.raises(SystemExit, match="reliability.py films --sub 01"):
        harness.stack_mask(tmp_path, "01")


def test_score_refuses_a_stacked_space_before_loading_anything(harness):
    import argparse

    with pytest.raises(SystemExit, match="harness.py stack"):
        harness.cmd_score(argparse.Namespace(space="stack-dev-vgg19.opaque", register="films", sub="01"))


def test_combine_sources_stacks_bands_in_the_order_named(harness):
    from braintwill.encoding import FrameFeatures

    t = np.arange(4) * 0.5
    per = {s: {"film": FrameFeatures("film", t, np.full((4, w), i, np.float64), 0.5, {s: slice(0, w)})}
           for i, (s, w) in enumerate([("a", 2), ("b", 3)])}
    one = harness.combine_sources(per, ["b"])
    assert one is per["b"]
    two = harness.combine_sources(per, ["b", "a"])["film"]
    assert two.bands == {"b": slice(0, 3), "a": slice(3, 5)}
    np.testing.assert_array_equal(two.x[:, :3], 1.0)


# --- fit_stack: synthetic fits (numpy backend) ------------------------------------------------

def _toy_stack_spec():
    from braintwill.encoding import RidgeSpec, StackSpec

    ridge = RidgeSpec(alphas=tuple(np.logspace(-2, 6, 9)), inner_folds=3, solver="random_search", n_iter=5,
                      random_state=0, dtype="float64")
    return StackSpec(ridge=ridge, outer_folds=3, oof="reuse", qp_jitter=1e-10, group_sums=True)


def _toy_design(seed=0, n_groups=9, rows=50):
    rng = np.random.default_rng(seed)
    n = n_groups * rows
    x = rng.standard_normal((n, 9)).astype(np.float32)
    bands = {"a": slice(0, 3), "b": slice(3, 6), "c": slice(6, 9)}
    y = 1.5 * rng.standard_normal((n, 12))
    y[:, :6] += x[:, :3] @ rng.standard_normal((3, 6))
    y[:, 6:] += x[:, 3:6] @ rng.standard_normal((3, 6))
    groups = np.repeat([f"film-{i}" for i in range(n_groups)], rows)
    return x, ((y - y.mean(0)) / y.std(0)).astype(np.float32), groups, bands


def test_fit_stack_scores_mask_columns_only_and_alike_with_or_without_the_rest(harness):
    pytest.importorskip("himalaya")
    x, y, groups, bands = _toy_design()
    spec = _toy_stack_spec()
    mask = np.zeros(y.shape[1], bool)
    mask[[0, 2, 5, 7, 11]] = True
    unions = {"a+b": ["a", "b"], "a": ["a"]}
    masked = harness.fit_stack(x, y, groups, bands, mask, unions, spec, "numpy")
    full = harness.fit_stack(x, y, groups, bands, np.ones_like(mask), unions, spec, "numpy")
    for u in unions:
        np.testing.assert_array_equal(masked[u].valid, mask)
        assert np.isnan(masked[u].r2[~mask]).all()
        # each column is fitted and weighted on its own: restricting columns moves no score
        np.testing.assert_allclose(masked[u].r2[mask], full[u].r2[mask], rtol=1e-6, atol=1e-7)
    assert masked["a"].bands == {"a": 3} and masked["a+b"].bands == {"a": 3, "b": 3}


def test_a_union_scores_the_same_whatever_else_the_job_fits(harness):
    """So a union cached from one arm's job is the score another arm's job would write."""
    pytest.importorskip("himalaya")
    x, y, groups, bands = _toy_design(seed=3)
    spec = _toy_stack_spec()
    mask = np.ones(y.shape[1], bool)
    alone = harness.fit_stack(x, y, groups, bands, mask, {"a+b": ["a", "b"]}, spec, "numpy")["a+b"]
    among = harness.fit_stack(x, y, groups, bands, mask, {"a+b": ["a", "b"], "c": ["c"], "a+b+c": ["a", "b", "c"]},
                              spec, "numpy")["a+b"]
    np.testing.assert_allclose(among.r2, alone.r2, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(among.band_weights, alone.band_weights, rtol=1e-6, atol=1e-7)
    for k in ("sy", "syy", "res"):
        np.testing.assert_allclose(among.groups[k], alone.groups[k], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("unions, mask_n, msg", [
    ({"a+z": ["a", "z"]}, 12, "bands the design lacks"),
    ({"a": ["a"]}, 11, "mask has"),
])
def test_fit_stack_refuses_unknown_bands_and_a_misshapen_mask(harness, unions, mask_n, msg):
    x, y, groups, bands = _toy_design()
    with pytest.raises(ValueError, match=msg):
        harness.fit_stack(x, y, groups, bands, np.ones(mask_n, bool), unions, _toy_stack_spec(), "numpy")


# --- matched-subspace control sources (control_draws.py writes them; ctrl:<pool>.<set>[.dNNN]) ---

def _ctrl_pool(root: Path, sid: str, n_frames: int, d: int = 5, k: int = 2, n_draws: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_frames, d)).astype(np.float32)
    pool = root / "p" / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    np.savez(pool / f"{sid}.npz", stimulus_id=sid, times=np.arange(n_frames) * 0.5, x=x,
             band_names=np.array(["a", "b"]), band_bounds=np.array([[0, 2], [2, d]]))
    bases = np.stack([np.linalg.qr(rng.standard_normal((d, k)))[0] for _ in range(n_draws)]).astype(np.float32)
    np.savez(root / "p" / "s.npz", members=np.array(["a"]), columns=np.array([0, 1]), k=k, share=0.4,
             bases=bases, shares=np.full(n_draws, 0.4), gamma_bracket=np.array([0.0, 1.0]))
    draws = root / "p" / "draws" / "s"  # control_draws.py's layout, written as its draws verb does
    draws.mkdir(parents=True, exist_ok=True)
    np.save(draws / f"{sid}.npy", np.matmul(x.astype(np.float64)[None], bases.astype(np.float64)).astype(np.float32))
    return x, bases


def test_film_ctrl_features_refuse_missing_or_stale_draw_features(harness, tmp_path):
    n = 30
    _ctrl_pool(tmp_path, "film-a", n_frames=n)
    rows = _film_row()
    f = tmp_path / "p" / "draws" / "s" / "film-a.npy"
    np.save(f, np.zeros((2, n, 2), np.float32))  # two draws written, the bases hold three
    with pytest.raises(RuntimeError, match="rerun `control_draws.py draws`"):
        harness.film_ctrl_features(tmp_path, "p", "s", 0, rows, {"film-a": n})
    f.unlink()
    with pytest.raises(FileNotFoundError, match="control_draws.py draws --pool p"):
        harness.film_ctrl_features(tmp_path, "p", "s", 0, rows, {"film-a": n})
    # the set itself needs no draw features
    assert harness.film_ctrl_features(tmp_path, "p", "s", None, rows, {"film-a": n})["film-a"].x.shape == (n, 2)


@pytest.mark.parametrize("src, parsed, band", [
    ("ctrl:dev-pool.nameable", ("ctrl", "ctrl-dev-pool.nameable", None), "ctrl-dev-pool.nameable"),
    ("ctrl:dev-pool.no-e.d007", ("ctrl", "ctrl-dev-pool.no-e", "d007"), "ctrl-dev-pool.no-e.d007"),
])
def test_ctrl_sources_parse_a_set_and_a_draw(harness, src, parsed, band):
    assert harness.common_source(src) == parsed and harness.source_band(src) == band


@pytest.mark.parametrize("src", ["ctrl:pool", "ctrl:pool.set.d7", "ctrl:pool.set.x001", "ctrl:Pool.set"])
def test_ctrl_sources_refuse_malformed_names(harness, src):
    with pytest.raises(ValueError, match="ctrl:<pool>.<set>"):
        harness.common_source(src)


def test_a_draw_arm_swaps_the_one_control_set_for_its_draw(harness, monkeypatch):
    monkeypatch.setitem(harness.COMMON_ARMS, "t-ctrl", {"opaque": ("cache:vgg19.conv4_3",),
                                                        "named": ("ctrl:p.s",)})
    assert harness.check_arm("t-ctrl@d012") == {"opaque": ("cache:vgg19.conv4_3",), "named": ("ctrl:p.s.d012",)}
    monkeypatch.setitem(harness.COMMON_ARMS, "t-none", {"a": ("model:faces",), "b": ("word-on",)})
    with pytest.raises(ValueError, match="exactly one ctrl"):
        harness.check_arm("t-none@d000")


def test_a_draw_job_stacks_each_draw_once_and_shares_the_opaque_unions(harness, monkeypatch):
    monkeypatch.setitem(harness.COMMON_ARMS, "t-ctrl", {"opaque": ("cache:vgg19.conv4_3",),
                                                        "named": ("ctrl:p.s",)})
    spaces = harness.stack_job_spaces("t-ctrl", "3:5")
    assert spaces[:3] == ["stack-t-ctrl.opaque", "stack-t-ctrl.named", "stack-t-ctrl.opaque+named"]
    assert "stack-t-ctrl@d004.opaque+named" in spaces and len(spaces) == 9
    srcs = {s: harness.stack_sources(*harness.parse_stack(s)) for s in spaces}
    assert srcs["stack-t-ctrl@d003.opaque"] == srcs["stack-t-ctrl.opaque"]
    assert srcs["stack-t-ctrl@d003.named"] == ["ctrl:p.s.d003"]
    for bad in ("4:4", "x:3", "3"):
        with pytest.raises(ValueError, match="--draws"):
            harness.stack_job_spaces("t-ctrl", bad)


def test_film_ctrl_features_read_the_set_columns_and_project_a_draw(harness, tmp_path):
    n = 30
    x, bases = _ctrl_pool(tmp_path, "film-a", n_frames=n)
    rows = _film_row()
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, n)
    s = harness.film_ctrl_features(tmp_path, "p", "s", None, rows, {"film-a": n})["film-a"]
    assert s.bands == {"ctrl-p.s": slice(0, 2)}
    np.testing.assert_allclose(s.x[on], x[on][:, :2] - x[on][:, :2].mean(0), rtol=1e-6)
    d = harness.film_ctrl_features(tmp_path, "p", "s", 2, rows, {"film-a": n})["film-a"]
    written = np.load(tmp_path / "p" / "draws" / "s" / "film-a.npy")[2]  # loaded, not projected
    assert d.bands == {"ctrl-p.s.d002": slice(0, 2)} and not d.x[~on].any()
    np.testing.assert_allclose(d.x[on], written[on] - written[on].mean(0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(written, x.astype(np.float64) @ bases[2], rtol=1e-5)
    with pytest.raises(ValueError, match="draw 3 outside the 3 written"):
        harness.film_ctrl_features(tmp_path, "p", "s", 3, rows, {"film-a": n})
    with pytest.raises(FileNotFoundError, match="control_draws.py build --pool q"):
        harness.film_ctrl_features(tmp_path, "q", "s", None, rows, {"film-a": n})


# --- block sources: a psytwill block's projected scores (model-readout R12) ----------------

@pytest.mark.parametrize("src, name", [("block:L", "block-L"), ("block:V", "block-V"),
                                       ("block:A.interp", "block-A.interp"), ("block:L.dev-010", "block-L.dev-010")])
def test_block_source_names_its_band_for_every_projectable_block(harness, src, name):
    assert harness.common_source(src) == ("block", name, None)
    assert harness.source_band(src) == name


@pytest.mark.parametrize("src", ["block:X", "block:", "block:L.", "block:L.Dev"])
def test_block_source_refuses_an_unknown_block_or_a_bad_tag(harness, src):
    with pytest.raises(ValueError, match="source 'block:"):
        harness.common_source(src)


def test_projectable_blocks_are_the_rescue_blocks_plus_d(harness):
    assert harness.block_stream("L.dev") == "L" and harness.block_stream("V") == "V"
    assert set(harness.RESCUE_FILM_TABLE) == {"V", "A", "L"}
    # D (motion) is a block source on the films, frame-keyed like V, but has no members to rescue
    assert set(harness.BLOCK_FILM_TABLE) == {"V", "A", "L", "D"}
    assert harness.block_stream("D.v021") == "D" and "D" not in harness.CHUNK_BLOCKS
    with pytest.raises(ValueError):
        harness.parse_rescue("rescue-D")
    assert harness.rescue_stream("L") == "L"
    assert harness.parse_rescue("rescue-L") == ("L", None)
    assert harness.parse_rescue("rescue-L.base+interaction") == ("L.base", "interaction")
    # an L rescue adds chunk-level L members, never a frame model; V and A never a chunk member
    for bad in ("rescue-L+clip", "rescue-L+lexical_norms_experiential", "rescue-V+interaction",
                "rescue-A+sentiment"):
        with pytest.raises(ValueError):
            harness.parse_rescue(bad)


def _l_rescue_inputs(harness, n=40):
    rows, win, idx = _l_window(harness, n)
    t = harness.fs_enc.FRAME_S
    b0, b1, b2 = (int(i) for i in idx[[0, 2, 5]])
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1, 2, 3],
                           "onset": [b0 * t, b1 * t, b1 * t + 0.1, b2 * t], "chunk_idx": [0, 0, 1, 2]})
    base = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1, 2, 3],
                         "c0": [1.0, 3.0, 8.0, 99.0], "c1": [0.0, 2.0, 4.0, 99.0]})
    member = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1, 2, 3], "m_a": [2.0, 4.0, 6.0, np.nan]})
    wordless = pd.DataFrame({"stimulus_id": ["film-a"], "chunk_idx": [3]})
    return rows, tokens, base, member, wordless, (b0, b1, b2), {"film-a": n}


def test_film_rescue_chunk_puts_word_on_and_the_base_unchanged_beside_a_member(harness):
    rows, tokens, base, member, wordless, (b0, b1, b2), grid = _l_rescue_inputs(harness)
    alone, none = harness.film_rescue_chunk_features(base, tokens, rows, grid, wordless=wordless)
    both, names = harness.film_rescue_chunk_features(base, tokens, rows, grid, member, "interaction", wordless)
    a, b = alone["film-a"], both["film-a"]
    assert a.bands == {"onoff": slice(0, 1), "base": slice(1, 3)} and none == []
    assert b.bands == {"onoff": slice(0, 1), "base": slice(1, 3), "interaction": slice(3, 4)}
    assert names == ["m_a"]
    np.testing.assert_array_equal(a.x, b.x[:, :3])
    on = np.zeros(a.x.shape[0], bool)
    on[[b0, b1, b2]] = True
    np.testing.assert_array_equal(a.x[:, 0], on.astype(float))  # word-on: bins holding a token onset
    # the member is placed as the base is: b1 holds a chunk-0 and a chunk-1 word -> (2 + 4) / 2
    raw = {b0: 2.0, b1: 3.0, b2: 6.0}
    mean = np.mean(list(raw.values()))
    for k, v in raw.items():
        assert b.x[k, 3] == pytest.approx(v - mean)
    assert not b.x[~on, 1:].any()  # modulators are 0 off word-on, never filled across silence
    # the wordless chunk (3) is dropped from both tables: its 99s and its undefined value never land
    assert np.isfinite(b.x).all() and np.abs(b.x).max() < 50


def test_film_rescue_chunk_refuses_a_member_short_of_a_token_chunk_and_a_band_name_clash(harness):
    rows, tokens, base, member, wordless, _, grid = _l_rescue_inputs(harness)
    with pytest.raises(RuntimeError, match="hold words but have no projection row"):
        harness.film_rescue_chunk_features(base, tokens, rows, grid, member[member["chunk_idx"] != 1],
                                           "interaction", wordless)
    for clash in ("base", "onoff"):
        with pytest.raises(ValueError, match="collides"):
            harness.film_rescue_chunk_features(base, tokens, rows, grid, member, clash, wordless)


def _chunk_store(tmp_path, long):
    """A one-group store mmmget reads (the harness reads the stores through it)."""
    import json

    long.assign(extractor_version="1.0.0").to_parquet(tmp_path / "psytwill" / "movies_transcript_chunks_features.parquet")
    models = sorted(long["model"].unique())
    (tmp_path / "psytwill" / "movies_transcript_chunks_features.meta.json").write_text(json.dumps(
        {"models": models, "inputs": [{"models": {m: {"checkpoint": m} for m in models}}], "model_nulls": {}}))


def test_load_chunk_member_is_wide_per_chunk_and_drops_bookkeeping(harness, tmp_path, monkeypatch):
    from mmmget import stimulus_features as mf

    (tmp_path / "psytwill").mkdir()
    monkeypatch.setattr(mf, "store_dir", lambda: tmp_path / "psytwill")
    long = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 0, 0, 1, 1, 1, 0],
                         "model": ["fasttext"] * 6 + ["sentiment"],
                         "feature": ["fasttext_001", "fasttext_000", "fasttext_n_pooled"] * 2 + ["sentiment_positive"],
                         "value": [1.0, 2.0, 5.0, 3.0, 4.0, 6.0, 0.5]})
    _chunk_store(tmp_path, long)
    rows = _film_row()
    got = harness.load_chunk_member(tmp_path, "movies_transcript_chunks", "fasttext", rows)
    assert list(got.columns) == ["stimulus_id", "chunk_idx", "fasttext_000", "fasttext_001"]
    assert got["chunk_idx"].tolist() == [0, 1] and got["fasttext_000"].tolist() == [2.0, 4.0]
    with pytest.raises(RuntimeError, match="no rows for model 'interaction'"):
        harness.load_chunk_member(tmp_path, "movies_transcript_chunks", "interaction", rows)
    _chunk_store(tmp_path, pd.concat([long, long.iloc[:1]]))
    with pytest.raises(RuntimeError, match="repeats a feature"):
        harness.load_chunk_member(tmp_path, "movies_transcript_chunks", "fasttext", rows)


def _l_window(harness, n=40):
    rows = _film_row(start=7, n=2, tr=1.5)
    on = harness._window_on(next(rows.itertuples(index=False)), n)
    return rows, on, np.flatnonzero(on)


def test_film_block_words_place_each_chunk_at_its_words_onsets_and_centre_over_word_on(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    b0, b1 = int(idx[1]), int(idx[4])  # two window bins; chunk 0 spans the silence between them
    t = harness.fs_enc.FRAME_S
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1, 2, 3, 4],
                           "onset": [b0 * t, b0 * t + 0.1, b1 * t, b1 * t + 0.2, (n - 1) * t],
                           "chunk_idx": [0, 0, 0, 1, 2]})
    base = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1, 2],
                         "c0": [1.0, 5.0, 9.0], "c1": [2.0, np.nan, 7.0]})
    f = harness.film_block_words(base, tokens, rows, {"film-a": n}, "block-L")["film-a"]
    assert f.bands == {"block-L": slice(0, 2)} and f.x.shape == (n, 2)
    # bin b0: two chunk-0 words -> 1; bin b1: one chunk-0 word + one chunk-1 word -> (1 + 5) / 2
    # c1 at b1 skips chunk 1's undefined value -> 2; the bin past the window is off
    raw = {b0: (1.0, 2.0), b1: (3.0, 2.0)}
    mean = np.mean([v for v in raw.values()], axis=0)
    for b, v in raw.items():
        np.testing.assert_allclose(f.x[b], np.subtract(v, mean))
    others = np.setdiff1d(np.arange(n), [b0, b1])
    assert not f.x[others].any()
    # the silence inside chunk 0's span (bins between b0 and b1) is off, not filled
    assert not f.x[b0 + 1:b1].any()


def test_film_block_words_keep_an_unplaced_chunk_undefined_and_a_silent_film_off(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    t = harness.fs_enc.FRAME_S
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1], "onset": [idx[0] * t, idx[2] * t],
                           "chunk_idx": [0, 1]})
    base = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1], "c0": [1.0, np.nan]})
    x = harness.film_block_words(base, tokens, rows, {"film-a": n}, "block-L")["film-a"].x
    assert x[idx[0], 0] == 0.0 and np.isnan(x[idx[2], 0])
    silent = harness.film_block_words(base.iloc[:0], tokens.iloc[:0], rows, {"film-a": n}, "block-L")
    assert not silent["film-a"].x.any() and silent["film-a"].x.shape == (n, 1)


def test_film_block_words_refuse_chunks_that_disagree_with_the_tokens(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    t = harness.fs_enc.FRAME_S
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1], "onset": [idx[0] * t, idx[1] * t],
                           "chunk_idx": [0, 1]})
    base = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1], "c0": [1.0, 2.0]})
    grid = {"film-a": n}
    with pytest.raises(RuntimeError, match="hold words but have no projection row"):
        harness.film_block_words(base.iloc[:1], tokens, rows, grid, "block-L")
    with pytest.raises(RuntimeError, match="hold no word"):
        harness.film_block_words(base, tokens.iloc[:1], rows, grid, "block-L")
    with pytest.raises(RuntimeError, match="for a film with no words"):
        harness.film_block_words(base, tokens.iloc[:0], rows, grid, "block-L")
    with pytest.raises(RuntimeError, match="repeats a stimulus_id/chunk_idx row"):
        harness.film_block_words(pd.concat([base, base]), tokens, rows, grid, "block-L")
    with pytest.raises(RuntimeError, match="outside the 40 bins"):
        harness.film_block_words(base, tokens.assign(onset=[idx[0] * t, n * t]), rows, grid, "block-L")


def test_film_block_frames_place_a_frame_keyed_block_as_a_cache_band(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    t = np.arange(n) * harness.fs_enc.FRAME_S
    x = np.random.default_rng(0).standard_normal((n, 3))
    base = pd.DataFrame({"stimulus_id": "film-a", "time": t, "c0": x[:, 0], "c1": x[:, 1], "c2": x[:, 2]})
    r = next(rows.itertuples(index=False))
    got = harness.film_block_frames(base, rows, {"film-a": n}, "block-V")["film-a"]
    want = harness.window_cache_frames("block-V", r, n, t, x)
    np.testing.assert_array_equal(got.x, want.x)
    assert got.bands == {"block-V": slice(0, 3)}
    with pytest.raises(RuntimeError, match="no projection rows for film film-a"):
        harness.film_block_frames(base.assign(stimulus_id="film-b"), rows, {"film-a": n}, "block-V")


def test_film_block_features_read_the_projection_and_name_the_verb_when_missing(harness, tmp_path):
    paths = type("P", (), {"out": tmp_path})()
    with pytest.raises(SystemExit, match="run rescue.py project"):
        harness.film_block_features(paths, "L", _film_row(), {"film-a": 40}, None)


def test_film_word_chunks_give_every_timed_token_its_chunk(harness, tmp_path):
    movies = tmp_path / harness.FILM_TOKENS.parent
    (movies / "film-a").mkdir(parents=True)
    pd.DataFrame({"stimulus_id": "film-a", "word_idx": [10, 11, 12], "word": ["i", "'m", "ok"],
                  "chunk_idx": [0, 0, 3]}).to_csv(tmp_path / harness.FILM_TOKENS, index=False)
    pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1], "word_idx": [0, 1], "word": ["I'm", "OK."],
                  "onset": [1.0, 5.0], "offset": [1.3, 5.2]}).to_csv(movies / "film-a" / harness.FILM_ASR_WORDS,
                                                                     index=False)
    got = harness.film_word_chunks(tmp_path)
    assert got[["word_idx", "onset", "chunk_idx"]].values.tolist() == [[10, 1.0, 0], [11, 1.0, 0], [12, 5.0, 3]]


def test_film_block_words_drop_only_chunks_word2psy_declares_wordless(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    t = harness.fs_enc.FRAME_S
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0], "onset": [idx[0] * t], "chunk_idx": [0]})
    base = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 7], "c0": [1.0, 2.0]})
    grid = {"film-a": n}
    wordless = pd.DataFrame({"stimulus_id": ["film-a"], "chunk_idx": [7]})
    got = harness.film_block_words(base, tokens, rows, grid, "block-L", wordless)["film-a"]
    want = harness.film_block_words(base.iloc[:1], tokens, rows, grid, "block-L")["film-a"]
    np.testing.assert_array_equal(got.x, want.x)
    with pytest.raises(RuntimeError, match="hold no word"):  # undeclared: still an error
        harness.film_block_words(base, tokens, rows, grid, "block-L", wordless.assign(chunk_idx=[8]))
    with pytest.raises(RuntimeError, match="declared wordless but hold words"):
        harness.film_block_words(base, tokens, rows, grid, "block-L", wordless.assign(chunk_idx=[0]))
    # a silent film whose only chunks are declared wordless is off, not an error
    silent = harness.film_block_words(base.iloc[1:], tokens.iloc[:0], rows, grid, "block-L", wordless)
    assert not silent["film-a"].x.any()


def test_film_wordless_chunks_read_n_words_zero(harness, tmp_path):
    dest = tmp_path / harness.FILM_CHUNKS
    dest.parent.mkdir(parents=True)
    pd.DataFrame({"chunk_idx": [3, 4, 5], "n_words": [2, 0, 1], "stimulus_id": "film-a",
                  "minilm_000": [0.1, 0.2, 0.3]}).to_csv(dest, index=False)
    assert harness.film_wordless_chunks(tmp_path).values.tolist() == [["film-a", 4]]


# --- direction spaces (settle 3): one block component at a time, primal route ---------------

def test_parse_direction_names_a_block_and_a_component(harness):
    assert harness.parse_direction("dir-L.c007") == ("L", 7)
    assert harness.parse_direction("dir-V.dev010.c335") == ("V.dev010", 335)
    assert harness.direction_space("A.x", 3) == "dir-A.x.c003"
    for bad in ("dir-L", "dir-L.7", "dir-L.c7", "dir-X.c001", "dir-L.Bad.c001", "dir-.c001", "model-x"):
        with pytest.raises(ValueError):
            harness.parse_direction(bad)


def test_direction_spec_is_read_b_ridge_by_the_primal_route_without_group_sums(harness):
    spec = harness.direction_spec()
    read_b = harness.model_spec().ridge
    assert spec.ridge.primal and not read_b.primal
    assert {**spec.ridge.to_dict(), "primal": None} == {**read_b.to_dict(), "primal": None}
    assert not spec.group_sums and spec.outer_folds == harness.OUTER_FOLDS


def test_direction_columns_slice_the_block_design_to_the_one_column_design(harness):
    from braintwill.encoding import FrameFeatures, fir_design

    rng = np.random.default_rng(3)
    n, k, tr = 60, 4, 1.5
    f = FrameFeatures("film-a", np.arange(n) * 0.5, rng.standard_normal((n, 2 + k)), 0.5,
                      {"other": slice(0, 2), "block-L": slice(2, 2 + k)})
    starts = np.arange(10, 18) * tr
    x, bands = fir_design(f, starts, tr, harness.fs_enc.DELAYS_TR)
    nd = len(harness.fs_enc.DELAYS_TR)
    for c in range(k):
        one = harness.direction_features({"film-a": f}, "block-L", c, f"dir-L.c{c:03d}")["film-a"]
        x1, _ = fir_design(one, starts, tr, harness.fs_enc.DELAYS_TR)
        np.testing.assert_array_equal(x[:, harness.direction_columns(bands["block-L"], k, c, nd)], x1)
        assert one.bands == {f"dir-L.c{c:03d}": slice(0, 1)}
    with pytest.raises(ValueError, match="not 3 x 5 delays"):
        harness.direction_columns(bands["block-L"], 3, 0, nd)
    with pytest.raises(ValueError, match="component 4 outside"):
        harness.direction_features({"film-a": f}, "block-L", 4, "dir-L.c004")


def test_component_range_defaults_to_every_component_and_refuses_past_k(harness):
    assert harness.component_range(None, 5) == range(5)
    assert harness.component_range("2:5", 5) == range(2, 5)
    for bad in ("3:3", "0:6", "a:2", "2"):
        with pytest.raises(ValueError):
            harness.component_range(bad, 5)


# --- the settle-3 reader (universality.py; the statistics are braintwill's) -----------------

@pytest.fixture(scope="module")
def uv():
    return _load("braintwill_encoding_universality", "universality.py")


def test_load_table_checks_the_direction_table_contract(uv, tmp_path):
    good = pd.DataFrame({"component": [2, 0, 1], "eigenvalue": [1.0, 3.0, 2.0], "u": [0.2, 0.5, 0.9]})
    path = tmp_path / "t.csv"
    good.to_csv(path, index=False)
    t = uv.load_table(path, "L")
    assert t["component"].tolist() == [0, 1, 2] and "rho" not in t.columns
    for bad, msg in [(good.drop(columns="u"), "missing columns"),
                     (pd.concat([good, good.iloc[:1]]), "appears twice"),
                     (good.assign(u=[0.1, np.nan, 0.3]), "u is not finite"),
                     (good.assign(rho=[0.1, np.nan, 0.3]), "rho is given but not finite"),
                     (good.assign(component=[-1, 0, 1]), "negative component")]:
        bad.to_csv(path, index=False)
        with pytest.raises(SystemExit, match=msg):
            uv.load_table(path, "L")
    with pytest.raises(SystemExit, match="is missing"):
        uv.load_table(tmp_path / "none.csv", "L")


def test_parse_blocks_takes_projectable_blocks_once_each(uv):
    assert uv.parse_blocks("V=a.csv,L.dev=b.parquet") == {"V": Path("a.csv"), "L.dev": Path("b.parquet")}
    for bad in ("V", "V=", "X=a.csv", "V=a.csv,V=b.csv"):
        with pytest.raises(SystemExit):
            uv.parse_blocks(bad)


def test_roi_means_and_holm_over_blocks(uv):
    r2 = np.arange(12.0).reshape(2, 6)
    rois = {"a": np.array([0, 1]), "b": np.array([3, 4, 5])}
    np.testing.assert_allclose(uv.roi_means(r2, rois), [[0.5, 4.0], [6.5, 10.0]])
    adj = uv.holm_over_blocks({"V": np.array([0.01, 0.2]), "A": np.array([0.04, 0.03]), "L": np.array([0.5, 0.01])})
    np.testing.assert_allclose([adj["V"][0], adj["A"][0], adj["L"][0]], [0.03, 0.08, 0.5])
    np.testing.assert_allclose([adj["L"][1], adj["A"][1], adj["V"][1]], [0.03, 0.06, 0.2])


# --- subspace spaces (settle 3): one psytwill subspace object at a time, primal route -------

def test_subspace_space_names_round_trip_and_refuse_bad_names(harness):
    for block, obj in (("L", "S"), ("L.v010", "U:minilm"), ("A.x", "S@d003"), ("V", "S@faces_extent.d019"),
                       ("L", "ref@d000"), ("L", "U@d012")):
        space = harness.subspace_space(block, obj)
        assert space == f"sub-{block}/{obj}" and harness.parse_subspace(space) == (block, obj)
    for bad in ("sub-L", "sub-X/S", "sub-L/", "sub-L/S@d3", "sub-L/S@x.d03", "sub-L/9S", "dir-L.c001"):
        with pytest.raises(ValueError):
            harness.parse_subspace(bad)


def test_subspace_spec_is_the_direction_spec_with_group_sums(harness):
    spec, d = harness.subspace_spec(), harness.direction_spec()
    assert spec.group_sums and spec.ridge == d.ridge and spec.outer_folds == d.outer_folds


def test_subspace_objects_default_to_every_object_with_a_dimension(harness):
    meta = {"subspaces": {"objects": {"S": {"kind": "shared", "dim": 2}, "U:b": {"kind": "unique", "dim": 0},
                                      "U": {"kind": "unique-union", "dim": 1}}}}
    assert list(harness.subspace_objects(meta, None)) == ["S", "U"]
    assert list(harness.subspace_objects(meta, ["U"])) == ["U"]
    with pytest.raises(SystemExit, match="not in the projection"):
        harness.subspace_objects(meta, ["U:z"])
    with pytest.raises(SystemExit, match="no dimensions"):
        harness.subspace_objects(meta, ["U:b"])


def test_subspace_features_place_one_object_as_its_block_source_would(harness):
    n = 40
    rows, win, idx = _l_window(harness, n)
    t = harness.fs_enc.FRAME_S
    # frame-keyed (V/A): the object's columns alone, placed and centred as film_block_frames does
    rng = np.random.default_rng(4)
    times = (np.arange(n) + 0.5) * t
    frames = pd.DataFrame({"stimulus_id": "film-a", "time": times, "S__000": rng.standard_normal(n),
                           "S__001": rng.standard_normal(n), "U__000": rng.standard_normal(n)})
    got = harness.subspace_features(frames, "A.x", "S", 2, rows, {"film-a": n}, None, None)["film-a"]
    ref = harness.film_block_frames(frames[["stimulus_id", "time", "S__000", "S__001"]], rows, {"film-a": n},
                                    "sub-A.x/S")["film-a"]
    np.testing.assert_array_equal(got.x, ref.x)
    assert got.bands == {"sub-A.x/S": slice(0, 2)}
    # chunk-keyed (L): placed on the word grid
    tokens = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1], "onset": [idx[0] * t, idx[2] * t],
                           "chunk_idx": [0, 1]})
    chunks = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 1], "U__000": [1.0, 3.0],
                           "S__000": [5.0, 5.0]})
    f = harness.subspace_features(chunks, "L.x", "U", 1, rows, {"film-a": n}, tokens, None)["film-a"]
    assert f.bands == {"sub-L.x/U": slice(0, 1)} and f.x[idx[0], 0] == -1.0 and f.x[idx[2], 0] == 1.0
    with pytest.raises(RuntimeError, match="lacks 1 of its 2 columns"):
        harness.subspace_features(chunks, "L.x", "U", 2, rows, {"film-a": n}, tokens, None)


def test_read_subspace_projection_needs_both_sidecars_and_a_subspace_meta(harness, tmp_path):
    path = tmp_path / "movies_L.x.parquet"
    pd.DataFrame({"stimulus_id": ["film-a"], "chunk_idx": ["0"], "S__000": [0.1]}).to_parquet(path)
    with pytest.raises(SystemExit, match="sidecar"):
        harness.read_subspace_projection(path)
    path.with_suffix(".json").write_text("{}")
    with pytest.raises(SystemExit, match="meta.json is missing"):
        harness.read_subspace_projection(path)
    meta = tmp_path / "movies_L.x.meta.json"
    meta.write_text('{"block": "L"}')
    with pytest.raises(SystemExit, match="not a subspace projection"):
        harness.read_subspace_projection(path)
    meta.write_text('{"subspaces": {"objects": {"S": {"kind": "shared", "dim": 1}}}}')
    w, m = harness.read_subspace_projection(path)
    assert w["chunk_idx"].tolist() == [0] and m["subspaces"]["objects"]["S"]["dim"] == 1


def test_film_design_is_film_fir_plus_film_responses(harness, monkeypatch):
    rows = _film_row(start=7, n=6, tr=1.5).assign(play_s=18.0)
    n = 40
    f = harness.FrameFeatures("film-a", np.arange(n) * 0.5, np.random.default_rng(5).standard_normal((n, 2)), 0.5,
                              {"b": slice(0, 2)})
    series = np.random.default_rng(6).standard_normal((6, 3))
    monkeypatch.setattr(harness.fm, "film_series", lambda r, cleaned, runs: series)
    x, y, groups, bands = harness.film_design(rows, {"film-a": f}, Path("unused"))
    x2, bands2 = harness.film_fir(rows, {"film-a": f})
    y2, g2 = harness.film_responses(rows, Path("unused"))
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    assert bands == bands2 and (groups == g2).all()


def test_pspace_floor_arm_pairs_blocks_against_the_ebind_pair(harness):
    """The brain floor's two arms are subsets of one arm: psytwill V + A vs ebind + ebind_audio,
    one kernel band per group, so both are scored on one spec and paired in one bootstrap."""
    assert list(harness.check_arm("pspace-floor")) == ["v", "a", "ebind", "ebind_audio"]
    p, e = "common-pspace-floor.v+a", "common-pspace-floor.ebind+ebind_audio"
    assert {p, e} <= set(harness.common_spaces("pspace-floor"))
    assert harness.common_merge(*harness.parse_common(p)) == {"v": ("block-V.f021",), "a": ("block-A.f021",)}
    assert harness.common_merge(*harness.parse_common(e)) == {"ebind": ("ebind",), "ebind_audio": ("ebind_audio",)}


def test_pspace_frontier_arms_declare_their_sources_and_draw_their_one_set(harness):
    for arm in ("pspace-frontier", "pspace-fr-nameable", "pspace-fr-noprobe", "pspace-fr-strict",
                "pspace-banding"):
        harness.check_arm(arm)
    assert harness.check_arm("pspace-fr-strict@d007")["n"] == ("ctrl:r021.fr-strict.d007",)
    assert harness.common_source("block:A.f021-centred") == ("block", "block-A.f021-centred", None)
    assert len(harness.check_arm("pspace-banding")["members"]) == 26
    with pytest.raises(ValueError, match="exactly one"):  # two control sets: no draw arm
        harness.check_arm("pspace-banding@d000")


def test_pspace030_arms_read_the_released_blocks_and_the_r030_pool(harness):
    arms = [a for a in harness.COMMON_ARMS if a.startswith("pspace030-")]
    assert len(arms) == 7
    for arm in arms:
        for srcs in harness.check_arm(arm).values():
            assert not any("021" in s for s in srcs), arm
    assert harness.check_arm("pspace030-fr-nameable-d@d007")["n"] == ("ctrl:r030.fr-nameable-d.d007",)
    # the P blocks are one source list everywhere, so the arms share P's fits
    assert (harness.check_arm("pspace030-frontier")["p"] == harness.check_arm("pspace030-banding")["blocks"]
            == harness.check_arm("pspace030-pd")["p"])
    with pytest.raises(ValueError, match="exactly one"):  # no control set: no draw arm
        harness.check_arm("pspace030-pd@d000")


def test_pspace030_sources_are_sets_the_pool_declares(harness):
    spec = importlib.util.spec_from_file_location("control_draws", HERE / "control_draws.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    sets = cd.POOLS["r030"]["sets"]
    named = {s[len("ctrl:r030."):] for a in harness.COMMON_ARMS if a.startswith("pspace030-")
             for srcs in harness.check_arm(a).values() for s in srcs if s.startswith("ctrl:")}
    assert named == set(sets)


@pytest.mark.parametrize("pool, n_members", [("r021", 14), ("r030mr", 12)])
def test_readout_arms_declare_four_blocks_by_three_sets_plus_attribution(harness, pool, n_members):
    arms = harness.readout_arms(pool)
    assert len(arms) == 16 and set(arms) <= set(harness.COMMON_ARMS)
    for arm in arms:
        decl = harness.check_arm(arm)
        assert len(decl.get("members", ())) == (n_members if arm.endswith("-members") else 0)


def test_readout_arms_name_their_pools_sets(harness):
    assert harness.check_arm("mr-r021-vgg19-conv1_2-no-e") == {
        "opaque": ("cache:vgg19.conv1_2",), "nameable": ("ctrl:r021.mr-no-e",)}
    assert harness.check_arm("mr-r021-vgg19-conv4_3-full@d042")["nameable"] == ("ctrl:r021.mr-full.d042",)
    assert harness.check_arm("mr-r030mr-vgg19-conv4_3-strict@d007")["nameable"] == ("ctrl:r030mr.mr-strict.d007",)
    new = harness.check_arm("mr-r030mr-vgg19-conv2_2-members")["members"]
    assert "model:moten" in new and not any(m.endswith(("faces_extent", "faces_layout", "resmem")) for m in new)
    with pytest.raises(ValueError, match="exactly one"):  # eight one-member sets: no draw arm
        harness.check_arm("mr-r021-vgg19-conv2_2-members@d000")


def test_readout_member_lists_match_the_pool_declaration(harness):
    spec = importlib.util.spec_from_file_location("control_draws", HERE / "control_draws.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    store = {"word-on": "word-on", harness.CUT_SPACE: "cuts",
             "model:speech_rate.speech_rate_words": "store:movies_audio_frames:speech_rate.speech_rate_words",
             "model:onsets": "store:movies_audio_frames:onsets",
             "model:loudness": "store:movies_audio_frames:loudness", "model:motion": "store:movies_frames:motion",
             "model:moten": "store:movies_frames:moten"}
    for pool, named in harness.READOUT_POOLS.items():
        sets = cd.POOLS[pool]["sets"]
        for name in harness.READOUT_SETS.values():
            assert name in sets
        full = cd.set_spec(sets["mr-full"])["members"]
        assert set(full) == set(named["v"]) | {store[e] for e in named["e"]}
        for m in named["v"]:
            assert cd.set_spec(sets[f"m-{m}"])["members"] == (m,)


def test_a_multi_arm_job_lists_each_arm_and_shares_units_with_the_same_members(harness, monkeypatch):
    for b in ("conv3_3", "conv4_3"):
        monkeypatch.setitem(harness.COMMON_ARMS, f"t-{b}", {"opaque": (f"cache:vgg19.{b}",),
                                                           "named": ("ctrl:p.s",)})
    one = harness.stack_job_spaces("t-conv3_3", "0:2")
    both = harness.stack_job_spaces(["t-conv3_3", "t-conv4_3"], "0:2")
    assert one == harness.stack_job_spaces(["t-conv3_3"], "0:2")
    assert set(both) == set(one) | set(harness.stack_job_spaces("t-conv4_3", "0:2"))
    members = {tuple(harness.stack_sources(*harness.parse_stack(s))) for s in both}
    # per draw: one solo draw union shared by both arms, plus one opaque+draw union per arm
    assert len({m for m in members if any(".d" in x for x in m)}) == 2 * (1 + 2)
    assert {x for m in members for x in m} == {"cache:vgg19.conv3_3", "cache:vgg19.conv4_3", "ctrl:p.s",
                                               "ctrl:p.s.d000", "ctrl:p.s.d001"}
    with pytest.raises(ValueError, match="at least one arm"):
        harness.stack_job_spaces([])
    with pytest.raises(ValueError, match="base arm"):
        harness.stack_job_spaces(["t-conv3_3", "t-conv4_3@d000"], "0:2")


def test_stack_takes_several_arms(harness, monkeypatch):
    import sys

    seen = {}
    monkeypatch.setattr(harness, "cmd_stack", lambda a: seen.update(vars(a)))
    monkeypatch.setattr(sys, "argv", ["harness.py", "stack", "--arm", "a", "b", "--sub", "##", "--oof", "reuse"])
    harness.main()
    assert seen["arm"] == ["a", "b"]
