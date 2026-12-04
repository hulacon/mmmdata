"""The encoding harness reads the *2psy stores through mmmget (mmmget-features settle 9A).

Each test builds a small store, points mmmget at it, and checks that the harness's readers
return what the old direct parquet reads returned, and refuse what they refused.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_harness_store", HERE / "harness.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


def _group(store: Path, name: str, df: pd.DataFrame, nulls: dict | None = None) -> None:
    df = df.assign(extractor_version="1.0.0")
    for c in ("time", "chunk_idx", "word_idx"):
        if c not in df.columns:
            df[c] = pd.Series([pd.NA] * len(df), dtype="Float64" if c == "time" else "Int64")
    df.to_parquet(store / f"{name}_features.parquet")
    meta = {"schema_version": "1.3", "models": sorted(df["model"].unique()),
            "inputs": [{"models": {m: {"checkpoint": f"ck:{m}"} for m in df["model"].unique()}}],
            "model_nulls": nulls or {}}
    (store / f"{name}_features.meta.json").write_text(json.dumps(meta))


def _frames(sid: str, model: str, values: dict[str, list[float]]) -> pd.DataFrame:
    n = len(next(iter(values.values())))
    return pd.concat([pd.DataFrame({"stimulus_id": sid, "time": np.arange(n) * 0.5, "model": model,
                                    "feature": f, "value": np.asarray(v, float)})
                      for f, v in values.items()], ignore_index=True)


@pytest.fixture
def stimfeat(tmp_path, monkeypatch):
    from mmmget import stimulus_features as mf

    store = tmp_path / "psytwill"
    store.mkdir()
    monkeypatch.setattr(mf, "store_dir", lambda: store)
    frames = pd.concat([_frames("film-a", "gist", {"g1": [1.0, np.nan, 3.0], "g0": [4.0, 5.0, 6.0]}),
                        _frames("film-b", "gist", {"g1": [7.0, 8.0], "g0": [9.0, 10.0]}),
                        _frames("film-a", "faces", {"n_faces": [0.0, 1.0, 2.0]})], ignore_index=True)
    _group(store, "movies_frames", frames,
           nulls={"faces": {"n_faces": {"means": "undefined"}}, "gist": {"g1": {"means": "missing"}}})
    _group(store, "movies_audio_frames", _frames("film-a", "pitch", {"f0": [np.nan, 100.0, 110.0]}),
           nulls={"pitch": {"f0": {"means": "undefined"}}})
    return tmp_path


def test_store_long_returns_the_direct_reads_rows(harness, stimfeat):
    got = harness.store_long(stimfeat, "movies_frames", "gist", ["film-a"])
    assert list(got.columns) == ["stimulus_id", "time", "model", "feature", "value"]
    direct = pd.read_parquet(stimfeat / "psytwill" / "movies_frames_features.parquet",
                             columns=["stimulus_id", "time", "model", "feature", "value"],
                             filters=[("model", "==", "gist"), ("stimulus_id", "in", ["film-a"])])
    key = ["stimulus_id", "time", "feature"]
    pd.testing.assert_frame_equal(got.sort_values(key).reset_index(drop=True),
                                  direct.sort_values(key).reset_index(drop=True), check_dtype=False)
    assert got["time"].dtype == np.float64
    # the gridder gives one table from either
    np.testing.assert_array_equal(harness.grid_wide(got, "gist", "start", 3).to_numpy(),
                                  harness.grid_wide(direct, "gist", "start", 3).to_numpy())


def test_store_long_refuses_another_store_a_missing_model_and_repeated_rows(harness, stimfeat, tmp_path):
    with pytest.raises(RuntimeError, match="mmmget's feature store is .* but the harness reads"):
        harness.store_long(tmp_path / "elsewhere", "movies_frames", "gist", ["film-a"])
    with pytest.raises(RuntimeError, match="no rows for model 'clip'"):
        harness.store_long(stimfeat, "movies_frames", "clip", ["film-a"])
    rows = _frames("film-a", "gist", {"g0": [1.0, 2.0]})
    _group(stimfeat / "psytwill", "movies_frames", pd.concat([rows, rows.iloc[:1]], ignore_index=True))
    with pytest.raises(RuntimeError, match="repeats a feature"):
        harness.store_long(stimfeat, "movies_frames", "gist", ["film-a"])


def test_store_long_chunk_coordinates_come_back_as_int64(harness, stimfeat):
    chunks = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": pd.array([0, 0, 1, 1], dtype="Int64"),
                           "model": "fasttext", "feature": ["f0", "f1"] * 2, "value": [1.0, 2.0, 3.0, 4.0]})
    _group(stimfeat / "psytwill", "movies_transcript_chunks", chunks)
    got = harness.store_long(stimfeat, "movies_transcript_chunks", "fasttext", coords=("chunk_idx",))
    assert got["chunk_idx"].dtype == np.int64 and sorted(got["chunk_idx"].unique()) == [0, 1]


def test_load_film_text_keeps_the_window_films_and_drops_the_dropped_features(harness, stimfeat, monkeypatch):
    dropped = next(iter(harness.TEXT_DROPPED))
    words = pd.DataFrame({"stimulus_id": ["film-a"] * 3 + ["film-b"] * 2,
                          "chunk_idx": pd.array([0, 0, 1, 0, 1], dtype="Int64"),
                          "word_idx": pd.array([0, 1, 0, 0, 1], dtype="Int64"),
                          "model": "wordform", "feature": ["n_letters", "n_letters", dropped, "n_letters", "n_letters"],
                          "value": [3.0, 5.0, 2.0, 4.0, 6.0]})
    _group(stimfeat / "psytwill", harness.TEXT_TABLE, words)
    seen = {}
    monkeypatch.setattr(harness, "film_text_features",
                        lambda long, onsets, rows, model, grid: seen.setdefault("long", long))
    rows = pd.DataFrame({"stimulus_id": ["film-a", "film-c"]})  # film-c: in the window, no speech
    onsets = pd.DataFrame({"stimulus_id": ["film-a", "film-a"], "onset": [0.1, 0.6]})
    harness.load_film_text(stimfeat, rows, "wordform", onsets, {})
    long = seen["long"]
    assert set(long["stimulus_id"]) == {"film-a"} and set(long["feature"]) == {"n_letters"}
    assert sorted(long["word_idx"]) == [0, 1] and long["word_idx"].dtype == np.int64


def test_film_grid_reads_the_grid_model_through_mmmget(harness, stimfeat, monkeypatch):
    monkeypatch.setattr(harness, "FILM_GRID_MODEL", ("movies_frames", "gist"))
    rows = pd.DataFrame({"stimulus_id": ["film-a", "film-b"]})
    assert harness.film_grid(stimfeat, rows) == {"film-a": 3, "film-b": 2}


def test_declared_undefined_reads_mmmgets_sidecars(harness, stimfeat):
    assert harness.declared_undefined(stimfeat) == {"faces": {"n_faces"}, "gist": set(), "pitch": {"f0"}}


def test_image_features_reads_a_group_set_through_mmmget(harness, stimfeat):
    ebind = pd.DataFrame({"stimulus_id": ["img2", "img2", "img1", "img1", "img1"],
                          "model": "ebind", "feature": ["ebind_0001", "ebind_0000", "ebind_0000", "ebind_0001",
                                                        "ebind_n_pooled"],
                          "value": [4.0, 3.0, 1.0, 2.0, 9.0]})
    _group(stimfeat / "psytwill", "shared1000_ebind", ebind)
    feats = harness.image_features(stimfeat, "ebind")
    assert sorted(feats) == ["img1", "img2"]
    assert feats["img1"].bands == {"ebind": slice(0, 2)}  # the band pattern leaves out ebind_n_pooled
    np.testing.assert_array_equal(feats["img1"].x, [[1.0, 2.0]])
    np.testing.assert_array_equal(feats["img2"].x, [[3.0, 4.0]])


def _tb_tree(harness, root: Path, sub: str, mmm_ids: list[str]) -> tuple[Path, Path]:
    deriv, bids = root / "derivatives", root / "bids"
    enc = deriv / harness.TB_TREE / f"sub-{sub}" / "enc"
    enc.mkdir(parents=True)
    ses = next(s for s in harness.TB_SESSIONS if s not in harness.fm.HELDOUT_SESSIONS)
    pd.DataFrame({"session": f"ses-{ses}", "run": "run-01", "onset": np.arange(len(mmm_ids)) * 4.5,
                  "mmmId": mmm_ids}).to_csv(enc / "trial_info.csv", index=False)
    reg = bids / "stimuli" / "stimulus_registry"
    reg.mkdir(parents=True)
    pd.DataFrame({"stimulus_id": ["shared0001_nsd00010", "shared0002_nsd00020"], "mmmId": [1, 2]}).to_csv(
        reg / "shared1000.tsv", sep="\t", index=False)
    return deriv, bids


def test_tb_trials_join_images_by_mmmgets_registry_rule(harness, tmp_path):
    deriv, bids = _tb_tree(harness, tmp_path, "01", ["2", "1", "1"])
    t = harness.tb_trials(deriv, bids, "01")
    assert t["stimulus_id"].tolist() == ["shared0002_nsd00020", "shared0001_nsd00010", "shared0001_nsd00010"]
    assert list(t.columns)[-1] == "stimulus_id" and t["mmmId"].tolist() == ["2", "1", "1"]


def test_tb_trials_refuse_a_trial_with_no_image(harness, tmp_path):
    deriv, bids = _tb_tree(harness, tmp_path, "01", ["1", "7"])
    with pytest.raises(ValueError, match="mmmId '7' matches 0 shared1000 rows"):
        harness.tb_trials(deriv, bids, "01")
