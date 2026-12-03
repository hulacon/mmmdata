"""mmmget.features(): item and trial grains over a synthetic feature store.

Everything is made up: images ``img01``/``img02``, words ``apple``/``river``,
films ``film-a``/``film-b``. The store mirrors the real one's shape: one
long-format parquet per group plus a ``.meta.json`` sidecar naming models,
inputs (with checkpoints) and per-model null semantics.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import mmmget
from mmmget import stimulus_features as F


def _rows(sid, model, feats, version="1.0.0", extractor="viz2psy", **coords):
    """Long rows for one stimulus: feats is {feature: value or str}."""
    out = []
    for f, v in feats.items():
        txt = isinstance(v, str)
        row = dict(stimulus_id=sid, voice=None, time=None, onset=None, offset=None,
                   chunk_idx=None, word_idx=None, modality="visual",
                   extractor=extractor, extractor_version=version, model=model,
                   feature=f, value=np.nan if txt else v, value_str=v if txt else None)
        row.update(coords)
        out.append(row)
    return out


def _group(store, name, rows, nulls=None, checkpoint="ckpt-1", extra_inputs=()):
    df = pd.DataFrame(rows)
    df["time"] = df["time"].astype(float)
    df["chunk_idx"] = df["chunk_idx"].astype("Int64")
    df.to_parquet(store / f"{name}_features.parquet")
    models = sorted(df["model"].unique())
    meta = {"schema_version": "1.3", "models": models,
            "inputs": [{"models": {m: {"checkpoint": f"{checkpoint}:{m}"} for m in models}},
                       *extra_inputs],
            "model_nulls": nulls or {}}
    (store / f"{name}_features.meta.json").write_text(json.dumps(meta))


def _tsv(path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, na_rep="n/a")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    bids = tmp_path / "bids"
    store = bids / "derivatives" / "stimuli_features" / "psytwill"
    store.mkdir(parents=True)
    reg = bids / "stimuli" / "stimulus_registry"
    reg.mkdir(parents=True)
    _tsv(reg / "shared1000.tsv", [dict(stimulus_id="img01", mmmId=1),
                                  dict(stimulus_id="img02", mmmId=2)])
    _tsv(reg / "twp1000.tsv", [dict(stimulus_id="apple", itmno=1, presented_voice="nova"),
                               dict(stimulus_id="river", itmno=2, presented_voice="onyx")])
    _tsv(reg / "movies.tsv", [
        dict(stimulus_id="film-a", movie_name="Film A", cue_file="movie_cues/Film-A_cue.jpg"),
        dict(stimulus_id="film-b", movie_name="Film B", cue_file="movie_cues/Film-B_cue.jpg")])

    _group(store, "shared1000_image",
           _rows("img01", "gist", {"gist_0": 0.1, "gist_1": 0.2})
           + _rows("img02", "gist", {"gist_0": 0.3, "gist_1": np.nan})
           + _rows("img01", "caption", {"caption_text": "a dog"})
           + _rows("img02", "caption", {"caption_text": "a boat"})
           + _rows("img01", "llstat", {"lum": 1.0}, version="1.0.0")
           + _rows("img02", "llstat", {"lum": 2.0}, version="2.0.0"),
           nulls={"gist": {"gist_1": {"means": "undefined", "when": "no edges"}}})
    for name in ("shared1000_caption_chunks", "shared1000_humancap_chunks"):
        _group(store, name, _rows("img01", "fasttext", {"ft_0": 0.5}, chunk_idx=0)
               + _rows("img02", "fasttext", {"ft_0": 0.6}, chunk_idx=0))
    _group(store, "twp1000_word_chunks",
           _rows("apple", "wordform", {"n_letters": 5.0}, chunk_idx=0)
           + _rows("river", "wordform", {"n_letters": 5.0}, chunk_idx=0))
    _group(store, "twp1000_word_words",
           _rows("apple", "lexnorm", {"aoa": 4.0}, chunk_idx=0, word_idx=0)
           + _rows("river", "lexnorm", {"aoa": 5.0}, chunk_idx=0, word_idx=0))
    _group(store, "twp1000_word_chunks2",
           _rows("apple", "lexnorm", {"aoa": 4.0}, chunk_idx=0)
           + _rows("river", "lexnorm", {"aoa": 5.0}, chunk_idx=0))
    # two extractions of one model under different checkpoints
    _group(store, "twp1000_word_audio_beats",
           _rows("apple", "beats", {"bpm": 90.0}) + _rows("river", "beats", {"bpm": 95.0}),
           extra_inputs=[{"models": {"beats": {"checkpoint": "other-ckpt"}}}])
    _group(store, "twp1000_word_audio_frames",
           _rows("apple", "loudness", {"rms": 0.1}, time=0.0)
           + _rows("apple", "loudness", {"rms": 0.2}, time=0.5))
    _group(store, "movies_frames",
           _rows("film-a", "gist", {"gist_0": 0.7}, time=0.0)
           + _rows("film-a", "gist", {"gist_0": 0.8}, time=0.5))
    # the cue store is keyed by the cue file's stem, not the film's id
    _group(store, "movies_cue", _rows("Film-A_cue", "gist", {"gist_0": 0.9})
           + _rows("Film-B_cue", "gist", {"gist_0": 1.1}))
    _group(store, "shared1000_psytwill_space", _rows("img01", "v", {"v_0": 0.0}))

    func = bids / "sub-01" / "ses-01" / "func"
    func.mkdir(parents=True)
    tb = _tsv(func / "sub-01_ses-01_task-enc_run-01_events.tsv", [
        dict(onset=9.0, duration=3.0, trial_type="image", mmmId=1, word="apple", voice="nova", itmno=1),
        dict(onset=9.0, duration=0.5, trial_type="word", mmmId=1, word="apple", voice="nova", itmno=1),
        dict(onset=13.5, duration=3.0, trial_type="rest", mmmId=None, word=None, voice=None, itmno=None),
        dict(onset=18.0, duration=3.0, trial_type="image", mmmId=2, word="river", voice="onyx", itmno=2),
        dict(onset=18.0, duration=0.5, trial_type="word", mmmId=2, word="river", voice="onyx", itmno=2),
    ])
    # word-cued retrieval: the row also carries the paired image's mmmId
    ret = _tsv(func / "sub-01_ses-01_task-ret_run-01_events.tsv", [
        dict(onset=9.0, duration=0.5, trial_type="word", mmmId=2, word="river", voice="onyx", itmno=2),
    ])
    nat_enc = _tsv(func / "sub-01_ses-02_task-natenc_run-01_events.tsv", [
        dict(onset=10.0, duration=2.0, trial_type="title", stimulus_id=None),
        dict(onset=12.0, duration=200.0, trial_type="movie", stimulus_id="film-a"),
    ])
    nat_ret = _tsv(func / "sub-01_ses-02_task-natret_events.tsv", [
        dict(onset=5.0, duration=0.0, trial_type="cue", stimulus_id="film-b"),
        dict(onset=6.0, duration=120.0, trial_type="recall", stimulus_id="film-b"),
    ])
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "base.toml").write_text(
        f'[paths]\nbids_project_dir = "{bids}"\noutput_dir = "{bids / "derivatives"}"\n')
    monkeypatch.setenv("MMMDATA_CONFIG_DIR", str(cfg))
    mmmget.reset_provenance()
    run = lambda p: SimpleNamespace(events=p)  # noqa: E731
    return SimpleNamespace(bids=bids, store=store, tb=run(tb), ret=run(ret),
                           nat_enc=run(nat_enc), nat_ret=run(nat_ret))


# --- item grain -----------------------------------------------------------

def test_item_rows_and_provenance(env):
    df = mmmget.features(["img01", "img02"], model="gist", stimulus_set="shared1000")
    assert list(df.index) == ["img01", "img02"] and list(df.columns) == ["gist_0", "gist_1"]
    assert df.loc["img01", "gist_1"] == 0.2
    assert np.isnan(df.loc["img02", "gist_1"])  # undefined stays NaN, never filled
    meta = df.attrs["mmmget"]
    assert meta["nulls"]["gist_1"]["means"] == "undefined"
    (rec,) = mmmget.provenance_records()
    assert rec["getter"] == "features" and rec["standard"] is True and rec["grain"] == "item"
    assert rec["extractor_version"] == ["1.0.0"] and rec["checkpoint"] == ["ckpt-1:gist"]
    assert len(rec["sidecar_sha256"]["shared1000_image"]) == 64


def test_item_text_feature_comes_from_value_str(env):
    df = mmmget.features("img02", model="caption", stimulus_set="shared1000")
    assert df.loc["img02", "caption_text"] == "a boat"


def test_item_time_resolved_keeps_its_coordinate(env):
    df = mmmget.features("apple", model="loudness", stimulus_set="twp1000")
    assert list(df.index.names) == ["stimulus_id", "time"] and len(df) == 2
    assert df.attrs["mmmget"]["coordinates"] == ["time"]


def test_item_unknown_id_is_loud(env):
    with pytest.raises(LookupError, match="no 'gist' rows"):
        mmmget.features(["img01", "img99"], model="gist", stimulus_set="shared1000")


def test_derived_space_is_refused(env):
    with pytest.raises(ValueError, match="derived psytwill space"):
        mmmget.features(model="v", stimulus_set="shared1000", group="shared1000_psytwill_space")
    with pytest.raises(LookupError, match="no shared1000 feature group carries model 'v'"):
        mmmget.features(model="v", stimulus_set="shared1000")


def test_model_in_two_groups_needs_group(env):
    with pytest.raises(LookupError, match="several shared1000 groups"):
        mmmget.features(model="fasttext", stimulus_set="shared1000")
    df = mmmget.features(model="fasttext", stimulus_set="shared1000",
                         group="shared1000_humancap_chunks")
    assert len(df) == 2


def test_versions_are_recorded_not_compared(env):
    # one checkpoint, two package versions: one model's output (Contract B)
    df = mmmget.features(model="llstat", stimulus_set="shared1000")
    assert len(df) == 2
    (rec,) = mmmget.provenance_records()
    assert rec["standard"] is True and rec["extractor_version"] == ["1.0.0", "2.0.0"]


def test_mixed_checkpoints_warn_and_are_non_standard(env):
    with pytest.warns(UserWarning, match="mixes 2 checkpoints"):
        df = mmmget.features(env.tb, model="beats")
    assert df.attrs["mmmget"]["non_standard"].startswith("model 'beats' mixes")
    (rec,) = mmmget.provenance_records()
    assert rec["standard"] is False and "mixes 2 checkpoints" in rec["reason"]


def test_tr_grain_is_not_available(env):
    with pytest.raises(NotImplementedError, match="grain='TR'"):
        mmmget.features(env.tb, model="gist", grain="TR")


def test_missing_store_names_the_key(env, tmp_path, monkeypatch):
    cfg = tmp_path / "cfg2"
    cfg.mkdir()
    (cfg / "base.toml").write_text(
        f'[paths]\nbids_project_dir = "{env.bids}"\noutput_dir = "{tmp_path / "nowhere"}"\n')
    monkeypatch.setenv("MMMDATA_CONFIG_DIR", str(cfg))
    with pytest.raises(mmmget.SourceNotConfigured, match="stimulus_features_dir"):
        mmmget.features(model="gist", stimulus_set="shared1000")


# --- trial grain ----------------------------------------------------------

def test_trial_rows_follow_trial_type(env):
    df = mmmget.features(env.tb, model="gist")
    assert list(df["event_row"]) == [0, 3] and list(df["stimulus_id"]) == ["img01", "img02"]
    assert list(df["onset"]) == [9.0, 18.0] and set(df["trial_type"]) == {"image"}
    (rec,) = mmmget.provenance_records()
    assert rec["grain"] == "trial" and rec["skipped_trial_types"] == ["word"]


def test_trial_words_join_on_the_word(env):
    df = mmmget.features(env.tb, model="wordform")
    assert list(df["stimulus_id"]) == ["apple", "river"] and list(df["event_row"]) == [1, 4]


def test_associate_id_on_a_retrieval_row_is_not_the_stimulus(env):
    # the word-cued row carries mmmId 2, but the image was not shown
    with pytest.raises(LookupError, match="no stimulus event type"):
        mmmget.features(env.ret, model="gist")
    df = mmmget.features(env.ret, model="wordform")
    assert list(df["stimulus_id"]) == ["river"]


def test_explicit_trial_type_without_the_model_is_loud(env):
    with pytest.raises(LookupError, match="no twp1000 feature group carries model 'gist'"):
        mmmget.features(env.tb, model="gist", trial_type=["image", "word"])
    with pytest.raises(ValueError, match="presents no registered stimulus"):
        mmmget.features(env.tb, model="gist", trial_type="rest")


def test_voice_other_than_presented_is_an_error(env, tmp_path):
    bad = _tsv(tmp_path / "bad_events.tsv", [
        dict(onset=1.0, duration=0.5, trial_type="word", word="apple", voice="echo", itmno=1)])
    with pytest.raises(ValueError, match="presented_voice is 'nova'"):
        mmmget.features(SimpleNamespace(events=bad), model="wordform")


def test_unresolvable_image_is_an_error(env, tmp_path):
    bad = _tsv(tmp_path / "bad_events.tsv", [
        dict(onset=1.0, duration=3.0, trial_type="image", mmmId=99)])
    with pytest.raises(ValueError, match="matches 0 shared1000 rows"):
        mmmget.features(SimpleNamespace(events=bad), model="gist")


def test_time_resolved_model_refuses_the_trial_grain(env):
    with pytest.raises(ValueError, match="several rows per stimulus"):
        mmmget.features(env.nat_enc, model="gist")


def test_cue_reads_the_cue_group_and_recall_is_not_a_stimulus(env):
    df = mmmget.features(env.nat_ret, model="gist")
    assert list(df["trial_type"]) == ["cue"] and df["gist_0"].tolist() == [1.1]
    assert list(df["stimulus_id"]) == ["film-b"] and "store_id" not in df
    assert mmmget.provenance_records()[-1]["groups"] == ["movies_cue"]


def test_presented_table_is_exhaustive_for_stimulus_sets():
    assert {p.stimulus_set for p in F.PRESENTED.values()} == {"shared1000", "twp1000", "movies"}


def test_ambiguous_group_on_a_trial_is_never_skipped(env):
    with pytest.raises(LookupError, match="several twp1000 groups"):
        mmmget.features(env.tb, model="lexnorm")
    df = mmmget.features(env.tb, model="lexnorm", group="twp1000_word_words")
    assert list(df["stimulus_id"]) == ["apple", "river"]
    df = mmmget.features(env.tb, model="lexnorm", group={"twp1000": "twp1000_word_chunks2"})
    assert mmmget.provenance_records()[-1]["groups"] == ["twp1000_word_chunks2"]
