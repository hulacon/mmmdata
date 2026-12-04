"""mmmget.features(): item and trial grains over a synthetic feature store.

Everything is made up: images ``img01``/``img02``, words ``apple``/``river``,
films ``film-a``/``film-b``. The store mirrors the real one's shape: one
long-format parquet per group plus a ``.meta.json`` sidecar naming models,
inputs (with checkpoints) and per-model null semantics.
"""

import json
import warnings
from pathlib import Path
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
    return SimpleNamespace(bids=bids, store=store, tb=_run(tb), ret=_run(ret),
                           nat_enc=_run(nat_enc), nat_ret=_run(nat_ret))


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


def test_item_long_layout_is_the_stores_own_rows(env, tmp_path):
    store = F.store_dir()
    # img02 has no gist_1 row at all; img01's gist_1 is a NaN row
    _group(store, "shared1000_sparse", _rows("img01", "gist", {"gist_0": 0.1, "gist_1": np.nan})
           + _rows("img02", "gist", {"gist_0": 0.3}))
    long = mmmget.features(model="gist", stimulus_set="shared1000", group="shared1000_sparse", layout="long")
    assert list(long.columns) == ["stimulus_id", "feature", "value"] and len(long) == 3
    assert not ((long["stimulus_id"] == "img02") & (long["feature"] == "gist_1")).any()  # absent, not NaN
    wide = mmmget.features(model="gist", stimulus_set="shared1000", group="shared1000_sparse")
    assert np.isnan(wide.loc["img02", "gist_1"])  # the wide form cannot tell the two apart
    assert mmmget.provenance_records()[-2]["layout"] == "long"


def test_item_long_layout_keeps_a_coordinate_that_never_varies(env):
    # one chunk per caption: the wide form drops chunk_idx, the long form keeps it
    long = mmmget.features(model="fasttext", stimulus_set="shared1000", group="shared1000_caption_chunks",
                           layout="long")
    assert list(long.columns) == ["stimulus_id", "chunk_idx", "feature", "value"]
    assert long["chunk_idx"].tolist() == [0, 0]
    wide = mmmget.features(model="fasttext", stimulus_set="shared1000", group="shared1000_caption_chunks")
    assert list(wide.index.names) == ["stimulus_id"]


def test_item_long_layout_refuses_repeats_other_grains_and_unknown_layouts(env):
    store = F.store_dir()
    rows = _rows("img01", "gist", {"gist_0": 0.1})
    _group(store, "shared1000_twice", rows + rows)
    with pytest.raises(ValueError, match="more than one row"):
        mmmget.features(model="gist", stimulus_set="shared1000", group="shared1000_twice", layout="long")
    with pytest.raises(TypeError, match="layout='long' is for grain='item'"):
        mmmget.features(env.tb, model="gist", layout="long")
    with pytest.raises(ValueError, match="layout 'tall'"):
        mmmget.features(model="gist", stimulus_set="shared1000", layout="tall")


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


def test_delays_are_for_the_tr_grain(env):
    with pytest.raises(TypeError, match="delays= is for grain='TR'"):
        mmmget.features(env.tb, model="gist", delays=3)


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


# --- TR grain: placement rules -------------------------------------------

from mmmget import _tr  # noqa: E402


def test_untimed_keeps_bins_covered_by_half():
    # [0.3, 1.3): bin 0 covered 0.4 (dropped), bin 1 fully, bin 2 0.6
    rep, b, contested = _tr.place_untimed(np.array([0.3]), np.array([1.0]))
    assert b.tolist() == [1, 2] and contested == 0


def test_short_presentation_keeps_its_best_bin_and_zero_duration_none():
    # 5.2 s with no duration sits inside bin 10 but covers none of it
    rep, b, _ = _tr.place_untimed(np.array([0.1, 5.2]), np.array([0.2, 0.0]))
    assert rep.tolist() == [0] and b.tolist() == [0]


def test_a_shared_bin_goes_to_the_later_onset_on_a_tie():
    # both cover half of bin 1 ([0.5, 1.0))
    rep, b, contested = _tr.place_untimed(np.array([0.0, 0.75]), np.array([0.75, 1.0]))
    assert contested == 1
    assert b.tolist().count(1) == 1                     # one owner per bin
    assert rep[b == 1].tolist() == [1]


def test_gridded_frames_start_on_the_first_kept_bin_and_stop_at_the_offset():
    # a 1.0 s presentation at 0.6: first kept bin 1 ([0.5, 1.0) covered 0.8)
    mask, b, _ = _tr.place_gridded(np.array([0.6]), np.array([1.0]), np.zeros(4, np.int64),
                                   np.array([0.0, 0.5, 1.0, 1.5]))
    assert b.tolist() == [1, 2, 3, 4]
    assert mask.tolist() == [True, True, False, False]  # bin 3 is covered 0.2


def test_centre_stamped_frames_bin_like_start_stamped():
    mask, b, _ = _tr.place_gridded(np.array([0.0]), np.array([1.0]), np.zeros(2, np.int64),
                                   np.array([0.25, 0.75]))
    assert b.tolist() == [0, 1] and mask.all()
    assert _tr.grid_stamp(np.array([0.25, 0.75])) == "center"
    with pytest.raises(ValueError, match="neither bin starts nor bin centres"):
        _tr.grid_stamp(np.array([0.37]))


def test_tr_mean_is_over_defined_bins_and_shifts_the_stimulus_later():
    values = np.array([[1.0], [np.nan], [3.0], [np.nan], [np.nan], [np.nan]])
    occupied = np.array([True, True, True, False, False, False])
    mean, cov = _tr.tr_means(values, occupied, n_vol=3, per_tr=3, delay=1)
    assert np.isnan(mean[0, 0]) and cov[0] == 0     # its span is before the run
    assert mean[1, 0] == 2.0 and cov[1] == 1.0      # volume 1 reads bins 0-2
    assert np.isnan(mean[2, 0]) and cov[2] == 0


# --- TR grain: the getter ------------------------------------------------

TR = 1.5


def _entities(events):
    """sub/ses/task/run of an events file's name."""
    stem = Path(events).name.removesuffix("_events.tsv")
    return stem, dict(e.split("-", 1) for e in stem.split("_"))


def _run(events):
    """A run handle for an events file: its entities, and the file."""
    _, e = _entities(events)
    return SimpleNamespace(subject=e["sub"], session=e.get("ses"), task=e["task"],
                           run=e.get("run"), events=events)


def _bold(events, n_vol):
    """The run's raw BOLD and sidecar where BIDS puts them, catalogued: the
    TR grain finds a run's BOLD by its entities, never beside its events."""
    import duckdb
    import nibabel as nib
    from mmmget import _config

    from tests.mmmget_fixtures import add_rows, index_tree

    bids = _config.bids_root()
    stem, e = _entities(events)
    rel = Path(f"sub-{e['sub']}") / f"ses-{e['ses']}" / "func" / f"{stem}_bold.nii.gz"
    bold = bids / rel
    bold.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, n_vol), np.float32), np.eye(4)), bold)
    bold.with_name(bold.name.replace(".nii.gz", ".json")).write_text(
        json.dumps({"RepetitionTime": TR}))
    db = bids / "inventory" / "catalog.duckdb"
    if not db.exists():
        index_tree(bids)
        return
    con = duckdb.connect(str(db))
    con.execute("DELETE FROM files WHERE path = ?", [rel.as_posix()])
    con.close()
    add_rows(db, [dict(dataset_relpath=".", sub=e["sub"], ses=e["ses"], datatype="func",
                       task=e["task"], run=int(e["run"]) if "run" in e else None,
                       space=None, res=None, hemi=None, desc=None, suffix="bold",
                       ext=".nii.gz", path=rel.as_posix())])


def test_tr_untimed_images_shifted_by_default(env):
    _bold(env.tb.events, 20)
    df = mmmget.features(env.tb, model="gist", grain="TR")
    assert list(df.columns) == ["volume", "onset", "gist_0@d3", "gist_1@d3", "coverage@d3"]
    assert len(df) == 20 and df["onset"].iloc[9] == 13.5
    # img01 on screen 9.0-12.0 s: read by volumes 9-10 (13.5-16.5 s), 4.5 s later
    assert df["gist_0@d3"].iloc[9] == pytest.approx(0.1)
    assert df["gist_0@d3"].iloc[10] == pytest.approx(0.1)
    assert np.isnan(df["gist_0@d3"].iloc[6]) and df["coverage@d3"].iloc[6] == 0
    # img02's gist_1 is undefined: NaN, though its span is fully covered
    assert np.isnan(df["gist_1@d3"].iloc[15]) and df["coverage@d3"].iloc[15] == 1.0
    a = df.attrs["mmmget"]
    assert a["delays"] == [3] and a["non_standard"] is None
    assert a["placement"]["rule"].startswith("untimed")
    assert mmmget.provenance_records()[-1]["standard"] is True


def test_tr_unshifted_is_recorded_non_standard(env):
    _bold(env.tb.events, 20)
    with pytest.warns(UserWarning, match="do not include the standard HRF shift"):
        df = mmmget.features(env.tb, model="gist", grain="TR", delays=0)
    assert df["gist_0@d0"].iloc[6] == pytest.approx(0.1)
    assert "do not include the standard HRF shift" in df.attrs["mmmget"]["non_standard"]
    assert mmmget.provenance_records()[-1]["standard"] is False


def test_tr_fir_delays_give_one_block_each(env):
    _bold(env.tb.events, 20)
    df = mmmget.features(env.tb, model="gist", grain="TR", delays=[3, 4], feature="gist_0")
    assert [c for c in df.columns if "@" in c] == ["gist_0@d3", "coverage@d3",
                                                   "gist_0@d4", "coverage@d4"]


def test_tr_fir_holding_the_standard_delay_is_standard(env):
    # An FIR whose delays include the standard shift (the encoding harness's 3-7) carries
    # the standard column, so it is standard and does not warn.
    _bold(env.tb.events, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = mmmget.features(env.tb, model="gist", grain="TR", delays=[3, 4, 5, 6, 7])
    assert df.attrs["mmmget"]["non_standard"] is None
    assert df.attrs["mmmget"]["delays"] == [3, 4, 5, 6, 7]
    assert mmmget.provenance_records()[-1]["standard"] is True


def test_tr_fir_without_the_standard_delay_is_non_standard(env):
    _bold(env.tb.events, 20)
    with pytest.warns(UserWarning, match="do not include the standard HRF shift"):
        df = mmmget.features(env.tb, model="gist", grain="TR", delays=[4, 5])
    assert "[4, 5]" in df.attrs["mmmget"]["non_standard"]
    assert mmmget.provenance_records()[-1]["standard"] is False


def test_tr_gridded_word_frames_stop_at_the_word_offset(env, tmp_path):
    ev = _tsv(env.tb.events.with_name("sub-01_ses-01_task-enc_run-02_events.tsv"), [
        dict(onset=9.0, duration=0.5, trial_type="word", word="apple", voice="nova", itmno=1)])
    _bold(ev, 20)
    df = mmmget.features(_run(ev), model="loudness", grain="TR")
    assert df["rms@d3"].iloc[9] == pytest.approx(0.1)  # the 0.5 s frame fell after the word
    p = df.attrs["mmmget"]["placement"]
    assert p["stamp"] == "start" and p["frames_placed"] == 1 and p["frames_dropped"] == 1


def test_tr_film_frames(env):
    _bold(env.nat_enc.events, 160)
    df = mmmget.features(env.nat_enc, model="gist", grain="TR")
    # film-a from 12.0 s: frames in bins 24-25, read by volume 11 (bins 24-26)
    assert df["gist_0@d3"].iloc[11] == pytest.approx(0.75)
    assert df["coverage@d3"].iloc[11] == pytest.approx(2 / 3)


def _film_words(env):
    root = env.store.parent
    (root / "movies" / "film-a").mkdir(parents=True)
    pd.DataFrame(dict(stimulus_id="film-a", chunk_idx=[0, 0, 1], word_idx=[0, 1, 2],
                      word=["I'm", "here", "now"], onset=[0.0, 1.2, 300.0],
                      offset=[0.4, 1.5, 300.4])).to_csv(
        root / "movies" / "film-a" / "transcribe_transcript_words.csv", index=False)
    pd.DataFrame(dict(stimulus_id="film-a", word_idx=[0, 1, 2, 3], chunk_idx=[0, 0, 0, 1],
                      word=["i", "'m", "here", "now"])).to_csv(
        root / "movies" / "transcript_fasttext_words.csv", index=False)
    pd.DataFrame(dict(stimulus_id="film-a", chunk_idx=[0, 1, 2], n_words=[3, 1, 0])).to_csv(
        root / "movies" / "transcript_readability_chunks.csv", index=False)
    rows = []
    for w, v in enumerate([1.0, 3.0, 8.0, 50.0]):
        rows += _rows("film-a", "fasttext", {"ft_0": v}, chunk_idx=0 if w < 3 else 1, word_idx=w)
    _group(env.store, "movies_transcript_words", rows)
    _group(env.store, "movies_transcript_chunks",
           _rows("film-a", "readability", {"fk": 4.0}, chunk_idx=0)
           + _rows("film-a", "readability", {"fk": 9.0}, chunk_idx=1)
           + _rows("film-a", "readability", {"fk": 7.0}, chunk_idx=2))
    _bold(env.nat_enc.events, 160)
    F._film_word_times.cache_clear()


def test_tr_film_words_sit_at_their_asr_onsets(env):
    _film_words(env)
    df = mmmget.features(env.nat_enc, model="fasttext", grain="TR")
    # "i" and "'m" take I'm's onset (12.0 s, bin 24), "here" 13.2 s (bin 26):
    # bin means 2.0 and 8.0, volume 11 their mean; "now" starts after the film ends
    assert df["ft_0@d3"].iloc[11] == pytest.approx(5.0)
    assert df["coverage@d3"].iloc[11] == pytest.approx(2 / 3)
    p = df.attrs["mmmget"]["placement"]
    assert p["words_placed"] == 3 and p["words_after_offset"] == 1


def test_tr_film_chunks_sit_at_their_words_and_wordless_chunks_are_allowed(env):
    _film_words(env)
    df = mmmget.features(env.nat_enc, model="readability", grain="TR")
    assert df["fk@d3"].iloc[11] == pytest.approx(4.0)  # chunk 0 at its three words


def test_tr_refuses_shapes_it_does_not_place(env):
    _group(env.store, "movies_annot_chunks",
           _rows("film-a", "annot", {"a_0": 1.0}, chunk_idx=0)
           + _rows("film-a", "annot", {"a_0": 2.0}, chunk_idx=1))
    _bold(env.nat_enc.events, 160)
    with pytest.raises(NotImplementedError, match="grain='item'"):
        mmmget.features(env.nat_enc, model="annot", grain="TR")


def test_tr_mixes_no_two_stimulus_sets(env):
    _group(env.store, "twp1000_word_extra", _rows("apple", "gist", {"gist_0": 5.0})
           + _rows("river", "gist", {"gist_0": 6.0}))
    _bold(env.tb.events, 20)
    with pytest.raises(ValueError, match="Pass trial_type="):
        mmmget.features(env.tb, model="gist", grain="TR")
    df = mmmget.features(env.tb, model="gist", grain="TR", trial_type="image")
    assert df["gist_0@d3"].iloc[9] == pytest.approx(0.1)


def test_tr_text_only_model_is_refused(env):
    _bold(env.tb.events, 20)
    with pytest.raises(ValueError, match="only text features"):
        mmmget.features(env.tb, model="caption", grain="TR")


def test_tr_needs_the_runs_catalogued_raw_bold(env):
    from tests.mmmget_fixtures import index_tree

    # a BOLD on disk beside the events, but not catalogued, is not found
    bold = env.tb.events.with_name(env.tb.events.name.replace("_events.tsv", "_bold.nii.gz"))
    bold.write_bytes(b"")
    index_tree(env.bids)
    import duckdb
    con = duckdb.connect(str(env.bids / "inventory" / "catalog.duckdb"))
    con.execute("DELETE FROM files WHERE suffix = 'bold'")
    con.close()
    with pytest.raises(mmmget.SourceNotConfigured, match="needs the run's raw BOLD"):
        mmmget.features(env.tb, model="gist", grain="TR")
