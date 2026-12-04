"""mmmget.select(): one selection, applied by every getter on its own index.

Synthetic data only (the features fixture's images, words and films). TR is
1.5 s and the standard shift 4.5 s, so an event at onset t is read by the
volumes from (t + 4.5) / 1.5.
"""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import mmmget
from mmmget import selection as S
from mmmget.errors import SourceNotConfigured
from neuroimaging.data_quality_tier2 import window
from tests.mmmget_fixtures import N_VOL, make_env
from tests.test_mmmget_features import TR, _bold, _tsv, env  # noqa: F401  (env is a fixture)


# --- the window rule ------------------------------------------------------

def test_inside_windows_match_the_data_quality_rule():
    """Where a window holds a whole volume, it is data_quality_tier2.window()
    on the shifted (and buffered) interval: the films.py rule exactly."""
    rng = np.random.default_rng(0)
    onset = rng.uniform(0, 500, 400)
    dur = rng.uniform(2, 300, 400)
    for buffer in (0.0, 6.0):
        got = S.event_windows(onset, dur, TR, 300, 4.5, buffer)
        assert (got["rule"] == "inside").mean() > 0.8  # the loop is not vacuous
        for o, d, (start, n, rule) in zip(onset, dur, got[["start", "n", "rule"]].itertuples(index=False)):
            want = window(o + 4.5 + buffer, max(d - buffer, 0.0), TR, 300)
            if rule == "inside":
                assert (start, n) == want
            else:  # floor or empty only where the data-quality rule finds nothing
                assert want[1] == 0


def test_a_short_event_keeps_the_volume_holding_its_shifted_onset():
    w = S.event_windows([9.0, 9.7], [0.5, 0.5], TR, 40, 4.5)
    assert w["rule"].tolist() == ["floor", "floor"]
    assert w["start"].tolist() == [9, math.floor(14.2 / TR)] and w["n"].tolist() == [1, 1]


def test_a_buffer_longer_than_the_event_leaves_it_empty_not_floored():
    w = S.event_windows([9.0], [3.0], TR, 40, 4.5, buffer=6.0)
    assert (w["rule"].iat[0], w["n"].iat[0]) == ("empty", 0)


def test_the_run_end_clips_and_says_so():
    w = S.event_windows([10.0], [100.0], TR, 40, 4.5)
    assert w["start"].iat[0] + w["n"].iat[0] == 40 and bool(w["clipped"].iat[0])


# --- select() and a run's events --------------------------------------------

def test_select_needs_something_to_select():
    with pytest.raises(TypeError, match="needs film="):
        mmmget.select()
    with pytest.raises(ValueError, match="empty"):
        mmmget.select(film="film-a", trial_type="image")
    with pytest.raises(ValueError, match="negative"):
        mmmget.select(trial_type="image", buffer_s=-1)


def test_tb_windows_shift_the_whole_event(env):
    _bold(env.tb.events, 20)
    win = mmmget.select(trial_type=["image", "word"]).windows(env.tb)
    assert win["event_row"].tolist() == [0, 1, 3, 4]
    assert win["stimulus_id"].tolist() == ["img01", "apple", "img02", "river"]
    # img01 on screen 9.0-12.0 s -> 13.5-16.5 s on the BOLD clock: volumes 9 and 10
    assert win[["start", "n", "rule"]].iloc[0].tolist() == [9, 2, "inside"]
    # the 0.5 s word gets the volume holding 13.5 s
    assert win[["start", "n", "rule"]].iloc[1].tolist() == [9, 1, "floor"]
    a = win.attrs["mmmget"]
    assert a["shift_s"] == 4.5 and a["buffer_s"] == 0.0 and a["non_standard"] is None
    rec = mmmget.provenance_records()[-1]
    assert rec["getter"] == "select" and rec["standard"] is True


def test_volumes_label_each_event_and_repeat_a_shared_volume(env):
    _bold(env.tb.events, 20)
    vol = mmmget.select(trial_type=["image", "word"]).volumes(env.tb)
    assert list(vol.columns) == ["volume", "event_row", "trial_type", "stimulus_id"]
    assert vol["volume"].tolist() == [9, 9, 10, 15, 15, 16]
    assert vol.loc[vol["volume"] == 9, "trial_type"].tolist() == ["image", "word"]


def test_stimulus_id_selects_the_presented_stimulus_only(env):
    """The word-cued retrieval row carries img02's mmmId, but img02 was not on
    screen: selecting img02 must not pick it."""
    _bold(env.ret.events, 20)
    assert mmmget.select(stimulus_id="img02").events(env.ret).empty
    _bold(env.tb.events, 20)
    assert mmmget.select(stimulus_id="img02").events(env.tb)["event_row"].tolist() == [3]


def test_rest_events_select_without_a_stimulus(env):
    _bold(env.tb.events, 20)
    win = mmmget.select(trial_type="rest").windows(env.tb)
    assert win["stimulus_id"].isna().all()
    assert win[["start", "n"]].iloc[0].tolist() == [12, 2]  # 13.5-16.5 s -> 18.0-21.0 s


def test_a_film_needs_events_with_the_shown_duration(env):
    _bold(env.nat_enc.events, 160)
    with pytest.raises(SourceNotConfigured, match="routine_duration"):
        mmmget.select(film="film-a").windows(env.nat_enc)


def _fixed_nat(env):
    ev = pd.read_csv(env.nat_enc.events, sep="\t")
    ev["routine_duration"] = ev["duration"]
    _tsv(env.nat_enc.events, ev.to_dict("records"))
    _bold(env.nat_enc.events, 160)
    return env.nat_enc


def test_film_window_and_the_non_standard_buffer(env):
    run = _fixed_nat(env)
    win = mmmget.select(film="film-a").windows(run)
    # film-a 12-212 s -> 16.5-216.5 s: volumes 11..143
    assert win[["event_row", "start", "n"]].iloc[0].tolist() == [1, 11, 133]
    mmmget.reset_provenance()
    with pytest.warns(UserWarning, match="not the standard window"):
        sel = mmmget.select(film="film-a", buffer_s=6)
    win6 = sel.windows(run)
    assert win6[["start", "n"]].iloc[0].tolist() == [15, 129]
    assert "buffer_s=6" in win6.attrs["mmmget"]["non_standard"]
    assert mmmget.provenance_records()[-1]["standard"] is False


def test_an_unknown_film_is_an_error_not_an_empty_selection(env):
    run = _fixed_nat(env)
    with pytest.raises(ValueError, match="film-z"):
        mmmget.select(film="film-z").events(run)


def test_runs_finds_the_runs_holding_a_selected_event(env, monkeypatch):
    other = SimpleNamespace(events=None)
    monkeypatch.setattr("mmmget.catalog_runs.runs", lambda **kw: [env.tb, env.ret, other])
    assert mmmget.select(stimulus_id="img01").runs(subject="01") == [env.tb]


# --- the getters ----------------------------------------------------------

def test_features_trial_grain_keeps_the_selected_trials(env):
    df = mmmget.features(env.tb, model="gist", select=mmmget.select(stimulus_id="img02"))
    assert df["event_row"].tolist() == [3] and df["gist_0"].tolist() == [0.3]
    assert df.attrs["mmmget"]["select"] == {"stimulus_id": ["img02"], "buffer_s": 0.0}


def test_features_tr_grain_keeps_the_selected_volumes_labelled(env):
    _bold(env.tb.events, 20)
    full = mmmget.features(env.tb, model="gist", grain="TR")
    sel = mmmget.features(env.tb, model="gist", grain="TR",
                          select=mmmget.select(trial_type="image"))
    assert list(sel.columns[:5]) == ["volume", "onset", "event_row", "trial_type", "stimulus_id"]
    assert sel["volume"].tolist() == [9, 10, 15, 16]
    pd.testing.assert_frame_equal(
        sel.drop(columns=["event_row", "trial_type", "stimulus_id"]),
        full.iloc[[9, 10, 15, 16]].reset_index(drop=True))
    assert sel.attrs["mmmget"]["delays"] == [3]


def test_features_item_grain_takes_the_selected_films(env):
    df = mmmget.features(model="gist", group="movies_frames", select=mmmget.select(film="film-a"))
    assert set(df.index.get_level_values("stimulus_id")) == {"film-a"}
    with pytest.raises(TypeError, match="names stimuli"):
        mmmget.features(model="gist", stimulus_set="shared1000",
                        select=mmmget.select(trial_type="image"))


@pytest.fixture
def run(tmp_path, monkeypatch):
    make_env(tmp_path, monkeypatch)
    (r,) = mmmget.runs(subject="01", task="memory", run=1)
    ev = _tsv(tmp_path / "sub-01_ses-01_task-memory_run-01_events.tsv",
              [dict(onset=3.0, duration=3.0, trial_type="rest")])
    _bold(ev, N_VOL)
    mmmget.reset_provenance()
    return dataclasses.replace(r, events=ev)


def test_confounds_stay_whole_and_label_the_selection(run):
    whole = mmmget.confounds(run, regime="base")
    design = mmmget.confounds(run, regime="base", select=mmmget.select(trial_type="rest"))
    assert isinstance(design, mmmget.SelectedDesign)
    pd.testing.assert_frame_equal(design.columns, whole.columns)  # never sliced
    assert design.selection["volume"].tolist() == [5, 6]  # 3-6 s -> 7.5-10.5 s
    picked = design.selected()
    assert list(picked.columns[:5]) == ["volume", "event_row", "trial_type", "stimulus_id", "nss"]
    pd.testing.assert_frame_equal(picked[list(whole.columns)],
                                  whole.columns.iloc[[5, 6]].reset_index(drop=True))


def test_confounds_refuse_a_bold_of_another_length(run):
    _bold(run.events, N_VOL + 1)
    with pytest.raises(ValueError, match="not the same run"):
        mmmget.confounds(run, regime="base", select=mmmget.select(trial_type="rest"))
