"""scripts/braintwill_encoding/harness.py — the films register's row selection and held-out guard.

Synthetic window tables only; the fits themselves are braintwill's and tested there.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

HARNESS = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding" / "harness.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_harness", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


def _windows(harness, n_pool=None):
    n_pool = harness.fm.N_POOL if n_pool is None else n_pool
    rows = [{"sub": "01", "ses": f"{2 + i // 4:02d}", "stimulus_id": f"film-{i:02d}", "role": "alignment"}
            for i in range(n_pool)]
    held = harness.fm.HELDOUT_SESSIONS[0]
    rows += [{"sub": "01", "ses": held, "stimulus_id": "film-held", "role": "heldout"},
             {"sub": "02", "ses": "02", "stimulus_id": "film-00", "role": "alignment"}]
    return pd.DataFrame(rows)


def test_the_pool_is_one_subjects_alignment_rows(harness):
    w = _windows(harness)
    rows = harness.alignment_rows(w, "01")
    assert len(rows) == harness.fm.N_POOL
    assert set(rows["role"]) == {"alignment"} and set(rows["sub"]) == {"01"}


def test_a_subset_keeps_table_order(harness):
    w = _windows(harness)
    rows = harness.alignment_rows(w, "01", ["film-03", "film-01"])
    assert list(rows["stimulus_id"]) == ["film-01", "film-03"]


def test_a_film_outside_the_pool_is_refused(harness):
    with pytest.raises(RuntimeError, match="not in the alignment pool"):
        harness.alignment_rows(_windows(harness), "01", ["film-held"])


def _timed_rows(onset=6.0, start=12, n=40, tr=1.5):
    return pd.DataFrame([{"stimulus_id": "film-00", "onset": onset, "start": start, "n": n, "repetition_time": tr}])


def test_a_lead_trim_drops_the_volumes_whose_fir_reads_reach_before_it(harness):
    """Volume i sits at film time i*TR - onset and reads from 7 TR earlier: with onset 6 s, TR 1.5 s
    and start 12, volume 12 reads from 1.5 s, 13 from 3.0, 14 from 4.5, 15 from 6.0. A 5 s trim
    keeps 15 onward."""
    r = harness.trim_lead(_timed_rows(), 5.0)
    assert (int(r["start"].iloc[0]), int(r["n"].iloc[0])) == (15, 37)
    reach = (harness.fs_enc.film_volume_starts(6.0, 15, 37, 1.5) - max(harness.fs_enc.DELAYS_TR) * 1.5)
    assert reach.min() >= 5.0


def test_the_placed_onset_is_mmmgets_first_bin(harness):
    """One rule, two homes: the harness's snap equals mmmget's first kept bin, ties included."""
    import numpy as np
    from mmmget import _tr

    onset = np.concatenate([np.random.default_rng(0).uniform(0, 900, 2000), np.arange(0, 5, 0.25),
                            [6.2499, 6.25, 6.2501, 6.7499, 6.75, 6.7501]])
    want = _tr._first_kept_bin(onset, np.full(len(onset), 60.3)) * _tr.W
    np.testing.assert_allclose([harness.placed_onset(o) for o in onset], want, atol=1e-9)


def _ramp(harness, n_bins):
    """A film whose one feature is its frame index."""
    import numpy as np

    x = np.arange(n_bins, dtype=np.float64)[:, None]
    return {"film-00": harness.FrameFeatures("film-00", np.arange(n_bins) * 0.5, x, 0.5, {"f": slice(0, 1)})}


@pytest.mark.parametrize("onset", [6.0, 6.2, 6.3, 6.49])
def test_film_fir_places_frames_as_mmmget_does(harness, onset):
    """Each volume × delay is the mean of the frames mmmget's grid puts in that TR."""
    import numpy as np
    from mmmget import _tr

    tr, n_bins, play = 1.5, 120, 60.0
    rows = _timed_rows(onset=onset, start=15, n=20).assign(play_s=play)
    x, _ = harness.film_fir(rows, _ramp(harness, n_bins))
    t = np.arange(n_bins) * 0.5
    kept, b, _ = _tr.place_gridded(np.array([onset]), np.array([play]), np.zeros(n_bins, int), t)
    run = np.full(400, np.nan)
    run[b[kept]] = np.arange(n_bins)[kept]
    per_tr = run[:399].reshape(-1, 3).mean(axis=1)
    want = np.stack([per_tr[np.arange(15, 35) - d] for d in harness.fs_enc.DELAYS_TR], axis=1)
    np.testing.assert_allclose(x, want, rtol=1e-6)


def test_an_onset_past_half_a_bin_swaps_one_frame_of_each_volume(harness):
    """Onset 6.3 s: the exact-onset rule starts each volume one frame later than the placed one."""
    import numpy as np

    rows = _timed_rows(onset=6.3, start=15, n=20).assign(play_s=60.0)
    feats = _ramp(harness, 120)
    placed, exact = harness.film_fir(rows, feats)[0], harness.film_fir(rows, feats, placed=False)[0]
    np.testing.assert_allclose(exact - placed, 1.0)
    same = _timed_rows(onset=6.2, start=15, n=20).assign(play_s=60.0)
    np.testing.assert_array_equal(harness.film_fir(same, feats)[0], harness.film_fir(same, feats, placed=False)[0])


def test_a_placed_read_may_end_with_the_partial_final_frame_and_no_later(harness):
    """Onset 7.1 s is placed at 7.0, so volume i's last read (delay 3) ends at film time
    1.5 i - 10. The final frame of a 45.42 s film is 45.0-45.5: volume 37 ends with it, volume
    38 (47.0 s) is refused."""
    from braintwill.ledger import Refusal

    feats = _ramp(harness, 93)
    ok = _timed_rows(onset=7.1, start=14, n=24).assign(play_s=45.42)
    assert harness.film_fir(ok, feats)[0].shape == (24, len(harness.fs_enc.DELAYS_TR))
    late = _timed_rows(onset=7.1, start=14, n=25).assign(play_s=45.42)
    with pytest.raises((Refusal, ValueError)):
        harness.film_fir(late, feats)


def test_a_zero_lead_trim_is_the_rows_unchanged(harness):
    rows = _timed_rows()
    assert harness.trim_lead(rows, 0.0) is rows


def test_a_lead_trim_that_empties_a_film_is_refused(harness):
    with pytest.raises(RuntimeError, match="leaves no volume"):
        harness.trim_lead(_timed_rows(n=3), 5.0)


def test_the_final_frame_trim_drops_volumes_reading_the_last_partial_frame(harness):
    """play_s 46.3 s: the final frame is the bin from 46.0 s. Volume i reads to i*TR - onset - 3 TR + TR;
    with onset 6 s, TR 1.5 s, volumes 12..51 read to 9.0 ... 67.5 s, so only those reading to <= 46.0 s
    stay (12..36, reads to 45.0 s; volume 37 reads to 46.5 s)."""
    rows = _timed_rows().assign(play_s=46.3)
    r = harness.trim_final_frame(rows)
    assert (int(r["start"].iloc[0]), int(r["n"].iloc[0])) == (12, 25)
    reach = harness.fs_enc.film_volume_starts(6.0, 12, 25, 1.5) - min(harness.fs_enc.DELAYS_TR) * 1.5 + 1.5
    assert reach.max() <= 46.0


def test_a_final_frame_trim_that_empties_a_film_is_refused(harness):
    with pytest.raises(RuntimeError, match="leaves no volume"):
        harness.trim_final_frame(_timed_rows().assign(play_s=5.0))


def test_a_heldout_session_row_with_an_alignment_role_is_refused(harness):
    w = _windows(harness)
    w.loc[w["stimulus_id"] == "film-held", "role"] = "alignment"
    with pytest.raises(RuntimeError, match="held-out sessions"):
        harness.alignment_rows(w, "01")


def test_a_short_pool_is_refused(harness):
    with pytest.raises(RuntimeError, match="expected the pool"):
        harness.alignment_rows(_windows(harness, n_pool=10), "01")


# --- reliability.py: the films mask ------------------------------------------------------------

RELIABILITY = HARNESS.with_name("reliability.py")


@pytest.fixture(scope="module")
def reliability():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_reliability", RELIABILITY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mean_pair_corr_equals_the_pairwise_average(reliability):
    import numpy as np

    rng = np.random.default_rng(0)
    z = np.stack([reliability._zscore(s) for s in rng.standard_normal((5, 50, 7))])
    pairs = [np.mean(z[i] * z[j], axis=0) for i in range(5) for j in range(i + 1, 5)]
    np.testing.assert_allclose(reliability.mean_pair_corr(z), np.mean(pairs, axis=0), atol=1e-12)


def test_bh_matches_the_step_up_rule(reliability):
    import numpy as np

    p = np.array([0.01, 0.04, 0.03, 0.2])
    # sorted .01 .03 .04 .2 -> p·m/rank .04 .06 .0533 .2 -> running min from the top
    np.testing.assert_allclose(reliability.bh(p), [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=1e-12)


def test_repeat_rows_refuse_a_heldout_session(reliability):
    held = reliability.fm.HELDOUT_SESSIONS[0]
    w = pd.DataFrame([{"sub": "01", "ses": "02", "stimulus_id": "rep-a", "role": "dropped_repeat", "showing": 1},
                      {"sub": "01", "ses": held, "stimulus_id": "rep-a", "role": "dropped_repeat", "showing": 2}])
    with pytest.raises(RuntimeError, match="held-out sessions"):
        reliability.repeat_rows(w, "01")
    ok = reliability.repeat_rows(w[w["ses"] != held], "01")
    assert list(ok) == ["rep-a"] and list(ok["rep-a"]) == ["1"]


def test_item_noise_is_the_item_weighted_within_variance(reliability):
    import numpy as np

    rng = np.random.default_rng(1)
    y = rng.standard_normal((9, 4))
    labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    want = np.mean([y[labels == i].var(axis=0, ddof=1) for i in range(3)], axis=0)
    np.testing.assert_allclose(reliability.item_noise(y, labels, 3), want, atol=1e-12)


def test_permutation_stays_within_blocks(reliability):
    import numpy as np

    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    blocks = [np.arange(4), np.arange(4, 8)]
    out = reliability.permute_within(labels, blocks, np.random.default_rng(0))
    assert sorted(out[:4]) == [0, 0, 1, 1] and sorted(out[4:]) == [2, 2, 3, 3]


# --- reliability.py: the time-series ceiling (tb-nat-encoding settle 3) -------------------------

def _tb_events():
    """A triplet (pairIds 1-3) intact, then broken by a rest, then intact in A-C-B order; one pair."""
    slots = [(9.0, 1, 3), (13.5, 2, 3), (18.0, 3, 3), (22.5, None, None),
             (27.0, 1, 3), (31.5, 2, 3), (36.0, None, None), (40.5, 3, 3),
             (45.0, 1, 3), (49.5, 3, 3), (54.0, 2, 3), (58.5, 7, 2)]
    rows = []
    for on, pid, con in slots:
        if pid is None:
            rows.append({"onset": on, "onset_actual": float("nan"), "trial_type": "rest",
                         "pairId": "n/a", "mmmId": "n/a", "enCon": "n/a"})
            continue
        for kind in ("image", "word"):
            rows.append({"onset": on, "onset_actual": on + 0.02, "trial_type": kind,
                         "pairId": pid, "mmmId": 100 + pid, "enCon": con})
    return pd.DataFrame(rows)


def test_triplet_presentations_split_at_rests_and_keep_item_order(reliability):
    p = reliability.triplet_presentations(_tb_events(), 1.5)
    assert list(p["k0"]) == [6, 18, 27, 30]
    assert list(p["n_slots"]) == [3, 2, 1, 3]
    assert set(p["seq"]) == {0}
    assert p["items"].iloc[0] == (101, 102, 103) and p["items"].iloc[3] == (101, 103, 102)


def test_triplet_presentations_refuse_an_offgrid_onset(reliability):
    e = _tb_events()
    e.loc[e["onset"] == 9.0, "onset"] = 9.2
    with pytest.raises(RuntimeError, match="off the volume grid"):
        reliability.triplet_presentations(e, 1.5)


def test_identical_volumes_are_those_whose_whole_fir_window_is_inside(reliability):
    import numpy as np

    tr, delays, k0 = 1.5, (3, 4, 5, 6, 7), 6
    got = reliability.identical_volumes(k0, 3, 4.5, tr, delays)
    lo, hi = k0 * tr, k0 * tr + 13.5
    want = [k for k in range(60) if all(lo <= k * tr - d * tr and k * tr - (d - 1) * tr <= hi for d in delays)]
    assert list(got) == want == list(np.arange(13, 18))


def test_ceiling_pairs_take_intact_same_order_presentations_only(reliability):
    e = _tb_events()
    late = e.assign(onset=e["onset"] + 90.0, onset_actual=e["onset_actual"] + 90.0)  # same design, later
    p = pd.concat([reliability.triplet_presentations(e, 1.5).assign(run="r1"),
                   reliability.triplet_presentations(late, 1.5).assign(run="r2")]).assign(ses="04")
    pairs = reliability.ceiling_pairs(p, 1.5, (3, 4, 5, 6, 7), {"r1": 210, "r2": 210}, 7)
    # intact: (A,B,C)@6 and @66 -> one same-order pair; (A,C,B)@30 and @90 -> another
    assert pairs["pair"].nunique() == 2 and len(pairs) == 10
    first = pairs[pairs["pair"] == 0]
    assert list(first["k_i"]) == [13, 14, 15, 16, 17] and list(first["k_j"]) == [73, 74, 75, 76, 77]
    assert set(pairs["unit"]) == {"04:0"}


def test_pair_products_average_to_mean_pair_corr(reliability):
    import numpy as np

    rng = np.random.default_rng(2)
    z = np.stack([reliability._zscore(s) for s in rng.standard_normal((4, 40, 6))])
    np.testing.assert_allclose(reliability.pair_products(z).mean(axis=0), reliability.mean_pair_corr(z),
                               atol=1e-12)


def test_unit_bootstrap_se(reliability):
    import numpy as np

    rng = np.random.default_rng(3)
    same = np.ones((20, 3))
    assert np.allclose(reliability.unit_bootstrap(same, np.ones(20), rng), 0.0)
    v = rng.standard_normal((400, 1))
    se = reliability.unit_bootstrap(v, np.ones(400), rng, n_boot=2000)
    np.testing.assert_allclose(se, v.std(ddof=1) / np.sqrt(400), rtol=0.1)
    # strata: units never move between strata, so two constant strata give SE 0
    strat = np.r_[np.zeros(10), np.ones(10)].astype(int)
    vals = np.r_[np.zeros(10), np.ones(10)][:, None]
    assert np.allclose(reliability.unit_bootstrap(vals, np.ones(20), rng, strata=strat), 0.0)


def test_ceiling_floor_needs_both_parts(reliability):
    import numpy as np

    nc = np.array([0.05, 0.12, 0.12, 0.30, np.nan])
    se = np.array([0.001, 0.05, 0.03, 0.01, 0.01])
    assert list(reliability.ceiling_floor(nc, se)) == [False, False, True, True, False]


def _tb_trials():
    """Two sessions: a triplet shown twice, a repeated pair, a single, and one super repeat x2 per session."""
    rows = []
    for ses in ("ses-04", "ses-05"):
        tag = ses[-1]
        seq = ([("t1" + tag, 3, 1), ("t2" + tag, 3, 2), ("t3" + tag, 3, 3)] * 2
               + [("r" + tag, 2, 4)] * 2 + [("s" + tag, 1, 5)] + [("super", 2, 6)] * 2)
        rows += [{"session": ses, "stimulus_id": s, "enCon": float(c), "pairId": float(pid)} for s, c, pid in seq]
    return pd.DataFrame(rows)


def test_tb_rows_average_super_repeats_and_group_triplets(harness):
    import numpy as np

    t = _tb_trials()
    betas = np.random.default_rng(2).standard_normal((len(t), 3)).astype(np.float32)
    rows, y = harness.tb_rows(t, betas)
    z = harness.zscore_sessions(t, betas)
    assert len(rows) == len(t) - 2  # one super row per session instead of two
    sup = rows["stimulus_id"] == "super"
    assert list(rows.loc[sup, "n_trials"]) == [2, 2]
    first = np.flatnonzero(sup.to_numpy())[0]
    sel = ((t["stimulus_id"] == "super") & (t["session"] == "ses-04")).to_numpy()
    # the super row is its trials' mean, shifted by the session re-centring like every row
    ses4 = (rows["session"] == "ses-04").to_numpy()
    rows4 = np.concatenate([z[(t["session"] == "ses-04").to_numpy() & ~(t["stimulus_id"] == "super").to_numpy()],
                            z[sel].mean(axis=0, keepdims=True)])
    np.testing.assert_allclose(y[first], z[sel].mean(axis=0) - rows4.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(y[ses4].mean(axis=0), 0, atol=1e-6)
    trip = rows[rows["stimulus_id"].str.startswith("t")]
    assert trip.groupby("session")["group"].nunique().tolist() == [1, 1]
    assert trip["group"].str.startswith("triplet:").all()
    other = rows[~rows["stimulus_id"].str.startswith("t") & ~sup]
    assert (other["group"] == other["stimulus_id"]).all()
    np.testing.assert_allclose(z[(t["session"] == "ses-04").to_numpy()].mean(axis=0), 0, atol=1e-6)


def test_tb_rows_refuse_a_broken_triplet(harness):
    import numpy as np

    t = _tb_trials()
    t.loc[t["stimulus_id"] == "t34", "pairId"] = 4.0  # third mate now falls in the next triplet slot
    with pytest.raises(RuntimeError, match="triplet groups"):
        harness.tb_rows(t, np.zeros((len(t), 2), np.float32))


# ---------------------------------------------------------------------------
# tb-enc-ts: on/off band, modulators, run selection
# ---------------------------------------------------------------------------

def _long(times, model, values):
    """Composed-table rows: one row per (time, feature); ``values`` is (n_times, n_features)."""
    rows = []
    for t, v in zip(times, values):
        for j, x in enumerate(v):
            rows.append({"time": t, "model": model, "feature": f"{model}_{j:03d}", "value": x})
    return pd.DataFrame(rows)


def test_modulators_centre_over_on_bins_and_zero_the_rest(harness):
    import numpy as np

    on = np.array([False, True, True, True, False])
    f = np.array([[np.nan], [1.0], [2.0], [6.0], [np.nan]])
    out = harness.modulators(f, on)
    np.testing.assert_allclose(out[:, 0], [0, -2, -1, 3, 0])
    f[2, 0] = np.nan  # undefined at an on-bin stays undefined, and leaves the mean
    out = harness.modulators(f, on)
    assert out[0, 0] == 0 and np.isnan(out[2, 0])
    np.testing.assert_allclose(out[[1, 3], 0], [-2.5, 2.5])


def test_modulators_refuse_a_value_where_the_stream_is_off(harness):
    import numpy as np

    with pytest.raises(RuntimeError, match="stream is off"):
        harness.modulators(np.array([[1.0], [2.0]]), np.array([False, True]))


def test_run_features_build_onoff_then_modulators(harness):
    import numpy as np

    n = 8
    vis_t = np.arange(n) * 0.5
    vis = np.full((n, 2), np.nan)
    vis[2:6] = [[1, 0], [3, 0], [1, 4], [3, 4]]
    aud_t = np.arange(n) * 0.5 + 0.25  # the generic audio table stamps bin centres
    aud = np.full((n, 1), np.nan)
    aud[3] = 7.0
    tables = {"movies_frames": (_long(vis_t, "ebind", vis), "start"),
              "movies_audio_frames": (_long(aud_t, "clap", aud), "center")}
    f = harness.run_features("run-x", tables, "ebind", n)
    assert list(f.bands) == ["onoff", "ebind"]
    np.testing.assert_array_equal(f.x[:, 0], [0, 0, 1, 1, 1, 1, 0, 0])  # visual-on
    np.testing.assert_array_equal(f.x[:, 1], [0, 0, 0, 1, 0, 0, 0, 0])  # audio-on, centre shifted to bin 3
    np.testing.assert_allclose(f.x[2:6, 2:], [[-1, -2], [1, -2], [-1, 2], [1, 2]])
    assert not f.x[[0, 1, 6, 7], 2:].any()


def test_onoff_space_is_the_onoff_band_alone(harness):
    import numpy as np

    n = 6
    vis = np.full((n, 1), np.nan)
    vis[1:4] = 2.0
    aud = np.full((n, 1), np.nan)
    aud[2] = 1.0
    tables = {"movies_frames": (_long(np.arange(n) * 0.5, "ebind", vis), "start"),
              "movies_audio_frames": (_long(np.arange(n) * 0.5 + 0.25, "clap", aud), "center")}
    f = harness.run_features("run-x", tables, harness.ONOFF_SPACE, n)
    assert list(f.bands) == ["onoff"] and f.x.shape == (n, 2)
    np.testing.assert_array_equal(f.x[:, 0], [0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(f.x[:, 1], [0, 0, 1, 0, 0, 0])
    assert harness.ONOFF_SPACE not in harness.MODEL_SPACES


def test_voice_features_one_column_per_voice_on_the_word_bins(harness):
    import numpy as np

    n = 8
    x = np.zeros((n, 2))
    x[[1, 4, 6], 1] = 1                                   # audio-on bins
    f = harness.FrameFeatures("run-x", np.arange(n) * 0.5, x, 0.5, {"onoff": slice(0, 2)})
    words = pd.DataFrame({"onset_actual": [3.1, 0.52, 2.01], "voice": ["nova", "echo", "nova"]})
    g = harness.voice_features(f, words)
    assert list(g.bands) == ["onoff", "voice"] and g.x.shape == (n, 2 + len(harness.VOICES))
    v = g.x[:, g.bands["voice"]]
    np.testing.assert_allclose(v[[1, 4, 6], 0], np.array([1, 0, 0]) - 1 / 3)   # echo
    np.testing.assert_allclose(v[[1, 4, 6], 1], np.array([0, 1, 1]) - 2 / 3)   # nova
    assert not v[[0, 2, 3, 5, 7]].any() and not v[:, 2:].any()
    with pytest.raises(RuntimeError, match="do not land"):
        harness.voice_features(f, words.assign(onset_actual=[3.6, 0.52, 2.01]))
    with pytest.raises(RuntimeError, match="outside"):
        harness.voice_features(f, words.assign(voice=["nova", "alloy", "nova"]))


def test_tb_ret_ts_onoff_is_audio_only_and_voice_follows_it(harness):
    import numpy as np

    n = 6
    aud = np.full((n, 1), np.nan)
    aud[[1, 4]] = 1.0
    tables = {"movies_audio_frames": (_long(np.arange(n) * 0.5 + 0.25, "clap", aud), "center")}
    f = harness.run_features("run-x", tables, harness.ONOFF_SPACE, n, on_tables=harness.TB_RET_ON)
    assert list(f.bands) == ["onoff"] and f.x.shape == (n, 1)
    np.testing.assert_array_equal(f.x[:, 0], [0, 1, 0, 0, 1, 0])
    words = pd.DataFrame({"onset_actual": [0.6, 2.1], "voice": ["onyx", "echo"]})
    g = harness.voice_features(f, words, tuple(harness.TB_RET_ON))
    np.testing.assert_allclose(g.x[[1, 4], 1 + harness.VOICES.index("onyx")], [.5, -.5])
    assert harness.RET_SPACES >= {harness.ONOFF_SPACE, harness.VOICE_SPACE, "model-clap"}
    assert "model-clip" not in harness.RET_SPACES and "model-fasttext" in harness.RET_SPACES
    assert len(harness.RET_SPACES) == 2 + 14 + 5


def test_run_cue_reads_one_modality_per_run(harness, tmp_path):
    func = tmp_path / "sub-01" / "ses-04" / "func"
    func.mkdir(parents=True)
    stem = "sub-01_ses-04_task-TBretrieval_run-01"
    pd.DataFrame({"trial_type": ["word", "rest", "word"], "modality": ["auditory", "n/a", "auditory"]}) \
        .to_csv(func / f"{stem}_events.tsv", sep="\t", index=False)
    assert harness.run_cue(tmp_path, "01", "04", stem) == "auditory"
    pd.DataFrame({"trial_type": ["word", "image"], "modality": ["auditory", "visual"]}) \
        .to_csv(func / f"{stem}_events.tsv", sep="\t", index=False)
    with pytest.raises(RuntimeError, match="one per run"):
        harness.run_cue(tmp_path, "01", "04", stem)


def _manifest(rows):
    base = {"sub": "01", "task": "TBencoding", "n_vol": "210", "n_nss": "0", "RepetitionTime": "1.5"}
    return pd.DataFrame([{**base, **r, "path": f"sub-01/ses-{r['ses']}/func/sub-01_ses-{r['ses']}_task-TBencoding"
                                              f"_run-{r['run']}_space-fsaverage6_desc-reference_bold.dtseries.nii"}
                         for r in rows])


def test_tb_ts_runs_sort_and_strip_the_stem(harness):
    m = _manifest([{"ses": "05", "run": "01"}, {"ses": "04", "run": "02"}, {"ses": "04", "run": "01"}])
    r = harness.tb_ts_runs(m, "01")
    assert list(zip(r["ses"], r["run"])) == [("04", "01"), ("04", "02"), ("05", "01")]
    assert r["stem"].iloc[0] == "sub-01_ses-04_task-TBencoding_run-01"


def test_tb_ts_runs_refuse_a_heldout_session(harness):
    held = harness.fm.HELDOUT_SESSIONS[0]
    with pytest.raises(RuntimeError, match="outside the trial-based sessions"):
        harness.tb_ts_runs(_manifest([{"ses": "04", "run": "01"}, {"ses": held, "run": "01"}]), "01")


def test_tb_ts_runs_refuse_too_many_nonsteady_volumes(harness):
    m = _manifest([{"ses": "04", "run": "01", "n_nss": str(harness.TB_TS_DROP)}])
    with pytest.raises(RuntimeError, match="non-steady-state"):
        harness.tb_ts_runs(m, "01")


def test_the_drop_is_the_first_volume_whose_delays_all_land_in_the_run(harness):
    import numpy as np
    from braintwill.encoding import fir_design

    n, tr = 60, 1.5  # 30 s of 0.5 s bins
    f = harness.FrameFeatures("run-x", np.arange(n) * 0.5, np.ones((n, 1)), 0.5)
    fir_design(f, np.arange(harness.TB_TS_DROP, 20) * tr, tr, harness.fs_enc.DELAYS_TR, end=n * 0.5)
    with pytest.raises(Exception, match="no frames"):
        fir_design(f, np.arange(harness.TB_TS_DROP - 1, 20) * tr, tr, harness.fs_enc.DELAYS_TR, end=n * 0.5)


# ---------------------------------------------------------------------------
# model spaces (read (b)): gridding, nested gates, film windows
# ---------------------------------------------------------------------------

def test_model_spaces_are_new_names_on_both_registers(harness):
    assert len(harness.MODEL_SPACES) == 13 + 14 + 5
    assert set(harness.MODEL_SPACES) <= set(harness.TB_TS_SPACES)
    assert harness.TB_TS_SPACES["ebind"] == {"ebind": ("movies_frames", "ebind")}  # summary space untouched
    spec = harness.model_spec().to_dict()["ridge"]
    assert spec["dtype"] == "float64" and "diagonalize_method" not in spec["solver_params"]
    assert "dtype" not in harness.film_spec().to_dict()["ridge"]  # existing specs keep their hash


def test_group_sums_is_its_own_model_spec(harness):
    plain, kept = harness.model_spec().to_dict(), harness.model_spec(group_sums=True).to_dict()
    assert kept.get("group_sums") is True and "group_sums" not in plain
    assert {k: v for k, v in kept.items() if k != "group_sums"} == plain


def test_joint_spaces_are_extractor_bands_of_the_read_b_models_without_places(harness):
    viz, aud = harness.EXTRACTORS["viz2psy"], harness.EXTRACTORS["aud2psy"]
    assert "places" not in viz and set(viz) | {"places"} == set(harness.MODEL_TABLES["movies_frames"])
    assert aud == harness.MODEL_TABLES["movies_audio_frames"]
    both = "joint-viz2psy+aud2psy"
    assert {s for s in harness.JOINT_SPACES if not s.startswith(harness.TOP_PREFIX)} == {
        both, "joint-viz2psy", "joint-aud2psy", "joint-viz2psy+aud2psy+word2psy",
        "joint-viz2psy+word2psy", "joint-aud2psy+word2psy"}
    assert list(harness.TB_TS_SPACES[both]) == [*viz, *aud]
    assert harness.TB_TS_SPACES[both]["clap"] == harness.MODEL_SPACES["model-clap"]
    assert harness.joint_merge(both) == {"viz2psy": viz, "aud2psy": aud}
    assert harness.joint_merge("joint-aud2psy") == {"aud2psy": aud}


def test_a_joint_spec_carries_its_merge_and_read_b_keeps_its_identity(harness):
    plain = harness.model_spec().to_dict()
    assert "merge" not in plain["ridge"]
    joint = harness.model_spec(merge=harness.joint_merge("joint-viz2psy+aud2psy")).to_dict()
    assert joint["ridge"]["merge"]["viz2psy"] == list(harness.EXTRACTORS["viz2psy"])
    assert {k: v for k, v in joint["ridge"].items() if k != "merge"} == plain["ridge"]


def test_stack_bands_puts_feature_sets_side_by_side_and_refuses_other_grids(harness):
    import numpy as np

    t = np.arange(4) * 0.5
    a = {"s": harness.FrameFeatures("s", t, np.ones((4, 2)), 0.5, {"m1": slice(0, 2)})}
    b = {"s": harness.FrameFeatures("s", t, np.zeros((4, 3)), 0.5, {"m2": slice(0, 3)})}
    out = harness.stack_bands([a, b])["s"]
    assert out.bands == {"m1": slice(0, 2), "m2": slice(2, 5)} and out.x.shape == (4, 5)
    np.testing.assert_array_equal(out.x[:, 2:], 0)
    short = {"s": harness.FrameFeatures("s", t[:3], np.zeros((3, 3)), 0.5, {"m2": slice(0, 3)})}
    with pytest.raises(RuntimeError, match="different frame grids"):
        harness.stack_bands([a, short])
    with pytest.raises(RuntimeError, match="appears twice"):
        harness.stack_bands([a, a])
    with pytest.raises(RuntimeError, match="different stimuli"):
        harness.stack_bands([a, {**b, "u": b["s"]}])


# ---------------------------------------------------------------------------
# text model spaces (the second pass): word grid, word-on, film token onsets
# ---------------------------------------------------------------------------

def _words(onsets, values, model="fasttext", chunk=0):
    """Text-table rows: one word per onset, ``values`` (n_words, n_features)."""
    return pd.DataFrame([{"onset": t, "chunk_idx": chunk, "word_idx": i, "model": model,
                          "feature": f"{model}_{j:03d}", "value": x}
                         for i, (t, v) in enumerate(zip(onsets, values)) for j, x in enumerate(v)])


def test_word_grid_means_a_bins_words_and_marks_word_on(harness):
    import numpy as np

    nan = np.nan
    long = _words([0.6, 0.9, 2.1, 2.2], [[1, 2], [3, nan], [nan, nan], [5, nan]])
    w, on = harness.word_grid(long, "fasttext", 6)
    np.testing.assert_array_equal(on, [0, 1, 0, 0, 1, 0])
    np.testing.assert_allclose(w.iloc[1], [2, 2])            # mean of 1, 3; the missing value leaves it
    assert w.iloc[4, 0] == 5 and np.isnan(w.iloc[4, 1])      # no word of bin 4 defines feature 1
    assert w.drop(index=[1, 4]).isna().all().all() and list(w.columns) == ["fasttext_000", "fasttext_001"]
    same = pd.concat([long, long.iloc[:2]])                  # copies with one value are one row
    pd.testing.assert_frame_equal(harness.word_grid(same, "fasttext", 6)[0], w)
    with pytest.raises(RuntimeError, match="different values"):
        harness.word_grid(pd.concat([long, long.iloc[:1].assign(value=9.0)]), "fasttext", 6)
    with pytest.raises(RuntimeError, match="outside"):
        harness.word_grid(long, "fasttext", 4)
    empty, on = harness.word_grid(long.iloc[:0], "fasttext", 3, ["fasttext_000"])
    assert empty.shape == (3, 1) and empty.isna().all().all() and not on.any()


def test_tb_text_band_rides_on_audio_on_and_refuses_other_word_bins(harness):
    import numpy as np

    n = 8
    aud = np.full((n, 1), np.nan)
    aud[[1, 5]] = 1.0
    tables = {"movies_frames": (_long(np.arange(n) * 0.5, "ebind", np.ones((n, 1))), "start"),
              "movies_audio_frames": (_long(np.arange(n) * 0.5 + 0.25, "clap", aud), "center"),
              harness.TEXT_TABLE: (_words([0.5, 2.6], [[1.0], [3.0]], "wordform"), harness.WORD_STAMP)}
    f = harness.run_features("run-x", tables, "model-wordform", n)
    assert list(f.bands) == ["onoff", "wordform"]
    np.testing.assert_allclose(f.x[[1, 5], 2], [-1, 1])
    assert not f.x[[0, 2, 3, 4, 6, 7], 2].any()
    ret = {k: tables[k] for k in ("movies_audio_frames", harness.TEXT_TABLE)}
    g = harness.run_features("run-x", ret, "model-wordform", n, on_tables=harness.TB_RET_ON)
    np.testing.assert_array_equal(g.x[:, 1], f.x[:, 2])
    tables[harness.TEXT_TABLE] = (_words([0.5, 3.1], [[1.0], [3.0]], "wordform"), harness.WORD_STAMP)
    with pytest.raises(RuntimeError, match="not the 2 audio-on bins"):
        harness.run_features("run-x", tables, "model-wordform", n)


def test_film_word_onsets_align_tokens_to_asr_words_exactly(harness, tmp_path):
    movies = tmp_path / harness.FILM_TOKENS.parent
    (movies / "film-a").mkdir(parents=True)
    pd.DataFrame({"stimulus_id": "film-a", "word_idx": [10, 11, 12, 13],
                  "word": ["i", "'m", "late", "ok"]}).to_csv(tmp_path / harness.FILM_TOKENS, index=False)
    asr = pd.DataFrame({"stimulus_id": "film-a", "chunk_idx": [0, 0, 1], "word_idx": [0, 1, 2],
                        "word": ["I'm", "late,", "OK."], "onset": [1.0, 1.4, 5.0], "offset": [1.3, 1.9, 5.2]})
    asr.to_csv(movies / "film-a" / harness.FILM_ASR_WORDS, index=False)
    got = harness.film_word_onsets(tmp_path)
    assert list(got["word_idx"]) == [10, 11, 12, 13]
    assert list(got["onset"]) == [1.0, 1.0, 1.4, 5.0] and list(got["offset"]) == [1.3, 1.3, 1.9, 5.2]
    asr.assign(word=["I'm", "later", "OK"]).to_csv(movies / "film-a" / harness.FILM_ASR_WORDS, index=False)
    with pytest.raises(RuntimeError, match="spell different text"):
        harness.film_word_onsets(tmp_path)


def test_film_text_and_word_on_stay_inside_the_window_and_a_silent_film_is_off(harness):
    import numpy as np

    n = 30
    rows = pd.concat([_film_row(), _film_row().assign(stimulus_id="film-b")], ignore_index=True)
    inside = np.flatnonzero(harness.window_bins(np.array([7, 8]) * 1.5, 1.5, n))
    t = [inside[0] * 0.5, inside[2] * 0.5 + 0.1, (inside[-1] + 2) * 0.5]  # two words in the window, one after it
    onsets = pd.DataFrame({"stimulus_id": "film-a", "word_idx": [0, 1, 2], "onset": t})
    long = _words(t, [[1.0], [5.0], [100.0]], "wordform").assign(stimulus_id="film-a").drop(columns="onset")
    grid = {"film-a": n, "film-b": n}
    on = harness.film_word_on(onsets, rows, grid)
    assert on["film-a"].bands == {"onoff": slice(0, 1)}
    np.testing.assert_array_equal(np.flatnonzero(on["film-a"].x[:, 0]), inside[[0, 2]])
    assert not on["film-b"].x.any()
    feats, names = harness.film_text_features(long, onsets, rows, "wordform", grid)
    np.testing.assert_allclose(feats["film-a"].x[inside[[0, 2]], 0], [-2, 2])
    assert np.count_nonzero(feats["film-a"].x) == 2 and not feats["film-b"].x.any()
    assert names == ["wordform_000"] and feats["film-b"].x.shape == (n, 1)
    with pytest.raises(RuntimeError, match="match no film token"):
        harness.film_text_features(long, onsets.iloc[:2], rows, "wordform", grid)


def test_text_modulators_keep_missing_values_undefined(harness):
    import numpy as np

    on = np.array([False, True, True, True])
    f = np.array([[np.nan, np.nan], [1.0, np.nan], [np.nan, np.nan], [3.0, np.nan]])
    out = harness.text_modulators(f, on)
    np.testing.assert_allclose(out[[0, 1, 3], 0], [0, -1, 1])
    assert np.isnan(out[2, 0]) and np.isnan(out[1:, 1]).all() and out[0, 1] == 0
    assert not harness.text_modulators(f, np.zeros(4, bool)).any()


def test_word_on_rides_with_every_films_text_and_joint_space(harness):
    assert harness.film_word_on_space(harness.ONOFF_SPACE)
    assert all(harness.film_word_on_space(s) for s in harness.JOINT_SPACES)
    assert harness.film_word_on_space("model-fasttext") and not harness.film_word_on_space("model-clip")
    full = "joint-viz2psy+aud2psy+word2psy"
    assert harness.joint_merge(full) == {e: harness.EXTRACTORS[e] for e in ("viz2psy", "aud2psy", "word2psy")}
    assert list(harness.TB_TS_SPACES[full])[-5:] == list(harness.MODEL_TABLES[harness.TEXT_TABLE])
    assert harness.table_stream(harness.TEXT_TABLE) == "audio"


def test_grid_wide_collapses_identical_copies_and_refuses_differing_ones(harness):
    import numpy as np

    d = _long([0.0, 0.5], "m", [[1.0], [2.0]])
    w = harness.grid_wide(pd.concat([d, d]), "m", "start", 3)
    np.testing.assert_array_equal(w.to_numpy()[:, 0], [1.0, 2.0, np.nan])
    other = d.assign(value=[1.0, 5.0])
    with pytest.raises(RuntimeError, match="different values"):
        harness.grid_wide(pd.concat([d, other]), "m", "start", 3)


def test_infer_stamp(harness):
    import numpy as np

    assert harness.infer_stamp(np.array([0.0, 0.5, 1.0])) == "start"
    assert harness.infer_stamp(np.array([0.25, 0.75])) == "center"
    with pytest.raises(RuntimeError):
        harness.infer_stamp(np.array([0.0, 0.25]))


def test_window_bins_are_the_bins_the_fir_spans_read(harness):
    import numpy as np

    tr = 1.5
    starts = np.array([10.5, 12.0])  # spans [starts - 7 TR, starts - 3 TR + TR)
    on = harness.window_bins(starts, tr, 40, delays=(3, 4, 5, 6, 7))
    t = np.arange(40) * 0.5
    np.testing.assert_array_equal(t[on], np.arange(0.0, 12.0 - 3 * tr + tr, 0.5))


def test_gated_modulators_nest_the_gate(harness):
    import numpy as np

    on = np.array([False, True, True, True, True, False])
    w = pd.DataFrame({"a": [np.nan, 1, 2, 3, 6, np.nan],                # ungated
                      "g": [np.nan, 2, np.nan, 4, np.nan, np.nan]})     # gated: defined on 2 of 4
    x, names = harness.gated_modulators(w, on, {"g"})
    assert names == ["a", "g", "g:defined"]
    np.testing.assert_allclose(x[:, 0], [0, -2, -1, 0, 3, 0])
    np.testing.assert_allclose(x[:, 1], [0, -1, 0, 1, 0, 0])            # centred over defined, 0 elsewhere
    np.testing.assert_allclose(x[:, 2], [0, .5, -.5, .5, -.5, 0])       # defined − its on-mean
    # a gated feature defined nowhere gives a zero value column (and a zero indicator)
    x, _ = harness.gated_modulators(w.assign(g=np.nan), on, {"g"})
    assert not x[:, 1:].any()
    with pytest.raises(RuntimeError, match="stream is off"):
        harness.gated_modulators(w.assign(g=[9, 2, np.nan, 4, np.nan, np.nan]), on, {"g"})


def test_prune_indicators_drops_zero_and_repeated_gates(harness):
    import numpy as np

    def ff(sid, x):
        return harness.FrameFeatures(sid, np.arange(3) * 0.5, np.asarray(x, float), 0.5,
                                     {"onoff": slice(0, 1), "m": slice(1, 5)})
    names = ["a", "a:defined", "b:defined", "c:defined"]
    feats = {"r1": ff("r1", [[1, 0, .5, .5, 0], [1, 1, -.5, -.5, 0], [0, 0, 0, 0, 0]]),
             "r2": ff("r2", [[1, 2, .5, .5, 0], [1, 3, -.5, -.5, 0], [0, 0, 0, 0, 0]])}
    out, gates = harness.prune_indicators(feats, "m", names)
    assert gates["indicators"] == ["a:defined"]
    assert gates["dropped"] == {"zero": ["c:defined"], "duplicate": {"b:defined": "a:defined"}}
    assert out["r1"].bands == {"onoff": slice(0, 1), "m": slice(1, 3)}
    np.testing.assert_array_equal(out["r2"].x, [[1, 2, .5], [1, 3, -.5], [0, 0, 0]])


def test_film_model_features_centre_over_the_window(harness):
    import numpy as np

    n = 30  # a 15 s film, audio stamped at bin centres
    vals = np.arange(n, dtype=float)[:, None]
    long = _long(np.arange(n) * 0.5 + 0.25, "m", vals).assign(stimulus_id="film-a")
    tr = 1.5
    rows = pd.DataFrame([{"stimulus_id": "film-a", "onset": 0.0, "start": 7, "n": 2, "repetition_time": tr}])
    feats, names = harness.film_model_features(long, rows, "m", set())
    f = feats["film-a"]
    on = harness.window_bins(np.array([7, 8]) * tr, tr, n)
    assert names == ["m_000"] and f.bands == {"m": slice(0, 1)}
    np.testing.assert_allclose(f.x[on, 0], vals[on, 0] - vals[on, 0].mean())
    assert not f.x[~on].any()


# --- rescue spaces (psytwill-space-next settle 2) ---------------------------------------------

RESCUE = HARNESS.with_name("rescue.py")


@pytest.fixture(scope="module")
def rescue():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_rescue", RESCUE)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


def test_parse_rescue_names_a_block_and_an_optional_member(harness):
    assert harness.parse_rescue("rescue-V") == ("V", None)
    assert harness.parse_rescue("rescue-V+clip") == ("V", "clip")
    assert harness.parse_rescue("rescue-A+loudness") == ("A", "loudness")
    for bad in ("rescue-X", "rescue-V+", "rescue-V+loudness", "rescue-A+clip", "model-clip"):
        with pytest.raises(ValueError):
            harness.parse_rescue(bad)


def test_parse_rescue_takes_a_named_projection_of_a_block(harness, tmp_path):
    assert harness.parse_rescue("rescue-A.interp") == ("A.interp", None)
    assert harness.parse_rescue("rescue-A.ao-all+ebind_audio") == ("A.ao-all", "ebind_audio")
    assert harness.rescue_stream("A.interp") == "A" and harness.rescue_stream("V") == "V"
    for bad in ("rescue-A.", "rescue-A.Interp", "rescue-X.x", "rescue-A.x+clip", "rescue-.x"):
        with pytest.raises(ValueError):
            harness.parse_rescue(bad)
    # the tag names the projection file; an untagged block keeps its old path
    assert harness.rescue_projection(tmp_path, "A", "movies").name == "movies_A.parquet"
    got = harness.rescue_projection(tmp_path, "A.interp", "movies")
    assert got.name == "movies_A.interp.parquet" and got.with_suffix(".json").name == "movies_A.interp.json"


def test_rescue_projection_inputs_key_l_by_chunk_and_frames_by_time(rescue, tmp_path):
    src, key = rescue.projection_inputs(tmp_path, "L.dev", "movies")
    assert src == tmp_path / "psytwill" / "movies_transcript_chunks_features.parquet"
    assert key == ["--key", "stimulus_id,chunk_idx"]
    src, key = rescue.projection_inputs(tmp_path, "A", "movies")
    assert src.name == "movies_audio_frames_features.parquet" and key[:2] == ["--key", "stimulus_id,time"]
    for block in ("L", "A"):
        with pytest.raises(SystemExit, match="not scored on tb-enc"):
            rescue.projection_inputs(tmp_path, block, "shared1000")
    with pytest.raises(SystemExit, match="is not one of"):
        rescue.projection_inputs(tmp_path, "X", "movies")


def test_rescue_projection_inputs_d_is_frame_keyed_on_the_frames_table(rescue, tmp_path):
    src, key = rescue.projection_inputs(tmp_path, "D", "movies")
    assert src.name == "movies_frames_features.parquet" and key[:2] == ["--key", "stimulus_id,time"]
    with pytest.raises(SystemExit, match="not scored on tb-enc"):
        rescue.projection_inputs(tmp_path, "D", "shared1000")


def test_rescue_causal_flags_only_on_time_keyed_projections(rescue, tmp_path):
    _, frames = rescue.projection_inputs(tmp_path, "A", "movies")
    assert rescue.causal_flags(frames, True) == ["--causal"]
    assert rescue.causal_flags(frames, False) == []
    _, chunks = rescue.projection_inputs(tmp_path, "L", "movies")
    assert rescue.causal_flags(chunks, False) == []
    with pytest.raises(SystemExit, match="not time-keyed"):
        rescue.causal_flags(chunks, True)
    _, images = rescue.projection_inputs(tmp_path, "V", "shared1000")
    with pytest.raises(SystemExit, match="not time-keyed"):
        rescue.causal_flags(images, True)


def test_read_projection_casts_string_keys(harness, tmp_path):
    path = tmp_path / "movies_L.parquet"
    pd.DataFrame({"stimulus_id": ["f"], "chunk_idx": ["3"], "c0": [1.0]}).to_parquet(path)
    path.with_suffix(".json").write_text("{}")
    assert harness.read_projection(path)["chunk_idx"].tolist() == [3]


def test_rescue_projection_k_defaults_to_the_fit_and_only_drops_components(rescue):
    m = {"k": 49}
    assert rescue.projection_k(m, None) == 49
    assert rescue.projection_k(m, 24) == 24 and rescue.projection_k(m, 49) == 49
    for bad in (0, 50):
        with pytest.raises(SystemExit, match="only drop components"):
            rescue.projection_k(m, bad)


def _film_row(start=7, n=2, tr=1.5):
    return pd.DataFrame([{"stimulus_id": "film-a", "onset": 0.0, "start": start, "n": n,
                          "repetition_time": tr}])


def test_film_rescue_base_is_the_same_band_with_or_without_a_member(harness):
    import numpy as np

    n = 30
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"stimulus_id": "film-a", "time": np.arange(n) * 0.5,
                         "V_000": rng.standard_normal(n), "V_001": rng.standard_normal(n)})
    vals = np.arange(n, dtype=float)[:, None]
    long = _long(np.arange(n) * 0.5, "m", vals).assign(stimulus_id="film-a")
    rows = _film_row()
    alone, _ = harness.film_rescue_features(base, rows, None, None, set())
    both, names = harness.film_rescue_features(base, rows, long, "m", set())
    a, b = alone["film-a"], both["film-a"]
    assert a.bands == {"base": slice(0, 2)} and b.bands == {"base": slice(0, 2), "m": slice(2, 3)}
    np.testing.assert_array_equal(a.x, b.x[:, :2])
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, n)
    np.testing.assert_allclose(b.x[on, 2], vals[on, 0] - vals[on, 0].mean())
    np.testing.assert_allclose(b.x[on, :2].mean(axis=0), 0, atol=1e-6)  # float32 frames
    assert not b.x[~on].any() and names == ["m_000"]


def test_film_rescue_refuses_a_window_bin_without_a_row(harness):
    import numpy as np

    n = 30
    base = pd.DataFrame({"stimulus_id": "film-a", "time": np.arange(n) * 0.5, "V_000": np.arange(n, dtype=float)})
    on = harness.window_bins(np.array([7, 8]) * 1.5, 1.5, n)
    hole = int(np.flatnonzero(on)[1])
    with pytest.raises(RuntimeError, match="window bins have no row"):
        harness.film_rescue_features(base.drop(index=hole), _film_row(), None, None, set())
    long = _long(np.arange(n) * 0.5, "m", np.ones((n, 1))).assign(stimulus_id="film-a")
    with pytest.raises(RuntimeError, match="window bins have no row"):
        harness.film_rescue_features(base, _film_row(), long[long["time"] != hole * 0.5], "m", set())


def test_image_rescue_joins_raw_values_and_refuses_gaps(harness):
    import numpy as np

    base = pd.DataFrame({"stimulus_id": ["i1", "i2"], "V_000": [1.0, 2.0], "V_001": [3.0, 4.0]})
    long = pd.DataFrame({"stimulus_id": ["i2", "i1"], "model": "m", "feature": "f", "value": [20.0, 10.0]})
    got = harness.image_rescue_features(base, long, "m")
    assert got["i1"].bands == {"base": slice(0, 2), "m": slice(2, 3)}
    np.testing.assert_array_equal(got["i2"].x, [[2.0, 4.0, 20.0]])
    with pytest.raises(RuntimeError, match="differ"):
        harness.image_rescue_features(base, long.iloc[:1], "m")
    with pytest.raises(RuntimeError, match="undefined"):
        harness.image_rescue_features(base, long.assign(value=[np.nan, 1.0]), "m")


def test_holm_steps_down_and_stays_monotone(rescue):
    adj = rescue.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert rescue.holm({"a": 0.6, "b": 0.5}) == pytest.approx({"b": 1.0, "a": 1.0})


def _group_sums(res_scale, n_groups=30, rows=50, n_cols=6, seed=0):
    """Per-group sums of z-scored responses whose residual is ``res_scale`` x SS per column."""
    import numpy as np

    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n_groups, rows, n_cols))
    p = y * (1 - np.sqrt(np.asarray(res_scale))) + 0.05 * rng.standard_normal(y.shape)
    return {"labels": [f"g{i}" for i in range(n_groups)], "n": np.full(n_groups, rows),
            "sy": y.sum(1), "syy": (y ** 2).sum(1), "res": ((y - p) ** 2).sum(1)}


def test_roi_deltas_see_a_gain_only_where_the_member_adds_one(rescue):
    import numpy as np

    base = _group_sums([0.9] * 6)
    member = _group_sums([0.8, 0.8, 0.8, 0.9, 0.9, 0.9])  # gain in columns 0-2 only
    rois = {"gain": np.arange(3), "none": np.arange(3, 6)}
    counts = rescue.draw_counts(30, 500, 0)
    assert (counts.sum(axis=1) == 30).all()
    d = rescue.roi_deltas(base, member, rois, counts)
    assert d["gain"]["delta"] > 0.05 and d["gain"]["p"] < 0.01
    assert abs(d["none"]["delta"]) < 1e-12 and d["none"]["p"] > 0.5
    with pytest.raises(RuntimeError, match="different CV groups"):
        rescue.roi_deltas(base, {**member, "labels": member["labels"][::-1]}, rois, counts)


def test_verdict_needs_two_subjects_and_the_floor_in_one_roi(rescue):
    def r(delta, p):
        return {"delta": delta, "p": p, "p_holm": p, "n_cols": 50}

    two = {"03": {"x": r(0.003, 0.001)}, "04": {"x": r(0.004, 0.01)}, "05": {"x": r(-0.001, 0.4)}}
    assert rescue.verdict(two)["rescued"] and rescue.verdict(two)["rescued_by"] == ["x"]
    small = {s: {"x": r(0.001, 0.001)} for s in ("03", "04", "05")}
    assert not rescue.verdict(small)["rescued"]  # reliable but under the .002 floor
    one = {"03": {"x": r(0.01, 0.001)}, "04": {"x": r(0.01, 0.2)}, "05": {"y": r(0.01, 0.001)}}
    assert not rescue.verdict(one)["rescued"]  # passes in one subject per ROI


def test_compare_stats_are_paired_and_match_the_direct_r2(rescue):
    import numpy as np
    from braintwill.encoding import resampled_r2

    a = _group_sums([0.8, 0.8, 0.8, 0.9, 0.9, 0.9])
    b = _group_sums([0.9] * 6)
    rois = {"gain": np.arange(3), "none": np.arange(3, 6), "(mask)": np.arange(6)}
    counts = rescue.draw_counts(30, 500, 0)
    got = rescue.compare_stats({"a": a, "b": b, "b2": b}, rois, counts, [("a", "b"), ("b", "b2")])
    direct = resampled_r2(a, np.ones(30))
    assert got["arms"]["a"]["gain"]["value"] == pytest.approx(direct[:3].mean())
    assert got["arms"]["a"]["gain"]["lo"] <= got["arms"]["a"]["gain"]["value"] <= got["arms"]["a"]["gain"]["hi"]
    ab = got["contrasts"]["a-b"]
    assert ab["gain"]["value"] > 0.05 and ab["gain"]["lo"] > 0 and ab["gain"]["p_two_sided"] < 0.01
    assert abs(ab["none"]["value"]) < 1e-12 and ab["none"]["p_two_sided"] > 0.5
    # one draw serves every arm: an arm against itself is exactly 0 in every resample
    same = got["contrasts"]["b-b2"]["gain"]
    assert same["value"] == 0 and same["lo"] == 0 and same["hi"] == 0 and same["p_two_sided"] == 1.0
    from braintwill.ledger import Refusal  # the reader is braintwill's combination_stats

    with pytest.raises(Refusal, match="different held-out groups"):
        rescue.compare_stats({"a": a, "b": {**b, "labels": b["labels"][::-1]}}, rois, counts, [("a", "b")])


def test_compare_arms_and_contrasts_parse_loudly(rescue):
    arms = rescue.parse_arms("E=model-ebind_audio,P=rescue-A.ao-all")
    assert arms == {"E": "model-ebind_audio", "P": "rescue-A.ao-all"}
    assert rescue.parse_contrasts("P-E", arms) == [("P", "E")]
    for bad in ("E=model-ebind_audio", "E=x,E=y", "E,P=x"):
        with pytest.raises(SystemExit):
            rescue.parse_arms(bad)
    for bad in ("P-X", "P-P", "PE", ""):
        with pytest.raises(SystemExit):
            rescue.parse_contrasts(bad, arms)


def test_roi_columns_keep_masked_valid_columns_and_drop_small_rois(rescue):
    import numpy as np

    labels = np.array(["a"] * 5 + ["b"] * 2 + [""] * 3, dtype=object)
    mask = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], bool)
    valid = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], bool)
    got = rescue.roi_columns(labels, mask, valid, min_cols=3)
    assert list(got) == ["a"] and got["a"].tolist() == [0, 1, 2]


def test_a_run_text_table_drops_the_left_out_features(harness, tmp_path):
    rows = [{"onset": 1.0, "chunk_idx": 0, "word_idx": 0, "model": "wordform", "feature": f, "value": 3.0}
            for f in ("wordform_length", *sorted(harness.TEXT_DROPPED))]
    pd.DataFrame(rows).to_parquet(tmp_path / f"{harness.TEXT_TABLE}_features.parquet")
    long, stamp = harness.read_run_table(tmp_path, harness.TEXT_TABLE, {"wordform"})
    assert stamp == harness.WORD_STAMP
    assert set(long["feature"]) == {"wordform_length"}


def test_top_joint_spaces_are_one_model_per_extractor_and_its_leave_one_outs(harness):
    top = {s for s in harness.JOINT_SPACES if s.startswith(harness.TOP_PREFIX)}
    assert top == {"joint-top-viz2psy+aud2psy+word2psy", "joint-top-viz2psy+aud2psy",
                   "joint-top-viz2psy+word2psy", "joint-top-aud2psy+word2psy"}
    full = harness.joint_merge("joint-top-viz2psy+aud2psy+word2psy")
    assert full == {"viz2psy": ("ebind",), "aud2psy": ("ebind_audio",), "word2psy": ("fasttext",)}
    assert all(m in harness.EXTRACTORS[e] for e, ms in full.items() for m in ms)
    assert list(harness.TB_TS_SPACES["joint-top-aud2psy+word2psy"]) == ["ebind_audio", "fasttext"]
    assert all(harness.film_word_on_space(s) for s in top)
