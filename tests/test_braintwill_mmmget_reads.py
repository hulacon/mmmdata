"""scripts/braintwill_encoding/harness.py — film volumes and TB betas read through mmmget.

The window table keeps roles, showings and the key's film times; mmmget gives each showing's
volumes and must agree with it. TB betas come from ``mmmget.betas(space="fsaverage6")`` and
their trial table must be the fit's. mmmget's getters are faked here; the live reads are
checked against the pre-mmmget harness on the cluster.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HARNESS = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding" / "harness.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_harness_mmmget", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


SERIES = "sub-01/ses-02/func/sub-01_ses-02_task-NATencoding_run-01_space-fsaverage6_desc-reference_bold.dtseries.nii"


def _rows():
    return pd.DataFrame({
        "sub": "01", "ses": "02", "run": "01", "stimulus_id": ["film-a", "film-b"],
        "role": "alignment", "showing": 1, "onset": [10.123456789012345, 200.5], "play_s": [180.25, 150.0],
        "repetition_time": 1.5, "start": [14, 141], "n": [116, 96], "series": SERIES})


def _got(rows):
    return rows[["sub", "ses", "run", "stimulus_id", "onset", "play_s", "start", "n",
                 "repetition_time", "series"]].copy()


# --- check_film_volumes -------------------------------------------------------------------------

def test_agreeing_volumes_pass_and_keep_the_tables_film_times(harness):
    rows = _rows()
    got = _got(rows)
    got["onset"] += 3e-14  # the #91 reconversion's last-digit drift
    out = harness.check_film_volumes(rows, got)
    pd.testing.assert_frame_equal(out, rows)
    assert out["onset"].tolist() == rows["onset"].tolist()


@pytest.mark.parametrize("col,value", [("start", 15), ("n", 115), ("repetition_time", 1.49),
                                       ("series", SERIES.replace("run-01", "run-02"))])
def test_a_volume_column_that_differs_is_refused(harness, col, value):
    rows = _rows()
    got = _got(rows)
    got.loc[1, col] = value
    with pytest.raises(RuntimeError, match=f"disagrees with mmmget's windows: {col} on 1 showings"):
        harness.check_film_volumes(rows, got)


@pytest.mark.parametrize("col", ["onset", "play_s"])
def test_a_film_time_off_by_more_than_the_tolerance_is_refused(harness, col):
    rows = _rows()
    got = _got(rows)
    got.loc[0, col] += 1e-3
    with pytest.raises(RuntimeError, match=f"{col} on 1 showings"):
        harness.check_film_volumes(rows, got)


def test_a_showing_mmmget_lacks_is_refused(harness):
    rows = _rows()
    with pytest.raises(RuntimeError, match="1 film showings have no movie event"):
        harness.check_film_volumes(rows, _got(rows).iloc[:1])


def test_a_showing_mmmget_gives_twice_is_refused(harness):
    rows = _rows()
    got = _got(rows)
    with pytest.raises(RuntimeError, match="gives a showing twice"):
        harness.check_film_volumes(rows, pd.concat([got, got.iloc[:1]]))


# --- film_volumes: mmmget's runs, windows and series -------------------------------------------

@pytest.fixture
def fake_mmmget(monkeypatch, tmp_path):
    import mmmget

    cleaned = tmp_path / "derivatives" / "functional_space" / "cleaned_timeseries"
    state = SimpleNamespace(excluded=False, runs=[("02", 1)], calls=[])

    def runs(**kw):
        state.calls.append(("runs", kw))
        return [SimpleNamespace(subject="01", session=s, task=kw["task"], run=r, excluded=state.excluded,
                                qc_decision={"decision": "exclude"} if state.excluded else None)
                for s, r in state.runs]

    class Sel:
        def windows(self, run, root):
            w = _got(_rows()).rename(columns={"play_s": "duration"})
            w.attrs["mmmget"] = {"tr": 1.5}
            return w

    def select(**kw):
        state.calls.append(("select", kw))
        return Sel()

    def file(run, **kw):
        state.calls.append(("file", kw))
        return cleaned / SERIES

    monkeypatch.setattr(mmmget, "runs", runs)
    monkeypatch.setattr(mmmget, "select", select)
    monkeypatch.setattr(mmmget, "file", file)
    monkeypatch.setattr(mmmget._config, "bids_root", lambda root=None: tmp_path)
    state.cleaned = cleaned
    return state


def test_film_volumes_reads_each_run_through_mmmget(harness, fake_mmmget):
    out = harness.film_volumes(_rows(), fake_mmmget.cleaned)
    pd.testing.assert_frame_equal(out, _rows())
    calls = dict((k, v) for k, v in fake_mmmget.calls)
    assert calls["runs"]["include_excluded"] is True and calls["runs"]["task"] == "NATencoding"
    assert calls["select"] == {"trial_type": "movie", "buffer_s": harness.fm.BUFFER_S}
    assert calls["file"]["dataset"] == "derivatives/functional_space/cleaned_timeseries"
    assert calls["file"]["desc"] == harness.fm.REGIME and calls["file"]["suffix"] == "bold"


def test_film_volumes_refuses_an_excluded_run(harness, fake_mmmget):
    fake_mmmget.excluded = True
    with pytest.raises(RuntimeError, match="QC-excluded"):
        harness.film_volumes(_rows(), fake_mmmget.cleaned)


def test_film_volumes_refuses_a_run_mmmget_does_not_list(harness, fake_mmmget):
    fake_mmmget.runs = [("03", 1)]
    with pytest.raises(RuntimeError, match="not a NATencoding run"):
        harness.film_volumes(_rows(), fake_mmmget.cleaned)


# --- tb_betas: mmmget.betas(space="fsaverage6") ------------------------------------------------

def _trials():
    return pd.DataFrame({"session": ["ses-04", "ses-04", "ses-05"], "run": ["run-01", "run-02", "run-01"],
                         "onset": [9.0, 9.0, 13.5], "mmmId": ["1", "2", "1"], "pairId": [1.0, 2.0, np.nan],
                         "stimulus_id": ["img1", "img2", "img1"]})


@pytest.fixture
def fake_betas(monkeypatch, tmp_path):
    import mmmget

    state = SimpleNamespace(excluded=set(), trials=None, order=None, picked=None, kw=None)
    data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)

    def runs(**kw):
        return [SimpleNamespace(subject="01", session=s, task="TBencoding", run=r,
                                excluded=(s, r) in state.excluded, qc_decision=None)
                for s, r in (("04", 1), ("04", 2), ("05", 1), ("06", 1))]

    def betas(picked, **kw):
        state.picked, state.kw = picked, kw
        t = (state.trials if state.trials is not None else _trials()).copy()
        t.insert(0, "fit_trial", state.order if state.order is not None else np.arange(len(t)))
        t.insert(0, "arm", "enc")
        t.insert(0, "subject", "01")
        return SimpleNamespace(data=data, trials=t)

    monkeypatch.setattr(mmmget, "runs", runs)
    monkeypatch.setattr(mmmget, "betas", betas)
    monkeypatch.setattr(mmmget._config, "bids_root", lambda root=None: tmp_path)
    state.data = data
    return state


def test_tb_betas_read_the_trials_runs_through_mmmget(harness, fake_betas):
    out = harness.tb_betas("01", _trials(), pd.DataFrame(index=range(4)))
    np.testing.assert_array_equal(out, fake_betas.data)
    assert [(r.session, r.run) for r in fake_betas.picked] == [("04", 1), ("04", 2), ("05", 1)]
    assert fake_betas.kw["space"] == "fsaverage6" and fake_betas.kw["arm"] == "enc"
    assert fake_betas.kw["variant"] == harness.BETAS_VARIANT


def test_tb_betas_refuse_an_excluded_run(harness, fake_betas):
    fake_betas.excluded = {("04", 2)}
    with pytest.raises(RuntimeError, match="QC-excluded"):
        harness.tb_betas("01", _trials(), pd.DataFrame(index=range(4)))


def test_tb_betas_refuse_a_fitted_run_mmmget_does_not_list(harness, fake_betas):
    t = _trials()
    t.loc[2, "session"] = "ses-07"
    with pytest.raises(RuntimeError, match="does not list"):
        harness.tb_betas("01", t, pd.DataFrame(index=range(4)))


def test_tb_betas_refuse_a_trial_table_unlike_the_fits(harness, fake_betas):
    fake_betas.trials = _trials().assign(onset=[9.0, 9.0, 14.0])
    with pytest.raises(RuntimeError, match="differs from the fit's trial_info"):
        harness.tb_betas("01", _trials(), pd.DataFrame(index=range(4)))


def test_tb_betas_refuse_betas_out_of_fit_order(harness, fake_betas):
    fake_betas.order = np.array([1, 0, 2])
    with pytest.raises(RuntimeError, match="not in fit order"):
        harness.tb_betas("01", _trials(), pd.DataFrame(index=range(4)))


def test_tb_betas_refuse_a_grid_unlike_the_grayordinates(harness, fake_betas):
    with pytest.raises(RuntimeError, match="grayordinates"):
        harness.tb_betas("01", _trials(), pd.DataFrame(index=range(5)))


def test_same_trials_takes_numbers_to_1e_9_and_text_exactly(harness):
    a = _trials()
    assert harness._same_trials(a, a.assign(onset=a["onset"] + 1e-12))
    assert not harness._same_trials(a, a.assign(mmmId=["1", "2", "01"]))
    assert not harness._same_trials(a, a[a.columns[::-1]])
