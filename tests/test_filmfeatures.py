"""filmfeatures: shots and pace on invented films."""

import json

import numpy as np
import pandas as pd
import pytest

from filmfeatures import write_set
from filmfeatures.editing import build, film_tables


def test_shots_tile_the_film():
    shots, _ = film_tables([4.2, 1.0], 10.3)
    assert shots.onset.tolist() == [0, 1.0, 4.2]
    assert shots.offset.tolist() == [1.0, 4.2, 10.3]
    assert shots.editing_shot_duration.sum() == pytest.approx(10.3)


def test_a_cut_on_a_grid_point_starts_that_row():
    _, f = film_tables([1.0, 1.2, 4.2], 6.0)
    assert f.time.tolist() == [i / 2 for i in range(12)]  # no row at the film's end
    assert f.editing_cuts.tolist() == [0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert f.shot_idx.tolist() == [0, 0, 1] + [2] * 6 + [3] * 3
    assert f.editing_time_since_cut[2] == 0
    assert f.editing_time_since_cut[3] == pytest.approx(0.3)


def test_cut_rate_is_even_at_the_ends():
    """One cut every 2 s is 30 a minute, with no dip where the window leaves the film."""
    _, f = film_tables(np.arange(1, 120, 2.0), 120.0)
    assert f.editing_cut_rate.between(24, 36).all()
    assert f.editing_cut_rate[120] == pytest.approx(30)


def test_a_film_with_no_cuts_is_one_shot():
    shots, f = film_tables([], 5.0)
    assert len(shots) == 1 and (f.editing_cut_rate == 0).all()


@pytest.mark.parametrize("cuts", [[0.0], [5.0], [2.0, 2.0]])
def test_impossible_cuts_are_refused(cuts):
    with pytest.raises(ValueError, match="inside the film"):
        film_tables(cuts, 5.0)


def test_build_uses_accepted_cuts_and_refuses_an_unsearched_film():
    cuts = pd.DataFrame({"corpus": ["c", "c", "c", "other"], "id": ["film-a", "film-a", "film-b", "film-a"],
                         "time": [1.0, 2.0, 1.5, 3.0], "classifier_accept": [True, False, False, True]})
    films = pd.DataFrame({"stimulus_id": ["film-a", "film-b"], "file_s": [5.0, 4.0]})
    out = build(cuts, films, "c")
    assert out["shots"].groupby("stimulus_id").size().to_dict() == {"film-a": 2, "film-b": 1}
    assert all(df.columns[0] == "stimulus_id" for df in out.values())
    assert out["films"].editing_n_cuts.tolist() == [1, 0]
    assert out["films"].editing_cut_rate.tolist() == [12, 0]
    assert out["films"].editing_n_rejected.tolist() == [1, 1]
    assert out["films"].editing_n_added.tolist() == [0, 0]
    films.loc[2] = ["film-c", 3.0]
    with pytest.raises(ValueError, match="film-c"):
        build(cuts, films, "c")


def test_added_cuts_must_be_rejected_candidates():
    cuts = pd.DataFrame({"corpus": ["c"] * 3, "id": ["film-a", "film-a", "film-b"],
                         "time": [1.0, 2.0, 1.5], "classifier_accept": [True, False, False]})
    films = pd.DataFrame({"stimulus_id": ["film-a", "film-b"], "file_s": [5.0, 4.0]})
    added = pd.DataFrame({"stimulus_id": ["film-a"], "time": [2.0]})
    out = build(cuts, films, "c", added)
    assert out["shots"].query("stimulus_id == 'film-a'").onset.tolist() == [0, 1.0, 2.0]
    assert out["films"].editing_n_cuts.tolist() == [2, 0]
    assert out["films"].editing_n_rejected.tolist() == [0, 1]
    assert out["films"].editing_n_added.tolist() == [1, 0]
    for bad in ([("film-a", 1.0)], [("film-a", 2.5)], [("film-b", 2.0)], [("film-a", 2.0)] * 2):
        with pytest.raises(ValueError, match="added cut"):
            build(cuts, films, "c", pd.DataFrame(bad, columns=["stimulus_id", "time"]))


def test_write_set_is_once_only_and_labelled(tmp_path):
    t = {"t": pd.DataFrame({"stimulus_id": ["film-a"]})}
    out = write_set(tmp_path, "s", "0.1.0", t, {"kind": "calculated"}, "none")
    meta = json.loads((out / "s.meta.json").read_text())
    assert meta["validation"] == "none" and meta["files"]["t.csv"]["rows"] == 1
    with pytest.raises(FileExistsError):
        write_set(tmp_path, "s", "0.1.0", t, {}, "none")
    with pytest.raises(ValueError, match="what was checked"):
        write_set(tmp_path, "s", "0.2.0", t, {}, "partial")
    with pytest.raises(FileNotFoundError):
        write_set(tmp_path / "absent", "s", "0.1.0", t, {}, "none")
    assert [p.name for p in (tmp_path / "s").iterdir()] == ["0.1.0"]
