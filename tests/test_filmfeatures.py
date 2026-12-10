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


# ---------------------------------------------------------------- causal links and release
from filmfeatures import causal, release  # noqa: E402
from filmfeatures.editing import LABELS as EDITING_LABELS  # noqa: E402


def _key():
    return pd.DataFrame({"stimulus_id": ["film-a"] * 3 + ["film-b"] * 2, "level": "segc",
                         "event": [1, 2, 3, 1, 2], "onset": [0, 5, 9, 0, 4], "offset": [5, 9, 12, 4, 8]})


def _pairs(rows):
    return pd.DataFrame(rows, columns=["event_A_number", "event_B_number", "rating"])


def test_causal_tables_count_each_pair_once_and_leave_flat_films_without_z():
    runs = [{("film-a", "segc"): _pairs([(1, 3, 6), (3, 1, 8), (2, 2, 5)]), ("film-b", "segc"): _pairs([(1, 2, 5)])},
            {("film-a", "segc"): _pairs([(1, 3, 7), (1, 2, 5)]), ("film-b", "segc"): _pairs([(1, 2, 9)])}]
    dropped = {}
    t = causal.tables(_key(), runs, dropped)
    assert dropped == {"segc": {"self_pairs": 1, "repeated_pairs": 1}}
    links = t["links_segc"].set_index(["stimulus_id", "causal_event_a", "causal_event_b"])
    assert links.loc[("film-a", 1, 3)].tolist() == [2, 7.5]  # run 1 at its higher rating, 8; run 2 at 7
    assert links.loc[("film-a", 1, 2)].tolist() == [1, 5.0]
    ev = t["events_segc"]
    a = ev[ev.stimulus_id == "film-a"]
    assert a.causal_degree.tolist() == [1.5, 0.5, 1.0]
    assert a.causal_weighted_degree.tolist() == [10.0, 2.5, 7.5]
    assert a.causal_degree_z.notna().all()
    assert ev[ev.stimulus_id == "film-b"].causal_degree_z.isna().all()  # every event has degree 1
    with pytest.raises(ValueError, match="not two events"):
        causal.tables(_key(), [{("film-a", "segc"): _pairs([(1, 4, 5)]), ("film-b", "segc"): _pairs([])}])


def _tree(tmp_path):
    stage, dest = tmp_path / "staging", tmp_path / "stimuli_features" / "movies"
    stage.mkdir()
    for f in ("film-a", "film-b"):
        (dest / f).mkdir(parents=True)
    (dest.parent / "dataset_description.json").write_text(json.dumps({"Name": "x", "GeneratedBy": [{"Name": "viz2psy"}]}))
    return stage, dest


def _stage_editing(stage, version, with_films=True):
    shots, frames = [], []
    for f, cuts, length in (("film-a", [2.0], 4.0), ("film-b", [], 3.0)):
        s, fr = film_tables(cuts, length)
        shots.append(s.assign(stimulus_id=f))
        frames.append(fr.assign(stimulus_id=f))
    t = {"shots": pd.concat(shots), "frames": pd.concat(frames)}
    if with_films:
        t["films"] = pd.DataFrame({"stimulus_id": ["film-a", "film-b"], "editing_n_cuts": [1, 0]})
    write_set(stage, "film-editing", version, t, {"labels": EDITING_LABELS}, "none")


def test_release_places_by_grain_and_records_the_set(tmp_path):
    stage, dest = _tree(tmp_path)
    _stage_editing(stage, "0.0.1")
    release.release("film-editing", "0.0.1", stage, dest, {"record": "here"})
    per = pd.read_csv(dest / "film-a" / "editing.csv")
    assert {"stimulus_id", "time", "editing_shot_idx"} <= set(per.columns) and "shot_idx" not in per.columns
    side = json.loads((dest / "film-a" / "editing.meta.json").read_text())
    assert side["validation"]["label"] == "none" and side["set"]["version"] == "0.0.1"
    cols = side["models"]["editing"]["labels"]["columns"]
    assert cols["editing_cut_rate"]["window_sec"] == 30.0 and cols["editing_cut_rate"]["window_align"] == "centred"
    assert cols["editing_shot_idx"]["derived_from"] is None  # bookkeeping drops the default's parent
    flat = json.loads((dest / "editing.meta.json").read_text())
    assert set(flat["output"]) == {"shots", "films"}
    whole = json.loads((dest / "film-editing.meta.json").read_text())
    assert set(whole["output"]) == {"film-a/editing.csv", "film-a/editing.meta.json", "film-b/editing.csv",
                                    "film-b/editing.meta.json", "editing_shots.csv", "editing_films.csv",
                                    "editing.meta.json"}
    names = [g["Name"] for g in json.loads((dest.parent / "dataset_description.json").read_text())["GeneratedBy"]]
    assert names == ["viz2psy", "mmmdata filmfeatures"]
    with pytest.raises(FileExistsError, match="already released"):
        release.release("film-editing", "0.0.1", stage, dest, {})
    _stage_editing(stage, "0.0.2", with_films=False)
    release.release("film-editing", "0.0.2", stage, dest, {})
    assert not (dest / "editing_films.csv").exists()  # the new version has no films table
    assert json.loads((dest / "film-editing.meta.json").read_text())["set"]["version"] == "0.0.2"


def test_release_refuses_another_producers_file_and_dry_run_writes_nothing(tmp_path, capsys):
    stage, dest = _tree(tmp_path)
    _stage_editing(stage, "0.0.1")
    before = sorted(p.relative_to(dest) for p in dest.rglob("*"))
    release.release("film-editing", "0.0.1", stage, dest, {}, dry_run=True)
    assert "film-editing 0.0.1" in capsys.readouterr().out
    assert sorted(p.relative_to(dest) for p in dest.rglob("*")) == before
    (dest / "film-a" / "editing.csv").write_text("stimulus_id,time\n")
    with pytest.raises(FileExistsError, match="not this set's"):
        release.release("film-editing", "0.0.1", stage, dest, {})


def test_release_carries_native_files_and_the_rating_model(tmp_path):
    stage, dest = _tree(tmp_path)
    runs = [{("film-a", "segc"): _pairs([(1, 3, 6)]), ("film-b", "segc"): _pairs([(1, 2, 5)])}]
    book = tmp_path / "film-a_segc_causal-x.xlsx"
    book.write_bytes(b"not really a workbook")
    t = causal.tables(_key(), runs)
    meta = {"labels": {k: causal.LABELS[k.split("_")[0]] for k in t}, "model": {"checkpoint": "some-model", "prompt": {"id": "p", "sha256": "0"}},
            "native_outputs": [{"path": "_native/narraters/", "format": "xlsx", "tool": "narRaters",
                                "tool_version": "9.9", "licence": "L"}]}
    write_set(stage, "causal-links", "0.1.0", t, meta, "provisional",
              native={"narraters/rep1/film-a_segc_causal-x.xlsx": book})
    release.release("causal-links", "0.1.0", stage, dest, {})
    assert (dest / "_native/narraters/rep1/film-a_segc_causal-x.xlsx").read_bytes() == book.read_bytes()
    side = json.loads((dest / "causal.meta.json").read_text())
    m = side["models"]["causal"]
    assert m["checkpoint"] == "some-model" and m["prompt"]["id"] == "p"
    assert m["labels"]["default"]["derived_from"] == "some-model"
    assert set(m["nulls"]) == {"causal_degree_z", "causal_weighted_degree_z"}
    assert side["validation"]["label"] == "provisional"
    gb = {g["Name"]: g for g in json.loads((dest.parent / "dataset_description.json").read_text())["GeneratedBy"]}
    assert gb["narRaters"]["Version"] == "9.9"


def test_withdraw_removes_the_set_and_only_its_own_credits(tmp_path):
    stage, dest = _tree(tmp_path)
    _stage_editing(stage, "0.0.1")
    release.release("film-editing", "0.0.1", stage, dest, {})
    runs = [{("film-a", "segc"): _pairs([(1, 3, 6)]), ("film-b", "segc"): _pairs([(1, 2, 5)])}]
    book = tmp_path / "w.xlsx"
    book.write_bytes(b"x")
    t = causal.tables(_key(), runs)
    meta = {"labels": {k: causal.LABELS[k.split("_")[0]] for k in t}, "model": {"checkpoint": "m"},
            "native_outputs": [{"path": "_native/narraters/", "format": "xlsx", "tool": "narRaters",
                                "tool_version": "1", "licence": "L"}]}
    write_set(stage, "causal-links", "0.1.0", t, meta, "provisional", native={"narraters/rep1/w.xlsx": book})
    release.release("causal-links", "0.1.0", stage, dest, {})
    with pytest.raises(ValueError, match="not 0.2.0"):
        release.withdraw("causal-links", "0.2.0", dest)
    release.withdraw("causal-links", "0.1.0", dest, dry_run=True)
    assert (dest / "causal-links.meta.json").exists()
    release.withdraw("causal-links", "0.1.0", dest)
    assert not list(dest.glob("causal*")) and not any((dest / "_native").iterdir())
    names = [g["Name"] for g in json.loads((dest.parent / "dataset_description.json").read_text())["GeneratedBy"]]
    assert names == ["viz2psy", "mmmdata filmfeatures"]  # film-editing still needs the filmfeatures entry
    assert (dest / "film-a" / "editing.csv").exists() and (stage / "causal-links" / "0.1.0").is_dir()
    with pytest.raises(FileNotFoundError):
        release.withdraw("causal-links", "0.1.0", dest)
