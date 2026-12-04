"""The campaign passes the reviewed framing table to every viz2psy video cell,
and counts such a cell done only if it was framed as that table frames its
video: same stage-0 rule and frame source, same per-file box. The table's
sha256 is not compared, so a table that only gains rows leaves cells done.

Offline: no extractor runs. The driver is imported as a module, as in
test_stimfeat_verify.py.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stimfeat_campaign.py"


@pytest.fixture
def campaign(monkeypatch):
    spec = importlib.util.spec_from_file_location("stimfeat_campaign_framing", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


HEADER = ("path,size_bytes,width,height,sar,crop_left,crop_right,crop_top,crop_bottom,"
          "error\n")


def _row(path, crop=(1, 0, 92, 89), wh=(640, 480), sar=1.0, error=""):
    l, r, t, b = crop
    return f"{path},1,{wh[0]},{wh[1]},{sar},{l},{r},{t},{b},{error}\n"


def _write_table(tmp_path, name, rows, sha):
    t = tmp_path / name
    t.write_text(HEADER + "".join(rows))
    (tmp_path / f"{name}.json").write_text(json.dumps({"sha256": sha}))
    return t


@pytest.fixture
def table(tmp_path, monkeypatch):
    t = _write_table(tmp_path, "framing_table.csv", [_row(tmp_path / "Film_A.mov")], "c" * 64)
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(t))
    return t


def _cells(campaign, tmp_path):
    video = campaign.Unit(id="film-a", out_dir=tmp_path / "movies" / "film-a",
                          inputs=[str(tmp_path / "Film_A.mov")], extra=["--stimulus-id", "film-a"])
    frames = campaign.Source("movies", "frames", "viz2psy", "", True, "films", lambda: [video])
    images = campaign.Unit(id="all", out_dir=tmp_path / "movie_cues", inputs=["a.png", "b.png"])
    cues = campaign.Source("movies", "cue", "viz2psy", "", True, "cues", lambda: [images])
    return frames, video, cues, images


def test_video_cells_pass_the_table(campaign, table, tmp_path):
    frames, video, cues, images = _cells(campaign, tmp_path)
    cmd = campaign.command_for(frames, video, "clip")
    assert cmd[cmd.index("--framing-table") + 1] == str(table)
    assert "--framing-table" not in campaign.command_for(cues, images, "clip")


def test_empty_override_runs_without_a_table(campaign, tmp_path, monkeypatch):
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", "")
    frames, video, _, _ = _cells(campaign, tmp_path)
    assert "--framing-table" not in campaign.command_for(frames, video, "clip")


def test_default_table_is_configured(campaign, monkeypatch):
    monkeypatch.delenv("STIMFEAT_FRAMING_TABLE", raising=False)
    assert campaign.framing_table() is not None and campaign.framing_table().name.endswith(".csv")


def _sidecar(stem, extractor="viz2psy", type_="video", sha=None, crop=(1, 0, 92, 89),
             wh=(640, 480), sar=1.0, stage0="1", source="raw decode"):
    framing = {"frame_source": source}
    if sha:
        l, r, t, b = crop
        framing.update({"stage0": "framing table", "stage0_version": stage0,
                        "stored_wh": list(wh), "pixel_aspect": sar,
                        "crop": {"left": l, "right": r, "top": t, "bottom": b},
                        "framing_table_sha256": sha})
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".meta.json").write_text(json.dumps(
        {"extractor": extractor, "input": {"type": type_, "framing": framing}}))


def test_video_cell_done_only_when_its_box_matches(campaign, table, tmp_path):
    frames, video, _, _ = _cells(campaign, tmp_path)
    stem = campaign.stem_for(frames, video, "clip")
    assert not campaign.is_done(frames, video, "clip")  # no sidecar
    _sidecar(stem)  # extracted before the framing table
    assert not campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64)
    assert campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64, crop=(0, 0, 92, 89))  # one edge moved by a pixel
    assert not campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64, wh=(720, 480))  # a different stored size
    assert not campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64, sar=8 / 9)  # a different pixel aspect
    assert not campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64, stage0="0")  # an older stage-0 rule
    assert not campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64, source="cached jpeg")  # another frame source
    assert not campaign.is_done(frames, video, "clip")


def test_a_table_that_only_gains_rows_leaves_the_cell_done(campaign, table, tmp_path, monkeypatch):
    """The reason for per-file parity: a new table version (another corpus's
    videos appended, so a new sha256) must not re-extract unchanged cells."""
    frames, video, _, _ = _cells(campaign, tmp_path)
    stem = campaign.stem_for(frames, video, "clip")
    _sidecar(stem, sha="c" * 64)  # framed under the old table
    newer = _write_table(tmp_path, "framing_table_v2.csv",
                         [_row(tmp_path / "Film_A.mov"), _row(tmp_path / "other.mkv", crop=(0, 0, 0, 0))],
                         "e" * 64)
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(newer))
    assert campaign.is_done(frames, video, "clip")
    moved = _write_table(tmp_path, "framing_table_v3.csv",
                         [_row(tmp_path / "Film_A.mov", crop=(1, 0, 90, 89))], "f" * 64)
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(moved))
    assert not campaign.is_done(frames, video, "clip")


def test_video_without_a_usable_row_is_not_done(campaign, tmp_path, monkeypatch):
    frames, video, _, _ = _cells(campaign, tmp_path)
    stem = campaign.stem_for(frames, video, "clip")
    _sidecar(stem, sha="c" * 64)
    absent = _write_table(tmp_path, "t_absent.csv", [_row(tmp_path / "other.mkv")], "c" * 64)
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(absent))
    assert not campaign.is_done(frames, video, "clip")
    errored = _write_table(tmp_path, "t_err.csv", [_row(tmp_path / "Film_A.mov", error="decode failed")], "c" * 64)
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(errored))
    assert not campaign.is_done(frames, video, "clip")


def test_no_table_configured_needs_a_cell_framed_without_one(campaign, tmp_path, monkeypatch):
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", "")
    frames, video, _, _ = _cells(campaign, tmp_path)
    stem = campaign.stem_for(frames, video, "clip")
    _sidecar(stem)
    assert campaign.is_done(frames, video, "clip")
    _sidecar(stem, sha="c" * 64)
    assert not campaign.is_done(frames, video, "clip")


def test_table_without_parameter_record_is_refused(campaign, tmp_path, monkeypatch):
    frames, video, _, _ = _cells(campaign, tmp_path)
    t = tmp_path / "bare.csv"
    t.write_text(HEADER + _row(tmp_path / "Film_A.mov"))
    monkeypatch.setenv("STIMFEAT_FRAMING_TABLE", str(t))
    _sidecar(campaign.stem_for(frames, video, "clip"), sha="c" * 64)
    with pytest.raises(SystemExit, match="no parameter record"):
        campaign.is_done(frames, video, "clip")


def test_other_cells_need_only_a_sidecar(campaign, table, tmp_path):
    frames, video, cues, images = _cells(campaign, tmp_path)
    soundtrack = campaign.Source("movies", "audio", "aud2psy", "", True, "films", lambda: [video])
    _sidecar(campaign.stem_for(soundtrack, video, "loudness"), extractor="aud2psy")  # no framing
    assert campaign.is_done(soundtrack, video, "loudness")
    _sidecar(campaign.stem_for(cues, images, "clip"), type_="image_folder")
    assert campaign.is_done(cues, images, "clip")


def test_a_cell_below_a_psytwill_battery_floor_is_not_done(campaign, tmp_path):
    # battery 0.7: faces < viz2psy 0.21.0 is another detector under the same checkpoint
    battery = pytest.importorskip("psytwill.battery")
    if not hasattr(battery, "version_key"):
        pytest.skip("installed psytwill declares no battery floors (< 0.90.0)")
    images = campaign.Unit(id="all", out_dir=tmp_path / "shared1000", inputs=["a.png"])
    still = campaign.Source("shared1000", "image", "viz2psy", "", True, "stills", lambda: [images])
    stem = campaign.stem_for(still, images, "faces")
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = {"schema_version": "1.2", "extractor": "viz2psy", "input": {"type": "images"},
            "models": {"faces": {"checkpoint": "opencv_zoo/face_detection_yunet_2023mar"}}}
    for version, done in (("0.8.0", False), (None, False), ("0.21.0", True), ("0.24.0", True)):
        stem.with_suffix(".meta.json").write_text(json.dumps({**meta, "extractor_version": version}))
        assert campaign.is_done(still, images, "faces") is done, version
    # a model the battery does not admit is not judged by it
    stem = campaign.stem_for(still, images, "phonetics")
    stem.with_suffix(".meta.json").write_text(json.dumps(
        {"extractor": "aud2psy", "extractor_version": "0.1.0", "models": {"phonetics": {"speech_gate": "diarize"}}}))
    assert campaign.is_done(still, images, "phonetics")
