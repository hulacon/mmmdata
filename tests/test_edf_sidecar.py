"""The eye-tracking sidecar says how to read the gaze columns.

Every value comes from the EDF. A recording that lacks one (no validation, no
screen message) gets no invented value.
"""

import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTERS = REPO_ROOT / "src" / "python" / "raw2bids_converters"
if str(CONVERTERS) not in sys.path:
    sys.path.insert(0, str(CONVERTERS))

from raw2bids_converters import edf_to_physio, run_all  # noqa: E402

CAL = b"!CAL CALIBRATION HV5 L LEFT    GOOD "
VAL = b"!CAL VALIDATION HV5 L LEFT  GOOD ERROR 0.50 avg. 0.90 max  OFFSET 0.10 deg. 1.0,2.0 pix."
POINT = b"VALIDATE L POINT 0  LEFT  at 480,270  OFFSET 0.10 deg.  1.0,2.0 pix."
SCREEN = b"GAZE_COORDS 0.00 0.00 959.00 539.00"


def _edf(messages, xpos=None, eye="LEFT_EYE"):
    """100 Hz, 10 s, triggers at 2, 3.5 and 5 s."""
    n = 1000
    x = np.full(n, 480.0) if xpos is None else np.asarray(xpos, float)
    return {
        "info": {"sfreq": 100.0, "sample_fields": ["xpos", "ypos", "ps"], "eye": eye,
                 "ps_units": "PUPIL_AREA"},
        "samples": np.vstack([x, np.full(n, 270.0), np.full(n, 900.0)]),
        "discrete": {"messages": [(m if isinstance(m, tuple) else (0.0, m)) for m in messages],
                     "inputs": [(0.0, 254.0), (2.0, 255.0), (3.5, 255.0), (5.0, 255.0)]},
    }


@pytest.fixture
def convert(tmp_path, monkeypatch):
    def run(edf, **kw):
        monkeypatch.setitem(sys.modules, "eyelinkio",
                            types.SimpleNamespace(read_edf=lambda path: edf))
        out = tmp_path / "func" / "x_recording-eye_physio.tsv.gz"
        ok = edf_to_physio.convert_file("s1s1r1m_2000_01_01_00_00.EDF", str(out), **kw)
        side = Path(str(out).replace(".tsv.gz", ".json"))
        return ok, out, json.loads(side.read_text()) if side.exists() else None
    return run


def test_sidecar_describes_the_coordinates(convert):
    ok, out, side = convert(_edf([CAL, VAL, POINT, SCREEN]))
    assert ok
    assert side["GazeScreen"]["Resolution"] == [960, 540]
    assert side["GazeScreen"]["Origin"] == ["top", "left"]
    assert side["SampleCoordinateSystem"] == "gaze-on-screen"
    assert side["RecordedEye"] == "left"
    for column in side["Columns"]:
        assert side[column]["Units"] and side[column]["Description"]
    assert side["eye1_x_coordinate"]["Units"] == "pixel"
    assert "area" in side["eye1_pupil_size"]["Description"]
    with gzip.open(out, "rt") as f:
        assert len(f.readline().split("\t")) == len(side["Columns"])


def test_screen_is_read_from_each_recording(convert):
    side = convert(_edf([b"DISPLAY_COORDS  0 0 1439 899"]))[2]
    assert side["GazeScreen"]["Resolution"] == [1440, 900]


def test_no_screen_message_means_no_screen(convert):
    side = convert(_edf([CAL]))[2]
    assert "GazeScreen" not in side and "OffScreenFraction" not in side


def test_validated_calibration(convert):
    side = convert(_edf([CAL, VAL, POINT, SCREEN]))[2]
    assert side["CalibrationValidated"] is True
    assert (side["AverageCalibrationError"], side["MaximalCalibrationError"]) == (0.5, 0.9)
    assert side["CalibrationCount"] == 1 and side["CalibrationType"] == "HV5"
    assert side["CalibrationPosition"] == [[480, 270]] and side["CalibrationUnit"] == "pixel"


@pytest.mark.parametrize("messages", [
    [CAL, SCREEN],                     # never validated
    [CAL, VAL, POINT, CAL, SCREEN],    # recalibrated after the validation
    [CAL, SCREEN, (4.0, VAL)],         # validated only after the scan started
])
def test_error_is_left_out_without_a_current_validation(convert, messages):
    side = convert(_edf(messages))[2]
    assert side["CalibrationValidated"] is False
    assert not {"AverageCalibrationError", "MaximalCalibrationError",
                "CalibrationPosition"} & set(side)


def test_recording_without_a_calibration_does_not_claim_one_failed_validation(convert):
    side = convert(_edf([SCREEN]))[2]
    assert side["CalibrationCount"] == 0
    assert "earlier recording" in side["CalibrationDescription"]
    assert not {"CalibrationValidated", "CalibrationType", "AverageCalibrationError"} & set(side)


def test_failed_calibration_is_not_counted(convert):
    side = convert(_edf([b"!CAL CALIBRATION HV5 L LEFT    FAILED", CAL, VAL]))[2]
    assert side["CalibrationCount"] == 1


def test_missing_and_off_screen_fractions(convert):
    # The scan window is samples 200..500, 301 samples.
    x = np.full(1000, 480.0)
    x[200:260] = np.nan
    x[300:330] = 1200.0
    x[0:100] = 5000.0   # before the scan: must not count
    side = convert(_edf([SCREEN], xpos=x))[2]
    assert side["NoGazeFraction"] == pytest.approx(60 / 301, abs=1e-3)
    assert side["OffScreenFraction"] == pytest.approx(30 / 301, abs=1e-3)


def test_sidecar_only_leaves_the_tsv_alone(convert):
    _, out, _ = convert(_edf([CAL]))
    before = out.read_bytes()
    ok, out, side = convert(_edf([CAL, VAL, SCREEN], xpos=np.zeros(1000)), sidecar_only=True)
    assert ok and out.read_bytes() == before
    assert side["CalibrationValidated"] is True


def test_a_hard_linked_copy_is_not_changed(convert, tmp_path):
    _, out, _ = convert(_edf([CAL]))
    side = Path(str(out).replace(".tsv.gz", ".json"))
    copies = {}
    for f in (out, side):
        copy = tmp_path / f"shared_{f.name}"
        copy.hardlink_to(f)
        copies[copy] = copy.read_bytes()
    convert(_edf([CAL, VAL, SCREEN], xpos=np.zeros(1000)))
    assert all(copy.read_bytes() == before for copy, before in copies.items())
    assert json.loads(side.read_text())["CalibrationValidated"] is True
    assert sorted(p.name for p in out.parent.iterdir()) == sorted([out.name, side.name])


def test_a_failed_write_keeps_the_old_file(convert, monkeypatch):
    _, out, before = convert(_edf([CAL]))

    def broken(*args, **kw):
        args[1].write("{")
        raise OSError("disk full")
    monkeypatch.setattr(edf_to_physio.json, "dump", broken)
    with pytest.raises(OSError):
        convert(_edf([CAL, VAL]), sidecar_only=True)
    side = Path(str(out).replace(".tsv.gz", ".json"))
    assert json.loads(side.read_text()) == before
    assert len(list(out.parent.iterdir())) == 2


def test_sidecar_only_refuses_without_a_tsv(convert):
    ok, out, side = convert(_edf([CAL]), sidecar_only=True)
    assert not ok and side is None and not out.exists()


def test_batch_option_runs_only_the_eye_tracking_rows(monkeypatch):
    rows = [{"source_file": s, "bids_destination": f"sub-##/{s}", "conversion_type": c}
            for s, c in (("a.EDF", "edf_to_physio"), ("b.csv", "psychopy_encoding"))]
    seen = []
    monkeypatch.setattr(run_all, "load_inventory", lambda: rows)
    monkeypatch.setattr(run_all.edf_to_physio, "convert_file",
                        lambda src, dest, **kw: seen.append((Path(src).name, kw)) or True)
    assert run_all.main(["--eye-sidecars-only"]) == 0
    assert seen == [("a.EDF", {"dry_run": False, "sidecar_only": True})]
    with pytest.raises(SystemExit):
        run_all.main(["--eye-sidecars-only", "--tasks", "psychopy_encoding"])
