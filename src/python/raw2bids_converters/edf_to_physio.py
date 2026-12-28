#!/usr/bin/env python3
"""Convert EyeLink EDF files into BIDS _recording-eye_physio.tsv.gz files.

Handles files with conversion_type='edf_to_physio' from the inventory.
These are EyeLink eyetracking recordings from the free recall sessions
(encoding and retrieval), BIDS ses-19 to ses-28.

Requires: eyelinkio (pip install eyelinkio)

EDF naming: s{Subj}s{Sess}r{Run}{m|r}_YYYY_MM_DD_HH_MM.EDF
  m = encoding (memory), r = recall (retrieval)

Scanner triggers: Input value 255 in the EDF discrete event stream marks
each BOLD volume onset (every 1.5s = TR). These define the scan window
and provide StartTime alignment.

Output format:
  - _recording-eye_physio.tsv.gz: continuous eye position + pupil samples
    trimmed to the scan window (first trigger to last trigger).
    Always 3 columns (eye1_x_coordinate, eye1_y_coordinate, eye1_pupil_size),
    with gaze columns as n/a when calibration was lost.
    No header, tab-separated, gzipped.
  - _recording-eye_physio.json: sampling rate, start time relative to first
    BOLD volume, column names and units, the screen the gaze coordinates refer
    to, and the calibration that was in force when the scan started. All of it
    is read from the EDF; nothing is filled in when the EDF lacks it.

``--sidecar-only`` rewrites the JSON and leaves the TSV alone. The TSV holds
the same values either way, so that is enough to update files converted before
the screen and calibration fields existed.

Usage:
    python edf_to_physio.py <edf_file> [<output_physio_tsv_gz>] [--sidecar-only] [--dry-run]
"""

import argparse
import gzip
import json
import os
import re
import sys
from contextlib import contextmanager

import numpy as np

from common import (
    BIDS_ROOT, FR_SESSION_OFFSET,
    bids_sub, bids_ses_fr,
    write_json_sidecar,
)

# Trigger value for scanner volume onset in EyeLink input channel
TRIGGER_VALUE = 255


def parse_edf_filename(edf_path):
    """Extract subject, session, run, phase from EDF filename.

    Returns (subj, sess, run, phase) where phase is 'encoding' or 'retrieval'.
    """
    fname = os.path.basename(edf_path)

    # Standard: s#s#r#m_YYYY_MM_DD_HH_MM.EDF
    m = re.match(r"s(\d+)s(\d+)r(\d+)([mr])_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}\.EDF$", fname)
    if m:
        subj = int(m.group(1))
        sess = int(m.group(2))
        run = int(m.group(3))
        phase = "encoding" if m.group(4) == "m" else "retrieval"
        return subj, sess, run, phase

    # Missing suffix: s#s#r#_YYYY_MM_DD_HH_MM.EDF (infer from directory)
    m = re.match(r"s(\d+)s(\d+)r(\d+)_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}\.EDF$", fname)
    if m:
        subj = int(m.group(1))
        sess = int(m.group(2))
        run = int(m.group(3))
        phase = "encoding" if "/Encoding/" in edf_path or "/encoding/" in edf_path else "retrieval"
        return subj, sess, run, phase

    # Extra 's': s#s#s#r_YYYY_MM_DD_HH_MM.EDF
    m = re.match(r"s(\d+)s(\d+)s(\d+)[mr]?_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}\.EDF$", fname)
    if m:
        subj = int(m.group(1))
        sess = int(m.group(2))
        run = int(m.group(3))
        phase = "encoding" if "/Encoding/" in edf_path or "/encoding/" in edf_path else "retrieval"
        return subj, sess, run, phase

    raise ValueError(f"Cannot parse EDF filename: {fname}")


def extract_triggers(edf):
    """Extract scanner trigger times (seconds) from EDF discrete events.

    Returns array of trigger onset times (input value 255).
    """
    disc = edf.get("discrete", {})
    inputs = disc.get("inputs", np.array([]))
    if len(inputs) == 0:
        return np.array([])
    inp_times = np.array([x[0] for x in inputs])
    inp_vals = np.array([x[1] for x in inputs])
    return inp_times[inp_vals == TRIGGER_VALUE]


def _messages(edf):
    """The EDF's messages as ``(time_s, text)``, in recorded order."""
    out = []
    for item in edf.get("discrete", {}).get("messages", []):
        text = item[1]
        out.append((float(item[0]),
                    text.decode("latin-1") if isinstance(text, bytes) else str(text)))
    return out


def gaze_screen(messages):
    """``(width, height)`` of the screen the gaze coordinates refer to, in pixels.

    Read from the tracker's own GAZE_COORDS (DISPLAY_COORDS if absent), which
    gives the first and last pixel. This is the screen the tracker was told
    about; it need not match the resolution of the display. None if neither
    message is present.
    """
    for key in ("GAZE_COORDS", "DISPLAY_COORDS"):
        found = [m.group(1) for _, text in messages
                 for m in [re.match(key + r"\s+(.+)", text.strip())] if m]
        if found:
            left, top, right, bottom = (float(v) for v in found[-1].split()[:4])
            return int(round(right - left + 1)), int(round(bottom - top + 1))
    return None


def calibration_metadata(messages, before_s):
    """Calibration fields for the sidecar, from messages up to ``before_s``.

    ``CalibrationCount`` counts completed calibrations. The error fields come
    from the last validation, and only if it followed the last calibration: an
    older validation says nothing about the calibration in force. With no such
    validation the error fields are left out and ``CalibrationValidated`` is
    false.

    A recording may hold no calibration at all, because the tracker kept the one
    from an earlier recording in the session. The EDF then cannot say how good it
    was, so ``CalibrationValidated`` is left out too and a note says why.
    """
    count, cal_type, validation, points = 0, None, None, []
    for time_s, text in messages:
        if time_s > before_s:
            break
        text = text.strip()
        m = re.match(r"!CAL CALIBRATION (\S+)\s+\S+\s+\S+\s+(\S+)", text)
        if m:
            if m.group(2).upper() in ("FAILED", "ABORTED"):
                continue
            count, cal_type, validation, points = count + 1, m.group(1), None, []
            continue
        m = re.match(r"!CAL VALIDATION \S+\s+\S+\s+\S+\s+(\S+)\s+ERROR\s+"
                     r"([\d.]+)\s+avg\.\s+([\d.]+)\s+max", text)
        if m:
            validation, points = (float(m.group(2)), float(m.group(3))), []
            continue
        m = re.match(r"VALIDATE \S+ \S+ \d+\s+\S+\s+at\s+(-?\d+),(-?\d+)", text)
        if m and validation:
            points.append([int(m.group(1)), int(m.group(2))])

    meta = {"CalibrationCount": count}
    if not count:
        meta["CalibrationDescription"] = (
            "No calibration in this recording. The tracker used whichever calibration was "
            "already loaded, normally that of an earlier recording in the same session; "
            "see that recording's sidecar.")
        return meta
    meta["CalibrationType"] = cal_type
    meta["CalibrationValidated"] = validation is not None
    if validation:
        meta["AverageCalibrationError"], meta["MaximalCalibrationError"] = validation
        if points:
            meta["CalibrationUnit"] = "pixel"
            meta["CalibrationPosition"] = points
    return meta


def build_sidecar(edf, triggers, xpos, ypos, pupil):
    """The physio JSON for one recording. Samples are already cut to the scan window."""
    info = edf["info"]
    messages = _messages(edf)
    screen = gaze_screen(messages)

    eye_map = {"LEFT_EYE": "left", "RIGHT_EYE": "right"}
    eye_info = str(info.get("eye") or "").upper()

    seen = np.isfinite(xpos) & np.isfinite(ypos)
    pupil_kind = {"PUPIL_AREA": "area", "PUPIL_DIAMETER": "diameter"}.get(
        str(info.get("ps_units") or "").upper(), "size")
    where = ("Horizontal", "Vertical")
    grows = ("left to right", "top to bottom")
    gaze_columns = {
        f"eye1_{axis}_coordinate": {
            "LongName": f"Gaze position ({axis})",
            "Description": f"{where[i]} gaze position on the screen described in "
                           f"GazeScreen, increasing from {grows[i]}. n/a where the "
                           "tracker reported no gaze. Positions outside the screen are "
                           "kept as recorded and are not valid on-screen gaze.",
            "Units": "pixel",
        } for i, axis in enumerate("xy")
    }

    sidecar = {
        "SamplingFrequency": float(info["sfreq"]),
        # Data are trimmed to start at the first trigger, the first BOLD volume.
        "StartTime": 0.0,
        "Columns": list(gaze_columns) + ["eye1_pupil_size"],
        "Manufacturer": "SR Research",
        "ManufacturersModelName": "EyeLink",
        "EyeTrackingMethod": "video-based",
        "SampleCoordinateSystem": "gaze-on-screen",
        **gaze_columns,
        "eye1_pupil_size": {
            "LongName": "Pupil size",
            "Description": f"Pupil {pupil_kind} as reported by the tracker. "
                           "n/a where no pupil was found.",
            "Units": "arbitrary",
        },
    }
    if eye_info in eye_map:
        sidecar["RecordedEye"] = eye_map[eye_info]
    fractions = {"NoGazeFraction": round(float(1 - seen.mean()), 4) if len(seen) else None}
    if screen:
        width, height = screen
        sidecar["GazeScreen"] = {
            "Description": "Screen the tracker was configured with; gaze coordinates are "
                           "pixels of this screen, with 0,0 at the top left. It can differ "
                           "from the resolution of the display itself, and between "
                           "recordings.",
            "Resolution": [width, height],
            "Origin": ["top", "left"],
        }
        off = seen & ((xpos < 0) | (xpos > width - 1) | (ypos < 0) | (ypos > height - 1))
        fractions["OffScreenFraction"] = round(float(off.mean()), 4) if len(off) else None
    sidecar.update({k: v for k, v in fractions.items() if v is not None})
    sidecar.update(calibration_metadata(messages, before_s=float(triggers[0])))
    sidecar["ScanWindow"] = {
        "Description": "Data trimmed to scan window defined by scanner triggers (input=255). "
                       "First sample corresponds to first BOLD volume onset.",
        "FirstTriggerTime": round(float(triggers[0]), 3),
        "LastTriggerTime": round(float(triggers[-1]), 3),
        "NumTriggers": len(triggers),
    }
    return sidecar


@contextmanager
def _replacing(path):
    """Yield a temporary path beside ``path``; move it into place on success.

    An existing file is replaced, never opened for writing. Files in the BIDS
    tree can be hard-linked elsewhere (the collaborator share is a hard-link
    tree), and writing in place would change that copy too. A failed write
    leaves the old file as it was.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_tsv(output_tsv_gz, xpos, ypos, ps):
    """Write the three columns, missing values as n/a. Always 3 columns, no header."""
    data = np.column_stack([xpos, ypos, ps])

    # --- Missing data detection ---
    # Gaze missing: isnan (EyeLink reports NaN when gaze can't be computed)
    # Pupil missing: == 0 (pupil not detected, e.g. blinks or lost tracking)
    missing_mask = np.zeros(data.shape, dtype=bool)
    missing_mask[:, 0] = np.isnan(data[:, 0])   # x
    missing_mask[:, 1] = np.isnan(data[:, 1])   # y
    missing_mask[:, 2] = data[:, 2] == 0         # pupil

    # --- Format as strings ---
    data_str = np.empty(data.shape, dtype=object)
    for col in range(data.shape[1]):
        for row in range(data.shape[0]):
            if missing_mask[row, col]:
                data_str[row, col] = "n/a"
            else:
                data_str[row, col] = f"{data[row, col]:.4f}"

    # --- Write gzipped TSV (no header per BIDS physio spec) ---
    with _replacing(output_tsv_gz) as tmp, gzip.open(tmp, "wt") as f:
        for row in data_str:
            f.write("\t".join(row) + "\n")


def convert_file(edf_path, output_tsv_gz, dry_run=False, sidecar_only=False):
    """Convert an EDF file to BIDS physio TSV.GZ + JSON sidecar.

    The output is trimmed to the scan window defined by scanner triggers.
    StartTime is set to 0.0 (first sample = first trigger = first BOLD volume).
    Always outputs 3 columns: eye1_x_coordinate, eye1_y_coordinate,
    eye1_pupil_size. Missing gaze (isnan) and missing pupil (==0) are
    written as 'n/a'.

    Parameters
    ----------
    edf_path : str
        Path to the EDF file.
    output_tsv_gz : str
        Destination path for the physio TSV.GZ file.
    dry_run : bool
        If True, print what would be done without writing files.
    sidecar_only : bool
        If True, write the JSON and leave the TSV as it is. Refused when the
        TSV does not exist, so a sidecar never stands alone.

    Returns
    -------
    bool
        True if conversion succeeded.
    """
    subj, sess, run, phase = parse_edf_filename(edf_path)

    json_path = output_tsv_gz.replace("_physio.tsv.gz", "_physio.json")
    if sidecar_only and not os.path.exists(output_tsv_gz):
        print(f"  WARNING: no TSV at {output_tsv_gz}, not writing a sidecar alone",
              file=sys.stderr)
        return False

    if dry_run:
        if not sidecar_only:
            print(f"  [dry-run] Would convert EDF -> {output_tsv_gz}")
        print(f"  [dry-run] Would write JSON -> {json_path}")
        return True

    try:
        from eyelinkio import read_edf
    except ImportError:
        print("ERROR: eyelinkio not installed. Run: pip install eyelinkio",
              file=sys.stderr)
        return False

    # Read the EDF file
    edf = read_edf(edf_path)

    # Extract sample data
    # eyelinkio 0.3 returns samples as ndarray (n_fields, n_samples) with
    # field names in info["sample_fields"]. Earlier versions used a dict.
    raw_samples = edf["samples"]
    sfreq = edf["info"]["sfreq"]
    sample_fields = edf["info"].get("sample_fields", [])

    # Normalise to a dict keyed by field name
    if isinstance(raw_samples, np.ndarray):
        samples = {name: raw_samples[i] for i, name in enumerate(sample_fields)}
    elif isinstance(raw_samples, dict):
        samples = raw_samples
    else:
        print(f"  WARNING: Unexpected samples type {type(raw_samples)} in {edf_path}",
              file=sys.stderr)
        return False

    xpos = samples.get("xpos")
    ypos = samples.get("ypos")
    ps = samples.get("ps", samples.get("pupil_size"))

    if xpos is None or ypos is None or ps is None:
        print(f"  WARNING: Missing sample channels in {edf_path}", file=sys.stderr)
        return False

    n_total = len(xpos)

    # --- Extract triggers and define scan window ---
    triggers = extract_triggers(edf)
    if len(triggers) < 2:
        print(f"  WARNING: Only {len(triggers)} triggers in {edf_path}, "
              "cannot define scan window", file=sys.stderr)
        return False

    first_trig_s = triggers[0]
    last_trig_s = triggers[-1]
    first_i = max(0, min(int(first_trig_s * sfreq), n_total - 1))
    last_i = max(first_i, min(int(last_trig_s * sfreq), n_total - 1))

    # Trim to scan window
    xpos = xpos[first_i : last_i + 1]
    ypos = ypos[first_i : last_i + 1]
    ps = ps[first_i : last_i + 1]
    n_samples = len(xpos)

    if not sidecar_only:
        _write_tsv(output_tsv_gz, xpos, ypos, ps)
        print(f"  Wrote {n_samples} samples (scan window) -> {output_tsv_gz}")

    sidecar = build_sidecar(edf, triggers, xpos, ypos, ps)
    with _replacing(json_path) as tmp, open(tmp, "w") as f:
        json.dump(sidecar, f, indent=4)
        f.write("\n")
    print(f"  Wrote JSON -> {json_path}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert EyeLink EDF to BIDS physio TSV.GZ"
    )
    parser.add_argument("edf_file", help="Path to EDF file")
    parser.add_argument("output_tsv_gz", nargs="?", default=None,
                        help="Output physio TSV.GZ path (auto-generated if omitted)")
    parser.add_argument("--sidecar-only", action="store_true",
                        help="Rewrite the JSON and leave the TSV alone")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.output_tsv_gz is None:
        subj, sess, run, phase = parse_edf_filename(args.edf_file)
        sub = bids_sub(subj)
        ses = bids_ses_fr(sess)

        if phase == "encoding":
            fname = f"{sub}_{ses}_task-NATencoding_run-{run:02d}_recording-eye_physio.tsv.gz"
        else:
            fname = f"{sub}_{ses}_task-NATretrieval_recording-eye_physio.tsv.gz"

        output = os.path.join(BIDS_ROOT, sub, ses, "func", fname)
    else:
        output = args.output_tsv_gz

    print(f"Input: {args.edf_file}")
    print(f"Output: {output}")
    ok = convert_file(args.edf_file, output, dry_run=args.dry_run,
                      sidecar_only=args.sidecar_only)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
