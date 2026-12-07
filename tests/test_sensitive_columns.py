"""Health columns stay out of the BIDS-root copies of sessions.tsv and
participants.tsv (DECIDED 2026-12-03); the source-side copies keep them."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sessions_bids_copy_drops_medications_and_pipeline_columns():
    gen = _load("generate_sessions_tsv")
    df = pd.DataFrame({
        "session_id": ["ses-01", "ses-02", "ses-31"],
        "acq_time": ["YYYY-MM-DD"] * 3,
        "medications": ["n/a", "Yes", "n/a"],
        "sleep_hours": ["7", "6", "8"],
        "scan_note": ["", "motion run 2", ""],
        **{c: [""] * 3 for c in gen.PIPELINE_COLS},
    })
    out = gen.bids_copy(df, {"ses-01", "ses-02"})
    assert "medications" not in out.columns
    assert not set(gen.PIPELINE_COLS) & set(out.columns)
    assert list(out.columns) == ["session_id", "acq_time", "sleep_hours", "scan_note"]
    assert list(out.session_id) == ["ses-01", "ses-02"]
    assert "medications" in df.columns                     # source-side frame untouched


def test_participants_bids_table_and_sidecar_drop_health_columns():
    gen = _load("generate_phenotype")
    df = pd.DataFrame({"participant_id": ["sub-01"], "age": [30], "psychiatric_history": ["no"],
                       "current_medications": ["yes"], "medication_list": ["drug"]})
    sidecar = {c: {"Description": c} for c in df.columns if c != "participant_id"}
    bids_df, bids_sidecar = gen.split_sensitive(df, sidecar)
    assert list(bids_df.columns) == ["participant_id", "age"]
    assert set(bids_sidecar) == {"age"}
    assert set(gen.SENSITIVE_COLS) <= set(df.columns)      # full table untouched


def _notes(gen, tmp_path, *rows):
    path = tmp_path / "session_note_redactions.tsv"
    path.write_text("\n".join("\t".join(r) for r in (gen.REDACTION_COLS, *rows)) + "\n")
    return gen.load_note_redactions(path)


def test_note_redaction_replaces_the_span_and_leaves_the_source_frame(tmp_path):
    gen = _load("generate_sessions_tsv")
    df = pd.DataFrame({"session_id": ["ses-01", "ses-02"],
                       "scan_note": ["AB restarted run 2", "AB was here"]})
    spec = _notes(gen, tmp_path, ("sub-01", "ses-01", "scan_note", "AB", "operator"),
                  ("sub-02", "ses-02", "scan_note", "AB", "operator"))
    out = gen.redact_notes(df, "sub-01", spec)
    assert list(out.scan_note) == ["operator restarted run 2", "AB was here"]
    assert df.scan_note[0] == "AB restarted run 2"


def test_note_redaction_fails_loudly(tmp_path):
    gen = _load("generate_sessions_tsv")
    df = pd.DataFrame({"session_id": ["ses-01"], "scan_note": ["fine"]})
    with pytest.raises(SystemExit, match="not found"):
        gen.load_note_redactions(tmp_path / "absent.tsv")
    with pytest.raises(SystemExit, match="span not found"):
        gen.redact_notes(df, "sub-01", _notes(gen, tmp_path, ("sub-01", "ses-01", "scan_note", "AB", "")))
    with pytest.raises(SystemExit, match="not a note column"):
        _notes(gen, tmp_path, ("sub-01", "ses-01", "session_id", "ses", ""))
