"""One speech gate on every source: the campaign gates egemaps, speech_emotion
and phonetics by diarized speaker turns everywhere, isolated spoken words
included, and counts a speech-gated cell done only if its sidecar records that
gate. Word-audio units read their own stored turn table, in the batch path too.

Offline: no extractor runs. The driver is imported as a module, as in
test_stimfeat_framing.py.
"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stimfeat_campaign.py"


@pytest.fixture
def campaign():
    spec = importlib.util.spec_from_file_location("stimfeat_campaign_gate", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _word_audio(campaign, tmp_path, n=2):
    out = tmp_path / "twp1000" / "word_audio" / "voice"
    units = []
    for i in range(n):
        wav = tmp_path / f"word{i}.mp3"
        wav.write_bytes(b"")
        units.append(campaign.Unit(id=f"word{i}_voice", out_dir=out, inputs=[str(wav)],
                                   extra=["--stimulus-id", f"word{i}"]))
    src = campaign.Source("twp1000", "word_audio", "aud2psy", "", True, "words",
                          lambda: units, batch=True)
    return src, units


def _film_audio(campaign, tmp_path):
    unit = campaign.Unit(id="film-a", out_dir=tmp_path / "movies" / "film-a",
                         inputs=[str(tmp_path / "film-a.wav")], extra=["--stimulus-id", "film-a"])
    src = campaign.Source("movies", "audio", "aud2psy", "", True, "films", lambda: [unit])
    return src, unit


def _write(stem, models, version="0.24.0"):
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".meta.json").write_text(json.dumps(
        {"schema_version": "1.2", "extractor": "aud2psy", "extractor_version": version,
         "input": {"type": "audio"}, "models": models}))


@pytest.mark.parametrize("model", ["egemaps", "speech_emotion", "phonetics"])
def test_a_speech_gated_cell_is_done_only_under_the_diarize_gate(campaign, tmp_path, model):
    src, (unit, _) = _word_audio(campaign, tmp_path)
    stem = campaign.stem_for(src, unit, model)
    for entry, done in (({"speech_gate": "diarize"}, True),
                        ({"speech_gate": "silero"}, False),
                        ({}, False),            # before aud2psy 0.20.0: no gate recorded
                        (None, False)):         # the sidecar does not carry the model
        _write(stem, {model: entry} if entry is not None else {"loudness": {}})
        assert campaign.is_done(src, unit, model) is done, entry


def test_ungated_models_need_no_gate_field(campaign, tmp_path):
    src, (unit, _) = _word_audio(campaign, tmp_path)
    stem = campaign.stem_for(src, unit, "loudness")
    _write(stem, {"loudness": {}})
    assert campaign.is_done(src, unit, "loudness")


def test_word_audio_commands_read_their_own_turns_under_the_diarize_gate(campaign, tmp_path):
    src, (unit, _) = _word_audio(campaign, tmp_path)
    for model in ("egemaps", "speech_emotion", "phonetics"):
        cmd = campaign.command_for(src, unit, model)
        assert cmd[cmd.index("--speech-gate") + 1] == "diarize"
        assert "silero" not in cmd
        assert cmd[cmd.index("--speakers") + 1] == str(
            unit.out_dir / "word0_voice_diarize_speakers.csv")
    assert "--speech-gate" not in campaign.command_for(src, unit, "loudness")


def test_film_stored_tables_keep_their_names(campaign, tmp_path):
    src, unit = _film_audio(campaign, tmp_path)
    cmd = campaign.command_for(src, unit, "conversation")
    assert cmd[cmd.index("--speakers") + 1] == str(unit.out_dir / "diarize_speakers.csv")
    assert "--speech-gate" not in cmd       # conversation reads turns but is not gated
    cmd = campaign.command_for(src, unit, "speech_rate")
    assert cmd[cmd.index("--words") + 1] == str(unit.out_dir / "transcribe_transcript_words.csv")
    cmd = campaign.command_for(src, unit, "egemaps")
    assert cmd[cmd.index("--speech-gate") + 1] == "diarize"


def test_batch_manifest_names_each_files_turns(campaign, tmp_path, monkeypatch):
    src, units = _word_audio(campaign, tmp_path)
    monkeypatch.setattr(campaign, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "INPUT_DIR", tmp_path / "_inputs")
    seen = {}

    def fake_run(cmd, *a, **k):
        seen["cmd"] = cmd
        return argparse.Namespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", fake_run)
    args = argparse.Namespace(dry_run=False, no_verify=True)
    campaign._run_batch_group([(src, u, "egemaps") for u in units], args)

    cmd = seen["cmd"]
    assert cmd[cmd.index("--speech-gate") + 1] == "diarize"
    with open(cmd[cmd.index("--inputs-from") + 1], newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["speakers"] for r in rows] == [
        str(u.out_dir / f"{u.id}_diarize_speakers.csv") for u in units]
    assert [r["output"] for r in rows] == [
        str(campaign.stem_for(src, u, "egemaps").relative_to(tmp_path / "twp1000" / "word_audio"))
        for u in units]


def test_ungated_batch_manifest_has_no_turn_column(campaign, tmp_path, monkeypatch):
    src, units = _word_audio(campaign, tmp_path)
    monkeypatch.setattr(campaign, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "INPUT_DIR", tmp_path / "_inputs")
    seen = {}
    monkeypatch.setattr(campaign.subprocess, "run",
                        lambda cmd, *a, **k: seen.setdefault("cmd", cmd) and argparse.Namespace(returncode=0))
    campaign._run_batch_group([(src, u, "loudness") for u in units],
                              argparse.Namespace(dry_run=False, no_verify=True))
    cmd = seen["cmd"]
    assert "--speech-gate" not in cmd
    with open(cmd[cmd.index("--inputs-from") + 1], newline="") as f:
        assert list(csv.DictReader(f).fieldnames) == ["path", "stimulus_id", "output"]
