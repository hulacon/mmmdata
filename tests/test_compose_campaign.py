"""scripts/tb_compose_campaign.py: the dataset switch (tb vs nat)."""

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tb_compose_campaign.py"


@pytest.fixture
def cc(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("compose_campaign_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)  # dataclasses look it up
    # the script inserts src/python at import; keep that out of the session's
    # sys.path (test_portability asserts a single entry)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec.loader.exec_module(mod)
    bids = tmp_path / "bids"
    func = bids / "sub-01" / "ses-01" / "func"
    func.mkdir(parents=True)
    for task, run in (("TBencoding", "01"), ("NATencoding", "01"), ("NATencoding", "02"),
                      ("NATretrieval", "01")):
        stem = f"sub-01_ses-01_task-{task}_run-{run}"
        (func / f"{stem}_events.tsv").write_text("onset\tduration\n")
        if run != "02":  # NATencoding run-02 has events but no BOLD
            (func / f"{stem}_bold.nii.gz").write_text("")
    monkeypatch.setattr(mod, "BIDS_ROOT", bids)
    monkeypatch.setattr(mod, "FEATURES_ROOT", tmp_path / "stimuli_features")
    return mod


def test_tb_is_the_default(cc):
    assert [r.task for r in cc.discover_runs()] == ["TBencoding"]


def test_nat_finds_naturalistic_encoding_runs_with_bold(cc, capsys):
    cc.use_dataset("nat")
    runs = cc.discover_runs()
    assert [(r.task, r.run) for r in runs] == [("NATencoding", "01")]
    assert "no BOLD beside" in capsys.readouterr().err
    assert runs[0].out_dir.parts[-4] == "nat"


def test_nat_reads_film_stores_without_comparability(cc):
    cc.use_dataset("nat")
    assert cc.comparability_path(Namespace(comparability=None, family=None)) is None
    with pytest.raises(SystemExit, match="takes no comparability"):
        cc.comparability_path(Namespace(comparability=Path("x.tsv"), family=None))
    (run,) = cc.discover_runs()
    cmd = cc.compose_cmd(run, [Path("movies_frames_features.parquet")], 2.0,
                         media=False, force=False, sparse=False, comparability=None)
    assert "--comparability" not in cmd and "--media" not in cmd
    assert cc.DEFAULT_STORES[0] == "movies_frames_features.parquet"


def test_tb_still_requires_its_comparability_table(cc):
    cc.use_dataset("tb")  # roots under tmp_path, where no table exists
    with pytest.raises(SystemExit, match="comparability table not found"):
        cc.comparability_path(Namespace(comparability=None, family=None))


def test_family_is_tb_only(cc):
    with pytest.raises(SystemExit, match="--family is for the tb dataset"):
        cc.main(["plan", "--dataset", "nat", "--family", "psytwill_space"])


def test_unknown_dataset(cc):
    with pytest.raises(SystemExit, match="unknown dataset"):
        cc.use_dataset("films")


def test_lead_out_puts_the_grid_end_on_the_scan_end(cc, monkeypatch):
    """Full-precision event times: last offset + lead-out (as passed) = scan end."""
    cc.use_dataset("nat")
    (run,) = cc.discover_runs()
    run.events.write_text("onset\tduration\n13.509463680995452\t1.97\n"
                          "695.5913613719894\t213.99095093600056\n")
    monkeypatch.setattr(cc.Run, "scan_end", lambda self: 942.0)
    passed = float(cc.lead_out_arg(run.lead_out()))
    assert abs(run.last_offset() + passed - 942.0) < 1e-6


def test_whole_ms_lead_out_is_unchanged(cc, monkeypatch):
    """A whole-ms last offset keeps its whole-ms lead-out (no recompose)."""
    (run,) = cc.discover_runs()
    run.events.write_text("onset\tduration\n9.0\t3.0\n285.0\t3.0\n")
    monkeypatch.setattr(cc.Run, "scan_end", lambda self: 303.0)
    assert run.lead_out() == 15.0 and cc.lead_out_arg(run.lead_out()) == "15"


def test_nat_refuses_the_untimed_transcript_store(cc):
    cc.use_dataset("nat")
    assert not any("transcript" in st for st in cc.DEFAULT_STORES)
    with pytest.raises(SystemExit, match="no word onsets"):
        cc.resolve_stores(["movies_transcript_words_features.parquet"])
