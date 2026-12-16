"""MRIQC's two output formats, and the one switch for which tree readers use.

``<stem>.json`` up to 24.x, ``<stem>+iqms.parquet`` with a ``+iqms.json`` sidecar
from 26.0. Both are read; a table that would mix them, or come back empty over
output nobody can read, is an error.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from neuroimaging import constants, qc

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
V24 = "24.1.0.dev0+gabc.d20240826"


def write_24(folder, stem, version=V24, **iqms):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.json"
    path.write_text(json.dumps({**iqms, "bids_meta": {}, "provenance": {"version": version}}))
    return path


def write_26(folder, stem, version="26.1.1", **iqms):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}+iqms.parquet"
    pd.DataFrame([iqms]).to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(
        {"mriqc_version": version, "bids_meta": {}, "provenance": {}, "columns": []}))
    return path


WRITERS = {"24": write_24, "26": write_26}


@pytest.fixture(params=sorted(WRITERS))
def write(request):
    return WRITERS[request.param]


def func(root, ses="01"):
    return root / "sub-01" / f"ses-{ses}" / "func"


def dwi(root):
    return root / "sub-01" / "ses-01" / "dwi"


class TestBothFormatsRead:

    def test_same_table(self, tmp_path):
        tables = []
        for name, writer in WRITERS.items():
            root = tmp_path / name
            for run, snr in (("01", 40.0), ("02", 42.0)):
                writer(func(root), f"sub-01_ses-01_task-x_run-{run}_bold", tsnr=snr, fd_num=3)
            tables.append(qc.get_iqm_table(root, "bold", metrics=["tsnr", "fd_num"]))
        assert tables[0] == tables[1]
        assert [r["tsnr"] for r in tables[0]] == [40.0, 42.0]
        assert tables[0][0]["run"] == "01" and tables[0][0]["suffix"] == "bold"

    def test_values_survive_json(self, tmp_path):
        # The MCP tools dump these with default=str: a numpy scalar would reach
        # the caller as a string, and NaN as invalid JSON.
        write_26(func(tmp_path), "sub-01_ses-01_task-x_bold", fd_num=3, tsnr=float("nan"))
        row = qc.get_iqm_table(tmp_path, "bold", metrics=["fd_num", "tsnr"])[0]
        assert json.loads(json.dumps(row, default=str))["fd_num"] == 3
        assert row["tsnr"] is None

    def test_every_reader(self, tmp_path, bids_root, fmriprep_dir, write):
        root = tmp_path / "mriqc"
        for sub in ("01", "02"):
            for ses in ("01", "02"):
                for run in ("01", "02"):
                    write(root / f"sub-{sub}" / f"ses-{ses}" / "func",
                          f"sub-{sub}_ses-{ses}_task-encoding_run-{run}_bold",
                          tsnr=30.0 + int(run), fd_mean=0.1)
        assert qc.aggregate_iqms(root, "bold")["groups"]["01"]["n_runs"] == 4
        assert qc.detect_outliers(root, "bold")["n_runs_checked"] == 8
        status = qc.processing_status(bids_root, root, fmriprep_dir)
        assert status["totals"]["pct_mriqc_complete"] == 100.0
        detail = qc.run_details(root, fmriprep_dir, "01", "01", "encoding", "02")
        assert detail["mriqc_iqms"]["tsnr"] == 32.0
        assert detail["fmriprep_motion"]

    def test_dashboard(self, tmp_path, write):
        from neuroimaging.qc_dashboard import generate_dashboard
        root = tmp_path / "mriqc"
        write(func(root), "sub-01_ses-01_task-x_run-01_bold", tsnr=47.25)
        html = Path(generate_dashboard(root, save_path=tmp_path / "d.html")).read_text()
        assert "47.2" in html


class TestLoudErrors:

    def test_mixed_tree(self, tmp_path):
        write_24(func(tmp_path), "sub-01_ses-01_task-x_run-01_bold", tsnr=1.0)
        write_26(func(tmp_path, "02"), "sub-01_ses-02_task-x_run-01_bold", tsnr=2.0)
        for call in (qc.get_iqm_table, qc.aggregate_iqms, qc.detect_outliers):
            with pytest.raises(qc.MriqcFormatError, match="mixes two MRIQC versions"):
                call(tmp_path, "bold")

    def test_processing_status_sees_a_tree_mixed_by_subject(self, tmp_path, bids_root):
        root = tmp_path / "mriqc"
        write_24(func(root), "sub-01_ses-01_task-encoding_run-01_bold", tsnr=1.0)
        write_26(root / "sub-02" / "ses-01" / "func",
                 "sub-02_ses-01_task-encoding_run-01_bold", tsnr=2.0)
        with pytest.raises(qc.MriqcFormatError):
            qc.processing_status(bids_root, root, root, pipeline="mriqc")

    @pytest.mark.parametrize("leftover", [
        "sub-01/ses-01/func/sub-01_ses-01_task-x_bold+iqms.feather",
        "sub-01/ses-01/func/sub-01_ses-01_task-x_bold+iqms.json",
        "sub-01_ses-01_task-x_bold.html",
    ])
    def test_output_in_no_format_read_here(self, tmp_path, leftover):
        path = tmp_path / leftover
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        with pytest.raises(qc.MriqcFormatError, match="no metrics file"):
            qc.get_iqm_table(tmp_path, "bold")
        # A selection MRIQC wrote nothing for is a true empty.
        assert qc.get_iqm_table(tmp_path, "bold", session="02") == []
        assert qc.get_iqm_table(tmp_path, "T1w") == []

    def test_no_tree_names_the_switch(self, tmp_path, fmriprep_dir):
        with pytest.raises(FileNotFoundError, match="DEFAULT_MRIQC"):
            qc.get_iqm_table(tmp_path / "gone", "bold")
        # One missing source must not cost the other.
        detail = qc.run_details(tmp_path / "gone", fmriprep_dir, "01", "01", "encoding", "01")
        assert detail["mriqc_iqms"] is None and "DEFAULT_MRIQC" in detail["mriqc_note"]
        assert detail["fmriprep_motion"]

    def test_processing_status_without_a_tree_says_so(self, tmp_path, bids_root):
        status = qc.processing_status(bids_root, tmp_path / "gone", tmp_path, pipeline="mriqc")
        assert status["totals"]["n_mriqc_bold"] == 0
        assert "DEFAULT_MRIQC" in status["totals"]["mriqc_note"]

    def test_parquet_without_its_sidecar(self, tmp_path):
        write_26(func(tmp_path), "sub-01_ses-01_task-x_bold", tsnr=1.0).with_suffix(".json").unlink()
        with pytest.raises(qc.MriqcFormatError, match="sidecar"):
            qc.get_iqm_table(tmp_path, "bold")


class TestDiffusionByVersion:

    IQMS = {"ndc": 0.9, "fd_mean": 17.0, "snr_cc_shell0": 8.0, "snr_cc_shell1_worst": 4.0,
            "snr_cc_shell2_worst": 3.0, "snr_cc_shell3_worst": 2.0}

    @pytest.mark.parametrize("writer, version, shell1, ndc", [
        (write_24, V24, False, False),
        (write_26, "26.0.0", False, True),   # ndc fixed, shells not yet
        (write_26, "26.1.0", False, True),
        (write_26, "26.1.1", True, True),
    ])
    def test_defaults_and_invalid_rules(self, tmp_path, writer, version, shell1, ndc):
        path = writer(dwi(tmp_path), "sub-01_ses-01_dir-AP_dwi", version=version, **self.IQMS)
        row = qc.get_iqm_table(tmp_path, "dwi")[0]
        assert ("snr_cc_shell1_worst" in row) is shell1
        assert row["snr_cc_shell3_worst"] == 2.0
        assert "ndc" not in row  # readable from 26.0, never a default
        loaded = qc.load_iqms(path)
        assert loaded["mriqc_version"] == version
        assert ("ndc" in loaded["iqms"]) is ndc
        assert "fd_mean" not in loaded["iqms"]
        if ndc:
            assert qc.get_iqm_table(tmp_path, "dwi", metrics=["ndc"])[0]["ndc"] == 0.9
        else:
            with pytest.raises(ValueError, match="wrong axis"):
                qc.get_iqm_table(tmp_path, "dwi", metrics=["ndc"])
        with pytest.raises(ValueError, match="across shells"):
            qc.get_iqm_table(tmp_path, "dwi", metrics=["fd_mean"])

    def test_versions_that_number_shells_differently_do_not_share_a_table(self, tmp_path):
        for direction, version in (("AP", "26.1.0"), ("PA", "26.1.1")):
            write_26(dwi(tmp_path), f"sub-01_ses-01_dir-{direction}_dwi", version=version,
                     **self.IQMS)
        with pytest.raises(qc.MriqcFormatError, match="number the dwi shells"):
            qc.get_iqm_table(tmp_path, "dwi")

    def test_both_default_lists_are_documented(self):
        from neuroimaging.qc_guidance import undocumented_keys
        assert undocumented_keys(qc.DWI_KEY_IQMS_26) == []


class TestValidator:

    @pytest.fixture
    def root(self, tmp_path):
        raw = func(tmp_path)
        raw.mkdir(parents=True)
        for run in ("01", "02"):
            (raw / f"sub-01_ses-01_task-x_run-{run}_bold.nii.gz").write_text("")
        return tmp_path

    def _validate(self, root):
        from pipeline.validators import validate_mriqc
        return validate_mriqc("01", "01", bids_root=root)

    def _record(self, root, version):
        (root / "derivatives" / "mriqc" / "dataset_description.json").write_text(
            json.dumps({"GeneratedBy": [{"Name": "MRIQC", "Version": version}]}))

    def test_complete_in_either_format(self, root, write):
        for run in ("01", "02"):
            write(func(root / "derivatives" / "mriqc"), f"sub-01_ses-01_task-x_run-{run}_bold")
        result = self._validate(root)
        assert (result.expected, result.found) == (2, 2)

    def test_another_versions_files_do_not_count(self, root):
        mriqc = root / "derivatives" / "mriqc"
        for run in ("01", "02"):
            write_24(func(mriqc), f"sub-01_ses-01_task-x_run-{run}_bold")
        self._record(root, "26.1.1")
        result = self._validate(root)
        assert result.found == 0
        assert any("Not counted: 2" in d for d in result.details)
        self._record(root, V24)
        assert self._validate(root).found == 2


class TestTreeSwitch:

    def test_names_a_registered_tree(self):
        assert constants.DEFAULT_MRIQC in constants.DERIVATIVES_DIRS
        assert constants.DERIVATIVES_DIRS["mriqc_v1"] == "derivatives/mriqc_v1"

    def test_the_mcp_tools_follow_it(self, monkeypatch, tmp_path):
        from mmmdata_mcp.paths import ProjectPaths
        for name in ("mriqc", "mriqc_v1"):
            monkeypatch.setattr(constants, "DEFAULT_MRIQC", name)
            paths = ProjectPaths.__new__(ProjectPaths)
            paths.__dict__["output_dir"] = tmp_path
            assert paths.mriqc_dir == tmp_path / name


class TestRunMriqc:

    @pytest.fixture
    def script(self):
        spec = importlib.util.spec_from_file_location("_run_mriqc", SCRIPTS / "run_mriqc.py")
        module = importlib.util.module_from_spec(spec)
        before = list(sys.path)
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = before
        return module

    @pytest.mark.parametrize("version, writer, other", [
        ("24.0.2", write_24, write_26), ("26.1.1", write_26, write_24)])
    def test_refuses_to_mix(self, script, tmp_path, version, writer, other):
        writer(func(tmp_path / "same"), "sub-01_ses-01_task-x_bold")
        other(func(tmp_path / "other"), "sub-01_ses-01_task-x_bold")
        assert script.format_conflict(tmp_path / "same", version) == ""
        assert script.format_conflict(tmp_path / "gone", version) == ""
        assert "another MRIQC version" in script.format_conflict(tmp_path / "other", version)

    def test_finds_either_image_spelling(self, script, tmp_path):
        (tmp_path / "mriqc-24.0.2.simg").write_text("")
        assert script.find_image(tmp_path, "24.0.2").name == "mriqc-24.0.2.simg"
        assert script.find_image(tmp_path, "26.1.1").name == "mriqc-26.1.1.sif"
