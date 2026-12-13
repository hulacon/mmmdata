"""mmmget.files() / file(): any BIDS-named file, by its entities, from the catalog."""

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

import mmmget
from mmmget import ABSENT
from tests.mmmget_fixtures import FMRIPREP, HIPPO, MNI, make_env

STEM = "sub-01_ses-01_task-memory_run-01"
#: The short name mmmget resolves to FMRIPREP (the default tree), as "fmriprep" once did.
FP_NAME = FMRIPREP.removeprefix("derivatives/")


@pytest.fixture
def bids(tmp_path, monkeypatch):
    return make_env(tmp_path, monkeypatch)


def _names(df):
    return [Path(p).name for p in df["path"]]


def _with_extra_entities(bids: Path) -> None:
    """Rebuild the fixture's files table with the sweep's extra_entities map,
    plus two betas files told apart only by an ``arm`` entity."""
    db = bids / "inventory" / "catalog.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE f2 AS SELECT *, CAST(NULL AS MAP(VARCHAR, VARCHAR)) "
                "AS extra_entities FROM files")
    con.execute("DROP TABLE files")
    con.execute("ALTER TABLE f2 RENAME TO files")
    for arm in ("enc", "ret"):
        con.execute(
            "INSERT INTO files (dataset_relpath, sub, ses, datatype, task, run, space, res, "
            "hemi, \"desc\", suffix, ext, path, extra_entities) VALUES "
            "('derivatives/glm', '01', '01', 'func', 'memory', 1, NULL, NULL, NULL, 'TYPED', "
            "'betas', '.nii.gz', ?, MAP {'arm': ?})",
            [f"sub-01/ses-01/func/{STEM}_arm-{arm}_desc-TYPED_betas.nii.gz", arm])
    con.execute("INSERT INTO datasets VALUES ('derivatives/glm', 'canonical')")
    con.close()


class TestQuery:
    def test_long_and_short_entity_names_and_prefixed_labels_agree(self, bids):
        a = mmmget.files(dataset=FP_NAME, subject="sub-01", session="01", task="memory",
                         run=1, description="preproc", extension="nii.gz")
        b = mmmget.files(dataset=FMRIPREP, sub="01", ses="ses-01", task="memory",
                         run="run-01", desc="preproc", ext=".nii.gz")
        assert _names(a) == _names(b) == [
            f"{STEM}_desc-preproc_bold.nii.gz",
            f"{STEM}_space-{MNI[0]}_res-{MNI[1]}_desc-preproc_bold.nii.gz"]

    def test_paths_are_absolute_under_the_root_and_never_walked(self, bids):
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=2, desc="preproc",
                          space=ABSENT)
        (p,) = df["path"]
        assert p == bids / FMRIPREP / f"sub-01/ses-01/func/sub-01_ses-01_task-memory_run-02_desc-preproc_bold.nii.gz"
        assert not p.exists()  # the catalog's answer, not a directory walk
        assert df["dataset"].tolist() == [FMRIPREP]

    def test_space_with_res_sets_both(self, bids):
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=1, suffix="mask",
                          space=f"{MNI[0]}_res-{MNI[1]}")
        assert _names(df) == [f"{STEM}_space-{MNI[0]}_res-{MNI[1]}_desc-brain_mask.nii.gz"]
        assert df["res"].tolist() == [MNI[1]]
        with pytest.raises(ValueError, match="already names the resolution"):
            mmmget.files(dataset=FP_NAME, space=f"{MNI[0]}_res-2", res="2")

    def test_absent_matches_names_without_the_entity(self, bids):
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=1, suffix="boldref")
        assert len(df) == 2
        (only,) = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=1,
                               suffix="boldref", space=ABSENT)["path"]
        assert only.name == f"{STEM}_desc-coreg_boldref.nii.gz"
        assert repr(ABSENT) == "mmmget.ABSENT"

    def test_a_list_is_any_of_its_labels(self, bids):
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=[1, 3],
                          desc="preproc", space=ABSENT)
        assert df["run"].tolist() == [1, 3]

    def test_raw_and_every_dataset(self, bids):
        raw = mmmget.files(dataset="raw", suffix="events", sub="02", task="rest")
        assert raw["dataset"].tolist() == ["."]
        assert raw["path"].iloc[0] == bids / "sub-02/ses-01/func/sub-02_ses-01_task-rest_events.tsv"
        both = mmmget.files(sub="01", suffix="dseg")
        assert set(both["dataset"]) == {HIPPO} and len(both) == 2

    def test_columns_are_the_entities_the_matches_carry(self, bids):
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", run=1,
                          suffix="timeseries")
        assert list(df.columns) == ["dataset", "path", "sub", "ses", "datatype", "task", "run",
                                    "desc", "suffix", "ext"]
        assert df["run"].dtype == "Int64"


class TestErrors:
    def test_unknown_dataset_names_the_ones_there_are(self, bids):
        with pytest.raises(LookupError, match=rf"'fmriprp' is not in the catalog.*'raw', '{FP_NAME}'"):
            mmmget.files(dataset="fmriprp")

    def test_a_typo_label_is_an_error_naming_the_real_ones(self, bids):
        with pytest.raises(LookupError, match=r"task='memroy' does not occur.*\['memory', 'rest'\]"):
            mmmget.files(dataset=FP_NAME, task="memroy")

    def test_a_typo_in_a_list_is_an_error_even_beside_a_real_label(self, bids):
        with pytest.raises(LookupError, match="run=33 does not occur"):
            mmmget.files(dataset=FP_NAME, run=[1, 33])
        _with_extra_entities(bids)
        with pytest.raises(LookupError, match="arm='rec' does not occur"):
            mmmget.files(dataset="glm", arm=["enc", "rec"])

    def test_real_labels_that_never_meet_are_an_empty_answer(self, bids):
        df = mmmget.files(dataset=FP_NAME, task="rest", run=2)
        assert df.empty and list(df.columns[:2]) == ["dataset", "path"]

    def test_a_non_entity_column_is_refused(self, bids):
        with pytest.raises(ValueError, match="not an entity"):
            mmmget.files(dataset=FP_NAME, path="x")

    def test_one_entity_twice_is_refused(self, bids):
        with pytest.raises(ValueError, match="given twice"):
            mmmget.files(dataset=FP_NAME, sub="01", subject="01")

    def test_an_unknown_entity_without_extra_entities_is_an_error(self, bids):
        with pytest.raises(LookupError, match="no extra_entities"):
            mmmget.files(dataset=FP_NAME, arm="enc")


class TestExtraEntities:
    def test_an_extra_entity_selects_and_becomes_a_column(self, bids):
        _with_extra_entities(bids)
        df = mmmget.files(dataset="glm", suffix="betas")
        assert df["arm"].tolist() == ["enc", "ret"]
        (p,) = mmmget.files(dataset="glm", arm="ret")["path"]
        assert "_arm-ret_" in p.name
        assert "arm" not in mmmget.files(dataset=FP_NAME, sub="01", run=1,
                                         suffix="mask").columns

    def test_extra_entity_typos_and_unknown_names_are_errors(self, bids):
        _with_extra_entities(bids)
        with pytest.raises(LookupError, match=r"arm='rec' does not occur.*\['enc', 'ret'\]"):
            mmmget.files(dataset="glm", arm="rec")
        with pytest.raises(LookupError, match=r"carries a 'flavour' entity.*extra entities: \['arm'\]"):
            mmmget.files(dataset="glm", flavour="x")

    def test_absent_extra_entity(self, bids):
        _with_extra_entities(bids)
        assert mmmget.files(dataset="glm", arm=ABSENT).empty


class TestRunHandle:
    def test_a_run_supplies_its_four_entities(self, bids):
        (r,) = mmmget.runs(subject="01", task="memory", run=1)
        df = mmmget.files(r, dataset="raw")
        assert _names(df) == [f"{STEM}_events.tsv"]
        assert mmmget.file(r, "raw", suffix="events") == r.events

    def test_a_run_less_handle_matches_run_less_names(self, bids):
        (r,) = mmmget.runs(subject="01", task="rest")
        assert r.run is None
        assert mmmget.file(r, "raw").name == "sub-01_ses-01_task-rest_events.tsv"

    def test_a_list_of_handles_queries_each(self, bids):
        rs = mmmget.runs(subject="01", task="memory", include_excluded=True)
        df = mmmget.files(rs, dataset="raw", suffix="events")
        assert df["run"].tolist() == [1, 2, 3]

    def test_no_handles_is_an_empty_answer(self, bids):
        df = mmmget.files([], dataset="raw", suffix="events")
        assert df.empty and list(df.columns) == ["dataset", "path"]
        assert mmmget.provenance_records()[-1]["n_sources"] == 0

    def test_an_entity_given_twice_through_the_handle_is_refused(self, bids):
        (r,) = mmmget.runs(subject="01", task="memory", run=1)
        with pytest.raises(ValueError, match="also comes from the run handle"):
            mmmget.files(r, dataset="raw", run=2)

    def test_a_handle_needs_its_entities(self, bids):
        with pytest.raises(TypeError, match="takes a run handle"):
            mmmget.files(SimpleNamespace(events="x"), dataset="raw")


class TestFile:
    def test_none_and_several_are_errors_naming_the_difference(self, bids):
        (r,) = mmmget.runs(subject="01", task="memory", run=1)
        with pytest.raises(LookupError, match="no file matches sub-01 ses-01 task-memory run-01"):
            mmmget.file(r, FP_NAME, suffix="mask", space=ABSENT)
        with pytest.raises(LookupError, match=r"2 files match .*differ in \['space', 'res'\]"):
            mmmget.file(r, FP_NAME, desc="preproc", suffix="bold")
        with pytest.raises(TypeError, match="one run handle"):
            mmmget.file([r], "raw")


class TestProvenanceAndSidecar:
    def test_a_query_is_recorded_standard_with_the_sweep(self, bids):
        mmmget.reset_provenance()
        df = mmmget.files(dataset=FP_NAME, sub="01", task="memory", suffix="mask")
        (rec,) = mmmget.provenance_records()
        assert rec["getter"] == "files" and rec["standard"] is True
        assert rec["dataset"] == [FMRIPREP] and rec["n_files"] == len(df) == 3
        assert rec["query"] == {"sub": "01", "task": "memory", "suffix": "mask"}
        assert rec["catalog_swept_at"] == df.attrs["mmmget"]["catalog_swept_at"]

    def test_sidecar_is_the_same_name_as_json(self, tmp_path):
        from mmmget.catalog_files import sidecar

        data = tmp_path / "sub-01_task-x_bold.nii.gz"
        assert sidecar(data) is None
        (tmp_path / "sub-01_task-x_bold.json").write_text("{}")
        assert sidecar(data) == tmp_path / "sub-01_task-x_bold.json"
        cifti = tmp_path / "sub-01_space-fsaverage6_bold.dtseries.nii"
        (tmp_path / "sub-01_space-fsaverage6_bold.json").write_text("{}")
        assert sidecar(cifti).name == "sub-01_space-fsaverage6_bold.json"
