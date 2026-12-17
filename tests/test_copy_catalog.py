"""A copy of the dataset gets its own catalog: complete, current, and outside the copy."""

import os
import time
from pathlib import Path

import pytest

import mmmget
from core import catalog, copy_catalog

pytest.importorskip("bids2table")

FP = "derivatives/fmriprep"
FUNC = "sub-01/ses-02/func"
RUN = "sub-01_ses-02_task-memory_run-01"
SPACE = "space-MNI152NLin2009cAsym_res-2"


def put(root, rel, text=""):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def snapshot(root):
    return sorted((str(p), p.lstat().st_mtime_ns) for p in root.rglob("*"))


@pytest.fixture(params=["mmmdata-share", "mmmdata-1.9.0", "my [copy] of mmmdata"])
def copy(request, tmp_path, monkeypatch):
    """A small shared copy, in folders whose names have tripped an indexer."""
    root = tmp_path / request.param
    put(root, "dataset_description.json", '{"Name": "copy"}')
    put(root, f"{FUNC}/{RUN}_events.tsv")
    put(root, f"{FUNC}/{RUN}_bold.nii.gz")
    put(root, f"{FP}/dataset_description.json",
        '{"Name": "fMRIPrep", "GeneratedBy": [{"Name": "fMRIPrep", "Version": "1.2"}]}')
    # fMRIPrep writes this, and it lists files the getters need
    put(root, f"{FP}/.bidsignore", "*_timeseries.tsv\n*_bold.func.gii\n*_boldref.nii.gz\n")
    for name in (f"{SPACE}_desc-preproc_bold.nii.gz", f"{SPACE}_desc-brain_mask.nii.gz",
                 f"{SPACE}_boldref.nii.gz", "desc-confounds_timeseries.tsv",
                 "hemi-L_space-fsaverage6_bold.func.gii", "hemi-R_space-fsaverage6_bold.func.gii"):
        put(root, f"{FP}/{FUNC}/{RUN}_{name}")
    put(root, "derivatives/glmsingle_tb/dataset_description.json", "{}")
    put(root, f"derivatives/glmsingle_tb/{FUNC}/{RUN}_arm-enc_{SPACE}_desc-TYPED_betas.nii.gz")
    put(root, "derivatives/stimuli_features/dataset_description.json", "{}")
    monkeypatch.setattr(copy_catalog, "RECHECK_S", 0.0)
    return root


def test_runs_and_files_work_with_nothing_set_up(copy):
    before = snapshot(copy)
    (run,) = mmmget.runs(bids_root=copy)
    for attr in ("bold", "mask", "boldref", "confounds", "events", "surface_L", "surface_R"):
        assert Path(getattr(run, attr)).is_file(), attr
        assert copy in Path(getattr(run, attr)).parents, attr
    betas = mmmget.files(dataset="glmsingle_tb", arm="enc", bids_root=copy)
    assert len(betas) == 1
    assert snapshot(copy) == before, "wrote into the copy"
    assert copy_catalog.cached_path(copy).parent == Path(os.environ["MMMDATA_CACHE_DIR"])


def test_it_is_built_once(copy, capsys):
    mmmget.runs(bids_root=copy)
    assert "indexing" in capsys.readouterr().err
    mmmget.runs(bids_root=copy)
    mmmget.files(dataset="raw", bids_root=copy)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("change", ["new session", "new file", "file removed", "new derivative",
                                    "files arrive in an empty folder"])
def test_a_changed_copy_is_indexed_again(copy, change):
    (copy / FP / "sub-01/ses-03/func").mkdir(parents=True)
    count = lambda: len(mmmget.files(bids_root=copy))
    before = count()
    time.sleep(0.02)
    if change == "new session":
        put(copy, "sub-01/ses-04/func/sub-01_ses-04_task-memory_bold.nii.gz")
    elif change == "new file":
        put(copy, f"{FUNC}/{RUN}_sbref.nii.gz")
    elif change == "file removed":
        (copy / FUNC / f"{RUN}_bold.nii.gz").unlink()
    elif change == "new derivative":
        put(copy, "derivatives/prf/sub-01/func/sub-01_task-prf_desc-size_stat.nii.gz")
    else:
        put(copy, f"{FP}/sub-01/ses-03/func/sub-01_ses-03_task-memory_desc-confounds_timeseries.tsv")
    assert count() == before + (-1 if change == "file removed" else 1)


def test_the_labs_catalog_in_a_copy_is_not_believed(copy, tmp_path):
    elsewhere = tmp_path / "lab"
    put(elsewhere, "dataset_description.json", "{}")
    put(elsewhere, "sub-09/func/sub-09_task-rest_bold.nii.gz")
    (copy / "inventory").mkdir()
    copy_catalog.build(elsewhere, copy / "inventory" / "catalog.duckdb")
    assert set(mmmget.files(bids_root=copy)["sub"]) == {"01"}


def test_a_datasets_own_catalog_is_used_as_it_is(copy):
    own = copy_catalog.build(copy, catalog.catalog_path(copy))
    put(copy, f"{FUNC}/{RUN}_sbref.nii.gz")
    assert catalog.for_root(copy)[0] == own
    assert not copy_catalog.cached_path(copy).exists()


def test_a_damaged_catalog_is_replaced(copy):
    db = copy_catalog.cached_path(copy)
    db.parent.mkdir(exist_ok=True)
    db.write_bytes(b"cut short")
    assert len(mmmget.runs(bids_root=copy)) == 1


def test_a_cache_that_cannot_be_written_names_the_setting(copy, monkeypatch, tmp_path):
    monkeypatch.setenv("MMMDATA_CACHE_DIR", str(put(tmp_path, "a-file") / "below"))
    with pytest.raises(OSError, match="MMMDATA_CACHE_DIR"):
        mmmget.runs(bids_root=copy)


def test_pipeline_versions_are_kept(copy):
    _, rows = catalog.run_select(copy_catalog.current(copy),
                                 "SELECT pipeline_version AS v FROM datasets WHERE relpath = ?", [FP])
    assert rows == [{"v": "1.2"}]
