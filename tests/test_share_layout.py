"""The getters and viewers on a shared copy, whose one fMRIPrep tree is ``fmriprep``.

The lab's dataset keeps the standard tree as ``fmriprep_v1`` while ``fmriprep``
is rebuilt; a shared copy carries the same outputs under the plain name. The
other fixtures follow DEFAULT_VARIANT, so they cannot see a reader that only
works under the lab's name. These can.
"""

import duckdb
import pytest

import mmmget
import mmmview
from neuroimaging import constants
from neuroimaging.constants import DEFAULT_VARIANT, default_mriqc, default_variant
from neuroimaging.io import fmriprep_runs_on_disk
from tests.mmmget_fixtures import FMRIPREP, make_env

pytestmark = pytest.mark.skipif(
    DEFAULT_VARIANT != "fmriprep_v1", reason="the lab and shared names are the same")


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


@pytest.fixture
def share(tmp_path, monkeypatch):
    """The synthetic dataset as a share lays it out: fmriprep, no fmriprep_v1."""
    bids = make_env(tmp_path, monkeypatch)
    (bids / FMRIPREP).rename(bids / "derivatives" / "fmriprep")
    con = duckdb.connect(str(bids / "inventory" / "catalog.duckdb"))
    for table, column in (("files", "dataset_relpath"), ("datasets", "relpath")):
        con.execute(f"UPDATE {table} SET {column} = 'derivatives/fmriprep' "
                    f"WHERE {column} = ?", [FMRIPREP])
    con.close()
    return bids


@pytest.mark.parametrize("present, expected", [
    (["fmriprep"], "fmriprep"),
    (["fmriprep_v1"], "fmriprep_v1"),
    (["fmriprep", "fmriprep_v1"], "fmriprep_v1"),  # the lab, mid-rebuild
    ([], "fmriprep_v1"),
])
def test_which_tree_is_the_default(tmp_path, present, expected):
    for name in present:
        (tmp_path / name).mkdir()
    assert default_variant(tmp_path) == expected


@pytest.mark.skipif(constants.DEFAULT_MRIQC != "mriqc_v1", reason="the names are the same")
def test_which_mriqc_tree_is_the_default(tmp_path):
    assert default_mriqc(tmp_path) == "mriqc_v1"
    (tmp_path / "mriqc").mkdir()
    assert default_mriqc(tmp_path) == "mriqc"
    (tmp_path / "mriqc_v1").mkdir()
    assert default_mriqc(tmp_path) == "mriqc_v1"


def test_the_switch_still_wins_once_it_is_flipped(tmp_path, monkeypatch):
    (tmp_path / "fmriprep_v1").mkdir()
    monkeypatch.setattr(constants, "DEFAULT_VARIANT", "fmriprep")
    assert default_variant(tmp_path) == "fmriprep"


def test_mmmget_runs_and_confounds(share):
    (run,) = mmmget.runs(subject="01", task="memory", run=1)
    assert run.variant == "fmriprep"
    assert share / "derivatives" / "fmriprep" in run.confounds.parents
    assert mmmget.confounds(run, regime="base").n_regressors
    assert mmmget.provenance_records()[0]["variant"] == "fmriprep"


def test_an_explicit_variant_is_not_redirected(share):
    with pytest.raises(LookupError, match="fmriprep_v1"):
        mmmget.runs(subject="01", task="memory", variant="fmriprep_v1")


def test_runs_on_disk(share):
    (run,) = fmriprep_runs_on_disk(subject="01", bids_root=share)
    assert run.variant == "fmriprep"


def test_mcp_server_paths(tmp_path):
    paths = pytest.importorskip("mmmdata_mcp.paths")
    (tmp_path / "fmriprep").mkdir()
    (tmp_path / "mriqc").mkdir()
    p = paths.ProjectPaths({"paths": {"output_dir": str(tmp_path)}})
    assert p.fmriprep_dir == tmp_path / "fmriprep"
    assert p.mriqc_dir == tmp_path / "mriqc"


def test_mmmview_underlays_and_meshes(tmp_path):
    fp = tmp_path / "derivatives" / "fmriprep"
    t1w = _touch(fp / "sub-07" / "anat" / "sub-07_desc-preproc_T1w.nii.gz")
    ref = _touch(fp / "sub-07" / "ses-04" / "func"
                 / "sub-07_ses-04_task-floc_desc-coreg_boldref.nii.gz")
    mesh = _touch(fp / "sourcedata" / "freesurfer" / "sub-07" / "surf" / "lh.inflated")
    roots = mmmview.Roots(deriv=tmp_path / "derivatives", bids=tmp_path)
    assert mmmview.find_underlay({"sub": "07", "space": "T1w"}, roots) == t1w
    assert mmmview.find_underlay({"sub": "07", "ses": "04", "task": "floc"}, roots) == ref
    assert mmmview.find_mesh({"sub": "07", "hemi": "L"}, roots, "inflated")[0] == mesh
