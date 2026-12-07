"""glmsingle_export_betas.py on toy fits: per-run files are exact slices of the fit,
the grayordinate betas place cortex and subcortex as the encoding harness does,
and a fit whose trial table cannot be split by run is refused."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

nib = pytest.importorskip("nibabel")
from nibabel import cifti2  # noqa: E402

from tests.mmmget_fixtures import make_env  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "functional_space"))
import glmsingle_export_betas as ex  # noqa: E402
import grayordinates as go  # noqa: E402

GRID = (3, 4, 2)
N_HEMI = 5  # toy cortex vertices per hemisphere


def _trials(runs=((1, 3), (2, 2), (3, 4))):
    rows = []
    for run, n in runs:
        for k in range(n):
            rows.append(dict(session="ses-01", run=f"run-{run:02d}", run_idx=run - 1, task="memory",
                             subgroup="enc", onset=9.0 + 4.5 * k, duration=3.0, mmmId=str(10 * run + k),
                             condition_id=10 * run + k, col_index=k))
    return pd.DataFrame(rows)


def _axis():
    sub = np.zeros(GRID, bool)
    sub[1, 2, 0] = sub[2, 0, 1] = True
    axis = (cifti2.BrainModelAxis.from_surface(np.arange(N_HEMI), N_HEMI, go.CORTEX["L"])
            + cifti2.BrainModelAxis.from_surface(np.arange(N_HEMI), N_HEMI, go.CORTEX["R"])
            + cifti2.BrainModelAxis.from_surface(np.arange(2), 2, go.HIPPOCAMPUS["L"])
            + cifti2.BrainModelAxis.from_mask(sub, name=go.SUBCORTICAL["Left Thalamus"],
                                              affine=np.diag([2, 2, 2, 1])))
    return axis, go.grayordinate_table(axis)


def _vertex_index():
    # the medial wall (vertex 4 of each hemisphere) is not fitted
    return pd.DataFrame({"row": range(8), "hemi": ["L"] * 4 + ["R"] * 4,
                         "vertex": [0, 1, 2, 3] * 2})


# --- pure helpers ---------------------------------------------------------

def test_run_groups_slice_the_fit_by_run_in_order():
    g = ex.run_groups(_trials())
    assert [(s, r, t) for s, r, t, _ in g] == [("ses-01", f"run-0{i}", "memory") for i in (1, 2, 3)]
    assert [c.tolist() for *_, c in g] == [[0, 1, 2], [3, 4], [5, 6, 7, 8]]


def test_a_run_split_across_the_fit_is_refused():
    t = _trials()
    t = pd.concat([t.iloc[:2], t.iloc[3:5], t.iloc[2:3], t.iloc[5:]], ignore_index=True)
    with pytest.raises(ValueError, match="not contiguous"):
        ex.run_groups(t)


def test_a_run_out_of_time_order_is_refused():
    t = _trials()
    t.loc[0, "onset"] = 99.0
    with pytest.raises(ValueError, match="time order"):
        ex.run_groups(t)


def test_stem_is_bids_named():
    assert (ex.stem("sub-01", "ses-01", "memory", "run-02", "enc", ex.SPACE_MNI)
            == "sub-01_ses-01_task-memory_run-02_arm-enc_space-MNI152NLin2009cAsym_res-2_desc-TYPED_betas")


def test_grayordinates_place_cortex_by_hemisphere_and_subcortex_by_voxel():
    _, table = _axis()
    rng = np.random.default_rng(0)
    surf = rng.normal(size=(8, 3)).astype(np.float32)
    vol = rng.normal(size=GRID + (3,)).astype(np.float32)
    out = ex.grayordinate_betas(surf, _vertex_index(), table, vol, N_HEMI)
    assert out.shape == (3, len(table))
    np.testing.assert_array_equal(out[:, 0:4], surf[0:4].T)                 # L 0-3
    np.testing.assert_array_equal(out[:, N_HEMI:N_HEMI + 4], surf[4:8].T)   # R 0-3
    assert np.isnan(out[:, [4, N_HEMI + 4]]).all()                          # medial wall
    hipp = table["piece"].to_numpy() == "hippocampus"
    assert np.isnan(out[:, hipp]).all()
    sub = np.flatnonzero(table["piece"].to_numpy() == "subcortex")
    for c in sub:
        i, j, k = table.loc[c, ["i", "j", "k"]]
        np.testing.assert_array_equal(out[:, c], vol[i, j, k])


def test_a_vertex_index_that_misses_the_beta_rows_is_refused():
    _, table = _axis()
    with pytest.raises(ValueError, match="vertex_index"):
        ex.grayordinate_betas(np.zeros((7, 2)), _vertex_index(), table, None, N_HEMI)


def test_the_axis_must_match_the_grayordinate_table(tmp_path):
    axis, table = _axis()
    clean = tmp_path / "cleaned"
    p = clean / "sub-01" / "x_bold.dtseries.nii"
    p.parent.mkdir(parents=True)
    series = cifti2.SeriesAxis(0, 1.5, 2)
    cifti2.Cifti2Image(np.zeros((2, len(axis)), np.float32), header=(series, axis)).to_filename(str(p))
    pd.DataFrame({"path": ["sub-01/x_bold.dtseries.nii"]}).to_csv(clean / "manifest.tsv", sep="\t", index=False)
    got, _ = ex.grayordinate_axis(clean, table)
    assert len(got) == len(table)
    bad = table.copy()
    bad.loc[0, "vertex"] = 3
    with pytest.raises(ValueError, match="differs"):
        ex.grayordinate_axis(clean, bad)


# --- a whole export ---------------------------------------------------------

@pytest.fixture
def fit(tmp_path, monkeypatch):
    bids = make_env(tmp_path, monkeypatch)
    rng = np.random.default_rng(1)
    trials = _trials()
    arm = bids / "derivatives" / "glmsingle_tb" / "sub-01" / "enc"
    (arm / "glmsingle_outputs").mkdir(parents=True)
    trials.to_csv(arm / "trial_info.csv", index=False)
    (arm / "run_metadata.json").write_text(json.dumps(
        {"run_labels": [f"ses-01/run-0{i}[enc]" for i in (1, 2, 3)]}))
    vol = rng.normal(size=GRID + (len(trials),)).astype(np.float32)
    np.save(arm / "glmsingle_outputs" / ex.FIT_FILE, {"betasmd": vol, "meanvol": vol[..., 0]},
            allow_pickle=True)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    ref = (bids / "derivatives" / "fmriprep" / "sub-01" / "ses-01" / "func"
           / "sub-01_ses-01_task-memory_run-01_space-MNI152NLin2009cAsym_res-2_boldref.nii.gz")
    ref.parent.mkdir(parents=True, exist_ok=True)
    nib.Nifti1Image(np.zeros(GRID, np.float32), affine).to_filename(str(ref))

    surf = bids / "derivatives" / ex.SURFACE_TREE / "sub-01" / "enc"
    (surf / "glmsingle_outputs").mkdir(parents=True)
    trials.to_csv(surf / "trial_info.csv", index=False)
    sb = rng.normal(size=(8, 1, 1, len(trials))).astype(np.float32)
    np.save(surf / "glmsingle_outputs" / ex.FIT_FILE, {"betasmd": sb}, allow_pickle=True)
    _vertex_index().to_csv(surf / "vertex_index.tsv", sep="\t", index=False)

    axis, table = _axis()
    clean = bids / "derivatives" / ex.GRAYORDINATES
    clean.mkdir(parents=True)
    table.to_csv(clean / "grayordinates.tsv", sep="\t", index=False)
    monkeypatch.setattr(ex, "grayordinate_axis", lambda root, t: (axis, N_HEMI))
    return dict(bids=bids, trials=trials, vol=vol, sb=sb.reshape(8, -1), table=table, affine=affine)


def _out(bids, run, space, ext):
    return (bids / "derivatives" / "glmsingle_tb" / "sub-01" / "ses-01" / "func"
            / (ex.stem("sub-01", "ses-01", "memory", run, "enc", space) + ext))


def test_export_writes_exact_run_slices_with_trials_and_provenance(fit):
    assert ex.main(["--subject", "01", "--arm", "enc"]) == 0
    bids, trials = fit["bids"], fit["trials"]
    for run, cols in (("run-01", [0, 1, 2]), ("run-02", [3, 4]), ("run-03", [5, 6, 7, 8])):
        img = nib.load(str(_out(bids, run, ex.SPACE_MNI, ".nii.gz")))
        assert img.get_data_dtype() == np.float32
        np.testing.assert_array_equal(np.asarray(img.dataobj), fit["vol"][..., cols])
        np.testing.assert_array_equal(img.affine, fit["affine"])

        g = nib.load(str(_out(bids, run, ex.SPACE_GRAY, ".dscalar.nii")))
        want = ex.grayordinate_betas(fit["sb"][:, cols], _vertex_index(), fit["table"],
                                     fit["vol"][..., cols], N_HEMI)
        np.testing.assert_array_equal(np.asarray(g.dataobj), want)
        assert list(g.header.get_axis(0).name) == [f"trial-{c}" for c in cols]

        for space in (ex.SPACE_MNI, ex.SPACE_GRAY):
            t = pd.read_csv(_out(bids, run, space, ".tsv"), sep="\t", dtype={"mmmId": str})
            assert t["fit_trial"].tolist() == cols
            pd.testing.assert_frame_equal(t.drop(columns="fit_trial"),
                                          trials.iloc[cols].reset_index(drop=True))
            side = json.loads(_out(bids, run, space, ".json").read_text())
            assert side["RunTrials"] == len(cols) and side["Arm"] == "enc"
            assert all(len(s["sha256"]) == 64 for s in side["Sources"])
    assert not list(bids.rglob(".partial.*"))


def test_export_keeps_existing_files_unless_forced(fit, capsys):
    ex.main(["--subject", "01", "--arm", "enc", "--space", "mni"])
    p = _out(fit["bids"], "run-01", ex.SPACE_MNI, ".nii.gz")
    before = p.stat().st_mtime_ns
    assert ex.main(["--subject", "01", "--arm", "enc", "--space", "mni"]) == 0
    assert "every export exists" in capsys.readouterr().out
    assert p.stat().st_mtime_ns == before


def test_an_arm_without_a_surface_refit_gets_volume_betas_only(fit):
    bids = fit["bids"]
    src = bids / "derivatives" / "glmsingle_tb" / "sub-01"
    (src / "enc").rename(src / "ret-image")
    ex.main(["--subject", "01", "--arm", "ret-image"])
    func = src / "ses-01" / "func"
    assert any("arm-ret-image_space-MNI" in p.name for p in func.iterdir())
    assert not any("fsaverage6" in p.name for p in func.iterdir())
    with pytest.raises(SystemExit, match="no surface refit"):
        ex.main(["--subject", "01", "--arm", "ret-image", "--space", "grayordinate", "--force"])


def test_surface_trials_that_differ_from_the_volume_fit_are_refused(fit):
    surf = fit["bids"] / "derivatives" / ex.SURFACE_TREE / "sub-01" / "enc" / "trial_info.csv"
    t = pd.read_csv(surf, dtype={"mmmId": str})
    t.loc[0, "mmmId"] = "999"
    t.to_csv(surf, index=False)
    with pytest.raises(SystemExit, match="differs from the volume fit"):
        ex.main(["--subject", "01", "--arm", "enc"])


def test_the_out_root_redirects_a_test_export(fit, tmp_path):
    ex.main(["--subject", "01", "--arm", "enc", "--space", "mni", "--out", str(tmp_path / "scratch")])
    assert (tmp_path / "scratch" / "sub-01" / "ses-01" / "func").is_dir()
    assert not (fit["bids"] / "derivatives" / "glmsingle_tb" / "sub-01" / "ses-01").exists()


def test_another_beta_type_is_read_from_its_own_fit_file_and_named_by_it(fit):
    bids = fit["bids"]
    vol, sb = fit["vol"] + 10, fit["sb"] + 10
    arm = bids / "derivatives" / "glmsingle_tb" / "sub-01" / "enc" / "glmsingle_outputs"
    surf = bids / "derivatives" / ex.SURFACE_TREE / "sub-01" / "enc" / "glmsingle_outputs"
    np.save(arm / "TYPEB_FITHRF.npy", {"betasmd": vol}, allow_pickle=True)
    np.save(surf / "TYPEB_FITHRF.npy", {"betasmd": sb[:, None, None, :]}, allow_pickle=True)
    ex.main(["--subject", "01", "--arm", "enc"])
    ex.main(["--subject", "01", "--arm", "enc", "--type", "TYPEB"])  # TYPED exports do not block it

    def out(space, ext, desc):
        return (bids / "derivatives/glmsingle_tb/sub-01/ses-01/func"
                / (ex.stem("sub-01", "ses-01", "memory", "run-02", "enc", space, desc) + ext))

    for desc, v, s in (("TYPEB", vol, sb), ("TYPED", fit["vol"], fit["sb"])):
        np.testing.assert_array_equal(
            np.asarray(nib.load(str(out(ex.SPACE_MNI, ".nii.gz", desc))).dataobj), v[..., [3, 4]])
        np.testing.assert_array_equal(
            np.asarray(nib.load(str(out(ex.SPACE_GRAY, ".dscalar.nii", desc))).dataobj),
            ex.grayordinate_betas(s[:, [3, 4]], _vertex_index(), fit["table"], v[..., [3, 4]], N_HEMI))
        for space in (ex.SPACE_MNI, ex.SPACE_GRAY):
            side = json.loads(out(space, ".json", desc).read_text())
            assert side["GLMsingleType"] == ex.TYPES[desc]
            assert all(Path(x["path"]).name == ex.TYPES[desc] + ".npy" for x in side["Sources"])
            assert ("Caveat" in side) == (desc == "TYPED")
