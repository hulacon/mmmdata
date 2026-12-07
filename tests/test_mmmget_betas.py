"""mmmget.betas(): GLMsingle TYPED betas per run, from the catalog only.

Toy fits are exported by ``glmsingle_export_betas.py`` (the fixture of its own
tests), the tree is indexed into the catalog, and betas() reads the result.
Runs are stand-ins with the fields betas() reads.
"""

import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import mmmget
from mmmget.errors import SourceNotConfigured
from tests.mmmget_fixtures import index_tree
from tests.test_glmsingle_export_betas import N_HEMI, GRID, _vertex_index, ex, fit  # noqa: F401

FMRIPREP = "fmriprep"


def _run(bids, run):
    ev = bids / "sub-01" / "ses-01" / "func" / f"sub-01_ses-01_task-memory_run-{run:02d}_events.tsv"
    return SimpleNamespace(subject="01", session="01", task="memory", run=f"{run:02d}",
                           events=ev if ev.exists() else None)


@pytest.fixture
def env(fit):
    """The toy fit, exported and catalogued, with a registry and run-01 events."""
    bids = fit["bids"]
    reg = bids / "stimuli" / "stimulus_registry"
    reg.mkdir(parents=True)
    ids = sorted(fit["trials"]["mmmId"].astype(int))
    pd.DataFrame({"stimulus_id": [f"img{m}" for m in ids], "mmmId": ids}).to_csv(
        reg / "shared1000.tsv", sep="\t", index=False)
    pd.DataFrame({"stimulus_id": ["w"], "itmno": [1], "presented_voice": ["nova"]}).to_csv(
        reg / "twp1000.tsv", sep="\t", index=False)
    rows = []
    for k, onset in enumerate((9.0, 13.5, 18.0)):
        rows += [dict(onset=onset, duration=3.0, trial_type="image", mmmId=10 + k, word="w"),
                 dict(onset=onset, duration=0.5, trial_type="word", mmmId=10 + k, word="w",
                      voice="nova")]
    rows.append(dict(onset=30.0, duration=3.0, trial_type="rest", mmmId=None, word=None))
    ev = bids / "sub-01" / "ses-01" / "func" / "sub-01_ses-01_task-memory_run-01_events.tsv"
    ev.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ev, sep="\t", index=False, na_rep="n/a")
    assert ex.main(["--subject", "01", "--arm", "enc"]) == 0
    index_tree(bids)
    mmmget.reset_provenance()
    return fit


def _arm_copy(env, arm):
    """Export the same fit again as another arm, and re-index."""
    src = env["bids"] / "derivatives" / "glmsingle_tb" / "sub-01"
    shutil.copytree(src / "enc", src / arm)
    ex.main(["--subject", "01", "--arm", arm, "--space", "mni"])
    index_tree(env["bids"])


# --- the standard fit -------------------------------------------------------

def test_the_default_nordic_fit_raises_naming_it_and_never_falls_back(env):
    with pytest.raises(SourceNotConfigured, match="F8") as exc:
        mmmget.betas(_run(env["bids"], 1))
    assert "preprocessing-v2" in str(exc.value) and "variant='fmriprep'" in str(exc.value)
    assert not [r for r in mmmget.provenance_records() if r["getter"] == "betas"]


def test_an_unknown_variant_is_an_error(env):
    with pytest.raises(ValueError, match="variant"):
        mmmget.betas(_run(env["bids"], 1), variant="nordic")


# --- volume betas -----------------------------------------------------------

def test_volume_betas_are_the_fits_columns_for_the_run(env):
    b = mmmget.betas(_run(env["bids"], 2), variant=FMRIPREP)
    want = np.moveaxis(env["vol"][..., [3, 4]], -1, 0).reshape(2, -1)
    np.testing.assert_array_equal(b.data, want)
    assert b.shape == GRID and b.axis is None
    np.testing.assert_array_equal(b.affine, env["affine"])
    t = b.trials
    assert t["fit_trial"].tolist() == [3, 4] and set(t["arm"]) == {"enc"}
    assert t["subject"].tolist() == ["01", "01"] and t["run"].tolist() == ["run-02"] * 2
    assert t["stimulus_id"].tolist() == ["img20", "img21"]


def test_other_beta_types_in_the_tree_do_not_reach_betas(env):
    out = env["bids"] / "derivatives" / "glmsingle_tb" / "sub-01" / "enc" / "glmsingle_outputs"
    np.save(out / "TYPEB_FITHRF.npy", {"betasmd": env["vol"] + 10}, allow_pickle=True)
    ex.main(["--subject", "01", "--arm", "enc", "--space", "mni", "--type", "TYPEB"])
    index_tree(env["bids"])
    b = mmmget.betas(_run(env["bids"], 2), variant=FMRIPREP)
    np.testing.assert_array_equal(b.data, np.moveaxis(env["vol"][..., [3, 4]], -1, 0).reshape(2, -1))


def test_fmriprep_betas_are_recorded_as_non_standard(env):
    mmmget.betas(_run(env["bids"], 1), variant=FMRIPREP)
    rec = [r for r in mmmget.provenance_records() if r["getter"] == "betas"]
    assert len(rec) == 1 and rec[0]["standard"] is False
    assert "fmriprep_nordic" in rec[0]["reason"] and rec[0]["arms"] == ["enc"]
    assert rec[0]["glmsingle"] == "TYPED_FITHRF_GLMDENOISE_RR" and rec[0]["n_trials"] == 3


def test_several_runs_stack_in_the_order_given(env):
    b = mmmget.betas([_run(env["bids"], 3), _run(env["bids"], 1)], variant=FMRIPREP)
    assert b.trials["fit_trial"].tolist() == [5, 6, 7, 8, 0, 1, 2]
    np.testing.assert_array_equal(
        b.data, np.moveaxis(env["vol"][..., [5, 6, 7, 8, 0, 1, 2]], -1, 0).reshape(7, -1))


def test_masked_takes_the_voxels_of_an_roi_mask(env):
    import nibabel as nib

    b = mmmget.betas(_run(env["bids"], 1), variant=FMRIPREP)
    m = np.zeros(GRID, bool)
    m[0, 1, 1] = m[2, 3, 0] = True
    got = b.masked(nib.Nifti1Image(m.astype(np.uint8), env["affine"]))
    np.testing.assert_array_equal(got, env["vol"][..., [0, 1, 2]][m].T)
    with pytest.raises(ValueError, match="grid"):
        b.masked(np.zeros((2, 2, 2), bool))


# --- grayordinates ----------------------------------------------------------

def test_grayordinate_betas_carry_the_surface_cortex_and_volume_subcortex(env):
    b = mmmget.betas(_run(env["bids"], 1), space="fsaverage6", variant=FMRIPREP)
    want = ex.grayordinate_betas(env["sb"][:, [0, 1, 2]], _vertex_index(), env["table"],
                                 env["vol"][..., [0, 1, 2]], N_HEMI)
    np.testing.assert_array_equal(b.data, want)
    assert b.axis is not None and len(b.axis) == len(env["table"]) and b.shape is None
    with pytest.raises(ValueError, match="grayordinates"):
        b.masked(np.zeros(GRID, bool))


def test_a_space_without_betas_is_a_lookup_error(env):
    with pytest.raises(LookupError, match="T1w"):
        mmmget.betas(_run(env["bids"], 1), space="T1w", variant=FMRIPREP)


# --- selection ----------------------------------------------------------------

def test_select_keeps_the_trials_of_the_selected_events(env):
    run = _run(env["bids"], 1)
    b = mmmget.betas(run, variant=FMRIPREP, select=mmmget.select(stimulus_id="img11"))
    assert b.trials["fit_trial"].tolist() == [1] and b.data.shape[0] == 1
    # a word and the image it was paired with share the trial
    b = mmmget.betas(run, variant=FMRIPREP, select=mmmget.select(trial_type="word"))
    assert b.trials["fit_trial"].tolist() == [0, 1, 2]
    b = mmmget.betas(run, variant=FMRIPREP, select=mmmget.select(trial_type="rest"))
    assert b.data.shape[0] == 0 and len(b.trials) == 0
    rec = [r for r in mmmget.provenance_records() if r["getter"] == "betas"]
    assert {tuple(r["select"].get("trial_type", ())) for r in rec} >= {("word",), ("rest",)}


# --- arms -----------------------------------------------------------------------

def test_a_non_final_arm_is_reachable_and_non_standard(env):
    _arm_copy(env, "ret-image-tbonly")
    run = _run(env["bids"], 1)
    assert set(mmmget.betas(run, variant=FMRIPREP).trials["arm"]) == {"enc"}
    mmmget.reset_provenance()
    b = mmmget.betas(run, variant=FMRIPREP, arm="ret-image-tbonly")
    assert set(b.trials["arm"]) == {"ret-image-tbonly"}
    rec = [r for r in mmmget.provenance_records() if r["getter"] == "betas"][0]
    assert "not the final fit" in rec["reason"]
    with pytest.raises(LookupError, match="catalogued arms"):
        mmmget.betas(run, variant=FMRIPREP, arm="ret-word")


def test_two_final_fits_holding_a_run_must_be_named(env):
    _arm_copy(env, "ret-image")
    with pytest.raises(LookupError, match="2 final fits"):
        mmmget.betas(_run(env["bids"], 1), variant=FMRIPREP)


# --- loud failures -----------------------------------------------------------------

def test_betas_without_their_trial_table_are_refused(env):
    for p in (env["bids"] / "derivatives" / "glmsingle_tb").rglob("*run-01*MNI*_betas.tsv"):
        p.unlink()
    index_tree(env["bids"])
    with pytest.raises(SourceNotConfigured, match="trial table"):
        mmmget.betas(_run(env["bids"], 1), variant=FMRIPREP)


def test_a_trial_whose_image_is_not_in_the_registry_is_refused(env):
    reg = env["bids"] / "stimuli" / "stimulus_registry" / "shared1000.tsv"
    pd.read_csv(reg, sep="\t").query("mmmId != 11").to_csv(reg, sep="\t", index=False)
    with pytest.raises(ValueError, match="mmmId"):
        mmmget.betas(_run(env["bids"], 1), variant=FMRIPREP)
