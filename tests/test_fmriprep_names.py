"""The resolver for fMRIPrep's native-space names: both name sets, both coregistration routes, every reader.

Layouts follow real 25.2 and 26.0 trees (run, session and subject level);
labels and transforms are made up.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from neuroimaging import fmriprep_layout as fl
from neuroimaging import fmriprep_names as fn
from neuroimaging import io as nio
from neuroimaging.constants import DEFAULT_VARIANT, DERIVATIVES_DIRS, NATIVE_SPACE

REPO = Path(__file__).resolve().parents[1]
P = "sub-aa_ses-01_task-t_run-01"
FMAP = "B0mapxsubaases01"
OLD = {"boldref": "desc-coreg_boldref.nii.gz", "hmc_boldref": "desc-hmc_boldref.nii.gz",
       "mask": "desc-brain_mask.nii.gz", "hmc_xfm": "from-orig_to-boldref_mode-image_desc-hmc_xfm.txt",
       "fmap_xfm": f"from-boldref_to-{FMAP}_mode-image_desc-fmap_xfm.txt",
       "coreg_xfm": "from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt"}
NEW = {"boldref": "space-run_boldref.nii.gz", "hmc_boldref": "space-orig_desc-hmc_boldref.nii.gz",
       "mask": "space-run_desc-brain_mask.nii.gz", "hmc_xfm": "from-orig_to-run_mode-image_desc-hmc_xfm.txt",
       "fmap_xfm": f"from-run_to-{FMAP}_mode-image_desc-fmap_xfm.txt",
       "coreg_xfm": "from-run_to-T1w_mode-image_desc-coreg_xfm.txt"}


def itk(path: Path, M: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = " ".join(repr(float(v)) for v in [*M[:3, :3].ravel(), *M[:3, 3]])
    path.write_text("#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_float_3_3\n"
                    f"Parameters: {params}\nFixedParameters: 0 0 0\n")
    return path


def rigid(axis: int, deg: float, shift) -> np.ndarray:
    a, b = [i for i in range(3) if i != axis]
    M, t = np.eye(4), np.deg2rad(deg)
    M[a, a] = M[b, b] = np.cos(t)
    M[a, b], M[b, a] = -np.sin(t), np.sin(t)
    M[:3, 3] = shift
    return M


RUN_STEP, TEMPLATE_STEP = rigid(0, 5, (1, -2, 3)), rigid(2, -9, (0, 4, 15))


def tree(root: Path, version: str, level: str = "run", prefix: str = P) -> Path:
    """One run's native files as that fMRIPrep writes them; returns its func folder."""
    names = OLD if int(version.split(".")[0]) < 26 else dict(NEW)
    sub, ses = prefix.split("_")[:2]
    func = root / sub / ses / "func"
    func.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"GeneratedBy": [{"Name": "fMRIPrep", "Version": version}]}))
    if level != "run":
        names["coreg_xfm"] = f"from-run_to-{level}_mode-image_desc-coreg_xfm.txt"
        where, stem = (func, f"{sub}_{ses}") if level == "session" else (root / sub / "func", sub)
        itk(where / f"{stem}_from-{level}_to-T1w_mode-image_desc-coreg_xfm.txt", TEMPLATE_STEP)
        (where / f"{stem}_space-{level}_boldref.nii.gz").touch()
    for name in names.values():
        (func / f"{prefix}_{name}").touch()
    itk(func / f"{prefix}_{names['coreg_xfm']}", RUN_STEP)
    for tail in ("desc-preproc_bold.nii.gz", "desc-confounds_timeseries.tsv", "space-T1w_boldref.nii.gz",
                 "space-T1w_desc-brain_mask.nii.gz"):
        (func / f"{prefix}_{tail}").touch()
    return func


# --- finding files -------------------------------------------------------------------------

@pytest.mark.parametrize("version, names", [("25.2.5", OLD), ("26.0.0rc1", NEW)])
def test_every_role_resolves_in_both_name_sets(tmp_path, version, names):
    func = tree(tmp_path, version)
    for role, name in names.items():
        assert fn.find(func, P, role) == func / f"{P}_{name}"
    assert fn.fieldmap_xfm(func, P) == (func / f"{P}_{names['fmap_xfm']}", FMAP)
    assert fn.run_prefixes(func) == [P]


@pytest.mark.parametrize("role", sorted(fn.SUFFIXES))
def test_no_match_names_the_patterns_and_the_folder(tmp_path, role):
    with pytest.raises(FileNotFoundError) as exc:
        fn.find(tmp_path, P, role)
    assert str(tmp_path) in str(exc.value) and all(s in str(exc.value) for s in fn.SUFFIXES[role])
    assert fn.find_or_none(tmp_path, P, role) is None
    with pytest.raises(FileNotFoundError, match="no runs"):
        fn.run_prefixes(tmp_path, role)


def test_two_matches_are_an_error_even_for_find_or_none(tmp_path):
    func = tree(tmp_path, "25.2.5")
    tree(tmp_path, "26.0.0")
    for role in fn.SUFFIXES:
        for look in (fn.find, fn.find_or_none):
            with pytest.raises(fn.AmbiguousOutput, match="2 files match") as exc:
                look(func, P, role)
            assert str(func) in str(exc.value)


def test_two_fieldmaps_for_one_run_are_ambiguous(tmp_path):
    func = tree(tmp_path, "26.0.0")
    (func / f"{P}_from-run_to-B0mapother_mode-image_desc-fmap_xfm.txt").touch()
    with pytest.raises(fn.AmbiguousOutput, match="B0mapother"):
        fn.fieldmap_xfm(func, P)


def test_a_task_without_runs_is_not_confused_with_a_numbered_one(tmp_path):
    short = "sub-aa_ses-01_task-t"
    func = tree(tmp_path, "26.0.0")
    with pytest.raises(FileNotFoundError):
        fn.find(func, short, "fmap_xfm")
    tree(tmp_path, "26.0.0", prefix=short)
    assert fn.find(func, short, "fmap_xfm").name == f"{short}_{NEW['fmap_xfm']}"
    assert fn.run_prefixes(func) == [short, P]


# --- run -> T1w ----------------------------------------------------------------------------

@pytest.mark.parametrize("version, level", [("25.2.5", "run"), ("26.0.0", "run"), ("26.0.0", "session"),
                                            ("26.0.0", "subject")])
def test_run_to_t1w_composes_in_fmriprep_order(tmp_path, version, level):
    chain = fn.run_to_t1w(tree(tmp_path, version, level), P)
    assert chain.level == level and len(chain.files) == (1 if level == "run" else 2)
    # a T1w point goes to the template first, then to the run
    want = RUN_STEP if level == "run" else RUN_STEP @ TEMPLATE_STEP
    np.testing.assert_allclose(chain.matrix(), want, atol=1e-12)
    pts = np.array([[10.0, -20.0, 30.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(chain.map_lps(pts), pts @ want[:3, :3].T + want[:3, 3], atol=1e-12)
    assert np.abs(TEMPLATE_STEP @ RUN_STEP - RUN_STEP @ TEMPLATE_STEP).max() > 0.5  # the order is tested


def test_centres_are_honoured(tmp_path):
    func = tree(tmp_path, "26.0.0")
    f = func / f"{P}_{NEW['coreg_xfm']}"
    f.write_text(f.read_text().replace("FixedParameters: 0 0 0", "FixedParameters: 3 4 5"))
    chain = fn.run_to_t1w(func, P)
    np.testing.assert_allclose(chain.map_lps(np.array([[3.0, 4.0, 5.0]]))[0], [3 + 1, 4 - 2, 5 + 3], atol=1e-12)
    np.testing.assert_allclose((chain.matrix() @ [3, 4, 5, 1])[:3], [4, 2, 8], atol=1e-12)


def test_one_tree_may_hold_runs_at_two_levels(tmp_path):
    alone = "sub-aa_ses-01_task-alone"
    func = tree(tmp_path, "26.0.0", "subject")
    tree(tmp_path, "26.0.0", "run", prefix=alone)
    assert [fn.run_to_t1w(func, p).level for p in (P, alone)] == ["subject", "run"]


def test_one_run_at_two_levels_is_ambiguous(tmp_path):
    func = tree(tmp_path, "26.0.0", "subject")
    tree(tmp_path, "26.0.0", "run")
    with pytest.raises(fn.AmbiguousOutput, match="from-run_to-T1w.*from-run_to-subject"):
        fn.run_to_t1w(func, P)


@pytest.mark.parametrize("level", ["session", "subject"])
def test_a_missing_template_step_is_an_error_not_half_a_transform(tmp_path, level):
    func = tree(tmp_path, "26.0.0", level)
    for f in tmp_path.rglob(f"*_from-{level}_to-T1w_*"):
        f.unlink()
    with pytest.raises(FileNotFoundError, match=f"no sub-aa.*_from-{level}_to-T1w"):
        fn.run_to_t1w(func, P)


# --- the gradient-warp guard -----------------------------------------------------------------

@pytest.mark.parametrize("version, needs", [("24.1.1", False), ("25.2.5", False), ("26.0.0rc1", True),
                                            ("26.0.0", True), ("27.1.0", True)])
def test_trees_from_26_need_the_gradient_warp(tmp_path, capsys, version, needs):
    tree(tmp_path, version)
    assert fn.needs_gradient_warp(tmp_path) is needs
    code = fn.main(["refuse-raw-bold", str(tmp_path), "a.sbatch"])
    err = capsys.readouterr().err
    assert code == (2 if needs else 0)
    assert ("a.sbatch" in err and "use_gnc" in err) if needs else err == ""


def test_a_tree_of_unknown_version_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset_description"):
        fn.needs_gradient_warp(tmp_path)
    for text in ("{}", '{"GeneratedBy": [{"Name": "other", "Version": "1.0"}]}',
                 '{"GeneratedBy": [{"Name": "fMRIPrep", "Version": "dev"}]}'):
        (tmp_path / "dataset_description.json").write_text(text)
        with pytest.raises(ValueError, match="version"):
            fn.needs_gradient_warp(tmp_path)
    assert fn.main(["refuse-raw-bold", str(tmp_path), "x"]) == 2


# --- readers ---------------------------------------------------------------------------------

@pytest.mark.parametrize("version, names", [("25.2.5", OLD), ("26.0.0", NEW)])
def test_runs_on_disk_and_layout_find_native_files(tmp_path, version, names):
    root = tmp_path / DERIVATIVES_DIRS[DEFAULT_VARIANT]
    func = tree(root, version)
    (run,) = nio.fmriprep_runs_on_disk(space=NATIVE_SPACE, bids_root=tmp_path)
    assert (run.mask, run.boldref) == tuple(func / f"{P}_{names[k]}" for k in ("mask", "boldref"))
    assert run.bold == func / f"{P}_desc-preproc_bold.nii.gz"
    assert fl.mask_path(root, "aa", "01", "t", "01", space=NATIVE_SPACE) == run.mask
    (run,) = nio.fmriprep_runs_on_disk(space="T1w", bids_root=tmp_path)
    assert run.mask.name == f"{P}_space-T1w_desc-brain_mask.nii.gz"


def test_native_pool_uses_the_composed_transform(tmp_path):
    """Two runs whose own steps differ by 0.3 mm, and one with another session's template step would differ more."""
    nib = pytest.importorskip("nibabel")
    root = tmp_path / DERIVATIVES_DIRS[DEFAULT_VARIANT]
    second = P.replace("run-01", "run-02")
    func = tree(root, "26.0.0", "subject")
    tree(root, "26.0.0", "subject", prefix=second)
    moved = RUN_STEP.copy()
    moved[0, 3] += 0.3
    itk(func / f"{second}_from-run_to-subject_mode-image_desc-coreg_xfm.txt", moved)
    for p in (P, second):
        nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.uint8), np.diag([2.0, 2, 2, 1])),
                 func / f"{p}_{NEW['mask']}")
    runs = nio.fmriprep_runs_on_disk(space=NATIVE_SPACE, bids_root=tmp_path)
    assert nio.check_native_pool(runs) == pytest.approx(0.3)


def _load(path: str):
    """A script as a module. Scripts put src/python on sys.path; the suite wants it there once."""
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_under_test", REPO / path)
    mod = importlib.util.module_from_spec(spec)
    before = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = before
    return mod


@pytest.mark.parametrize("version, level, n", [("25.2.5", "run", 1), ("26.0.0", "run", 1), ("26.0.0", "subject", 2)])
def test_prf_projection_and_fit_resolve_both(tmp_path, monkeypatch, version, level, n):
    prefix = "sub-aa_ses-01_task-prf_run-01"
    func = tree(tmp_path / DEFAULT_VARIANT, version, level, prefix=prefix)
    proj, fit = _load("scripts/project_prf_fsnative.py"), _load("scripts/fit_prf.py")
    for mod in (proj, fit):
        monkeypatch.setattr(mod, "DERIV_ROOT", tmp_path)
    assert len(proj.coreg_xfm("aa", "01").files) == n
    mask = func / f"{prefix}_{(OLD if n == 1 and version < '26' else NEW)['mask']}"
    assert proj.reference_mask({"space": "func", "subject": "aa", "session": "01"}) == mask
    assert fit.mask_path("aa", "01", 1) == mask
    with pytest.raises(SystemExit, match="no coreg xfm"):
        proj.coreg_xfm("aa", "02")


def test_arm_tree_refuses_a_tree_made_with_the_gradient_warp(tmp_path):
    from neuroimaging import alignment_candidates as ac

    tree(tmp_path / "prod", "26.0.0", "subject")
    with pytest.raises(RuntimeError, match="alignment-arm tree"):
        ac.build_arm_tree(tmp_path / "prod", tmp_path, "aa", "A", ["01"], ["t"], tmp_path / "out")


def test_run_fmriprep_refuses_stock_bold_processing_for_such_a_tree(tmp_path):
    rf = _load("scripts/run_fmriprep.py")
    tree(tmp_path / "new", "26.0.0")
    for kw in (dict(output_dir=tmp_path / "new"), dict(output_dir=tmp_path / "o", derivatives=tmp_path / "new")):
        with pytest.raises(RuntimeError, match="run_fmriprep.py"):
            rf.run_fmriprep(tmp_path, **kw)
    with pytest.raises(ValueError, match="singularity_dir"):  # past the guard: anatomy has no raw BOLD
        rf.run_fmriprep(tmp_path, output_dir=tmp_path / "new", anat_only=True)


@pytest.mark.parametrize("script", ["fmriprep_t1w_backfill", "fmriprep_session_refit"])
def test_resampling_jobs_check_the_tree_before_they_start_fmriprep(script):
    text = (REPO / "scripts" / f"{script}.sbatch").read_text()
    assert text.index("fmriprep_names refuse-raw-bold") < text.index("singularity run")


# --- resample_bold_to_func.py ------------------------------------------------------------------

def _resampler_world(tmp_path, version):
    func = tree(tmp_path / "deriv", version, "run" if version < "26" else "subject")
    (func / f"{P}_desc-preproc_bold.nii.gz").unlink()
    fmap, raw = func.parent / "fmap", tmp_path / "in" / "sub-aa" / "ses-01" / "func"
    fmap.mkdir(), raw.mkdir(parents=True)
    for desc in ("coeff", "epi"):
        (fmap / f"sub-aa_ses-01_run-01_fmapid-{FMAP}_desc-{desc}_fieldmap.nii.gz").touch()
    (raw / f"{P}_bold.nii.gz").touch()
    (raw / f"{P}_bold.json").write_text(json.dumps(
        {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05, "RepetitionTime": 1.5}))
    entry = {k: str(tmp_path / f"{k}.nii.gz") for k in ("source", "warp", "jacobian")}
    for p in entry.values():
        Path(p).touch()
    gmap = tmp_path / "map.json"
    gmap.write_text(json.dumps({f"sub-aa/ses-01/func/{P}_bold.nii.gz": entry}))
    argv = ["x", "--subject", "aa", "--session", "01", "--bids-dir", str(tmp_path), "--fmriprep-dir", "deriv",
            "--nordic-dir", "in", "--work-dir", str(tmp_path / "w")]
    return func, gmap, entry, argv


def _fake_interfaces(monkeypatch, calls, traits):
    """Stand-ins for fMRIPrep's interfaces that record their inputs."""
    def interface(name):
        class Node:
            def __init__(self, **kw):
                self.kw = kw
                self.inputs = types.SimpleNamespace(copyable_trait_names=lambda: traits)

            def run(self, cwd=None):
                out = Path(cwd) / f"{name}.nii.gz"
                out.touch()
                calls[name] = {**{k: v for k, v in vars(self.inputs).items() if k != "copyable_trait_names"}, **self.kw}
                return types.SimpleNamespace(outputs=types.SimpleNamespace(out_file=str(out)))
        return Node
    mod = types.ModuleType("fmriprep.interfaces.resampling")
    for n in ("ResampleSeries", "ReconstructFieldmap", "ReconstructGradient"):
        setattr(mod, n, interface(n))
    pkg, sub = types.ModuleType("fmriprep"), types.ModuleType("fmriprep.interfaces")
    sub.resampling = mod
    for name, m in (("fmriprep", pkg), ("fmriprep.interfaces", sub), ("fmriprep.interfaces.resampling", mod)):
        monkeypatch.setitem(sys.modules, name, m)


def test_resampler_refuses_a_26_tree_without_the_map_and_an_old_tree_with_one(tmp_path, monkeypatch, capsys):
    rb = _load("scripts/resample_bold_to_func.py")
    for version, extra, message in (("26.0.0", False, "gradient-nonlinearity"), ("25.2.5", True, "not unwarped")):
        root = tmp_path / version
        _, gmap, _, argv = _resampler_world(root, version)
        monkeypatch.setattr(sys, "argv", argv + (["--gnc-map", str(gmap)] if extra else []))
        with pytest.raises(SystemExit) as exc:
            rb.main()
        assert exc.value.code == 1 and message in capsys.readouterr().out


def test_resampler_applies_the_warp_to_the_series_before_unwarping(tmp_path, monkeypatch, capsys):
    rb, calls = _load("scripts/resample_bold_to_func.py"), {}
    func, gmap, entry, argv = _resampler_world(tmp_path, "26.0.0")
    monkeypatch.setattr(sys, "argv", argv + ["--gnc-map", str(gmap)])

    _fake_interfaces(monkeypatch, calls, ["in_file"])
    with pytest.raises(SystemExit):  # an unpatched container fails the run, and the job
        rb.main()
    assert "cannot apply the gradient warp" in capsys.readouterr().out
    assert not (func / f"{P}_desc-preproc_bold.nii.gz").exists()

    _fake_interfaces(monkeypatch, calls, ["in_file", "gnc_warp"])
    rb.main()
    series, fmap = calls["ResampleSeries"], calls["ReconstructFieldmap"]
    assert (series["in_file"], series["gnc_warp"], series["gnc_jacobian"]) == tuple(entry.values())
    assert series["transforms"] == [str(func / f"{P}_{NEW['hmc_xfm']}")]
    assert series["ref_file"] == str(func / f"{P}_{NEW['boldref']}")
    assert fmap["transforms"] == [str(func / f"{P}_{NEW['fmap_xfm']}")] and fmap["inverse"] == [True]
    assert (func / f"{P}_desc-preproc_bold.nii.gz").exists()


def test_resampler_brings_the_fieldmap_to_the_run_without_the_warp_too(tmp_path, monkeypatch):
    """run -> fieldmap is inverted, as in every fMRIPrep; uninverted, the field lands in the wrong place."""
    rb, calls = _load("scripts/resample_bold_to_func.py"), {}
    func, _, _, argv = _resampler_world(tmp_path, "25.2.5")
    monkeypatch.setattr(sys, "argv", argv)
    _fake_interfaces(monkeypatch, calls, ["in_file"])
    rb.main()
    fmap, series = calls["ReconstructFieldmap"], calls["ResampleSeries"]
    assert fmap["transforms"] == [str(func / f"{P}_{OLD['fmap_xfm']}")] and fmap["inverse"] == [True]
    assert series["transforms"] == [str(func / f"{P}_{OLD['hmc_xfm']}")] and "gnc_warp" not in series
    assert series["fieldmap"].startswith(str(tmp_path / "w"))  # intermediates stay in the work dir


def _patch_dir(root: Path) -> Path:
    d, site = root / "patches" / "fmriprep" / "0.0.0", "/opt/lib/site-packages"
    names = ("nipost/resampling.py", "fmriprep/interfaces/resampling.py")
    for n in names:
        (d / n).parent.mkdir(parents=True)
        (d / n).touch()
    (d / "SHA256SUMS").write_text("".join(f"{'0' * 64}  {site}/{n}\n" for n in names))
    return d


def _patch_binds(tmp_path: Path, patch_dir: Path, image_matches: bool = True):
    """Run the bind script with a stand-in singularity whose checksum check passes or fails."""
    stub = tmp_path / "bin" / "singularity"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(f"#!/bin/bash\ncat > /dev/null\nexit {0 if image_matches else 1}\n")
    stub.chmod(0o755)
    (tmp_path / "image.sif").touch()
    env = {"PATH": f"{stub.parent}:/usr/bin:/bin"}  # no BASH_ENV: it would load real modules
    return subprocess.run(["bash", REPO / "scripts" / "gnc_patch_binds.sh", patch_dir, tmp_path / "image.sif"],
                          env=env, capture_output=True, text=True)


def test_patch_binds_cover_every_patched_file(tmp_path):
    d = _patch_dir(tmp_path)
    out = _patch_binds(tmp_path, d)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [f"{d}/{n}:/opt/lib/site-packages/{n}:ro" for n in
                                  ("nipost/resampling.py", "fmriprep/interfaces/resampling.py")]


def test_patch_binds_refuse_an_absent_or_partial_patch_and_another_release(tmp_path):
    d = _patch_dir(tmp_path)
    assert "no patch directory" in _patch_binds(tmp_path, tmp_path / "absent").stderr
    out = _patch_binds(tmp_path, d, image_matches=False)
    assert out.returncode == 1 and "does not hold" in out.stderr and not out.stdout
    (d / "fmriprep/interfaces/resampling.py").unlink()
    out = _patch_binds(tmp_path, d)
    assert out.returncode == 1 and "incomplete" in out.stderr
    (d / "SHA256SUMS").unlink()
    assert "no SHA256SUMS" in _patch_binds(tmp_path, d).stderr


def test_resampler_map_must_cover_every_run(tmp_path):
    rb = _load("scripts/resample_bold_to_func.py")
    _, gmap, entry, _ = _resampler_world(tmp_path, "26.0.0")
    assert rb.load_gnc_map(gmap, "sub-aa", "ses-01", [P]) == {P: entry}
    with pytest.raises(KeyError, match="no entry for sub-aa/ses-01/func/sub-aa_ses-01_task-u_bold"):
        rb.load_gnc_map(gmap, "sub-aa", "ses-01", [P, "sub-aa_ses-01_task-u"])
    Path(entry["warp"]).unlink()
    with pytest.raises(FileNotFoundError, match="warp.nii.gz"):
        rb.load_gnc_map(gmap, "sub-aa", "ses-01", [P])


def test_resampler_fieldmap_must_be_unique(tmp_path):
    rb = _load("scripts/resample_bold_to_func.py")
    func, *_ = _resampler_world(tmp_path, "25.2.5")
    fmap = func.parent / "fmap"
    assert [Path(p).name.split("desc-")[1].split("_")[0] for p in rb.find_fmap_files(fmap, FMAP)] == ["coeff", "epi"]
    (fmap / f"sub-aa_ses-01_run-02_fmapid-{FMAP}_desc-coeff_fieldmap.nii.gz").touch()
    with pytest.raises(FileNotFoundError, match="found 2"):
        rb.find_fmap_files(fmap, FMAP)


# --- one home for the names ----------------------------------------------------------------------

def test_no_other_code_spells_the_renamed_files():
    """Readers ask fmriprep_names; a name spelled elsewhere would read one fMRIPrep version only."""
    renamed = re.compile(r"desc-(coreg|hmc)_boldref|space-run_|from-(boldref|run)_to-|from-orig_to-(boldref|run)")
    found = []
    for path in [*(REPO / "src").rglob("*.py"), *(REPO / "scripts").rglob("*.py")]:
        if path.name == "fmriprep_names.py":
            continue
        root = ast.parse(path.read_text())
        docs = {id(n.value) for n in ast.walk(root) if isinstance(n, ast.Expr)}  # docstrings may name them
        found += [f"{path.relative_to(REPO)}:{n.lineno}" for n in ast.walk(root)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                  and renamed.search(n.value)]
    assert not found
