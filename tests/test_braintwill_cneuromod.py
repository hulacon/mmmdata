"""scripts/braintwill_encoding/cneuromod.py — the CNeuroMod friends register (synthetic data)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REGISTER = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding" / "cneuromod.py"
#: 8 segments over 7 episodes: the smallest pool whose 5 x 5 grouped CV can run.
TASKS = ["s01e04a", "s01e04b", "s01e08a", "s01e12a", "s02e04a", "s02e08a", "s02e12a", "s02e16a"]
VIDEO_S = 60.0
N_VOLS = 42
N_COLS = 60  # columns 0-29 in section S1, 30-59 in S2


@pytest.fixture(scope="module")
def reg():
    spec = importlib.util.spec_from_file_location("braintwill_encoding_cneuromod", REGISTER)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, SyntaxError) as exc:  # braintwill needs Python >= 3.12
        pytest.skip(f"braintwill.encoding not importable here: {exc}")
    return mod


def _manifest(tmp_path, subjects=("sub-01", "sub-02"), tasks=TASKS, repeat=None, drop_conf=None):
    rows = []
    for s in subjects:
        for i, t in enumerate(tasks):
            for ses in [f"ses-{i + 1:03d}"] + ([f"ses-0{50 + i}"] if repeat == (s, t) else []):
                for kind, stem in (("bold.dtseries.nii", "space-fsLR_den-91k_bold.dtseries.nii"),
                                   ("timeseries.tsv", "desc-confounds_timeseries.tsv")):
                    if kind == "timeseries.tsv" and drop_conf == (s, t):
                        continue
                    rows.append({"dataset": "friends.fmriprep", "subject": s, "session": ses, "task": t,
                                 "season": str(int(t[1:3])), "episode": "", "run": "", "role": "dev",
                                 "kind": kind, "path": f"friends.fmriprep/{s}/{ses}/func/{s}_{ses}_task-{t}_{stem}",
                                 "bytes": "0"})
    p = tmp_path / "manifest.tsv"
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False)
    return p


def _media(tmp_path, tasks=TASKS):
    for t in tasks:
        d = tmp_path / "media" / f"s{int(t[1:3])}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"friends_{t}.mkv").write_bytes(b"")
    return tmp_path / "media"


def _args(tmp_path, **kw):
    a = dict(manifest=tmp_path / "manifest.tsv", root=tmp_path / "root", media=tmp_path / "media", role="dev",
             subjects=None, regime="reference", work=tmp_path / "work", tasks=None, set=None,
             n_segments=len(TASKS), offset_s=-1.49, solver="random_search", n_iter=3, outer_folds=5,
             backend="numpy", cache=tmp_path / "cache")
    a.update(kw)
    return argparse.Namespace(**a)


# ---------------------------------------------------------------------------
# segments, timing rows, selection

def test_episode_groups_segment_halves(reg):
    assert reg.episode("s01e04a") == reg.episode("s01e04b") == "s01e04"
    assert reg.episode("s01e04") == "s01e04"


def test_a_repeated_showing_keeps_the_first_session(reg, tmp_path, capsys):
    m = _manifest(tmp_path, repeat=("sub-02", "s01e08a"))
    r = reg.runs(m)
    hit = r[(r.subject == "sub-02") & (r.task == "s01e08a")]
    assert len(hit) == 1 and hit.iloc[0].session == "ses-003"
    assert "first showing is kept" in capsys.readouterr().err


def test_a_run_without_confounds_is_refused(reg, tmp_path):
    m = _manifest(tmp_path, drop_conf=("sub-01", "s01e04a"))
    with pytest.raises(RuntimeError, match="no confounds row"):
        reg.runs(m)


def test_volume_rows_respect_the_offset_and_every_delay(reg):
    tr, delays = reg.TR, (3, 4, 5, 6, 7)
    nss = np.zeros(N_VOLS, bool)
    v0 = reg.volume_rows(N_VOLS, nss, VIDEO_S, 0.0, delays)
    v1 = reg.volume_rows(N_VOLS, nss, VIDEO_S, -tr, delays)
    assert v0[0] == 7 and v1[0] == 6  # video one TR earlier: one volume sooner has a full history
    for v, off in ((v0, 0.0), (v1, -tr)):
        start = v * tr - off
        assert (start - max(delays) * tr >= -1e-6).all() and (start + tr - min(delays) * tr <= VIDEO_S + 1e-6).all()
    nss[6] = True
    assert 6 not in reg.volume_rows(N_VOLS, nss, VIDEO_S, -tr, delays)


def test_select_keeps_whole_episodes_out_of_the_pool_and_is_fixed_once(reg, tmp_path):
    _manifest(tmp_path)
    _media(tmp_path)
    a = _args(tmp_path, n_mask=2, seed=0, force=False)
    reg.cmd_select(a)
    sel = json.loads((tmp_path / "work" / "selection.json").read_text())
    mask_eps = {reg.episode(t) for t in sel["mask"]}
    assert not mask_eps & {reg.episode(t) for t in sel["scored_order"]}
    assert sorted(sel["mask"] + sel["scored_order"]) == sorted(TASKS)
    reg.cmd_select(a)  # the same selection again is fine
    with pytest.raises(SystemExit, match="differs"):
        reg.cmd_select(_args(tmp_path, n_mask=2, seed=1, force=False))


def test_a_missing_video_is_refused(reg, tmp_path):
    _manifest(tmp_path)
    _media(tmp_path, TASKS[:-1])
    with pytest.raises(FileNotFoundError, match="videos are missing"):
        reg.segments(_args(tmp_path))


# ---------------------------------------------------------------------------
# features

def _frames(d: Path, name: str, cols: dict, n: int):
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"stimulus_id": "x", "time": 0.25 + 0.5 * np.arange(n), **cols})
    df.to_csv(d / f"{name}_frames.csv", index=False)


def test_features_drop_the_trailing_undefinable_frame_only(reg, tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "work" / "features" / "s01e04a"
    a = rng.normal(size=10)
    a[-1] = np.nan
    _frames(d, "m", {"m_1": a, "m_2": rng.normal(size=10)}, 10)
    f = reg.load_features(tmp_path / "work", "s01e04a", {"m": "^m_"})
    assert f.x.shape == (9, 2) and f.times[0] == 0.0
    a[3] = np.nan
    _frames(d, "m", {"m_1": a, "m_2": rng.normal(size=10)}, 10)
    with pytest.raises(RuntimeError, match="undefined value"):
        reg.load_features(tmp_path / "work", "s01e04a", {"m": "^m_"})
    with pytest.raises(KeyError, match="band 'z'"):
        reg.load_features(tmp_path / "work", "s01e04a", {"z": "^z_"})


# ---------------------------------------------------------------------------
# rois

def _cifti_axes(nib, n_vert=10, keep=None):
    keep = np.ones(n_vert, bool) if keep is None else keep
    vox = np.zeros((2, 2, 2), bool)
    vox[0, 0, 0] = vox[1, 1, 1] = True
    return (nib.cifti2.BrainModelAxis.from_mask(keep, name="CortexLeft")
            + nib.cifti2.BrainModelAxis.from_mask(keep, name="CortexRight")
            + nib.cifti2.BrainModelAxis.from_mask(vox, name="thalamus_left", affine=np.eye(4)))


def _rois_inputs(tmp_path, areas=("L_A_ROI", "R_A_ROI", "L_B_ROI", "R_B_ROI"), extra=None):
    nib = pytest.importorskip("nibabel")
    bm = _cifti_axes(nib)
    bold = tmp_path / "bold.dtseries.nii"
    nib.save(nib.cifti2.Cifti2Image(np.zeros((3, len(bm)), np.float32),
                                    nib.cifti2.Cifti2Header.from_axes((nib.cifti2.SeriesAxis(0, 1.49, 3), bm))), bold)
    keep = np.ones(10, bool)
    keep[0] = False  # medial wall left out of the dlabel, as in BALSA's
    lbm = (nib.cifti2.BrainModelAxis.from_mask(keep, name="CortexRight")  # other order than the BOLD's
           + nib.cifti2.BrainModelAxis.from_mask(keep, name="CortexLeft"))
    names = {0: ("???", (0, 0, 0, 0))}
    names.update({i + 1: (n, (1, 0, 0, 1)) for i, n in enumerate(list(areas) + ([extra] if extra else []))})
    key = {n: k for k, (n, _) in names.items()}
    # vertices 1-4 area A, 5-9 area B (or the extra label), per hemisphere
    data = []
    for st, v in zip(lbm.name, lbm.vertex):
        h = "L" if st.endswith("LEFT") else "R"
        a = f"{h}_A_ROI" if v < 5 else (extra if extra and v == 9 else f"{h}_B_ROI")
        data.append(key.get(a, 0))
    lab = nib.cifti2.LabelAxis(["parc"], [names])
    dlabel = tmp_path / "mmp.dlabel.nii"
    nib.save(nib.cifti2.Cifti2Image(np.array([data], np.float32), nib.cifti2.Cifti2Header.from_axes((lab, lbm))), dlabel)
    table = tmp_path / "areas.tsv"
    pd.DataFrame({"name": ["L_A_ROI", "R_A_ROI", "L_B_ROI", "R_B_ROI"],
                  "section": ["Sec_A", "Sec_A", "Sec_B", "Sec_B"]}).to_csv(table, sep="\t", index=False)
    return dlabel, bold, table


def test_rois_map_areas_to_sections_by_structure_and_vertex(reg, tmp_path):
    dlabel, bold, table = _rois_inputs(tmp_path)
    out = reg.grayordinate_sections(dlabel, bold, table)
    assert len(out) == 22
    left = out[out.structure == "CORTEX_LEFT"].set_index("vertex")
    assert left.loc[0, "section"] == "" and left.loc[1, "section"] == "Sec_A" and left.loc[7, "section"] == "Sec_B"
    assert left.loc[7, "area"] == "L_B_ROI"
    right = out[out.structure == "CORTEX_RIGHT"].set_index("vertex")
    assert right.loc[2, "area"] == "R_A_ROI"
    assert (out[out.vertex < 0]["section"] == "").all()  # voxels carry no section


def test_rois_refuse_an_unknown_label_or_a_missing_area(reg, tmp_path):
    dlabel, bold, table = _rois_inputs(tmp_path, extra="L_Z_ROI")
    with pytest.raises(ValueError, match="not HCP-MMP1 areas"):
        reg.grayordinate_sections(dlabel, bold, table)
    dlabel, bold, table = _rois_inputs(tmp_path, areas=("L_A_ROI", "R_A_ROI", "L_B_ROI"))
    with pytest.raises(ValueError, match="cover no grayordinate"):
        reg.grayordinate_sections(dlabel, bold, table)


# ---------------------------------------------------------------------------
# score + read: rescue.py's rule on this register

@pytest.fixture
def scored_root(reg, tmp_path, monkeypatch):
    """2 subjects x 8 segments; the member band drives section S1 only, the base every column."""
    pytest.importorskip("himalaya")
    _manifest(tmp_path)
    _media(tmp_path)
    monkeypatch.setattr(reg, "video_seconds", lambda path: VIDEO_S)
    work = tmp_path / "work"
    rng = np.random.default_rng(1)
    n_frames = int(VIDEO_S / 0.5)
    for t in TASKS:
        _frames(work / "features" / t, "m", {"base_1": rng.normal(size=n_frames), "base_2": rng.normal(size=n_frames),
                                             "mem_1": rng.normal(size=n_frames)}, n_frames)
    (work / "selection.json").write_text(json.dumps({"subjects": ["sub-01", "sub-02"], "mask": [],
                                                     "scored_order": TASKS}))
    a = _args(tmp_path)
    n_delays = len(reg.h.fs_enc.DELAYS_TR)
    for sub in ("sub-01", "sub-02"):
        wb = rng.normal(size=(2 * n_delays, N_COLS))  # one response per subject, every segment
        wm = rng.normal(size=(n_delays, 30))
        for t in TASKS:
            f = reg.load_features(work, t, {"base": "^base_", "mem": "^mem_"})
            v = reg.volume_rows(N_VOLS, np.zeros(N_VOLS, bool), VIDEO_S, a.offset_s)
            x, bands = reg.fir_design(f, v * reg.TR - a.offset_s, reg.TR, reg.h.fs_enc.DELAYS_TR, end=VIDEO_S)
            xb, xm = x[:, bands["base"]], x[:, bands["mem"]]
            y = rng.normal(size=(N_VOLS, N_COLS))
            y[v] += 0.8 * (xb @ wb)
            y[v, :30] += 0.8 * (xm @ wm)
            d = work / "cleaned" / sub
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{t}.npy", y.astype(np.float32))
            (d / f"{t}.json").write_text(json.dumps({"sub": sub, "task": t}))
    np.savez(work / "isc.npz", mask=np.ones(N_COLS, bool), valid=np.ones(N_COLS, bool))
    pd.DataFrame({"column": np.arange(N_COLS), "section": ["S1"] * 30 + ["S2"] * 30}).to_csv(
        work / "rois.tsv", sep="\t", index=False)
    return tmp_path


def test_read_rescues_by_the_section_the_member_drives(reg, scored_root, capsys):
    a = _args(scored_root)
    for sub in ("01", "02"):
        for bands in ("base=^base_", "base=^base_,mem=^mem_"):
            reg.cmd_score(argparse.Namespace(**{**vars(a), "sub": sub, "bands": bands}))
    out = scored_root / "read"
    reg.cmd_read(argparse.Namespace(**{**vars(a), "block": "T", "base": "base=^base_", "member": ["mem=^mem_"],
                                       "subs": None, "rois": None, "out": out}))
    got = json.loads((out / "rescue_T_friends.json").read_text())
    v = got["members"]["mem"]
    assert v["rescued"] and v["rescued_by"] == ["S1"]
    assert v["rois"]["S1"]["subjects_passing"] == ["sub-01", "sub-02"] and not v["rois"]["S2"]["pass"]
    assert max(got["group_sums_check_max_abs"].values()) < 1e-6
    assert (out / "rescue_T_friends.csv").exists()


def test_read_names_the_fit_it_cannot_find(reg, scored_root):
    a = _args(scored_root)
    with pytest.raises(SystemExit, match="is not scored"):
        reg.cmd_read(argparse.Namespace(**{**vars(a), "block": "T", "base": "base=^base_", "member": ["mem=^mem_"],
                                           "subs": "01", "rois": None, "out": scored_root / "read"}))


def test_read_refuses_a_member_named_like_a_base_band(reg, scored_root):
    a = _args(scored_root)
    with pytest.raises(SystemExit, match="collide"):
        reg.cmd_read(argparse.Namespace(**{**vars(a), "block": "T", "base": "base=^base_", "member": ["base=^mem_"],
                                           "subs": "01", "rois": None, "out": scored_root / "read"}))
