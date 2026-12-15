"""release.share: the collaborator share tree (allowlisted hard-link copy)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from release import share
from release.share import MARKER, ShareConfig, check_share_root, find_transcripts, plan, sync
from release.stage import StageError
from tests.release_fixtures import TRANSCRIPT_REL, make_env, write, write_config

REPO_ROOT = Path(__file__).resolve().parents[1]

TOP = ("dataset_description.json", "README*", "participants.tsv", "CHANGES")
INCLUDE = ("sub-*", "phenotype", "derivatives/fmriprep")
EXCLUDE = ("sub-*/*_task-FINrecall*_beh.*", "sub-*/*word_timestamps*.csv")
WORD_TIMES = "sub-01/ses-29/beh/recording_mic_YYYY_MM_DD_word_timestamps.csv"


def env(tmp_path):
    """work/ = synthetic BIDS root with the private material a share must leave out."""
    cfg, work, _, _ = make_env(tmp_path)
    write(work / "participants.tsv", "participant_id\nsub-01\nsub-02\n")
    write(work / "CHANGES", "1.9.0 2000-01-01\n - first\n\n1.10.0 2000-02-01\n - second\n")
    write(work / "code" / "private-repo" / "notes.md", "lab code\n")
    write(work / "logs" / "job.out", "log\n")
    write(work / "derivatives" / "scratchpad" / "x.tsv", "a\n1\n")
    write(work / WORD_TIMES, "word,start,end\nhello,0.1,0.4\n")
    write(work / "sub-01" / "ses-01" / "anat" / "sub-01_ses-01_T1w.nii.gz", "nifti")
    surf = work / "derivatives" / "fmriprep" / "sourcedata" / "freesurfer" / "sub-01" / "surf"
    write(surf / "lh.white.preaparc.H", "surface")
    os.symlink("lh.white.preaparc.H", surf / "lh.white.H")
    scfg = ShareConfig(share_dir=tmp_path / "share", top_files=TOP, include=INCLUDE, exclude=EXCLUDE)
    return cfg, scfg, work


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}


# --- guard -------------------------------------------------------------------

def test_guard_refuses_the_bids_root_and_inside_it(tmp_path):
    cfg, scfg, work = env(tmp_path)
    for bad in (work, work / "share"):
        with pytest.raises(StageError, match="BIDS root"):
            check_share_root(bad, cfg)


def test_guard_refuses_source_dir_and_a_parent_of_either(tmp_path):
    cfg, scfg, work = env(tmp_path)
    with pytest.raises(StageError, match="source-data"):
        check_share_root(cfg.source_dir / "share", cfg)
    with pytest.raises(StageError, match="contains"):
        check_share_root(tmp_path, cfg)


def test_guard_refuses_a_nonempty_directory_it_did_not_build(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    write(scfg.share_dir / "someone_elses.txt", "keep me\n")
    with pytest.raises(StageError, match="marker"):
        sync(scfg.share_dir, cfg, scfg)
    assert (scfg.share_dir / "someone_elses.txt").read_text() == "keep me\n"


# --- what goes in --------------------------------------------------------------

def test_sync_links_only_the_allowlist(tmp_path):
    cfg, scfg, work = env(tmp_path)
    rep = sync(scfg.share_dir, cfg, scfg)
    got = files(scfg.share_dir)
    assert {"dataset_description.json", "README", "participants.tsv",
            "phenotype/final_debriefing.tsv", "sub-01/sub-01_sessions.tsv",
            "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz",
            "derivatives/fmriprep/dataset_description.json", MARKER} <= got
    for private in ("code/private-repo/notes.md", "logs/job.out", "derivatives/scratchpad/x.tsv",
                    TRANSCRIPT_REL, TRANSCRIPT_REL.replace(".tsv", ".json"), WORD_TIMES):
        assert private not in got
    assert {TRANSCRIPT_REL, WORD_TIMES} <= set(rep.excluded)
    assert not rep.failed and not rep.refused and not rep.unmatched


def test_files_are_hard_links_and_the_working_tree_is_unchanged(tmp_path):
    cfg, scfg, work = env(tmp_path)
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file() and not p.is_symlink()}
    sync(scfg.share_dir, cfg, scfg)
    assert os.path.samefile(work / "README", scfg.share_dir / "README")
    assert {p: p.read_bytes() for p in before} == before
    assert files(work) >= {p.relative_to(work).as_posix() for p in before}


def test_internal_symlink_becomes_a_link_to_its_target(tmp_path):
    cfg, scfg, work = env(tmp_path)
    sync(scfg.share_dir, cfg, scfg)
    alias = scfg.share_dir / "derivatives/fmriprep/sourcedata/freesurfer/sub-01/surf/lh.white.H"
    assert alias.is_file() and not alias.is_symlink()
    assert os.path.samefile(alias, alias.with_name("lh.white.preaparc.H"))


def test_symlink_leaving_its_directory_is_refused(tmp_path):
    cfg, scfg, work = env(tmp_path)
    os.symlink(work / "code" / "private-repo" / "notes.md", work / "sub-01" / "leak.md")
    rep = sync(scfg.share_dir, cfg, scfg)
    assert [r for r, _ in rep.refused] == ["sub-01/leak.md"]
    assert not (scfg.share_dir / "sub-01" / "leak.md").exists()


def test_unmatched_include_pattern_is_reported_by_a_dry_run_and_refused_by_a_sync(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    scfg = ShareConfig(scfg.share_dir, scfg.top_files, scfg.include + ("derivatives/mriqcc",), scfg.exclude)
    assert sync(scfg.share_dir, cfg, scfg, dry_run=True).unmatched == ["derivatives/mriqcc"]
    with pytest.raises(StageError, match="derivatives/mriqcc"):
        sync(scfg.share_dir, cfg, scfg)
    assert not scfg.share_dir.exists()


def test_dry_run_writes_nothing(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    rep = sync(scfg.share_dir, cfg, scfg, dry_run=True)
    assert rep.linked and not scfg.share_dir.exists()


# --- sync in place -----------------------------------------------------------

def test_second_sync_changes_nothing(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    first = sync(scfg.share_dir, cfg, scfg)
    inodes = {p: p.stat().st_ino for p in scfg.share_dir.rglob("*") if p.is_file()}
    second = sync(scfg.share_dir, cfg, scfg)
    assert second.kept == len(first.linked)
    assert not (second.linked or second.relinked or second.pruned)
    assert {p: p.stat().st_ino for p in inodes} == inodes


def test_sync_prunes_what_left_the_source_or_the_allowlist(tmp_path):
    cfg, scfg, work = env(tmp_path)
    sync(scfg.share_dir, cfg, scfg)
    (work / "sub-01" / "ses-01" / "anat" / "sub-01_ses-01_T1w.nii.gz").unlink()
    narrower = ShareConfig(scfg.share_dir, scfg.top_files, ("sub-*", "phenotype"), scfg.exclude)
    rep = sync(scfg.share_dir, cfg, narrower)
    assert "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz" in rep.pruned
    assert not (scfg.share_dir / "derivatives").exists()      # emptied dirs removed
    assert not (scfg.share_dir / "sub-01" / "ses-01" / "anat").exists()
    assert (work / "derivatives" / "fmriprep" / "dataset_description.json").exists()


def test_renaming_an_included_directory_does_not_empty_the_share(tmp_path):
    cfg, scfg, work = env(tmp_path)
    sync(scfg.share_dir, cfg, scfg)
    before = files(scfg.share_dir)
    (work / "derivatives" / "fmriprep").rename(work / "derivatives" / "fmriprep_old")
    write(work / "sub-01" / "late.tsv", "a\n")
    with pytest.raises(StageError, match="derivatives/fmriprep"):
        sync(scfg.share_dir, cfg, scfg)
    assert files(scfg.share_dir) == before                    # nothing pruned, nothing added
    rep = sync(scfg.share_dir, cfg, scfg, dry_run=True)
    assert "derivatives/fmriprep/dataset_description.json" in rep.pruned


def test_sync_relinks_a_file_replaced_by_rename(tmp_path):
    cfg, scfg, work = env(tmp_path)
    sync(scfg.share_dir, cfg, scfg)
    new = work / "README.new"
    new.write_text("updated\n")
    os.replace(new, work / "README")                       # new inode in the working tree
    assert (scfg.share_dir / "README").read_text() != "updated\n"
    rep = sync(scfg.share_dir, cfg, scfg)
    assert rep.relinked == ["README"]
    assert (scfg.share_dir / "README").read_text() == "updated\n"


# --- versions ----------------------------------------------------------------

def _sync_version(cfg, scfg, **kw):
    sync(scfg.share_dir, cfg, scfg)
    return share.write_version(scfg.share_dir, "abc1234", **kw)


def test_version_files_name_the_state_and_survive_the_next_sync(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    first = _sync_version(cfg, scfg, record_dir=tmp_path / "private")
    assert first["dataset_version"] == "1.10.0" and first["changes"] is None
    manifest = share.read_manifest(scfg.share_dir / share.MANIFEST_NAME)
    assert set(manifest) == files(scfg.share_dir) - share.GENERATED
    assert json.loads((scfg.share_dir / share.VERSION_NAME).read_text())["files"] == len(manifest)
    for name in (share.VERSION_NAME, share.MANIFEST_NAME):
        assert (tmp_path / "private" / name).read_bytes() == (scfg.share_dir / name).read_bytes()
    assert sync(scfg.share_dir, cfg, scfg).pruned == []
    again = share.write_version(scfg.share_dir, "abc1234")
    assert again["manifest_sha256"] == first["manifest_sha256"]
    assert not any(again["changes"].values()) and not again["same_version"]


def test_manifest_shows_an_in_place_edit_the_link_report_misses(tmp_path):
    cfg, scfg, work = env(tmp_path)
    _sync_version(cfg, scfg)
    with open(work / "participants.tsv", "a") as fh:      # same inode: nothing to relink
        fh.write("sub-03\n")
    write(work / "sub-01" / "new.tsv", "a\n")
    (work / "README").unlink()
    ver = _sync_version(cfg, scfg)
    assert ver["changes"] == dict(added=["sub-01/new.tsv"], removed=["README"], changed=["participants.tsv"])
    assert ver["same_version"]


def test_a_new_changes_entry_is_a_new_version(tmp_path):
    cfg, scfg, work = env(tmp_path)
    _sync_version(cfg, scfg)
    with open(work / "CHANGES", "a") as fh:
        fh.write("\n1.11.0 2000-03-01\n - third\n")
    ver = _sync_version(cfg, scfg)
    assert ver["dataset_version"] == "1.11.0" and not ver["same_version"]


def test_changes_without_a_version_is_refused(tmp_path):
    write(tmp_path / "CHANGES", "Revision history\n - 1.0.0 is mentioned here\n")
    with pytest.raises(StageError, match="no 'X.Y.Z"):
        share.dataset_version(tmp_path)


# --- checks ------------------------------------------------------------------

def test_find_transcripts_flags_recall_not_cue_words(tmp_path):
    root = tmp_path / "t"
    write(root / "sub-01/beh/a_word_timestamps.csv", "word,start,end\nhi,0,1\n")
    write(root / "sub-01/beh/renamed.csv", "﻿word,start,end\nhi,0,1\n")
    write(root / "sub-01/beh/harmonized_beh.tsv", "onset\tduration\tword\trecording_onset\n")
    write(root / "sub-01/beh/cue_beh.tsv", "onset\tduration\ttrial_type\tword\timage1\n")
    write(root / "stimuli/films/dialogue.tsv", "word\tstart\tend\n")
    got = {f.path for f in find_transcripts(root)}
    assert got == {"sub-01/beh/a_word_timestamps.csv", "sub-01/beh/renamed.csv",
                   "sub-01/beh/harmonized_beh.tsv"}


def test_built_tree_passes_the_transcript_check(tmp_path):
    cfg, scfg, work = env(tmp_path)
    assert find_transcripts(work)                           # the working tree has some
    sync(scfg.share_dir, cfg, scfg)
    assert find_transcripts(scfg.share_dir) == []


def test_media_check_passes_listed_stimulus_audio_only(tmp_path):
    root = tmp_path / "t"
    feat = "derivatives/stimuli_features"
    write(root / feat / "movies/a-film/audio.m4a", "x")
    write(root / feat / "tb/sub-01/ses-04/run/movies/run/audio.m4a", "x")
    write(root / feat / "tb/sub-01/ses-04/run/recording.m4a", "x")
    write(root / "sub-01/ses-04/beh/audio.m4a", "x")
    scfg = ShareConfig(root, (), (), (), (f"{feat}/movies/*/audio.m4a", f"{feat}/tb/*/audio.m4a"))
    assert {f.path for f in share.find_participant_media(root, scfg)} == {
        f"{feat}/tb/sub-01/ses-04/run/recording.m4a", "sub-01/ses-04/beh/audio.m4a"}


def test_configured_share_leaves_out_viewer_pages_with_an_anatomical_underlay(tmp_path):
    cfg, _, work = env(tmp_path)
    live = share.load_share_config(REPO_ROOT / "config")
    write(work / "derivatives/prf/sub-01/sub-01_desc-R2_prf.nii.gz", "map")
    write(work / "derivatives/prf/sub-01/viz/sub-01_space-T1w_desc-viewer.html", "underlay")
    write(work / "derivatives/nilearn_glm/sub-01/viz/index.html", "underlay")
    got = plan(work, live).links
    assert "derivatives/prf/sub-01/sub-01_desc-R2_prf.nii.gz" in got
    assert not [p for p in got if "/viz/" in p]


def test_configured_share_has_per_run_betas_but_not_the_whole_fit_pickles(tmp_path):
    cfg, _, work = env(tmp_path)
    live = share.load_share_config(REPO_ROOT / "config")
    tree = "derivatives/glmsingle_tb"
    run = f"{tree}/sub-01/ses-04/func/sub-01_ses-04_task-TBencoding_run-01_arm-enc_desc-TYPED_betas"
    keep = {f"{tree}/dataset_description.json", f"{run}.nii.gz", f"{run}.tsv", f"{run}.json",
            f"{tree}/sub-01/enc/trial_info.csv", f"{tree}/sub-01/enc/hrf/sub-01_desc-hrfindex_dseg.nii.gz"}
    for rel in keep | {f"{tree}/sub-01/enc/glmsingle_outputs/TYPED_FITHRF_GLMDENOISE_RR.npy"}:
        write(work / rel, "x")
    assert {p for p in plan(work, live).links if p.startswith(tree)} == keep


# --- CLI ---------------------------------------------------------------------

def _cli(tmp_path, cfg, scfg, *args):
    cdir = write_config(tmp_path, cfg)
    with open(cdir / "base.toml", "a") as fh:
        fh.write(f'\n[share]\nshare_dir = "{scfg.share_dir}"\n'
                 f"top_files = {json.dumps(list(scfg.top_files))}\n"
                 f"include = {json.dumps(list(scfg.include))}\n"
                 f"exclude = {json.dumps(list(scfg.exclude))}\n")
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "share_tree.py"),
                           "--config-dir", str(cdir), *args], capture_output=True, text=True)


def test_cli_sync_then_check_is_clean_and_report_stays_private(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    report = tmp_path / "private" / "sync.json"
    r = _cli(tmp_path, cfg, scfg, "sync", "--report", str(report))
    assert r.returncode == 0, r.stderr
    assert json.loads(report.read_text())["linked"] > 0
    r = _cli(tmp_path, cfg, scfg, "check")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _cli(tmp_path, cfg, scfg, "sync", "--report", str(scfg.share_dir / "r.json"))
    assert r.returncode == 2 and "would ship" in r.stderr


def test_cli_sync_records_versions_and_diff_lists_the_change(tmp_path):
    cfg, scfg, work = env(tmp_path)
    for n in ("a", "b"):
        r = _cli(tmp_path, cfg, scfg, "sync", "--report", str(tmp_path / "private" / n / "sync.json"))
        assert r.returncode == 0, r.stderr
        assert ("add an entry" in r.stdout) == (n == "b")
        write(work / "sub-01" / "late.tsv", "a\n")
    r = _cli(tmp_path, cfg, scfg, "diff", *(str(tmp_path / "private" / n / share.MANIFEST_NAME) for n in "ab"))
    assert r.returncode == 0 and r.stdout == "added\tsub-01/late.tsv\n"


def test_cli_docs_reads_the_synced_version(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    docs = tmp_path / "docs"
    write(docs / "d.md", "This describes dataset version 1.10.0.\n\n## fmriprep\n\n`derivatives/fmriprep`\n")
    assert _cli(tmp_path, cfg, scfg, "docs", str(docs)).returncode == 2       # nothing synced yet
    assert _cli(tmp_path, cfg, scfg, "sync").returncode == 0
    r = _cli(tmp_path, cfg, scfg, "docs", str(docs))
    assert r.returncode == 0, r.stdout + r.stderr
    write(docs / "e.md", "`derivatives/scratchpad`\n")
    r = _cli(tmp_path, cfg, scfg, "docs", str(docs))
    assert r.returncode == 1 and "e.md\t1\tnot-shared\tderivatives/scratchpad" in r.stdout


def test_cli_check_finds_a_transcript_planted_in_the_tree(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    assert _cli(tmp_path, cfg, scfg, "sync").returncode == 0
    write(scfg.share_dir / "sub-01/beh/stray.csv", "word,start,end\nhi,0,1\n")
    r = _cli(tmp_path, cfg, scfg, "check")
    assert r.returncode == 1 and "sub-01/beh/stray.csv" in r.stdout


def test_cli_exits_2_on_an_unmatched_include(tmp_path):
    cfg, scfg, _ = env(tmp_path)
    scfg = ShareConfig(scfg.share_dir, scfg.top_files, scfg.include + ("derivatives/nope",), scfg.exclude)
    r = _cli(tmp_path, cfg, scfg, "plan")
    assert r.returncode == 2 and "UNMATCHED\tderivatives/nope" in r.stdout
    r = _cli(tmp_path, cfg, scfg, "sync")
    assert r.returncode == 2 and "derivatives/nope" in r.stderr
    assert not scfg.share_dir.exists()                        # no version stamp either


def test_repo_config_has_a_share_section():
    scfg = share.load_share_config(REPO_ROOT / "config")
    assert "sub-*" in scfg.include and scfg.exclude
    assert scfg.share_dir.name == "mmmdata-share"
