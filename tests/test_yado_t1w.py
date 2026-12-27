"""What scripts/yado_t1w.sbatch records, and when it refuses to run.

The job script itself is run with bash on a made-up dataset. The container, the
weights and YADO are stand-ins, so the pinned values are swapped for theirs; the
checks around them are the script's own.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODEL = "oasis_t1w_1p0_u-ReN2N"
NAME = "sub-aa_ses-01_T1w"

APPTAINER = r"""#!/bin/bash
# exec [--nv] <image> <command...>: just enough of each command for the job to go on
out() { while [ $# -gt 0 ]; do [ "$1" = "$flag" ] && { echo x > "$2"; return; }; shift; done; }
case "$*" in
    *build-stamp.txt) echo fs-test-8 ;;
    *mri_synthstrip*) flag=-m; out "$@" ;;
    *mri_binarize*) flag=--o; out "$@" ;;
    *wrapper.py*) flag=-o; out "$@"; echo ran >> "$CALLS" ;;
    *yado_paste.py*) a=("$@"); n=$#; echo pasted > "${a[n-2]}"; echo '{"mask_fraction_inside_crop": 1.0}' > "${a[n-1]}" ;;
esac
"""


NVIDIA_SMI = """#!/bin/bash
echo "GPU 0: Test Card (UUID: GPU-0000)"
echo "  MIG 3g.40gb     Device  0: (UUID: MIG-0000)"
"""


def git(cwd: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *who, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit_all(repo: Path) -> str:
    if not (repo / ".git").exists():
        git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "c")
    return git(repo, "rev-parse", "HEAD")


class Job:
    def __init__(self, root: Path):
        self.bids, self.code, self.yado = root / "bids", root / "code", root / "images" / "yado"
        self.out = self.bids / "derivatives" / "yado"
        self.sidecar = self.out / "sub-aa" / "ses-01" / "anat" / "sub-aa_ses-01_desc-yado_T1w.json"
        self.calls = root / "calls"
        anat = self.bids / "sub-aa" / "ses-01" / "anat"
        self.weights = self.yado / "weights" / MODEL / MODEL
        for d in (anat, self.weights / "ckpt", self.yado / "repo", self.code / "scripts", root / "bin"):
            d.mkdir(parents=True)
        (anat / f"{NAME}.nii.gz").write_text("t1")
        (self.weights / "config.yml").write_text("c")
        (self.weights / "ckpt" / "last.pth").write_text("weights")
        (self.yado / "dagobah.sif").write_text("image")
        (self.yado / "repo" / "wrapper.py").write_text("w")
        (root / "images" / "license.txt").write_text("l")
        (root / "fs.sif").write_text("fs")
        self.yado_commit = commit_all(self.yado / "repo")

        text = (REPO / "scripts" / "yado_t1w.sbatch").read_text()
        for name, value in {
            "YADO_PIN": self.yado_commit,
            "CONTAINER_PIN": hashlib.sha256(b"image").hexdigest(),
            "WEIGHTS_PIN": hashlib.sha256(b"weights").hexdigest(),
        }.items():
            old = next(ln for ln in text.splitlines() if ln.strip().startswith(f"{name}="))
            text = text.replace(old, f"{name}={value}", 1)
        self.script = self.code / "scripts" / "yado_t1w.sbatch"
        self.script.write_text(text)
        shutil.copy(REPO / "scripts" / "yado_paste.py", self.code / "scripts")
        (self.code / "scripts" / "load_config.sh").write_text(
            f"export BIDS_DIR={self.bids} SINGULARITY_DIR={root}/images CODE_ROOT={self.code} FREESURFER_SIF={root}/fs.sif\n")
        self.commit = commit_all(self.code)
        for name, body in {"apptainer": APPTAINER, "nvidia-smi": NVIDIA_SMI}.items():
            (root / "bin" / name).write_text(body)
            (root / "bin" / name).chmod(0o755)
        # Without BASH_ENV and friends, which bring back the cluster's own `module`.
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("BASH_ENV", "ENV", "DERIV_ROOT", "YADO_MODEL") and not k.startswith("BASH_FUNC_")}
        self.env |= {"PATH": f"{root}/bin:{os.environ['PATH']}", "SUBJECT": "aa", "CALLS": str(self.calls),
                     "REPO_ROOT": str(self.code), "TMPDIR": str(root), "SLURM_JOB_ID": "7"}

    def run(self, **env: str) -> subprocess.CompletedProcess:
        # SLURM runs a copy taken at submission, from its own folder.
        spool = self.code.parent / "slurm_script"
        shutil.copy(self.script, spool)
        return subprocess.run(["bash", str(spool)], env=self.env | env, capture_output=True, text=True)

    def record(self) -> dict:
        return json.loads(self.sidecar.read_text())


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return Job(tmp_path)


@pytest.mark.parametrize("owner", ["", "1"], ids=["own checkout", "somebody else's checkout"])
def test_the_record_names_everything_that_ran(job, owner):
    env = {"GIT_TEST_ASSUME_DIFFERENT_OWNER": owner} if owner else {}
    done = job.run(**env)
    assert done.returncode == 0, done.stdout + done.stderr
    got = job.record()
    assert got["YADORepoCommit"] == job.yado_commit
    assert got["YADOWeights"]["SHA256"] == hashlib.sha256(b"weights").hexdigest()
    assert got["YADOContainer"]["SHA256"] == hashlib.sha256(b"image").hexdigest()
    assert got["FreeSurferVersion"] == "fs-test-8"
    assert (got["MaskAndPasteCode"]["Commit"], got["MaskAndPasteCode"]["Modified"]) == (job.commit, False)
    assert got["GPU"] == "GPU 0: Test Card MIG 3g.40gb"
    assert got["PasteQC"]["mask_fraction_inside_crop"] == 1.0
    tree = json.loads((job.out / "dataset_description.json").read_text())
    assert [g["Version"] for g in tree["GeneratedBy"]] == [job.yado_commit, job.commit, "fs-test-8"]


def test_nothing_runs_on_changed_pieces(job):
    def refused(why: str) -> None:
        done = job.run()
        assert done.returncode != 0 and why in done.stdout, done.stdout + done.stderr
        assert not job.out.exists()

    paste = job.code / "scripts" / "yado_paste.py"
    was = paste.read_text()
    paste.write_text(was + "# edit\n")
    refused("not as committed")
    paste.write_text(was)
    (job.weights / "ckpt" / "last.pth").write_text("other")
    refused("not the released file")
    (job.weights / "ckpt" / "last.pth").write_text("weights")
    (job.yado / "repo" / "wrapper.py").write_text("edited")
    refused("local edits")
    commit_all(job.yado / "repo")
    refused("not the pinned")


def test_an_edited_script_can_be_run_on_purpose_and_says_so(job):
    with open(job.script, "a") as f:
        f.write("# edit\n")
    assert job.run().returncode != 0
    assert job.run(ALLOW_MODIFIED="1").returncode == 0
    assert job.record()["MaskAndPasteCode"]["Modified"] is True


@pytest.mark.parametrize("edited", ["yado_paste.py", "yado_t1w.sbatch"])
def test_a_finished_image_is_kept_only_if_made_the_same_way(job, edited):
    assert job.run().returncode == 0
    (job.code / "unrelated").write_text("x")
    commit_all(job.code)  # the repo moving on is not another way of making the image
    again = job.run()
    assert again.returncode == 0 and "done already" in again.stdout
    assert job.calls.read_text().count("ran") == 1
    with open(job.code / "scripts" / edited, "a") as f:
        f.write("# another way\n")
    commit_all(job.code)
    mixed = job.run()
    assert mixed.returncode != 0 and "made another way" in mixed.stdout
