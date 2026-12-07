"""release.docs_check: the docs name the share's derivative trees, all of them and no others."""

import pytest

from release.docs_check import check_docs, documented_trees
from tests.release_fixtures import write

PAGE = """# Derivatives

This page describes dataset version 1.2.0.

```
derivatives/
├── alpha/      # maps
└── beta/       # tables
```

## Alpha maps (`alpha/`)

## beta

```
derivatives/alpha/
├── dataset_description.json
└── figures/
```
"""
SHARED = ["README", "sub-01/x.tsv", "derivatives/alpha/sub-01/a.nii.gz", "derivatives/beta/t.tsv"]


def _kinds(docs, paths=SHARED, version="1.2.0", withheld=()):
    return sorted((f.kind, f.match) for f in check_docs(docs, paths, version, withheld))


def test_matching_docs_have_no_findings(tmp_path):
    write(tmp_path / "derivatives.md", PAGE)
    assert _kinds(tmp_path) == []
    assert set(documented_trees(tmp_path)[0]) == {"alpha", "beta"}     # not alpha's own figures/


def test_a_documented_tree_must_be_shared_or_withheld(tmp_path):
    write(tmp_path / "derivatives.md", PAGE)
    write(tmp_path / "qa.md", "Decisions are in `derivatives/gamma/qc/`.\n")
    assert _kinds(tmp_path) == [("not-shared", "derivatives/gamma")]
    assert _kinds(tmp_path, withheld=["gamma"]) == []
    assert _kinds(tmp_path, SHARED + ["derivatives/gamma/x"], withheld=["gamma"]) == [
        ("withheld-but-shared", "derivatives/gamma")]


def test_a_shared_tree_needs_a_mention_and_its_own_heading(tmp_path):
    write(tmp_path / "derivatives.md", PAGE.replace("## beta\n", "## beta_other\n"))
    assert _kinds(tmp_path, SHARED + ["derivatives/delta/x"]) == [
        ("no-section", "derivatives/beta"), ("undocumented", "derivatives/delta")]


def test_the_docs_must_name_the_shared_version(tmp_path):
    write(tmp_path / "derivatives.md", PAGE)
    assert [k for k, _ in _kinds(tmp_path, version="1.3.0")] == ["version"]
    write(tmp_path / "derivatives.md", PAGE.replace("describes dataset", "renamed in dataset"))
    assert [k for k, _ in _kinds(tmp_path)] == ["version"]


def test_an_empty_docs_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="submodule"):
        check_docs(tmp_path, SHARED, "1.2.0")
