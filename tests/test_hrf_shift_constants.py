"""One HRF shift: every copy of it equals ``[mmmget] hrf_shift_s``.

``functional_space/films.py`` reads the config. ``pattern_similarity`` and
``srm_stimulus_space`` keep constants, because their rawTR cache was built at
+3 TRs and a config change cannot move it. Changing the configured shift
therefore fails here, rather than leaving the analyses silently apart.
"""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

from mmmget import stimulus_features
from mmmget.selection import shift_seconds

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load(relpath: str, monkeypatch):
    path = SCRIPTS / relpath
    # films.py imports its siblings by bare name; undo its path entries after.
    monkeypatch.setattr(sys, "path", list(sys.path))
    name = "hrf_shift_" + relpath.removesuffix(".py").replace("/", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_base_config_sets_the_shift_and_the_code_default_matches():
    with open(REPO_ROOT / "config" / "base.toml", "rb") as f:
        base = tomllib.load(f)
    assert base["mmmget"]["hrf_shift_s"] == stimulus_features.HRF_SHIFT_S


def test_films_reads_the_configured_shift(monkeypatch):
    monkeypatch.setattr("mmmget._config.load_config", lambda: {"mmmget": {"hrf_shift_s": 6.0}})
    assert _load("functional_space/films.py", monkeypatch).SHIFT_S == 6.0


def test_films_shift_is_the_standard_one(monkeypatch):
    assert _load("functional_space/films.py", monkeypatch).SHIFT_S == shift_seconds()


def test_pattern_similarity_constant_matches_config(monkeypatch):
    ps = _load("pattern_similarity/shared.py", monkeypatch)
    assert ps.HRF_SHIFT_TRS * ps.TR == pytest.approx(shift_seconds())


def test_srm_stimulus_space_constant_matches_config(monkeypatch):
    a1 = _load("srm_stimulus_space/a1_encoding.py", monkeypatch)
    assert a1.HRF_SHIFT_S == pytest.approx(shift_seconds())
