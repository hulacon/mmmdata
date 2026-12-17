"""The slim ``mmmdata`` package: three import names, nothing borrowed.

``pip install mmmdata`` ships mmmget, mmmview and resultsview (setup.py). The
rest of src/python is the clone's and is not in the wheel, so a shipped module
that imports it works in the lab and breaks for everyone else. These tests read
the source; .github/workflows/tests.yml also builds the wheel and imports it in
a clean environment.
"""

import ast
import importlib
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src" / "python"


def shipped():
    """The package names setup.py ships."""
    tree = ast.parse((REPO_ROOT / "setup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "SHIPPED" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("setup.py has no SHIPPED tuple")


def first_party():
    return {p.stem if p.suffix == ".py" else p.name for p in SRC.iterdir()
            if p.suffix == ".py" or (p / "__init__.py").exists()}


def imports_of(path):
    """Top-level names a module imports, absolute imports only, anywhere in it."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node.lineno, a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            yield node.lineno, node.module.split(".")[0]


def test_shipped_packages_are_the_three():
    assert shipped() == ("mmmget", "mmmview", "resultsview")


def test_shipped_code_imports_only_shipped_first_party_code():
    ships = set(shipped())
    others = first_party() - ships
    bad = [f"{f.relative_to(SRC)}:{line} imports {name}"
           for pkg in ships for f in sorted((SRC / pkg).rglob("*.py"))
           for line, name in imports_of(f) if name in others]
    assert not bad, ("shipped code imports a package the wheel lacks; move what "
                     "it needs into mmmget._lib:\n" + "\n".join(bad))


def test_shipped_code_imports_only_declared_third_party_packages():
    """Every module-level third-party import is a declared dependency, so the
    wheel's own requirements are enough to import it. Imports inside
    functions are optional features and may need more."""
    meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    declared = {d.split(">")[0].split("=")[0].split("[")[0].strip().replace("-", "_")
                for d in meta["project"]["dependencies"]}
    known = declared | {"pytest"}   # mmmget.testing is a pytest plugin
    allowed = known | set(sys.stdlib_module_names) | set(shipped())
    bad = []
    for pkg in shipped():
        for f in sorted((SRC / pkg).rglob("*.py")):
            for node in ast.parse(f.read_text()).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)) and not getattr(node, "level", 0):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                             else [node.module])
                    bad += [f"{f.relative_to(SRC)}:{node.lineno} {n}"
                            for n in names if n.split(".")[0] not in allowed]
    assert not bad, "undeclared module-level imports:\n" + "\n".join(bad)


ALIASES = {
    "core.catalog": "mmmget._lib.catalog",
    "core.config": "mmmget._lib.config",
    "core.copy_catalog": "mmmget._lib.copy_catalog",
    "neuroimaging.atlas": "mmmget._lib.atlas",
    "neuroimaging.confounds": "mmmget._lib.confounds",
    "neuroimaging.constants": "mmmget._lib.constants",
    "neuroimaging.fmriprep_layout": "mmmget._lib.fmriprep_layout",
    "neuroimaging.fmriprep_names": "mmmget._lib.fmriprep_names",
    "neuroimaging.io": "mmmget._lib.io",
    "neuroimaging.glm.config": "mmmget._lib.glm_config",
    "neuroimaging.glm.reference": "mmmget._lib.glm_reference",
    "neuroimaging.viewer": "mmmview.viewer",
    "stimuli.film_words": "mmmget._lib.film_words",
}


@pytest.mark.parametrize("old,new", sorted(ALIASES.items()))
def test_old_name_is_the_same_module(old, new):
    """Pipeline code imports the old names; a patch through one is seen
    through the other only if they are one object."""
    assert importlib.import_module(old) is importlib.import_module(new)
    parent, _, child = old.rpartition(".")
    assert getattr(importlib.import_module(parent), child) is importlib.import_module(new)


def test_every_moved_module_has_its_alias():
    lib = {f"mmmget._lib.{p.stem}" for p in (SRC / "mmmget" / "_lib").glob("*.py")
           if p.stem not in ("__init__", "qc_decisions")}
    assert lib <= set(ALIASES.values())


def test_qc_dashboard_reexports_the_decision_readers():
    qd = importlib.import_module("neuroimaging.qc_dashboard")
    qdec = importlib.import_module("mmmget._lib.qc_decisions")
    for name in ("load_decisions", "decision_search_dirs", "decisions_dir",
                 "is_signed_off", "_build_run_key", "SIGNED_OFF_DECISIONS"):
        assert getattr(qd, name) is getattr(qdec, name)
