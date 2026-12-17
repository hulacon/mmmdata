"""``python -m mmmview``, and what bin/mmmview runs in a clone, by file path.

Run by path, Python puts this folder first on the path; it is replaced by the
folder holding the package, so ``mmmview`` imports as a package and nothing
here is importable under a bare name. Nothing else is added to PYTHONPATH, so
tools mmmview starts in other environments do not see this repo's packages.
"""
import sys
from pathlib import Path

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from mmmview import cli  # noqa: E402

sys.exit(cli())
