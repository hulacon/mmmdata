# Everything else is in pyproject.toml. Only the package list is here, because
# pyproject's `find` can't add the mapped mmmget._lib.default_config package.
# The wheel ships three packages (pyproject's header says why); the rest of
# src/python is the clone's, found on the path, never installed.
from setuptools import find_packages, setup

SHIPPED = ("mmmget", "mmmview", "resultsview")

setup(packages=find_packages(
          "src/python",
          include=[n for name in SHIPPED for n in (name, f"{name}.*")])
      + ["mmmget._lib.default_config"])
