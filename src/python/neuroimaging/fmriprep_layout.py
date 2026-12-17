"""Moved to :mod:`mmmget._lib.fmriprep_layout`, which ships in the slim ``mmmdata`` package.

This name stays for pipeline code: importing it gives the same module object,
so attributes set or patched through either name are seen through both.
"""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("mmmget._lib.fmriprep_layout")
