"""Moved to :mod:`mmmget._lib.fmriprep_names`, which ships in the slim ``mmmdata`` package.

This name stays for pipeline code: importing it gives the same module object,
so attributes set or patched through either name are seen through both.
``python -m neuroimaging.fmriprep_names ...`` still runs its command line, which
the sbatch scripts call.
"""
import importlib
import sys

_moved = importlib.import_module("mmmget._lib.fmriprep_names")
if __name__ == "__main__":
    sys.exit(_moved.main())
sys.modules[__name__] = _moved
