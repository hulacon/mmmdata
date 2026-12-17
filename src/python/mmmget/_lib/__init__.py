"""Code mmmget and mmmview share with the pipeline, shipped with them.

The slim ``mmmdata`` package installs three names: ``mmmget``, ``mmmview`` and
``resultsview``. What those need from the rest of the repo lives here. Its old
homes (``core.catalog``, ``neuroimaging.io``, ...) are aliases to these same
modules, so pipeline code imports them by either name. Nothing here may import
from ``core``, ``neuroimaging`` or ``stimuli``: those are not in the package.
"""
