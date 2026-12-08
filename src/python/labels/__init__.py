"""Human ratings and segmentations of the stimuli: task specs and ingest.

A labeling task is a small versioned spec (``labels.spec``). Raters answer it
on a form; the answers leave the collection site as one export file that names
raters only by ID. ``labels.ingest`` checks every row against the spec version
it was collected under and writes one table per task::

    python -m labels check <task dir>             # is this spec valid?
    python -m labels publish <task dir>           # freeze it, write its form file
    python -m labels ingest <export> --dry-run    # what would be written?
    python -m labels ingest <export>

    from labels import read_ratings
    df = read_ratings("<task id>")                # one row per answered form

Formats, layout and rules: ``docs/repo/human-labels.md``.
"""

from .ingest import IngestError, ingest, read_ratings
from .publish import publish
from .spec import SpecError, Task, load_task

__all__ = ["IngestError", "SpecError", "Task", "ingest", "load_task", "publish", "read_ratings"]
