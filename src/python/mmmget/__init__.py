"""mmmget: the lab's getters for MMMData analysis inputs, and its result writer.

Call these instead of globbing derivatives or listing confound columns, and
the lab's standards come with the data:

    import mmmget

    mmmget.files(dataset="<derivative>", subject="##", suffix="<suffix>")  # any BIDS file
    for run in mmmget.runs(subject="##", task="<label>"):   # catalog, QC applied
        design = mmmget.confounds(run, regime="<name>")      # registry regime
        ...
    v1 = mmmget.roi("##", "schaefer400-7:LH_Vis_1")
    trials = mmmget.features(run, model="<model>")           # one row per stimulus event
    tr = mmmget.features(run, model="<model>", grain="TR")   # per volume, HRF-shifted (@d3)
    film = mmmget.select(film="<stimulus_id>")              # one selection, every getter
    mmmget.features(run, model="<model>", grain="TR", select=film)  # the film's volumes
    b = mmmget.betas(run, variant="fmriprep")                # GLMsingle TYPED, one row per trial
    mmmget.write_result(table, spec, out_dir, "<stem>")      # mmmview-valid + provenance

and ``mmmview check <out_dir>`` confirms a results directory still meets the
page contract and says which results lack standard provenance.

Every getter finds its files through ``files()``, one query of the catalog
(the dataset's BIDS index) by BIDS entities, so no getter builds a path by
hand; ``file(run, dataset=..., **entities)`` is that query's single match.

Each getter records what it was asked for (``provenance_records()``), and
``write_result`` stamps that record, with ``__version__``, into the result's
spec, so a result says whether it followed the standard path. Escape hatches
(``confounds(run, columns=[...])``, ``runs(include_excluded=True)``) work and
are recorded as non-standard.

Where a standard is not decided yet the getter raises
:class:`~mmmget.errors.OpenDecisionError` naming the decision, rather than
guessing: ``events(run, scheme=...)`` (where condition definitions live).
Where the standard input does not exist yet the getter raises
:class:`~mmmget.errors.SourceNotConfigured` naming it, rather than falling
back: ``betas(run)`` (the nordic TYPED fit, decision F8).
``confounds(run, regimes="standard")`` returns the lab's comparison set of
confound regimes (D3).
"""

from ._version import __version__
from .betas import Betas, betas
from .catalog_runs import Run, runs
from .catalog_files import ABSENT, file, files
from .conditions import events
from .confound_regimes import SelectedDesign, confounds
from .selection import Selection, select
from .stimulus_features import features
from .provenance import provenance_records, reset_provenance
from .results import provenance_block, write_result
from .rois import ROI, roi
from .errors import OpenDecisionError, SourceNotConfigured

__all__ = [
    "__version__",
    "files", "file", "ABSENT",
    "runs", "Run",
    "confounds", "SelectedDesign",
    "features",
    "betas", "Betas",
    "select", "Selection",
    "roi", "ROI",
    "events",
    "write_result", "provenance_block",
    "provenance_records", "reset_provenance",
    "OpenDecisionError", "SourceNotConfigured",
]
