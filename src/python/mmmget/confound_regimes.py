"""confounds(): a run's nuisance regressors, through the regime registry."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence

import pandas as pd

from neuroimaging import confounds as registry
from neuroimaging.io import FmriprepRun, load_confounds

from .provenance import record

STANDARD = "standard"


class ComparisonDesigns(dict):
    """``{regime: RegimeDesign}`` for one comparison set, on one run.

    A member the run cannot carry (too few aCompCor components) is left out
    of the mapping and listed in :attr:`absent` with the reason: declared
    absent, never filled with a smaller design.
    """

    def __init__(self, comparison_set: registry.ComparisonSet,
                 designs: dict[str, registry.RegimeDesign], absent: dict[str, str]):
        super().__init__(designs)
        self.comparison_set = comparison_set.name
        self.version = comparison_set.version
        self.members = comparison_set.regimes
        self.absent = absent


@dataclasses.dataclass(frozen=True)
class SelectedDesign(registry.RegimeDesign):
    """A whole-run :class:`~neuroimaging.confounds.RegimeDesign` that also
    carries a selection's volumes.

    The design is the whole run's, unchanged: nuisance regressors are fit over
    the run, and the selected volumes are picked afterwards. ``selection`` is
    :meth:`mmmget.Selection.volumes` for the run (``volume``, ``event_row``,
    ``trial_type``, ``stimulus_id``); index a cleaned series with
    ``selection["volume"]``.
    """

    selection: Optional[pd.DataFrame] = None

    def selected(self) -> pd.DataFrame:
        """The design's rows at the selected volumes, after the labels and an
        ``nss`` column (True on a non-steady-state volume, which a measure drops)."""
        vol = self.selection.reset_index(drop=True)
        idx = vol["volume"].to_numpy()
        return pd.concat([vol, pd.DataFrame({"nss": self.nss[idx]}),
                          self.columns.iloc[idx].reset_index(drop=True)], axis=1)


def _with_selection(design: registry.RegimeDesign, select: Any, run: FmriprepRun):
    vol = select.volumes(run)
    if vol.attrs["mmmget"]["n_vol"] != design.n_vol:
        raise ValueError(
            f"the BOLD beside {run.events} has {vol.attrs['mmmget']['n_vol']} volumes but "
            f"the confounds file {design.n_vol} rows; they are not the same run")
    fields = {f.name: getattr(design, f.name) for f in dataclasses.fields(design)}
    return SelectedDesign(**fields, selection=vol)


def confounds(
    run: FmriprepRun,
    regime: Optional[str] = None,
    *,
    regimes: str | Sequence[str] | None = None,
    columns: Optional[Sequence[str]] = None,
    select: Any = None,
) -> registry.RegimeDesign | dict[str, registry.RegimeDesign] | ComparisonDesigns | pd.DataFrame:
    """A run's confound regressors, by regime name.

    Give exactly one of:

    ``regime="<name>"``
        One regime from the registry (``neuroimaging.confounds``; the
        ``confound_regimes`` block of ``glm/reference_spec.json``). Returns
        its :class:`~neuroimaging.confounds.RegimeDesign`: the regressor
        columns, the non-steady-state volumes, and the drift count.
    ``regimes="standard"`` (or another comparison set's name)
        The lab's comparison set (decision D3): every regime a result is
        compared across, as a :class:`ComparisonDesigns` mapping. Members
        the run cannot carry are in its ``.absent``, not in the mapping.
        The set's name and version are recorded.
    ``regimes=[...]``
        Several regimes by name: ``{name: RegimeDesign}``. A regime the run
        cannot carry raises :class:`~neuroimaging.confounds.RegimeNotApplicable`.
    ``columns=[...]``
        The escape hatch: these raw fMRIPrep columns, as a DataFrame, with
        no drift or non-steady-state handling. Works, and is recorded as
        non-standard so any result built on it says so.

    A provisional regime is returned when asked for by name but recorded
    as non-standard, since its definition is not yet confirmed.

    ``select=`` (an :func:`mmmget.select` selection) leaves every design
    whole and returns a :class:`SelectedDesign`, labelling the selected
    events' volumes: fit on the run, then pick with ``.selected()`` or
    ``.selection["volume"]``. With ``columns=``, the selection is
    ``df.attrs["mmmget_selection"]``.
    """
    given = [x is not None for x in (regime, regimes, columns)]
    if sum(given) != 1:
        raise TypeError("confounds() takes exactly one of regime=, regimes= or columns=")

    if columns is not None:
        cols = list(columns)
        df = load_confounds(run, columns=cols)
        record("confounds", standard=False,
               reason="raw columns instead of a registry regime", columns=cols)
        if select is not None:
            df.attrs["mmmget_selection"] = select.volumes(run)
        return df

    if regimes is not None:
        if isinstance(regimes, str):
            cset = registry.get_comparison_set(regimes)
            designs, absent = {}, {}
            for name in cset.regimes:
                try:
                    designs[name] = confounds(run, regime=name, select=select)
                except registry.RegimeNotApplicable as exc:
                    absent[name] = str(exc)
            record("confounds", standard=True, comparison_set=cset.name,
                   comparison_set_version=cset.version,
                   absent_regimes=sorted(absent) or None)
            return ComparisonDesigns(cset, designs, absent)
        return {name: confounds(run, regime=name, select=select) for name in regimes}

    reg = registry.get_regime(regime)
    design = registry.regime_design(reg, load_confounds(run))
    record("confounds", standard=not reg.provisional,
           reason="provisional regime" if reg.provisional else None,
           regime=reg.name, regime_version=reg.version, regime_status=reg.status)
    return design if select is None else _with_selection(design, select, run)
