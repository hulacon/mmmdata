"""The frozen reference GLM specification — the stand-in every contrast consumer cites.

Until braintwill's estimator exists, every condition-level contrast or effect
map in MMMData is fitted to one resolved specification rather than to whatever
``GlmConfig()`` happens to default to (mmmdata-agents
``docs/workbench/glm-strategy/``: ratification R7/R8, WP5; stand-in DECIDED
2026-09-23). The specification is data, in ``reference_spec.json`` beside this
module, so it can be cited, hashed and read without importing any code.
:func:`reference_config` is how code turns it into a :class:`~.config.GlmConfig`.

Frozen means: ``sha256`` covers every key except ``confound_regimes`` and
``comparison_sets`` (named lists of regimes; see ``neuroimaging.confounds``), and
:func:`load_reference_spec` refuses a file whose content no longer matches it.
Regimes may GROW — a new named regime is an extension, not a change — but a
regime already marked ``frozen`` may not change (the bake-off harness's rule,
glm-strategy log 2026-09-12). Changing anything else is a new version in a new
file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

from .constants import DEFAULT_VARIANT
from .glm_config import GlmConfig

SPEC_PATH = Path(__file__).with_name("reference_spec.json")

#: Keys outside the frozen digest: the digest itself, the regimes, which may
#: grow (a regime's own ``status`` says whether it may still change), and the
#: comparison sets, which carry their own version digest.
UNHASHED_KEYS: tuple[str, ...] = ("sha256", "confound_regimes", "comparison_sets")

#: GlmConfig fields a regime supplies; every other field comes from ``config``.
#: The drift fields are the regime's only when it declares a non-cosine drift;
#: a cosine regime (``reference``, and any entry without ``drift``) keeps the
#: frozen ``config``'s fMRIPrep cosines.
REGIME_FIELDS: tuple[str, ...] = ("confounds", "acompcor_n", "drift_model", "drift_order", "include_cosine")

#: GlmConfig fields that are a consumer's choice, not a modelling decision.
CONSUMER_FIELDS: tuple[str, ...] = ("output_tree",)


def spec_digest(spec: dict[str, Any]) -> str:
    content = {k: v for k, v in spec.items() if k not in UNHASHED_KEYS}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]


def load_reference_spec(path: Path = SPEC_PATH) -> dict[str, Any]:
    """The specification, after checking it was not edited since it was frozen."""
    spec = json.loads(Path(path).read_text())
    if spec_digest(spec) != spec.get("sha256"):
        raise RuntimeError(
            f"{path} no longer matches its sha256 {spec.get('sha256')!r}: the frozen reference "
            "was edited. Restore it from git; a changed reference is a new version in a new file."
        )
    return spec


def _drift_fields(regime: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The GlmConfig drift fields a regime's ``drift`` declaration means.

    ``cosine`` (the default) is the frozen config's own: fMRIPrep's cosine
    columns, no nilearn drift. ``polynomial`` is nilearn's polynomial drift of
    the regime's ``drift_order`` and no cosines; with the design's intercept it
    spans the same space as the data-quality cleaner's Legendre columns
    (:func:`neuroimaging.confounds.polynomial_drift`), so the residuals agree.
    ``none`` is the intercept alone. Anything else is refused rather than
    fitted under a drift the regime did not ask for.
    """
    drift = entry.get("drift", "cosine")
    if drift == "cosine":
        return {}
    if drift == "polynomial":
        order = int(entry.get("drift_order", 0))
        if order < 1:
            raise ValueError(f"Confound regime {regime!r} declares polynomial drift without a drift_order >= 1")
        return {"drift_model": "polynomial", "drift_order": order, "include_cosine": False}
    if drift == "none":
        return {"drift_model": None, "include_cosine": False}
    raise ValueError(f"Confound regime {regime!r} declares drift={drift!r}; expected cosine, polynomial or none")


def reference_config(regime: str = "reference", *, calibrated: bool = False, **overrides: Any) -> GlmConfig:
    """The reference :class:`GlmConfig`, under one named confound regime.

    ``calibrated=True`` swaps in the spec's calibrated-inference engine (AR(1)
    prewhitening) for consumers that need calibrated z/t; the default is the
    effect engine (OLS). ``overrides`` are for consumer fields such as
    ``output_tree``; anything else changes the model, and the fit's metadata
    will say so because it records the whole config.
    """
    spec = load_reference_spec()
    regimes = spec["confound_regimes"]
    if regime not in regimes:
        raise KeyError(f"Unknown confound regime {regime!r}; the reference spec has {sorted(regimes)}")
    entry = regimes[regime]
    fields = dict(spec["config"])
    # The spec's ``variant`` means "the standard preprocessing", which is
    # whichever tree DEFAULT_VARIANT names (the spec itself is hash-frozen).
    if fields.get("variant") == "fmriprep":
        fields["variant"] = DEFAULT_VARIANT
    fields["confounds"] = tuple(entry["confounds"])
    fields["acompcor_n"] = int(entry["acompcor_n"])
    fields.update(_drift_fields(regime, entry))
    if calibrated:
        fields["noise_model"] = spec["estimation"]["calibrated_noise_model"]
    return dataclasses.replace(GlmConfig(**fields), **overrides)
