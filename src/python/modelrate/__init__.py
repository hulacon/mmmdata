"""Ratings of stimuli by a Claude model, with the cost known before it is spent.

A rating set is a small versioned spec (``modelrate.spec``): the model, the
instructions, the questions and a table of units to rate. Calls go through the
Message Batches API, every response is kept, and nothing is submitted unless
its estimated cost fits under a cap given on the command line::

    python -m modelrate check  <spec dir>                          # valid? (free)
    python -m modelrate pilot  <spec dir> --cap-usd 2 --key-file K # ~50 units
    python -m modelrate fetch  <spec dir> --key-file K             # keep what has come back
    python -m modelrate estimate <spec dir>                        # cost of the rest, from the pilot
    python -m modelrate submit <spec dir> --cap-usd 30 --key-file K
    python -m modelrate build  <spec dir>                          # the table, once every unit is in

Format, layout and rules: ``docs/repo/model-ratings.md``.
"""

from .cost import Estimate, estimate
from .run import RunError
from .spec import RatingSpec, load_spec

__all__ = ["Estimate", "RatingSpec", "RunError", "estimate", "load_spec"]
