"""What a batch of calls will cost, before it is sent.

Input can be counted exactly. Output can't: it includes the model's thinking.
So there are two estimates. Before any call has come back, the only safe one is
the ceiling, every call writing ``max_tokens``. After a pilot, the cost per call
is measured, and the estimate is its mean with a margin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import fmean, stdev
from typing import Iterable, Mapping

#: Standard USD per million tokens, (input, output), read from Anthropic's
#: price list on PRICES_READ. Check them before a large run.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
}
PRICES_READ = "2026-12-08"
#: The Message Batches API bills every token at half price.
BATCH = 0.5
#: Fewer measured calls than this can't set a margin.
MIN_PILOT = 20


def call_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """The batch price of one call."""
    cost_in, cost_out = PRICES[model]
    return BATCH * (input_tokens * cost_in + output_tokens * cost_out) / 1e6


@dataclass(frozen=True)
class Estimate:
    calls: int
    expected: float
    #: What a cap is compared with.
    upper: float
    basis: str


def ceiling(model: str, input_tokens: Iterable[int], max_tokens: int) -> Estimate:
    """The most these calls can cost, from their counted input."""
    costs = [call_usd(model, n, max_tokens) for n in input_tokens]
    return Estimate(len(costs), sum(costs), sum(costs), "ceiling: counted input, every call at max_tokens")


def estimate(model: str, measured: Iterable[Mapping[str, int]], calls: int) -> Estimate:
    """The cost of *calls* more calls like the *measured* ones.

    The upper figure allows for both the pilot's mean being off and the new
    calls varying, at three standard errors, and never less than 10 %.
    """
    costs = [call_usd(model, u["input_tokens"], u["output_tokens"]) for u in measured]
    n = len(costs)
    if n < MIN_PILOT:
        raise ValueError(f"{n} measured calls; an estimate needs at least {MIN_PILOT}")
    expected = calls * fmean(costs)
    margin = 3 * stdev(costs) * math.sqrt(calls**2 / n + calls)
    return Estimate(calls, expected, expected + max(margin, 0.1 * expected), f"measured on {n} calls")
