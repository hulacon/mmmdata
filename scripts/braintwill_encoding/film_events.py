"""Film event timing for the encoding harness, with no braintwill import.

The word onsets and shot cuts that the harness turns into ``word-on`` and ``cuts`` bands
(``harness.film_word_on``, ``harness.film_cuts``), kept here so a script in an env without
braintwill (``control_draws.py``, the stimfeat env) reads them the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# The film-word alignment lives in the library (src/python/stimuli/film_words.py), shared
# with mmmget; re-exported here under its old names for the harness and its scripts.
import sys as _sys  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src" / "python"
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))
from stimuli.film_words import (FILM_ASR_WORDS, FILM_CHUNKS, FILM_TOKENS, _chars,  # noqa: E402,F401
                                film_word_chunks, film_word_onsets, film_wordless_chunks)

#: The films' shot cuts: space-timescale's cut schema v1, under ``fit_corpora_dir``. A cut bin
#: is a classifier-accepted cut, the schema's high-precision rule, not its high-recall masking
#: rule (the union): as a regressor a false cut is noise in the column (model-readout).
CUT_TABLE = Path("space-timescale") / "cuts" / "cut_schema_v1.parquet"
CUT_CORPUS = "mmmdata"
CUT_RULE = "classifier_accept"
CUT_SPACE = "cuts"


def load_cuts(fit_corpora: Path) -> pd.DataFrame:
    """The films' accepted shot cuts (``CUT_TABLE``, ``CUT_RULE``): ``stimulus_id``, ``bin``."""
    src = Path(fit_corpora) / CUT_TABLE
    if not src.exists():
        raise FileNotFoundError(f"cut table {src} is missing (space-timescale cut schema v1; "
                                f"fit_corpora_dir in mmmdata config)")
    d = pd.read_parquet(src, columns=["corpus", "id", "bin", CUT_RULE])
    d = d[(d["corpus"] == CUT_CORPUS) & d[CUT_RULE].astype(bool)]
    if d.empty:
        raise RuntimeError(f"{src}: no {CUT_CORPUS!r} rows with {CUT_RULE}")
    return d.rename(columns={"id": "stimulus_id"})[["stimulus_id", "bin"]].reset_index(drop=True)


def event_bins(seconds: np.ndarray, n_bins: int, frame_s: float, name: str = "") -> np.ndarray:
    """A film's ``n_bins`` grid bins holding at least one event at ``seconds`` (bool)."""
    b = np.floor(np.asarray(seconds, float) / frame_s + 1e-9).astype(int)
    if b.size and (b.min() < 0 or b.max() >= n_bins):
        raise RuntimeError(f"{name}: events outside the film's {n_bins} bins")
    on = np.zeros(n_bins, bool)
    on[b] = True
    return on
