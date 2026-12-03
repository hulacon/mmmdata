"""Film transcript tokens with their timing: word2psy's tokens aligned to the ASR words.

word2psy re-tokenises each film's ASR transcript (``i'm`` -> ``i`` ``'m``) and its store
tables carry no word timing, so a token takes the timing of the ASR word holding its first
character. The alignment is exact or an error. Shared by ``mmmget.features(grain="TR")`` and
the encoding harness (``scripts/braintwill_encoding/film_events.py`` re-exports it), so both
place film words by one rule. Paths are relative to the stimulus-features root
(``<derivatives>/stimuli_features``).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

#: Film word tokens: word2psy's tokens of the films' transcript, the rows of every text model's
#: films store table (keyed by ``stimulus_id`` and the corpus-wide ``word_idx``; the five
#: models' token lists are identical). They carry no timing; see ``film_word_onsets``.
FILM_TOKENS = Path("movies") / "transcript_fasttext_words.csv"
#: Film transcript chunks as word2psy wrote them (one row per corpus-wide ``chunk_idx``, with
#: ``n_words``; every ``transcript_<model>_chunks.csv`` lists the same chunks). Read for
#: ``n_words`` only: a chunk with none holds no token (``film_wordless_chunks``).
FILM_CHUNKS = Path("movies") / "transcript_readability_chunks.csv"
#: A film's ASR words with their onsets, per film under ``movies/``.
FILM_ASR_WORDS = "transcribe_transcript_words.csv"


def _chars(word) -> str:
    return re.sub(r"[^a-z0-9]", "", str(word).lower())


def film_word_onsets(stimfeat: Path) -> pd.DataFrame:
    """Every film token's ``onset`` and ``offset`` (keyed ``stimulus_id``, ``word_idx``).

    The tokens are word2psy's re-tokenisation of the ASR transcript (``i'm`` → ``i`` ``'m``)
    and carry no timing, so each takes the timing of the ASR word holding its first character.
    Per film, the tokens' and the ASR words' character streams (lowercase letters and digits)
    must be identical: the alignment is exact or it is an error.
    """
    movies = Path(stimfeat) / FILM_TOKENS.parent
    tokens = pd.read_csv(Path(stimfeat) / FILM_TOKENS, usecols=["stimulus_id", "word_idx", "word"])
    out = []
    for sid, g in tokens.groupby("stimulus_id", sort=True):
        src = movies / sid / FILM_ASR_WORDS
        asr = pd.read_csv(src).sort_values(["chunk_idx", "word_idx"])
        if (np.diff(asr["onset"].to_numpy(float)) < 0).any():
            raise RuntimeError(f"{src}: word onsets go backwards in chunk/word order")
        g = g.sort_values("word_idx")
        t = [_chars(w) for w in g["word"]]
        if not all(t):
            raise RuntimeError(f"{sid}: a transcript token has no letters or digits")
        a = [_chars(w) for w in asr["word"]]
        if "".join(t) != "".join(a):
            raise RuntimeError(f"{sid}: transcript tokens and the ASR words of {src} spell different text")
        owner = np.repeat(np.arange(len(a)), [len(s) for s in a])[np.cumsum([0] + [len(s) for s in t[:-1]])]
        out.append(pd.DataFrame({"stimulus_id": sid, "word_idx": g["word_idx"].to_numpy(),
                                 "onset": asr["onset"].to_numpy(float)[owner],
                                 "offset": asr["offset"].to_numpy(float)[owner]}))
    return pd.concat(out, ignore_index=True)


def film_word_chunks(stimfeat: Path) -> pd.DataFrame:
    """Every film token's timing (``film_word_onsets``) and the transcript chunk holding it.

    ``chunk_idx`` is the token table's, the key a chunk-keyed store table's rows carry, so a
    chunk-level value can be placed at its words' onsets. A token with no chunk is an error.
    """
    on = film_word_onsets(stimfeat)
    ch = pd.read_csv(Path(stimfeat) / FILM_TOKENS, usecols=["stimulus_id", "word_idx", "chunk_idx"])
    if ch["chunk_idx"].isna().any():
        raise RuntimeError(f"{FILM_TOKENS}: {int(ch['chunk_idx'].isna().sum())} tokens have no chunk_idx")
    out = on.merge(ch.astype({"chunk_idx": int}), on=["stimulus_id", "word_idx"], how="left",
                   validate="one_to_one")
    if out["chunk_idx"].isna().any():
        raise RuntimeError(f"{FILM_TOKENS}: {int(out['chunk_idx'].isna().sum())} timed tokens match no row")
    return out


def film_wordless_chunks(stimfeat: Path) -> pd.DataFrame:
    """The film chunks word2psy declares wordless (``n_words`` 0): ASR segments with no token,
    so nothing places them on the word grid. Keyed ``stimulus_id``, ``chunk_idx``."""
    d = pd.read_csv(Path(stimfeat) / FILM_CHUNKS, usecols=["stimulus_id", "chunk_idx", "n_words"])
    if d["n_words"].isna().any():
        raise RuntimeError(f"{FILM_CHUNKS}: {int(d['n_words'].isna().sum())} chunks have no n_words")
    return d.loc[d["n_words"] == 0, ["stimulus_id", "chunk_idx"]].astype({"chunk_idx": int}).reset_index(drop=True)
