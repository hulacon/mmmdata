"""Film features computed here rather than by a *2psy extractor.

Each set is written to ``[paths] film_features_dir`` as
``<set>/<version>/<table>.csv`` with one ``.meta.json`` saying what it was
built from. Tables key on the registry's ``stimulus_id``, with times in seconds.
"""

from .provenance import code_version, sha256_file, write_set

__all__ = ["code_version", "sha256_file", "write_set"]
