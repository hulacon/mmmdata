"""rescue.py released: a released block's store table as the harness's projection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("braintwill")
pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parents[1] / "scripts" / "braintwill_encoding"


@pytest.fixture(scope="module")
def rescue():
    spec = importlib.util.spec_from_file_location("rescue_released", HERE / "rescue.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _long(k: int = 3) -> pd.DataFrame:
    rows = [("film-a", t, f"ps_a_{i:03d}", 10.0 * t + i) for t in (0.0, 0.5) for i in reversed(range(k))]
    long = pd.DataFrame(rows, columns=["stimulus_id", "time", "feature", "value"])
    long.loc[(long["time"] == 0.5) & (long["feature"] == f"ps_a_{k - 1:03d}"), "value"] = np.nan
    return long


def test_released_wide_keeps_the_first_k_components_in_order(rescue):
    w = rescue.released_wide(_long(), "ps_a", 3, 2)
    assert list(w.columns) == ["stimulus_id", "time", "ps_a_000", "ps_a_001"]
    np.testing.assert_array_equal(w.iloc[:, 2:], [[0.0, 1.0], [5.0, 6.0]])
    full = rescue.released_wide(_long(), "ps_a", 3, 3)  # a row placed below K stays undefined past its k
    assert np.isnan(full.iloc[1, 4]) and full.iloc[:, 2:].notna().to_numpy().sum() == 5


def test_released_wide_refuses_another_blocks_width_and_repeated_rows(rescue):
    for k_block in (2, 4):
        with pytest.raises(SystemExit, match="the release declares"):
            rescue.released_wide(_long(), "ps_a", k_block, 2)
    with pytest.raises(SystemExit, match="repeats"):
        rescue.released_wide(pd.concat([_long(), _long().head(1)]), "ps_a", 3, 2)


def _site(rescue, tmp_path, monkeypatch, pin: str | None = None):
    import core.config

    rel = tmp_path / "fit" / "space" / "releases" / "psytwill-space_9.9.9.json"
    rel.parent.mkdir(parents=True)
    rel.write_text(json.dumps({"version": "9.9.9", "model_prefix": "ps",
                               "blocks": {"A": {"k": 3, "members": ["m"]}}}))
    store = tmp_path / "stimfeat" / "psytwill"
    store.mkdir(parents=True)
    stem = rescue.RELEASED_FILM_TABLE["A"]
    _long().assign(model="ps_a").to_parquet(store / f"{stem}_features.parquet", index=False)
    grain = tmp_path / "grain.meta.json"
    grain.write_text(json.dumps({"input": {"release_sha256": pin or rescue.sha256(rel)}}))
    (store / f"{stem}_features.meta.json").write_text(
        json.dumps({"model_labels_from": {"ps_a": {"path": str(grain)}}}))
    monkeypatch.setattr(core.config, "load_config", lambda *a, **k: {"paths": {"fit_corpora_dir": str(tmp_path / "fit")}})
    paths = argparse.Namespace(stimfeat=tmp_path / "stimfeat", out=tmp_path / "out")
    monkeypatch.setattr(rescue.h, "Paths", lambda: paths)
    return paths


def _args(block: str = "A.t", k: int | None = 2, force: bool = False) -> argparse.Namespace:
    return argparse.Namespace(block=block, release="9.9.9", k=k, force=force)


def test_released_writes_what_the_harness_reads_back(rescue, tmp_path, monkeypatch):
    paths = _site(rescue, tmp_path, monkeypatch)
    rescue.cmd_released(_args())
    out = rescue.h.rescue_projection(paths.out, "A.t", "movies")
    w = rescue.h.read_projection(out)
    assert w.shape == (2, 4) and w["time"].tolist() == [0.0, 0.5]
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["k"] == 2 and side["k_fit"] == 3 and side["release"]["version"] == "9.9.9"
    with pytest.raises(SystemExit, match="--force"):
        rescue.cmd_released(_args())
    rescue.cmd_released(_args(k=None, force=True))
    assert json.loads(out.with_suffix(".json").read_text())["rows_undefined_within_k"] == 1


def test_released_refuses_another_releases_table_a_chunk_block_and_k_past_the_block(rescue, tmp_path, monkeypatch):
    _site(rescue, tmp_path, monkeypatch, pin="0" * 64)
    with pytest.raises(SystemExit, match="another release"):
        rescue.cmd_released(_args())
    with pytest.raises(SystemExit, match="only"):
        rescue.cmd_released(_args(block="L.t"))
    with pytest.raises(SystemExit, match="outside this fit"):
        rescue.cmd_released(_args(k=4))
