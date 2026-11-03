"""Tests for the fixture generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from generate_fixtures import main

if TYPE_CHECKING:
    from pathlib import Path


def test_generate_fixtures_reproduces_committed_files(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    main(tmp_path)

    committed = sorted(path.name for path in fixtures_dir.iterdir())
    assert sorted(path.name for path in tmp_path.iterdir()) == committed
    for name in committed:
        generated, expected = tmp_path / name, fixtures_dir / name
        # Tables are compared by content: the bytes of a Parquet or CSV file
        # depend on the Polars version that wrote it.
        if name.endswith(".parquet"):
            assert pl.read_parquet(generated).equals(pl.read_parquet(expected)), name
        elif name.endswith(".csv"):
            assert pl.read_csv(generated).equals(pl.read_csv(expected)), name
        else:
            assert generated.read_bytes() == expected.read_bytes(), name
