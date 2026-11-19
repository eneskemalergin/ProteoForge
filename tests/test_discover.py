"""Tests for discover and the object it returns."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

from proteoforge import (
    Config,
    DiscoveryResult,
    ProteoForgeIOError,
    ProteoForgeScopeWarning,
    ProteoForgeValidationError,
    assign_proteoforms,
    discover,
    prepare,
    prepare_from_parquet,
    run_cluster,
    run_discordance,
    save_results,
)

if TYPE_CHECKING:
    from pathlib import Path

TABLES = [
    "peptides.parquet",
    "peptides.tsv",
    "profiles.parquet",
    "profiles.tsv",
    "proteins.parquet",
    "proteins.tsv",
]


def _stage_calls(path: Path, config: Config) -> DiscoveryResult:
    dataset = prepare_from_parquet(path, config)
    discordance = run_discordance(dataset)
    clusters = run_cluster(dataset, discordance)
    mapping = assign_proteoforms(dataset, discordance, clusters)
    return DiscoveryResult(dataset, discordance, clusters, mapping)


@pytest.mark.parametrize(
    "entry", ["prepare", "prepare_from_parquet", "discover-frame", "discover-path"]
)
def test_scope_warning_names_the_calling_line_whatever_function_is_called(
    fixtures_dir: Path, minimal_config: Config, tmp_path: Path, entry: str
) -> None:
    # P22222 keeps three peptides, one below min_peptides, so it is left out.
    frame = pl.read_parquet(fixtures_dir / "minimal_long.parquet").filter(
        (pl.col("protein_id") != "P22222") | (pl.col("peptide_id") != "PEP4")
    )
    path = tmp_path / "peptides.parquet"
    frame.write_parquet(path)
    calls = {
        "prepare": lambda: prepare(frame, minimal_config),
        "prepare_from_parquet": lambda: prepare_from_parquet(path, minimal_config),
        "discover-frame": lambda: discover(frame, minimal_config),
        "discover-path": lambda: discover(path, minimal_config),
    }

    with pytest.warns(ProteoForgeScopeWarning, match="Dropped 1 protein") as caught:
        calls[entry]()

    assert [warning.filename for warning in caught] == [__file__]


def test_discover_returns_the_results_of_the_four_stage_calls(
    fixtures_dir: Path, minimal_config: Config
) -> None:
    path = fixtures_dir / "minimal_long.parquet"
    expected = _stage_calls(path, minimal_config)

    result = discover(path, minimal_config)

    assert result.dataset.peptides.equals(expected.dataset.peptides)
    assert result.dataset.metadata == expected.dataset.metadata
    assert result.discordance.table.equals(expected.discordance.table)
    assert result.clusters.table.equals(expected.clusters.table)
    assert result.mapping.table.equals(expected.mapping.table)


def test_discover_takes_a_frame_or_a_path(
    fixtures_dir: Path, minimal_config: Config
) -> None:
    path = fixtures_dir / "minimal_long.parquet"

    from_path = discover(str(path), minimal_config)
    from_frame = discover(pl.read_parquet(path), minimal_config)
    from_scan = discover(pl.scan_parquet(path), minimal_config)

    for other in (from_frame, from_scan):
        assert other.peptides.equals(from_path.peptides)
        assert other.proteins.equals(from_path.proteins)
    assert from_path.dataset.metadata["input_file"] == "minimal_long.parquet"
    assert "input_file" not in from_frame.dataset.metadata


def test_discovery_result_tables_are_the_saved_tables(
    fixtures_dir: Path, minimal_config: Config, tmp_path: Path
) -> None:
    result = discover(fixtures_dir / "minimal_long.parquet", minimal_config)

    folder = result.save(tmp_path / "results")

    assert folder == tmp_path / "results"
    assert result.peptides.equals(pl.read_parquet(folder / "peptides.parquet"))
    assert result.proteins.equals(pl.read_parquet(folder / "proteins.parquet"))
    assert result.profiles.equals(pl.read_parquet(folder / "profiles.parquet"))
    assert result.peptides.height == 8
    assert result.proteins.get_column("protein_id").to_list() == ["P11111", "P22222"]


def test_discovery_result_save_writes_what_save_results_writes(
    fixtures_dir: Path, minimal_config: Config, tmp_path: Path
) -> None:
    result = discover(fixtures_dir / "minimal_long.parquet", minimal_config)
    expected = save_results(
        tmp_path / "stages",
        result.dataset,
        result.discordance,
        result.clusters,
        result.mapping,
    )

    folder = result.save(tmp_path / "discover")

    for name in [*TABLES, "config.yaml"]:
        assert (folder / name).read_bytes() == (expected / name).read_bytes()
    with pytest.raises(ProteoForgeIOError, match="already holds results"):
        result.save(folder)
    assert result.save(folder, overwrite=True) == folder


def test_discovery_result_rejects_parts_of_different_runs(
    fixtures_dir: Path, minimal_config: Config
) -> None:
    result = discover(fixtures_dir / "minimal_long.parquet", minimal_config)
    other_config = minimal_config.replace(fdr=0.5)
    other = replace(result.discordance, config=other_config)

    with pytest.raises(ProteoForgeValidationError, match="different configurations"):
        DiscoveryResult(result.dataset, other, result.clusters, result.mapping)


def test_discover_passes_provenance_to_prepare(
    minimal_peptides_frame: pl.DataFrame, minimal_config: Config
) -> None:
    config = minimal_config.replace(model="wls")
    provenance = minimal_peptides_frame.select(
        "protein_id", "peptide_id", "sample_id"
    ).with_columns(pl.lit(1.0).alias("weight"))
    expected = run_discordance(
        prepare(minimal_peptides_frame, config, provenance=provenance)
    )

    result = discover(minimal_peptides_frame, config, provenance=provenance)

    assert result.discordance.table.equals(expected.table)
    with pytest.raises(ProteoForgeValidationError, match="weight"):
        discover(minimal_peptides_frame, config)
