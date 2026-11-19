"""Tests for the list of public names."""

from __future__ import annotations

import dataclasses
import inspect
from typing import TYPE_CHECKING

import proteoforge

if TYPE_CHECKING:
    import polars as pl

PUBLIC_NAMES = [
    "ClusterResult",
    "ColumnMap",
    "Config",
    "DesignTable",
    "DiscordanceResult",
    "DiscoveryResult",
    "FixtureBundle",
    "PreparedDataset",
    "ProteoForgeError",
    "ProteoForgeIOError",
    "ProteoForgeInputWarning",
    "ProteoForgeMissingExtraError",
    "ProteoForgeParallelFallbackWarning",
    "ProteoForgeScopeWarning",
    "ProteoForgeValidationError",
    "ProteoformMappingResult",
    "SavedResults",
    "VALID_METHODS",
    "__version__",
    "assign_proteoforms",
    "discover",
    "load_fixture_bundle",
    "p_adjust",
    "p_adjust_by_group",
    "plot",
    "prepare",
    "prepare_from_parquet",
    "read_peptides",
    "read_provenance",
    "read_results",
    "run_cluster",
    "run_discordance",
    "save_results",
    "validate_and_prepare",
]


def test_all_is_the_pinned_list_of_public_names() -> None:
    assert sorted(proteoforge.__all__) == PUBLIC_NAMES


def test_every_public_name_is_an_attribute_of_the_package() -> None:
    missing = [name for name in PUBLIC_NAMES if not hasattr(proteoforge, name)]

    assert missing == []


def test_stages_name_the_results_they_share_alike() -> None:
    def names(function: object) -> list[str]:
        return list(inspect.signature(function).parameters)  # type: ignore[arg-type]

    results = ["dataset", "discordance", "clusters", "mapping"]

    assert names(proteoforge.run_discordance)[:1] == results[:1]
    assert names(proteoforge.run_cluster)[:2] == results[:2]
    assert names(proteoforge.assign_proteoforms) == results[:3]
    assert names(proteoforge.save_results)[1:5] == results
    fields = [field.name for field in dataclasses.fields(proteoforge.DiscoveryResult)]
    assert fields == results


def test_stages_take_the_results_by_name(
    minimal_peptides_frame: pl.DataFrame, minimal_config: proteoforge.Config
) -> None:
    dataset = proteoforge.prepare(minimal_peptides_frame, minimal_config)

    discordance = proteoforge.run_discordance(dataset=dataset, n_jobs=1)
    clusters = proteoforge.run_cluster(dataset=dataset, discordance=discordance)
    mapping = proteoforge.assign_proteoforms(
        dataset=dataset, discordance=discordance, clusters=clusters
    )

    assert mapping.table.height == dataset.n_peptides


def test_plot_exports_the_two_figure_functions() -> None:
    assert proteoforge.plot.__all__ == ["peptide_clusters", "peptide_profiles"]


def test_package_errors_share_the_exported_base_class() -> None:
    assert issubclass(
        proteoforge.ProteoForgeValidationError, proteoforge.ProteoForgeError
    )
    assert issubclass(proteoforge.ProteoForgeIOError, proteoforge.ProteoForgeError)
    assert issubclass(
        proteoforge.ProteoForgeMissingExtraError, proteoforge.ProteoForgeError
    )


def test_missing_extra_error_is_an_import_error() -> None:
    assert issubclass(proteoforge.ProteoForgeMissingExtraError, ImportError)


def test_warning_categories_are_user_warnings() -> None:
    assert issubclass(proteoforge.ProteoForgeParallelFallbackWarning, UserWarning)
    assert issubclass(proteoforge.ProteoForgeScopeWarning, UserWarning)
    assert issubclass(proteoforge.ProteoForgeInputWarning, UserWarning)
