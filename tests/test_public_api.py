"""Tests for the list of public names."""

from __future__ import annotations

import proteoforge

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
    "ProteoForgeMissingExtraError",
    "ProteoForgeParallelFallbackWarning",
    "ProteoForgeScopeWarning",
    "ProteoForgeValidationError",
    "ProteoformMappingResult",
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
