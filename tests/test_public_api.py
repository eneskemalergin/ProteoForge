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


def test_package_errors_share_the_exported_base_class() -> None:
    assert issubclass(
        proteoforge.ProteoForgeValidationError, proteoforge.ProteoForgeError
    )
    assert issubclass(proteoforge.ProteoForgeIOError, proteoforge.ProteoForgeError)


def test_warning_categories_are_user_warnings() -> None:
    assert issubclass(proteoforge.ProteoForgeParallelFallbackWarning, UserWarning)
    assert issubclass(proteoforge.ProteoForgeScopeWarning, UserWarning)
