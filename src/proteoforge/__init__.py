"""ProteoForge public API."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from proteoforge import plot
from proteoforge._config import Config
from proteoforge._discover import DiscoveryResult, discover
from proteoforge._exceptions import (
    ProteoForgeError,
    ProteoForgeInputWarning,
    ProteoForgeIOError,
    ProteoForgeMissingExtraError,
    ProteoForgeParallelFallbackWarning,
    ProteoForgeScopeWarning,
    ProteoForgeValidationError,
)
from proteoforge._results import SavedResults, read_results, save_results
from proteoforge.cluster import (
    ClusterResult,
    ProteoformMappingResult,
    assign_proteoforms,
    run_cluster,
)
from proteoforge.correction import VALID_METHODS, p_adjust, p_adjust_by_group
from proteoforge.discordance import DiscordanceResult, run_discordance
from proteoforge.fixture import FixtureBundle, load_fixture_bundle
from proteoforge.io import read_peptides, read_provenance
from proteoforge.prepare import prepare, prepare_from_parquet, validate_and_prepare
from proteoforge.types import ColumnMap, DesignTable, PreparedDataset

try:
    __version__ = version("proteoforge")
except PackageNotFoundError:
    __version__ = "0.0.5"

__all__ = [
    "VALID_METHODS",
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
