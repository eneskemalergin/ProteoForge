"""Canonical column name constants for ProteoForge data contracts."""

from __future__ import annotations

import polars as pl

PROTEIN_ID = "protein_id"
PEPTIDE_ID = "peptide_id"
SAMPLE_ID = "sample_id"
CONDITION = "condition"
INTENSITY = "intensity"
NORMALIZED_INTENSITY = "intensity_normalized"
IS_REAL = "is_real"
IS_COMPLETE_MISSING = "is_complete_missing"
WEIGHT = "weight"
FIT_STATUS = "fit_status"

RAW_P_VALUE = "raw_p_value"
WITHIN_P_VALUE = "within_p_value"
ADJUSTED_P_VALUE = "adjusted_p_value"
IS_DISCORDANT = "is_discordant"
CLUSTER_ID = "cluster_id"
CUT_METHOD = "cut_method"
LINKAGE_METHOD = "linkage_method"
DPF_ID = "dpf_id"
MEDIAN_LOG2 = "median_log2"
MEDIAN_NORMALIZED = "median_normalized"

N_PEPTIDES = "n_peptides"
N_DISCORDANT = "n_discordant"
N_CLUSTERS = "n_clusters"
N_DPF = "n_dpf"
N_SINGLETONS = "n_singletons"
IS_DIFFERENTIAL = "is_differential"

DESIGN_SAMPLE_ID = "sample_id"
DESIGN_CONDITION = "condition"

CANONICAL_PEPTIDE_COLUMNS: frozenset[str] = frozenset(
    {
        PROTEIN_ID,
        PEPTIDE_ID,
        SAMPLE_ID,
        INTENSITY,
    }
)

CANONICAL_PEPTIDE_COLUMNS_WITH_CONDITION: frozenset[str] = CANONICAL_PEPTIDE_COLUMNS | {
    CONDITION,
}

OPTIONAL_PEPTIDE_COLUMNS: frozenset[str] = frozenset(
    {
        IS_REAL,
        IS_COMPLETE_MISSING,
        WEIGHT,
    }
)

DISCORDANCE_RESULT_COLUMNS: frozenset[str] = frozenset(
    {
        PROTEIN_ID,
        PEPTIDE_ID,
        RAW_P_VALUE,
        WITHIN_P_VALUE,
        ADJUSTED_P_VALUE,
        IS_DISCORDANT,
        FIT_STATUS,
    }
)

CLUSTER_RESULT_COLUMNS: frozenset[str] = frozenset(
    {
        PROTEIN_ID,
        PEPTIDE_ID,
        CLUSTER_ID,
        CUT_METHOD,
        LINKAGE_METHOD,
    }
)

PROTEOFORM_MAPPING_COLUMNS: frozenset[str] = frozenset(
    {
        PROTEIN_ID,
        PEPTIDE_ID,
        IS_DISCORDANT,
        CLUSTER_ID,
        DPF_ID,
    }
)

# Every input column the engine reads. Any other input column is an extra one.
INPUT_PEPTIDE_COLUMNS: frozenset[str] = (
    CANONICAL_PEPTIDE_COLUMNS_WITH_CONDITION | OPTIONAL_PEPTIDE_COLUMNS
)

# Fixed columns of the per-peptide and per-protein result tables, in order,
# with their dtypes. The tables are sorted by their key: (protein_id,
# peptide_id) and protein_id. Carried input columns follow the fixed ones and
# keep their input dtype.
PEPTIDE_RESULT_SCHEMA: pl.Schema = pl.Schema(
    {
        PROTEIN_ID: pl.String(),
        PEPTIDE_ID: pl.String(),
        RAW_P_VALUE: pl.Float64(),
        WITHIN_P_VALUE: pl.Float64(),
        ADJUSTED_P_VALUE: pl.Float64(),
        IS_DISCORDANT: pl.Boolean(),
        FIT_STATUS: pl.String(),
        CLUSTER_ID: pl.Int64(),
        DPF_ID: pl.Int64(),
    }
)

PROTEIN_RESULT_SCHEMA: pl.Schema = pl.Schema(
    {
        PROTEIN_ID: pl.String(),
        N_PEPTIDES: pl.Int64(),
        N_DISCORDANT: pl.Int64(),
        N_CLUSTERS: pl.Int64(),
        N_DPF: pl.Int64(),
        N_SINGLETONS: pl.Int64(),
        IS_DIFFERENTIAL: pl.Boolean(),
    }
)

# One row per tested peptide and condition, sorted by protein, peptide, and
# the conditions in the order of the run.
PROFILE_RESULT_SCHEMA: pl.Schema = pl.Schema(
    {
        PROTEIN_ID: pl.String(),
        PEPTIDE_ID: pl.String(),
        CONDITION: pl.String(),
        MEDIAN_LOG2: pl.Float64(),
        MEDIAN_NORMALIZED: pl.Float64(),
    }
)

PEPTIDE_RESULT_COLUMNS: tuple[str, ...] = tuple(PEPTIDE_RESULT_SCHEMA.names())
PROTEIN_RESULT_COLUMNS: tuple[str, ...] = tuple(PROTEIN_RESULT_SCHEMA.names())

# Version of the results folder layout. It rises only when a file, column, or
# run.json key is removed or changes meaning; additions keep it.
RESULTS_FORMAT_VERSION = 1


def validate_discordance_result_table(table: pl.DataFrame) -> None:
    """
    Raise when a discordance result frame does not match the contract.

    Parameters
    ----------
    table
        Candidate :class:`~polars.DataFrame`.

    Raises
    ------
    ProteoForgeValidationError
        If required columns are missing or unexpected columns are present.
    """
    from proteoforge._exceptions import ProteoForgeValidationError

    columns = set(table.columns)
    if columns != DISCORDANCE_RESULT_COLUMNS:
        missing = sorted(DISCORDANCE_RESULT_COLUMNS - columns)
        extra = sorted(columns - DISCORDANCE_RESULT_COLUMNS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing columns: {missing}")
        if extra:
            parts.append(f"unexpected columns: {extra}")
        msg = "DiscordanceResult.table has invalid columns"
        if parts:
            msg = f"{msg} ({'; '.join(parts)})."
        raise ProteoForgeValidationError(msg)


def validate_cluster_result_table(table: pl.DataFrame) -> None:
    """
    Raise when a cluster result frame does not match the contract.

    Parameters
    ----------
    table
        Candidate :class:`~polars.DataFrame`.

    Raises
    ------
    ProteoForgeValidationError
        If required columns are missing or unexpected columns are present.
    """
    from proteoforge._exceptions import ProteoForgeValidationError

    columns = set(table.columns)
    if columns != CLUSTER_RESULT_COLUMNS:
        missing = sorted(CLUSTER_RESULT_COLUMNS - columns)
        extra = sorted(columns - CLUSTER_RESULT_COLUMNS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing columns: {missing}")
        if extra:
            parts.append(f"unexpected columns: {extra}")
        msg = "ClusterResult.table has invalid columns"
        if parts:
            msg = f"{msg} ({'; '.join(parts)})."
        raise ProteoForgeValidationError(msg)


def validate_proteoform_mapping_table(table: pl.DataFrame) -> None:
    """
    Raise when a proteoform mapping frame does not match the contract.

    Parameters
    ----------
    table
        Candidate :class:`~polars.DataFrame`.

    Raises
    ------
    ProteoForgeValidationError
        If required columns are missing or unexpected columns are present.
    """
    from proteoforge._exceptions import ProteoForgeValidationError

    columns = set(table.columns)
    if columns != PROTEOFORM_MAPPING_COLUMNS:
        missing = sorted(PROTEOFORM_MAPPING_COLUMNS - columns)
        extra = sorted(columns - PROTEOFORM_MAPPING_COLUMNS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing columns: {missing}")
        if extra:
            parts.append(f"unexpected columns: {extra}")
        msg = "ProteoformMappingResult.table has invalid columns"
        if parts:
            msg = f"{msg} ({'; '.join(parts)})."
        raise ProteoForgeValidationError(msg)
