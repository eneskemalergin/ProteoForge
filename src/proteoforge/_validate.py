"""Validation and PreparedDataset assembly for the prepare pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from proteoforge._exceptions import (
    ProteoForgeInputWarning,
    ProteoForgeScopeWarning,
    ProteoForgeValidationError,
    warn_at_caller,
)
from proteoforge._normalize import (
    normalize_control_relative_long,
    normalize_grand_mean_long,
)
from proteoforge.io._design import attach_conditions
from proteoforge.io._ingest import (
    collect_peptides,
    ingest_peptides,
    missing_samples_error,
    require_ids,
    require_polars_table,
    sample_ids_in_frame,
)
from proteoforge.io._provenance import attach_provenance
from proteoforge.schema import (
    CANONICAL_PEPTIDE_COLUMNS_WITH_CONDITION,
    CONDITION,
    INTENSITY,
    IS_COMPLETE_MISSING,
    IS_REAL,
    N_PEPTIDES,
    PEPTIDE_ID,
    PEPTIDE_RESULT_COLUMNS,
    PROTEIN_ID,
    PROTEIN_RESULT_COLUMNS,
    SAMPLE_ID,
    WEIGHT,
)
from proteoforge.types import DesignTable, PreparedDataset

if TYPE_CHECKING:
    from proteoforge._config import Config

PRIMARY_KEY = (PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID)
PEPTIDE_KEY = (PROTEIN_ID, PEPTIDE_ID)

_RESULT_COLUMN_NAMES = frozenset(PEPTIDE_RESULT_COLUMNS) | frozenset(
    PROTEIN_RESULT_COLUMNS
)
_N_ROWS = "_n_rows"
_LEFT_OUT_TYPE = "nested or binary type"
_LEFT_OUT_VARIES = "more than one value within a peptide"
_PREVIEW = 8


def validate_and_prepare(
    peptides: pl.DataFrame | pl.LazyFrame,
    config: Config,
    *,
    provenance: pl.DataFrame | None = None,
) -> PreparedDataset:
    """
    Validate inputs, normalize intensities, and build a PreparedDataset.

    The experimental design and sample scope come from ``config.conditions``.
    The input rules, and what is rejected, left out, or carried, are listed in
    :func:`proteoforge.prepare.prepare`.

    Parameters
    ----------
    peptides
        Long-format peptide intensity table (canonical or mappable columns).
    config
        Pipeline configuration including ``control_condition`` and
        ``conditions``.
    provenance
        Optional provenance masks or weights aligned to peptide keys.

    Returns
    -------
    PreparedDataset
        Validated long-format table with normalized intensities.

    Raises
    ------
    ProteoForgeValidationError
        If the input breaks one of the rules.

    Warns
    -----
    ProteoForgeScopeWarning
        When samples, proteins, or extra columns are left out.
    ProteoForgeInputWarning
        When the intensities that are used contradict ``config.input_is_log2``.
    """
    require_polars_table(
        peptides,
        what="peptide table",
        advice=(
            "Pass a file path to prepare_from_parquet() or discover(), and "
            "convert a pandas frame with polars.from_pandas()."
        ),
    )
    if provenance is not None:
        given: object = provenance
        require_polars_table(
            provenance,
            what="provenance table",
            advice=(
                "Call .collect() on it first."
                if isinstance(given, pl.LazyFrame)
                else "Read a file with read_provenance()."
            ),
            lazy=False,
        )
    ingested = ingest_peptides(peptides, config)
    _reject_result_column_names(ingested.extra_columns)
    frame = ingested.frame

    design = config.to_design_table()
    data_samples = sample_ids_in_frame(frame)
    frame, scope_metadata = _apply_config_scope(
        frame,
        config,
        design,
        data_samples=data_samples,
        scope_prefiltered=ingested.scope_prefiltered,
        samples_dropped_at_ingest=ingested.samples_dropped_at_ingest,
    )
    require_ids(frame, PEPTIDE_KEY)

    if CONDITION in frame.columns:
        frame = frame.drop(CONDITION)
    frame = attach_conditions(frame, design)

    if provenance is not None:
        frame = attach_provenance(frame, provenance)

    frame = _select_peptide_columns(frame)
    _validate_structure(frame, design, config, peptide_samples=data_samples)

    peptide_rows = frame.group_by(PEPTIDE_KEY).len(name=_N_ROWS).sort(PEPTIDE_KEY)
    _reject_incomplete_peptides(peptide_rows, n_samples=len(design.sample_ids))
    frame, peptide_keys, dropped_proteins = _drop_small_proteins(
        frame, peptide_rows.select(PEPTIDE_KEY), config.min_peptides
    )
    n_proteins = peptide_keys.get_column(PROTEIN_ID).n_unique()
    if not dropped_proteins.is_empty():
        _warn_scope(
            f"Dropped {dropped_proteins.height} protein(s) with fewer than "
            f"{config.min_peptides} peptides; {n_proteins} protein(s) remain. "
            f"Examples: {_preview(dropped_proteins.get_column(PROTEIN_ID).to_list())}. "
            "PreparedDataset.dropped_proteins lists all of them."
        )

    carried_peptides, carried_proteins, left_out = _carry_extra_columns(
        ingested.extras, ingested.extra_columns, peptide_keys
    )
    if left_out:
        _warn_scope(_left_out_message(left_out))

    _warn_on_intensity_scale(frame, input_is_log2=config.input_is_log2)
    sample_ids = _ordered_samples(design, config.condition_levels)
    if config.centering == "grand_mean":
        frame = normalize_grand_mean_long(
            frame,
            condition_sample_ids=design.condition_to_samples,
            input_is_log2=config.input_is_log2,
        )
    else:
        control_samples = design.condition_to_samples[config.control_condition]
        frame = normalize_control_relative_long(
            frame,
            control_sample_ids=control_samples,
            input_is_log2=config.input_is_log2,
        )

    protein_ids = frame.get_column(PROTEIN_ID).to_numpy().astype(np.str_)
    _, protein_index = np.unique(protein_ids, return_inverse=True)

    metadata: dict[str, object] = {
        "n_proteins": int(n_proteins),
        "n_peptides": int(peptide_keys.height),
        "n_samples": len(sample_ids),
        "n_proteins_dropped": int(dropped_proteins.height),
        "extra_columns_left_out": left_out,
        "nan_fraction": float(frame.select(pl.col(INTENSITY).is_nan().mean()).item()),
        "control_condition": config.control_condition,
        "conditions_used": config.condition_levels,
        **scope_metadata,
    }

    return PreparedDataset(
        config=config,
        peptides=frame,
        sample_ids=sample_ids,
        condition_levels=config.condition_levels,
        protein_index=protein_index.astype(np.intp),
        metadata=metadata,
        dropped_proteins=dropped_proteins,
        carried_peptide_columns=carried_peptides,
        carried_protein_columns=carried_proteins,
    )


def _warn_scope(message: str) -> None:
    warn_at_caller(message, ProteoForgeScopeWarning)


# Mass spectrometry intensities in log2 lie far below this bound; raw ones,
# above it in practice. Raw values that all fall in [1, 50] are as unlikely.
_LOG2_HIGHEST = 50.0
_LOG2_LOWEST = 1.0
# No log2 intensity comes near this value.
_RAW_LOWEST_MAXIMUM = 100.0


def _warn_on_intensity_scale(frame: pl.DataFrame, *, input_is_log2: bool) -> None:
    """
    Warn when the intensities that are used contradict ``input_is_log2``.

    A table of log2 values read as raw is log-transformed a second time, and a
    raw table read as log2 is not transformed at all. Both run without an
    error and give other results, so the scale of the values is checked.
    """
    lowest, highest = frame.select(
        pl.col(INTENSITY).min().alias("lowest"),
        pl.col(INTENSITY).max().alias("highest"),
    ).row(0)
    if lowest is None or highest is None:
        return
    if not input_is_log2 and lowest >= _LOG2_LOWEST and highest <= _LOG2_HIGHEST:
        message = (
            f"Every intensity lies between {lowest:g} and {highest:g}, the range "
            "of log2 values, but input_is_log2 is false, so they are "
            "log-transformed again. Set input_is_log2 to true if they are "
            "already log2."
        )
        warn_at_caller(message, ProteoForgeInputWarning)
    elif input_is_log2 and highest > _RAW_LOWEST_MAXIMUM:
        message = (
            f"The largest intensity is {highest:g}, far above any log2 value, "
            "but input_is_log2 is true, so the values are used as they are. "
            "Set input_is_log2 to false if they are raw intensities."
        )
        warn_at_caller(message, ProteoForgeInputWarning)


def _preview(values: list[str]) -> str:
    suffix = ", ..." if len(values) > _PREVIEW else ""
    return f"[{', '.join(repr(value) for value in values[:_PREVIEW])}{suffix}]"


def _reject_result_column_names(extra_columns: tuple[str, ...]) -> None:
    clashes = [name for name in extra_columns if name in _RESULT_COLUMN_NAMES]
    if clashes:
        msg = (
            f"Input column(s) {clashes} have the name of a result column. "
            "Rename or remove them before prepare()."
        )
        raise ProteoForgeValidationError(msg)


def _apply_config_scope(
    frame: pl.DataFrame,
    config: Config,
    design: DesignTable,
    *,
    data_samples: frozenset[str],
    scope_prefiltered: bool = False,
    samples_dropped_at_ingest: tuple[str, ...] = (),
) -> tuple[pl.DataFrame, dict[str, object]]:
    """
    Restrict the peptide table to samples listed in ``config.conditions``.

    Returns the filtered frame and metadata describing which samples were used
    or dropped from the input table.
    """
    selected = config.selected_sample_ids
    data_sample_set = set(data_samples)

    if samples_dropped_at_ingest:
        dropped_samples = list(samples_dropped_at_ingest)
    else:
        dropped_samples = sorted(data_sample_set - selected)
    missing_samples = sorted(selected - data_sample_set)

    if dropped_samples:
        preview = dropped_samples[:8]
        suffix = "..." if len(dropped_samples) > 8 else ""
        _warn_scope(
            f"Dropping {len(dropped_samples)} sample(s) not listed in "
            f"config.conditions: {preview}{suffix}. "
            f"Using conditions {list(config.condition_levels)} "
            f"({len(selected)} samples)."
        )

    if missing_samples:
        raise missing_samples_error(missing_samples)

    extra_samples = data_sample_set - selected
    if extra_samples and not scope_prefiltered:
        filtered = frame.filter(pl.col(SAMPLE_ID).is_in(list(selected)))
    else:
        filtered = frame
    if filtered.is_empty():
        msg = "No peptide rows remain after applying config.conditions sample filter."
        raise ProteoForgeValidationError(msg)

    metadata: dict[str, object] = {
        "samples_used": design.sample_ids,
        "samples_dropped": tuple(dropped_samples),
        "conditions_used": config.condition_levels,
    }
    return filtered, metadata


def _validate_structure(
    frame: pl.DataFrame,
    design: DesignTable,
    config: Config,
    *,
    peptide_samples: frozenset[str] | None = None,
) -> None:
    required = CANONICAL_PEPTIDE_COLUMNS_WITH_CONDITION
    missing = required - set(frame.columns)
    if missing:
        msg = f"Peptide table missing required columns: {sorted(missing)}."
        raise ProteoForgeValidationError(msg)

    present_samples = (
        peptide_samples if peptide_samples is not None else sample_ids_in_frame(frame)
    )
    design_samples = set(design.sample_ids)
    missing_samples = sorted(design_samples - present_samples)
    if missing_samples:
        msg = (
            f"Design samples missing from peptide table: {missing_samples[:10]}. "
            "Ensure all design samples appear in the intensity data."
        )
        raise ProteoForgeValidationError(msg)

    if config.control_condition not in design.condition_to_samples:
        valid = sorted(design.condition_to_samples)
        msg = (
            f"control_condition '{config.control_condition}' not found in design. "
            f"Valid conditions: {valid}."
        )
        raise ProteoForgeValidationError(msg)

    conditions = sorted(design.condition_to_samples)
    if len(conditions) < 2:
        msg = "At least two experimental conditions are required."
        raise ProteoForgeValidationError(msg)

    for condition, samples in design.condition_to_samples.items():
        if len(samples) < 2:
            msg = (
                f"Condition '{condition}' has fewer than 2 samples "
                f"({len(samples)}). Add replicates for interaction modeling."
            )
            raise ProteoForgeValidationError(msg)

    n_rows = frame.height
    n_unique_keys = frame.select(list(PRIMARY_KEY)).n_unique()
    if n_rows != n_unique_keys:
        duplicates = frame.group_by(list(PRIMARY_KEY)).len().filter(pl.col("len") > 1)
        examples = duplicates.head(3).select(list(PRIMARY_KEY)).rows()
        msg = (
            f"Duplicate peptide keys found ({duplicates.height} groups). "
            f"Examples: {examples}. Primary key must be unique."
        )
        raise ProteoForgeValidationError(msg)

    unusable = frame.filter(
        pl.col(INTENSITY).is_null()
        | pl.col(INTENSITY).is_nan()
        | pl.col(INTENSITY).is_infinite()
    ).height
    if unusable > 0:
        msg = (
            f"Column '{INTENSITY}' contains {unusable} null or non-finite value(s). "
            "Impute missing values before running ProteoForge."
        )
        raise ProteoForgeValidationError(msg)

    if config.model == "wls" and _provenance_columns_missing(frame):
        msg = (
            "model='wls' requires a weight column or both is_real and "
            "is_complete_missing for mask-derived weights. Attach provenance "
            "before prepare()."
        )
        raise ProteoForgeValidationError(msg)
    if config.model == "wls":
        _require_usable_provenance(frame)


def _require_usable_provenance(frame: pl.DataFrame) -> None:
    """
    Raise when a provenance value that the weighted fit reads cannot be used.

    A weight column is read alone, so the masks beside it are not checked.
    """
    if WEIGHT in frame.columns:
        weight = pl.col(WEIGHT)
        unusable = frame.filter(
            weight.is_null() | weight.is_nan() | weight.is_infinite() | (weight < 0)
        ).height
        if unusable:
            msg = (
                f"Column '{WEIGHT}' has {unusable} value(s) that are missing, not "
                "finite, or negative. Under model='wls' every row needs a weight "
                "of zero or more."
            )
            raise ProteoForgeValidationError(msg)
        return
    for name in (IS_REAL, IS_COMPLETE_MISSING):
        n_null = frame.get_column(name).null_count()
        if n_null:
            msg = (
                f"Column '{name}' has {n_null} row(s) without a value. Under "
                "model='wls' every row needs true or false there."
            )
            raise ProteoForgeValidationError(msg)


def _provenance_columns_missing(frame: pl.DataFrame) -> bool:
    """Return True when WLS provenance columns are insufficient."""
    has_weight = WEIGHT in frame.columns
    has_both_masks = IS_REAL in frame.columns and IS_COMPLETE_MISSING in frame.columns
    return not has_weight and not has_both_masks


def _select_peptide_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Order the columns used for validation and normalization."""
    columns = [PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID, INTENSITY, CONDITION]
    for optional in (IS_REAL, IS_COMPLETE_MISSING, WEIGHT):
        if optional in frame.columns:
            columns.append(optional)
    return frame.select(columns)


def _reject_incomplete_peptides(peptide_rows: pl.DataFrame, *, n_samples: int) -> None:
    """
    Raise when a peptide has no row for one of the configured samples.

    Row keys are unique at this point, so a peptide with fewer rows than
    samples has a sample without a measurement. That is a missing value that
    no later step would see: the peptide would be fitted on the rows it has.
    """
    incomplete = peptide_rows.filter(pl.col(_N_ROWS) < n_samples)
    if incomplete.is_empty():
        return
    examples = [
        f"{protein}/{peptide} ({n_rows} of {n_samples})"
        for protein, peptide, n_rows in incomplete.head(3).iter_rows()
    ]
    msg = (
        f"{incomplete.height} peptide(s) have no row for at least one of the "
        f"{n_samples} configured samples. Examples: {examples}. Every peptide "
        "needs an intensity in every sample: impute missing values before "
        "running ProteoForge."
    )
    raise ProteoForgeValidationError(msg)


def _drop_small_proteins(
    frame: pl.DataFrame,
    peptide_keys: pl.DataFrame,
    min_peptides: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Remove proteins with fewer than ``min_peptides`` peptides.

    Parameters
    ----------
    frame
        Long table, one row per ``(protein_id, peptide_id, sample_id)``.
    peptide_keys
        One row per ``(protein_id, peptide_id)`` of ``frame``, sorted.
    min_peptides
        Smallest number of peptides a tested protein has.

    Returns
    -------
    frame
        The remaining rows in their input order.
    peptide_keys
        The remaining peptide keys, sorted.
    dropped
        One row per removed protein (``protein_id``, ``n_peptides``), sorted by
        ``protein_id``.

    Raises
    ------
    ProteoForgeValidationError
        If no protein has ``min_peptides`` peptides.
    """
    counts = (
        peptide_keys.group_by(PROTEIN_ID)
        .len(name=N_PEPTIDES)
        .with_columns(pl.col(N_PEPTIDES).cast(pl.Int64))
        .sort(PROTEIN_ID)
    )
    dropped = counts.filter(pl.col(N_PEPTIDES) < min_peptides)
    if dropped.is_empty():
        return frame, peptide_keys, dropped
    if dropped.height == counts.height:
        msg = (
            f"No protein has at least {min_peptides} peptides: all "
            f"{counts.height} protein(s) in the table have fewer. "
            "Lower min_peptides or add peptides."
        )
        raise ProteoForgeValidationError(msg)
    is_kept = ~pl.col(PROTEIN_ID).is_in(dropped.get_column(PROTEIN_ID).to_list())
    return frame.filter(is_kept), peptide_keys.filter(is_kept), dropped


def _carry_extra_columns(
    extras: pl.LazyFrame | None,
    extra_columns: tuple[str, ...],
    peptide_keys: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str]]:
    """
    Place each extra column at the grain where it has one value.

    A column with one value per protein goes to the protein table, a column
    with one value per peptide to the peptide table. A null counts as a value:
    a column that is null on some rows of a peptide and filled on others has
    two values there. Filling the gap would invent data.

    Parameters
    ----------
    extras
        Lazy table with the peptide key and the extra columns, or ``None``.
    extra_columns
        Extra column names in input order.
    peptide_keys
        One row per kept ``(protein_id, peptide_id)``, sorted.

    Returns
    -------
    peptide_table
        ``peptide_keys`` plus the peptide-level columns, sorted by key.
    protein_table
        One row per kept protein plus the protein-level columns, sorted.
    left_out
        Reason for every column that is not carried, keyed by column name.
    """
    protein_keys = peptide_keys.select(PROTEIN_ID).unique().sort(PROTEIN_ID)
    left_out: dict[str, str] = {}
    if extras is None:
        return peptide_keys, protein_keys, left_out

    schema = extras.collect_schema()
    candidates: list[str] = []
    for name in extra_columns:
        dtype = schema[name]
        if dtype.is_nested() or dtype in (pl.Binary, pl.Object):
            left_out[name] = _LEFT_OUT_TYPE
        else:
            candidates.append(name)
    if not candidates:
        return peptide_keys, protein_keys, left_out

    # Positional aliases cannot collide with a user's column name.
    values = [f"__value_{i}" for i in range(len(candidates))]
    counts = [f"__n_unique_{i}" for i in range(len(candidates))]
    per_peptide = collect_peptides(
        extras.group_by(PEPTIDE_KEY).agg(
            [
                pl.col(c).first().alias(v)
                for c, v in zip(candidates, values, strict=True)
            ]
            + [
                pl.col(c).n_unique().alias(n)
                for c, n in zip(candidates, counts, strict=True)
            ]
        )
    )
    per_peptide = peptide_keys.join(
        per_peptide, on=PEPTIDE_KEY, how="left", validate="1:1"
    ).sort(PEPTIDE_KEY)

    one_per_peptide = per_peptide.select(
        [(pl.col(n).max() == 1).alias(n) for n in counts]
    ).row(0)
    peptide_level = [
        (c, v)
        for c, v, single in zip(candidates, values, one_per_peptide, strict=True)
        if single
    ]
    for name, single in zip(candidates, one_per_peptide, strict=True):
        if not single:
            left_out[name] = _LEFT_OUT_VARIES
    if not peptide_level:
        return peptide_keys, protein_keys, left_out

    per_protein = per_peptide.group_by(PROTEIN_ID).agg(
        [pl.col(v).first().alias(v) for _, v in peptide_level]
        + [pl.col(v).n_unique().alias(f"{v}_n") for _, v in peptide_level]
    )
    one_per_protein = per_protein.select(
        [(pl.col(f"{v}_n").max() == 1).alias(v) for _, v in peptide_level]
    ).row(0)
    in_protein_table = {
        v
        for (_, v), single in zip(peptide_level, one_per_protein, strict=True)
        if single
    }

    peptide_table = per_peptide.select(
        *PEPTIDE_KEY,
        *(pl.col(v).alias(c) for c, v in peptide_level if v not in in_protein_table),
    )
    protein_table = per_protein.select(
        PROTEIN_ID,
        *(pl.col(v).alias(c) for c, v in peptide_level if v in in_protein_table),
    ).sort(PROTEIN_ID)
    return peptide_table, protein_table, left_out


def _left_out_message(left_out: dict[str, str]) -> str:
    parts = []
    for reason in (_LEFT_OUT_VARIES, _LEFT_OUT_TYPE):
        names = [name for name, why in left_out.items() if why == reason]
        if names:
            parts.append(f"{_preview(names)} ({reason})")
    return (
        f"{len(left_out)} input column(s) are not carried into the results: "
        f"{'; '.join(parts)}."
    )


def _ordered_samples(
    design: DesignTable,
    condition_levels: tuple[str, ...],
) -> tuple[str, ...]:
    ordered: list[str] = []
    for condition in condition_levels:
        ordered.extend(design.condition_to_samples[condition])
    return tuple(ordered)
