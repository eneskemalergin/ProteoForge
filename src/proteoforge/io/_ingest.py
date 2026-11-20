"""Shared peptide table materialization for read and prepare paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from proteoforge._exceptions import ProteoForgeIOError, ProteoForgeValidationError
from proteoforge.io._harmonize import (
    frame_is_canonical,
    frame_is_canonical_lazy,
    harmonize_columns,
    protein_ids_need_resolution,
    resolve_protein_ids,
    resolve_protein_ids_lazy,
)
from proteoforge.io._provenance import coerce_provenance_columns
from proteoforge.schema import (
    CANONICAL_PEPTIDE_COLUMNS,
    CONDITION,
    INPUT_PEPTIDE_COLUMNS,
    INTENSITY,
    IS_COMPLETE_MISSING,
    IS_REAL,
    PEPTIDE_ID,
    PROTEIN_ID,
    SAMPLE_ID,
    WEIGHT,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from proteoforge._config import Config

_PROVENANCE_COLUMNS = (IS_REAL, IS_COMPLETE_MISSING, WEIGHT)

# The dtype each input column has once it is coerced.
_INPUT_DTYPES: dict[str, type[pl.DataType]] = {
    PROTEIN_ID: pl.String,
    PEPTIDE_ID: pl.String,
    SAMPLE_ID: pl.String,
    INTENSITY: pl.Float64,
    CONDITION: pl.String,
    IS_REAL: pl.Boolean,
    IS_COMPLETE_MISSING: pl.Boolean,
    WEIGHT: pl.Float64,
}


@dataclass(frozen=True)
class IngestedPeptides:
    """
    Canonical peptide input, split into the engine's columns and the extra ones.

    Attributes
    ----------
    frame
        The columns the engine reads, with canonical names and dtypes and with
        protein groups resolved. One row per
        ``(protein_id, peptide_id, sample_id)``.
    extras
        Lazy table with ``protein_id``, ``peptide_id``, and the extra columns,
        restricted to the configured samples. ``None`` when the input has no
        extra column.
    extra_columns
        Names of the extra columns, in input order.
    samples_dropped_at_ingest
        Sample IDs removed from a lazy input before it was collected.
    scope_prefiltered
        True when ``frame`` already holds configured samples only.
    """

    frame: pl.DataFrame
    extras: pl.LazyFrame | None
    extra_columns: tuple[str, ...]
    samples_dropped_at_ingest: tuple[str, ...]
    scope_prefiltered: bool


def sample_ids_in_frame(frame: pl.DataFrame) -> frozenset[str]:
    """Return the unique sample IDs present in a peptide table."""
    return frozenset(frame.get_column(SAMPLE_ID).unique().to_list())


def peptide_table_ready(frame: pl.DataFrame, config: Config) -> bool:
    """
    Return True when ``frame`` needs no harmonization, coercion, or scoping.

    That is: canonical column names and dtypes, no protein group to resolve,
    and no sample outside the configured ones. Used to skip redundant work when
    chaining :func:`read_peptides` with :func:`prepare`.
    """
    if frame.is_empty():
        return False
    if not frame_is_canonical(frame, config.column_map):
        return False
    if not _has_input_dtypes(frame.schema):
        return False
    if protein_ids_need_resolution(frame):
        return False
    return sample_ids_in_frame(frame) <= config.selected_sample_ids


def materialize_peptide_table(
    peptides: pl.DataFrame | pl.LazyFrame,
    config: Config,
) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """
    Harmonize, coerce types, and resolve protein groups.

    Applies the same lazy pipeline used by :func:`read_peptides` so ``prepare``
    behaves identically whether input comes from a scan or an in-memory frame.
    Every column of the input is kept. A lazy scan is restricted to the
    configured samples while it is read; an in-memory frame keeps every
    sample, and :func:`~proteoforge.prepare.prepare` leaves the others out
    with a warning.

    Parameters
    ----------
    peptides
        Long-format input table or lazy scan.
    config
        Pipeline configuration.

    Returns
    -------
    frame
        Canonical long-format table, restricted to configured samples when
        ``peptides`` is a lazy scan.
    samples_dropped_at_ingest
        Sample IDs removed during lazy ingest before the main collect. Empty for
        eager inputs or when no extra samples were present in the scan.

    Raises
    ------
    ProteoForgeValidationError
        If the table is empty, a required column is missing after
        harmonization, the intensity column is not numeric, or a sample ID is
        null.
    ProteoForgeIOError
        If a lazy table cannot be read.
    """
    samples_dropped_at_ingest: tuple[str, ...] = ()
    if isinstance(peptides, pl.LazyFrame):
        scoped, samples_dropped_at_ingest = _canonical_lazy_peptides(peptides, config)
        frame = coerce_provenance_columns(collect_peptides(scoped))
    elif peptide_table_ready(peptides, config):
        frame = peptides
    else:
        frame = _prepare_eager_peptides(peptides, config)

    if frame.is_empty() and samples_dropped_at_ingest:
        # The scan has rows, and none of them belongs to a configured sample.
        raise missing_samples_error(sorted(config.selected_sample_ids))
    _require_rows(frame)
    return frame, samples_dropped_at_ingest


def ingest_peptides(
    peptides: pl.DataFrame | pl.LazyFrame,
    config: Config,
) -> IngestedPeptides:
    """
    Harmonize the input and split it into the engine's columns and the extra ones.

    The engine's columns are collected. The extra columns stay lazy, so a file
    scan never loads them at one row per sample.

    Parameters
    ----------
    peptides
        Long-format input table or lazy scan.
    config
        Pipeline configuration.

    Returns
    -------
    IngestedPeptides
        The collected engine columns and a lazy view of the extra columns.

    Raises
    ------
    ProteoForgeValidationError
        If the table is empty, a required column is missing after
        harmonization, the intensity column is not numeric, or a sample ID is
        null.
    ProteoForgeIOError
        If a lazy table cannot be read.
    """
    samples_dropped_at_ingest: tuple[str, ...] = ()
    if isinstance(peptides, pl.LazyFrame):
        scoped, samples_dropped_at_ingest = _canonical_lazy_peptides(peptides, config)
        names = scoped.collect_schema().names()
        frame = coerce_provenance_columns(
            collect_peptides(
                scoped.select([name for name in names if name in INPUT_PEPTIDE_COLUMNS])
            )
        )
        scope_prefiltered = True
    else:
        if peptide_table_ready(peptides, config):
            full = peptides
            scope_prefiltered = True
        else:
            full = _prepare_eager_peptides(peptides, config)
            scope_prefiltered = False
        names = full.columns
        frame = full.select([name for name in names if name in INPUT_PEPTIDE_COLUMNS])
        # Checked before any sample filter: a row without a sample ID belongs
        # to no sample, so it cannot be scoped.
        require_ids(frame, (SAMPLE_ID,))
        selected = list(config.selected_sample_ids)
        scoped = full.lazy().filter(pl.col(SAMPLE_ID).is_in(selected))

    # A scan whose rows all belong to unlisted samples is not an empty table:
    # the check of the configured samples reports which ones are missing.
    if not (frame.is_empty() and samples_dropped_at_ingest):
        _require_rows(frame)
    extra_columns = tuple(name for name in names if name not in INPUT_PEPTIDE_COLUMNS)
    extras = (
        scoped.select([PROTEIN_ID, PEPTIDE_ID, *extra_columns])
        if extra_columns
        else None
    )
    return IngestedPeptides(
        frame=frame,
        extras=extras,
        extra_columns=extra_columns,
        samples_dropped_at_ingest=samples_dropped_at_ingest,
        scope_prefiltered=scope_prefiltered,
    )


def collect_peptides(lf: pl.LazyFrame) -> pl.DataFrame:
    """
    Collect a lazy peptide table.

    Raises
    ------
    ProteoForgeIOError
        If Polars cannot read or parse the source of the table.
    """
    try:
        return lf.collect()
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise _unreadable(exc) from exc


def _unreadable(exc: Exception) -> ProteoForgeIOError:
    # Polars appends the query plan after the first line; the first line says
    # what went wrong.
    lines = str(exc).strip().splitlines()
    detail = lines[0] if lines else type(exc).__name__
    return ProteoForgeIOError(f"Cannot read the peptide table: {detail}")


def _canonical_lazy_peptides(
    lf: pl.LazyFrame,
    config: Config,
) -> tuple[pl.LazyFrame, tuple[str, ...]]:
    """Harmonize, coerce, scope, and resolve a lazy table without collecting it."""
    try:
        if not frame_is_canonical_lazy(lf, config.column_map):
            lf = harmonize_columns(lf, config.column_map)
        schema = lf.collect_schema()
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise _unreadable(exc) from exc
    names = schema.names()
    _require_canonical_columns(names)
    if not schema[INTENSITY].is_numeric():
        # A text file without rows has no value to take a type from, so its
        # columns are text: it is an empty table, not a wrong intensity column.
        _require_rows(collect_peptides(lf.head(1)))
    _require_numeric_intensity(schema[INTENSITY])
    # IDs are cast before the sample filter: the filter compares them with the
    # configured sample IDs, which are strings.
    lf = lf.with_columns(_coerce_peptide_exprs(names))
    selected = config.selected_sample_ids
    present = _lazy_sample_ids(lf)
    if any(sample is None or not sample.strip() for sample in present):
        n_missing = collect_peptides(lf.select(_is_missing_id(SAMPLE_ID).sum())).item()
        raise _missing_id(SAMPLE_ID, int(n_missing))
    samples_dropped_at_ingest = tuple(sorted(present - selected))
    lf = lf.filter(pl.col(SAMPLE_ID).is_in(list(selected)))
    return resolve_protein_ids_lazy(lf), samples_dropped_at_ingest


def _lazy_sample_ids(lf: pl.LazyFrame) -> frozenset[str]:
    """Collect unique sample IDs from a lazy scan (one column, small collect)."""
    return frozenset(
        collect_peptides(lf.select(pl.col(SAMPLE_ID).unique()))
        .get_column(SAMPLE_ID)
        .to_list()
    )


def _prepare_eager_peptides(frame: pl.DataFrame, config: Config) -> pl.DataFrame:
    if not frame_is_canonical(frame, config.column_map):
        frame = harmonize_columns(frame, config.column_map)
    _require_canonical_columns(frame.columns)
    _require_rows(frame)
    _require_numeric_intensity(frame.schema[INTENSITY])
    # Cast first: resolving protein groups needs string protein IDs.
    frame = frame.with_columns(_coerce_peptide_exprs(frame.columns))
    frame = coerce_provenance_columns(frame)
    if protein_ids_need_resolution(frame):
        frame = resolve_protein_ids(frame)
    return frame


def _has_input_dtypes(schema: Mapping[str, pl.DataType]) -> bool:
    return all(
        schema[name] == dtype for name, dtype in _INPUT_DTYPES.items() if name in schema
    )


def _require_canonical_columns(columns: Iterable[str]) -> None:
    missing = CANONICAL_PEPTIDE_COLUMNS - set(columns)
    if missing:
        msg = (
            f"Peptide table missing required columns after harmonization: "
            f"{sorted(missing)}. Set column_map in Config to match your file."
        )
        raise ProteoForgeValidationError(msg)


def _require_numeric_intensity(dtype: pl.DataType) -> None:
    if not dtype.is_numeric():
        msg = (
            f"Column '{INTENSITY}' must be numeric, but it holds {dtype} values. "
            "Remove entries that are not numbers and impute missing values "
            "before running ProteoForge."
        )
        raise ProteoForgeValidationError(msg)


def _require_rows(frame: pl.DataFrame) -> None:
    if frame.is_empty():
        msg = "Peptide table is empty."
        raise ProteoForgeValidationError(msg)


def missing_samples_error(missing: list[str]) -> ProteoForgeValidationError:
    """Return the error for configured samples that the peptide table lacks."""
    msg = (
        f"Config lists {len(missing)} sample(s) missing from the "
        f"peptide table: {missing[:10]}. "
        "Ensure configured samples appear in the input data."
    )
    return ProteoForgeValidationError(msg)


def require_polars_table(
    value: object, *, what: str, advice: str, lazy: bool = True
) -> None:
    """
    Raise when ``value`` is not a Polars frame.

    Parameters
    ----------
    value
        The object that was passed as a table.
    what
        The table's role in the message, such as ``"peptide table"``.
    advice
        What to pass instead.
    lazy
        Whether a ``LazyFrame`` is accepted beside a ``DataFrame``.
    """
    if isinstance(value, (pl.DataFrame, pl.LazyFrame) if lazy else pl.DataFrame):
        return
    kind = type(value)
    name = (
        kind.__qualname__
        if kind.__module__ == "builtins"
        else f"{kind.__module__}.{kind.__qualname__}"
    )
    expected = "a Polars DataFrame or LazyFrame" if lazy else "a Polars DataFrame"
    msg = f"The {what} must be {expected}, got {name}. {advice}"
    raise ProteoForgeValidationError(msg)


def require_ids(frame: pl.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise when one of the text ID ``columns`` holds a null or blank text."""
    counts = frame.select([_is_missing_id(name).sum() for name in columns]).row(0)
    for name, n_missing in zip(columns, counts, strict=True):
        if n_missing:
            raise _missing_id(name, int(n_missing))


def _is_missing_id(column: str) -> pl.Expr:
    """Whether a text ID is null, empty, or only spaces."""
    return pl.col(column).is_null() | (pl.col(column).str.strip_chars() == "")


def _missing_id(column: str, n_missing: int) -> ProteoForgeValidationError:
    return ProteoForgeValidationError(
        f"Column '{column}' has {n_missing} row(s) without a value (null, empty, "
        "or only spaces). Every row needs a protein ID, a peptide ID, and a "
        "sample ID."
    )


def _coerce_peptide_exprs(columns: list[str]) -> list[pl.Expr]:
    """
    Casts for the ID, intensity and condition columns.

    The provenance columns are typed by :func:`coerce_provenance_columns`,
    which looks at their values: a cast would read any number but zero as true.
    """
    return [
        pl.col(name).cast(dtype)
        for name, dtype in _INPUT_DTYPES.items()
        if name in columns and name not in _PROVENANCE_COLUMNS
    ]
