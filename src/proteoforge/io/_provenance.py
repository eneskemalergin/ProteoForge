"""Provenance mask and weight matrix I/O."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from proteoforge._exceptions import ProteoForgeIOError, ProteoForgeValidationError
from proteoforge.schema import (
    IS_COMPLETE_MISSING,
    IS_REAL,
    PEPTIDE_ID,
    PROTEIN_ID,
    SAMPLE_ID,
    WEIGHT,
)

_MASKS = (IS_REAL, IS_COMPLETE_MISSING)


def read_provenance(
    path: str | Path,
    *,
    fmt: str = "auto",
) -> pl.DataFrame:
    """
    Load provenance masks or precomputed weights from file.

    The key columns are ``protein_id``, ``peptide_id``, and ``sample_id``,
    under these names: ``column_map`` does not apply to this table. In a CSV
    or TSV file they are read as text, so an ID such as ``007`` keeps its
    zeros, as in the peptide table.

    Parameters
    ----------
    path
        Parquet, CSV, or TSV file (``.tsv`` or ``.txt``).
    fmt
        Reserved for future wide-format support. Currently long-format only.

    Returns
    -------
    polars.DataFrame
        Provenance table with canonical key columns and mask/weight fields.

    Raises
    ------
    ProteoForgeIOError
        If the file cannot be read.
    ProteoForgeValidationError
        If required key columns are missing.
    """
    _ = fmt
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"Provenance file not found: {file_path}"
        raise ProteoForgeIOError(msg)

    suffix = file_path.suffix.lower()
    if suffix not in {".parquet", ".csv", ".tsv", ".txt"}:
        msg = (
            f"Unsupported provenance file extension '{suffix}'. "
            "Use .parquet, .csv, or .tsv (.txt is read as tab-separated)."
        )
        raise ProteoForgeIOError(msg)
    try:
        if suffix == ".parquet":
            frame = pl.read_parquet(file_path)
        else:
            frame = _read_delimited(file_path, "," if suffix == ".csv" else "\t")
    except (pl.exceptions.PolarsError, OSError) as exc:
        detail = str(exc).strip().splitlines()
        msg = (
            f"Cannot read provenance file {file_path}: {detail[0] if detail else exc!r}"
        )
        raise ProteoForgeIOError(msg) from exc

    return provenance_from_frame(frame)


def _read_delimited(path: Path, separator: str) -> pl.DataFrame:
    """Read a delimited provenance file with its key columns as text."""
    header = (
        pl.scan_csv(path, separator=separator, infer_schema=False)
        .collect_schema()
        .names()
    )
    keys = {PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID}
    return pl.read_csv(
        path,
        separator=separator,
        infer_schema_length=None,
        schema_overrides={name: pl.String for name in header if name in keys},
    )


def provenance_from_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """
    Validate and coerce a provenance table.

    Parameters
    ----------
    frame
        Long-format provenance with peptide keys and mask/weight columns.

    Returns
    -------
    polars.DataFrame
        Coerced provenance table.

    Raises
    ------
    ProteoForgeValidationError
        If key columns or value columns are missing.
    """
    _require_provenance_columns(frame)
    keys = [
        pl.col(name).cast(pl.String) for name in (PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID)
    ]
    return coerce_provenance_columns(frame.with_columns(keys))


def coerce_provenance_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """
    Give the provenance columns of ``frame`` their types.

    The masks become Boolean and the weight Float64. A mask may arrive as
    Boolean, as numbers that are all 0 or 1, or as text that reads ``true`` or
    ``false`` in any letter case. A weight may have any numeric type. A null
    stays a null: whether a value may be missing is decided where the column
    is read.

    Parameters
    ----------
    frame
        Table that may hold ``is_real``, ``is_complete_missing``, or ``weight``.

    Returns
    -------
    polars.DataFrame
        ``frame`` with those columns typed; unchanged when it has none of them.

    Raises
    ------
    ProteoForgeValidationError
        If a mask holds anything but true and false, or the weight is not
        numeric.
    """
    typed = [_mask_expr(frame, name) for name in _MASKS if name in frame.columns]
    if WEIGHT in frame.columns:
        typed.append(_weight_expr(frame.schema[WEIGHT]))
    return frame.with_columns(typed) if typed else frame


def _mask_expr(frame: pl.DataFrame, name: str) -> pl.Expr:
    """Return the mask ``name`` as a Boolean expression, or raise for other values."""
    dtype = frame.schema[name]
    column = pl.col(name)
    if dtype == pl.Boolean:
        return column
    if dtype == pl.Null:
        return column.cast(pl.Boolean)
    if dtype.is_numeric():
        # A plain cast would read every number but zero as true. The values
        # are compared one by one: is_in does not mix integer and float types.
        reads_true = column == 1
        is_valid = reads_true | (column == 0)
    elif dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum)):
        text = column.cast(pl.String).str.strip_chars().str.to_lowercase()
        reads_true = text == "true"
        is_valid = reads_true | (text == "false")
    else:
        msg = f"Column '{name}' must hold true or false, but it holds {dtype} values."
        raise ProteoForgeValidationError(msg)
    other = frame.filter(column.is_not_null() & ~is_valid).get_column(name)
    if not other.is_empty():
        examples = other.unique(maintain_order=True).head(3).to_list()
        msg = (
            f"Column '{name}' must hold true or false, but {other.len()} row(s) "
            f"hold something else, such as {examples}."
        )
        raise ProteoForgeValidationError(msg)
    return reads_true.alias(name)


def _weight_expr(dtype: pl.DataType) -> pl.Expr:
    """Return the weight as a Float64 expression, or raise when it is not numeric."""
    if dtype.is_numeric() or dtype == pl.Null:
        return pl.col(WEIGHT).cast(pl.Float64)
    msg = f"Column '{WEIGHT}' must be numeric, but it holds {dtype} values."
    raise ProteoForgeValidationError(msg)


def _require_provenance_columns(frame: pl.DataFrame) -> None:
    """Raise when a provenance table lacks a key column or every value column."""
    key_cols = {PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID}
    value_cols = {IS_REAL, IS_COMPLETE_MISSING, WEIGHT}
    missing_keys = key_cols - set(frame.columns)
    if missing_keys:
        msg = (
            f"Provenance table missing key columns: {sorted(missing_keys)}. "
            f"Required: {sorted(key_cols)}, under these names: column_map does "
            "not apply to the provenance table."
        )
        raise ProteoForgeValidationError(msg)

    if not value_cols.intersection(frame.columns):
        msg = f"Provenance table must include at least one of: {sorted(value_cols)}."
        raise ProteoForgeValidationError(msg)


def attach_provenance(peptides: pl.DataFrame, provenance: pl.DataFrame) -> pl.DataFrame:
    """
    Join provenance columns onto a peptide table by primary key.

    Parameters
    ----------
    peptides
        Canonical long-format peptide table.
    provenance
        Provenance table with matching keys.

    Returns
    -------
    polars.DataFrame
        Peptide table with provenance columns attached.

    Raises
    ------
    ProteoForgeValidationError
        If the provenance table lacks a key column or every value column, if
        one of its value columns holds values of the wrong kind, if the
        peptide table already has one of its value columns, if two of its
        rows have the same keys, or if its keys do not align with the peptide
        table.
    """
    _require_provenance_columns(provenance)
    provenance = coerce_provenance_columns(provenance)
    key_cols = [PROTEIN_ID, PEPTIDE_ID, SAMPLE_ID]
    prov_cols = [
        col
        for col in (IS_REAL, IS_COMPLETE_MISSING, WEIGHT)
        if col in provenance.columns
    ]
    in_both = [col for col in prov_cols if col in peptides.columns]
    if in_both:
        # A join would keep the peptide table's values and drop the others
        # without a word.
        msg = (
            f"The peptide table and the provenance table both have the column(s) "
            f"{in_both}. Keep them in one of the two."
        )
        raise ProteoForgeValidationError(msg)

    repeated = provenance.filter(pl.struct(key_cols).is_duplicated())
    if repeated.height > 0:
        # A join would repeat the peptide table's rows.
        examples = repeated.select(key_cols).unique(maintain_order=True).head(3).rows()
        msg = (
            f"The provenance table has {repeated.height} rows that share their "
            f"protein, peptide, and sample IDs with another row. Examples: "
            f"{examples}. Give each peptide and sample one row."
        )
        raise ProteoForgeValidationError(msg)

    joined = peptides.join(
        provenance.select([*key_cols, *prov_cols]),
        on=key_cols,
        how="left",
        suffix="_prov",
    )

    peptide_keys = peptides.select(key_cols)
    prov_keys = provenance.select(key_cols).unique()
    missing = prov_keys.join(peptide_keys, on=key_cols, how="anti")
    if missing.height > 0:
        examples = missing.head(3).rows()
        msg = (
            f"Provenance contains {missing.height} key(s) not present in peptide "
            f"table. Examples: {examples}. Align keys before calling prepare()."
        )
        raise ProteoForgeValidationError(msg)

    extra = peptide_keys.join(prov_keys, on=key_cols, how="anti")
    if extra.height > 0 and prov_keys.height > 0:
        msg = (
            f"Peptide table has {extra.height} row(s) without matching provenance. "
            "Provide provenance for all peptide entries when using WLS."
        )
        raise ProteoForgeValidationError(msg)

    return joined
