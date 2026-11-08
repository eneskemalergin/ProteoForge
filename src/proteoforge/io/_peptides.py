"""Peptide matrix I/O for long-format tables."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from proteoforge._exceptions import ProteoForgeIOError
from proteoforge.io._ingest import materialize_peptide_table

if TYPE_CHECKING:
    from proteoforge._config import Config


def read_peptides(
    path: str | Path,
    config: Config,
) -> pl.DataFrame:
    """
    Load a long-format peptide intensity table.

    Expects a long table with columns mappable to ``protein_id``, ``peptide_id``,
    ``sample_id``, and ``intensity`` via ``config.column_map``. Supported file
    types: Parquet, CSV, TSV. Every column of the file is read, so
    :func:`~proteoforge.prepare.prepare` can carry the extra ones; rows are
    restricted to the samples in ``config.conditions``. In a CSV or TSV file
    the ID columns are read as text and every other column gets the type that
    fits all of its rows.

    Parameters
    ----------
    path
        Parquet or delimited text file.
    config
        Pipeline configuration with column mappings.

    Returns
    -------
    polars.DataFrame
        Harmonized long-format peptide table: the mapped columns under their
        canonical names, then every other column of the file unchanged.

    Raises
    ------
    ProteoForgeIOError
        If the file cannot be read.
    ProteoForgeValidationError
        If required columns are missing after harmonization.
    """
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"Peptide file not found: {file_path}"
        raise ProteoForgeIOError(msg)

    return materialize_peptide_table(_scan_peptide_file(file_path, config), config)[0]


def peptides_from_frame(frame: pl.DataFrame, config: Config) -> pl.DataFrame:
    """
    Harmonize an in-memory long-format table to canonical input columns.

    .. deprecated::
        Use :func:`materialize_peptide_table` instead.

    Parameters
    ----------
    frame
        Long-format input table.
    config
        Pipeline configuration with ``column_map``.

    Returns
    -------
    polars.DataFrame
        Harmonized peptide table.
    """
    warnings.warn(
        "peptides_from_frame() is deprecated; use materialize_peptide_table() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return materialize_peptide_table(frame, config)[0]


def file_sha256(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in blocks."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _scan_peptide_file(path: Path, config: Config) -> pl.LazyFrame:
    """
    Lazy-scan a peptide file.

    A Parquet file is not read until the scan is collected. A CSV or TSV file
    is parsed once here to find its column types (:func:`_scan_delimited`).

    Raises
    ------
    ProteoForgeIOError
        If the extension is not ``.parquet``, ``.csv``, or ``.tsv``, or the
        file's columns cannot be read.
    """
    suffix = path.suffix.lower()
    if suffix not in {".parquet", ".csv", ".tsv", ".txt"}:
        msg = (
            f"Unsupported peptide file extension '{suffix}'. "
            "Use .parquet, .csv, or .tsv."
        )
        raise ProteoForgeIOError(msg)
    try:
        if suffix == ".parquet":
            lf = pl.scan_parquet(path)
        else:
            lf = _scan_delimited(path, "," if suffix == ".csv" else "\t", config)
        lf.collect_schema()
    except (pl.exceptions.PolarsError, OSError) as exc:
        detail = str(exc).strip().splitlines()
        msg = f"Cannot read peptide file {path}: {detail[0] if detail else exc!r}"
        raise ProteoForgeIOError(msg) from exc
    return lf


def _scan_delimited(path: Path, separator: str, config: Config) -> pl.LazyFrame:
    """
    Scan a delimited text file with column types taken from the whole file.

    The ID and condition columns named in ``config.column_map`` are read as
    text, so an ID such as ``007`` keeps its zeros. Every other column gets the
    type that fits all of its rows: a type guessed from the first rows fails
    on a later value such as ``NA``, even in a column the engine never reads.
    """
    header = (
        pl.scan_csv(path, separator=separator, infer_schema=False)
        .collect_schema()
        .names()
    )
    column_map = config.column_map
    text_columns = {
        column_map.protein_id,
        column_map.peptide_id,
        column_map.sample_id,
        column_map.condition,
    }
    return pl.scan_csv(
        path,
        separator=separator,
        infer_schema_length=None,
        schema_overrides={name: pl.String for name in header if name in text_columns},
    )
