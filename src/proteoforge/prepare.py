"""Public prepare entry point."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from proteoforge._exceptions import ProteoForgeIOError
from proteoforge._validate import validate_and_prepare
from proteoforge.io._peptides import _scan_peptide_file, file_sha256

if TYPE_CHECKING:
    import polars as pl

    from proteoforge._config import Config
    from proteoforge.types import PreparedDataset

__all__ = ["prepare", "prepare_from_parquet", "validate_and_prepare"]


def prepare(
    peptides: pl.DataFrame | pl.LazyFrame,
    config: Config,
    *,
    provenance: pl.DataFrame | None = None,
) -> PreparedDataset:
    """
    Validate peptide data and return a normalized PreparedDataset.

    Experimental design and sample scope are taken from ``config.conditions``.
    Only samples listed under configured conditions are used.

    Parameters
    ----------
    peptides
        Long-format peptide intensity table or lazy scan, one row per
        ``(protein_id, peptide_id, sample_id)``. See Notes for the columns.
    config
        Pipeline configuration including ``control_condition`` and
        ``conditions``.
    provenance
        Optional provenance masks or weights, joined on the row key.

    Returns
    -------
    PreparedDataset
        Validated, normalized data for downstream modeling. Proteins that are
        left out are in ``dropped_proteins``, carried columns in
        ``carried_peptide_columns`` and ``carried_protein_columns``.

    Raises
    ------
    ProteoForgeValidationError
        If the input breaks one of the rules under Notes, or normalization
        fails.
    ProteoForgeIOError
        If a lazy table cannot be read.

    Warns
    -----
    ProteoForgeScopeWarning
        Once for each kind of input that is left out: samples, proteins, and
        extra columns.
    ProteoForgeInputWarning
        When the intensities that are used contradict
        ``config.input_is_log2``: all between 1 and 50 while it is false, or
        one above 100 while it is true.

    Notes
    -----
    Columns. Source names are mapped to these through ``config.column_map``.

    - Required: ``protein_id``, ``peptide_id``, and ``sample_id`` of any type
      (cast to string), and a numeric ``intensity`` (cast to float64).
      Intensities are raw unless ``config.input_is_log2`` is true.
    - Optional: the masks ``is_real`` and ``is_complete_missing``, or a numeric
      ``weight``. A mask holds true or false: as booleans, as the numbers 0
      and 1, or as the text ``true`` and ``false`` in any letter case.
      ``model="wls"`` needs the two masks or the weight, and reads the weight
      alone when the table has one. The other model reads none of them.
    - A ``condition`` column is ignored. Conditions come from
      ``config.conditions``.
    - A protein group such as ``"A0A075B6K5;Q12345"`` is reduced to one
      accession: the first one with six characters, else the first. Spaces
      around an accession are ignored, and an empty one is skipped.

    Rejected with ``ProteoForgeValidationError``:

    - a missing required column, an empty table, or a column that
      ``config.column_map`` would rename to the name of another column;
    - a row without a protein, peptide, or sample ID, where an empty ID, or
      one of spaces only, counts as none;
    - an ``intensity`` column that is not numeric;
    - two rows with the same ``(protein_id, peptide_id, sample_id)``;
    - a null, NaN, or infinite intensity, and a peptide without a row for one
      of the configured samples: both are missing values, so impute before
      calling;
    - a zero or negative intensity when ``config.input_is_log2`` is false;
    - a sample in ``config.conditions`` that the table does not hold, fewer
      than two conditions, or a condition with fewer than two samples;
    - an extra column with the name of a result column, such as ``dpf_id``;
    - a mask that holds anything but true and false, a ``weight`` that is not
      numeric, and a ``provenance`` table with a column that the peptide table
      already has, or with two rows for one peptide and sample;
    - under ``model="wls"``, a mask without a value, and a weight that is
      null, NaN, infinite, or negative;
    - a table in which no protein has ``config.min_peptides`` peptides.

    Left out, each with one ``ProteoForgeScopeWarning``:

    - samples that are not in ``config.conditions``;
    - proteins with fewer than ``config.min_peptides`` peptides. They are
      removed before normalization and are not tested, so they are in no
      result table and in no correction family;
    - extra columns with more than one value within a peptide, or of a nested
      or binary type.

    Carried: every other extra column. A column with one value per protein
    goes to ``carried_protein_columns``; otherwise a column with one value per
    peptide goes to ``carried_peptide_columns``. A null counts as a value, so a
    column that is null on some rows of a peptide and filled on others is left
    out.

    Normalization. ``intensity_normalized`` is the log2 intensity, z-scored
    across the peptides of each sample, then centered per peptide as
    ``config.centering`` says: on the mean of the peptide's control samples
    (``"control"``, the default), or on the mean of its condition means
    (``"grand_mean"``), for a design without a control.
    """
    return validate_and_prepare(
        peptides,
        config,
        provenance=provenance,
    )


def prepare_from_parquet(
    path: str | Path,
    config: Config,
    *,
    provenance: pl.DataFrame | None = None,
) -> PreparedDataset:
    """
    Load a peptide table from a file and return a normalized PreparedDataset.

    Uses a lazy scan: the columns the engine reads are loaded for the
    configured samples only, and the extra columns are reduced to one row per
    peptide while they are read. Prefer this over ``read_peptides`` +
    ``prepare`` when starting from a file path. The input rules are those of
    :func:`prepare`, and every column named in ``config.column_map`` must be
    in the file.

    A CSV or TSV file is parsed once more than a Parquet file, to find the
    type of each column from all of its rows. Its ID columns are read as text,
    so an ID such as ``007`` keeps its zeros.

    Parameters
    ----------
    path
        Parquet, CSV, or TSV file with long-format intensities.
    config
        Pipeline configuration.
    provenance
        Optional provenance masks or weights.

    Returns
    -------
    PreparedDataset
        Validated, normalized data for downstream modeling. Its ``metadata``
        records the file under ``input_file`` (the name, without its folder)
        and ``input_sha256``.

    Raises
    ------
    ProteoForgeIOError
        If ``path`` is missing, has an unsupported extension, or cannot be
        read.
    ProteoForgeValidationError
        If the input breaks one of the rules of :func:`prepare`.

    Warns
    -----
    ProteoForgeScopeWarning, ProteoForgeInputWarning
        As for :func:`prepare`.
    """
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"Peptide file not found: {file_path}"
        raise ProteoForgeIOError(msg)
    dataset = validate_and_prepare(
        _scan_peptide_file(file_path, config), config, provenance=provenance
    )
    source = {"input_file": file_path.name, "input_sha256": file_sha256(file_path)}
    return replace(dataset, metadata={**dataset.metadata, **source})
