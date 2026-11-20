"""Column harmonization helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import polars as pl

from proteoforge._exceptions import ProteoForgeValidationError
from proteoforge.schema import CANONICAL_PEPTIDE_COLUMNS, PROTEIN_ID

if TYPE_CHECKING:
    from proteoforge.types import ColumnMap

PRIORITY_ACCESSION_LENGTH = 6
PROTEIN_GROUP_SEPARATOR = ";"


def select_representative_protein(
    proteins: str,
    *,
    separator: str = PROTEIN_GROUP_SEPARATOR,
    priority_length: int = PRIORITY_ACCESSION_LENGTH,
) -> str:
    """
    Select a representative protein ID from a delimited string.

    Prefers UniProt accessions with ``priority_length`` characters when
    multiple IDs are present. In a group, spaces around a member are ignored
    and an empty member is skipped, so ``";P1"`` gives ``"P1"``. A group of
    empty members gives ``""``.

    Parameters
    ----------
    proteins
        Delimited protein identifier string.
    separator
        Delimiter between protein IDs.
    priority_length
        Preferred accession length (default 6 for canonical UniProt).

    Returns
    -------
    str
        Representative protein ID.
    """
    if separator not in proteins:
        return proteins
    protein_ids = [entry.strip() for entry in proteins.split(separator)]
    protein_ids = [entry for entry in protein_ids if entry]
    if not protein_ids:
        return ""
    priority_ids = [entry for entry in protein_ids if len(entry) == priority_length]
    return priority_ids[0] if priority_ids else protein_ids[0]


@overload
def harmonize_columns(
    frame: pl.LazyFrame,
    column_map: ColumnMap,
) -> pl.LazyFrame: ...


@overload
def harmonize_columns(
    frame: pl.DataFrame,
    column_map: ColumnMap,
) -> pl.DataFrame: ...


def harmonize_columns(
    frame: pl.DataFrame | pl.LazyFrame,
    column_map: ColumnMap,
) -> pl.DataFrame | pl.LazyFrame:
    """
    Rename source columns to canonical ProteoForge names.

    Parameters
    ----------
    frame
        Input peptide table.
    column_map
        Source-to-canonical column mapping.

    Returns
    -------
    polars.DataFrame | polars.LazyFrame
        Frame with canonical column names where mappings exist.

    Raises
    ------
    ProteoForgeValidationError
        If a mapped column would take the name of another column of the table.
    """
    if isinstance(frame, pl.LazyFrame):
        columns = frame.collect_schema().names()
    else:
        columns = frame.columns
    rename_map = {
        source: target
        for source, target in column_map.as_dict().items()
        if source in columns and source != target
    }
    for source, target in rename_map.items():
        if target in columns and target not in rename_map:
            msg = (
                f"column_map maps '{source}' to '{target}', but the table already "
                f"has a column named '{target}'. Rename or remove one of the two."
            )
            raise ProteoForgeValidationError(msg)
    if rename_map:
        frame = frame.rename(rename_map)
    return frame


def require_mapped_columns(
    columns: list[str], column_map: ColumnMap, *, table: str
) -> None:
    """
    Raise when ``column_map`` names a column that ``columns`` lacks.

    Only a file is checked this way. A table in memory may come from
    :func:`~proteoforge.io.read_peptides`, which has already given the columns
    their ProteoForge names.

    Raises
    ------
    ProteoForgeValidationError
        If an entry of ``column_map`` names a column the table does not have.
    """
    present = set(columns)
    for source, target in column_map.as_dict().items():
        if source != target and source not in present:
            msg = (
                f"column_map maps '{source}' to '{target}', but the {table} has "
                f"no column '{source}'. Correct the name, or remove the entry "
                f"if the column is named '{target}'."
            )
            raise ProteoForgeValidationError(msg)


def frame_is_canonical(frame: pl.DataFrame, column_map: ColumnMap) -> bool:
    """
    Return True when ``frame`` already uses canonical column names from ``column_map``.
    """
    return _frame_is_canonical_names(set(frame.columns), column_map)


def frame_is_canonical_lazy(lf: pl.LazyFrame, column_map: ColumnMap) -> bool:
    """Lazy variant of :func:`frame_is_canonical`."""
    return _frame_is_canonical_names(set(lf.collect_schema().names()), column_map)


def _frame_is_canonical_names(columns: set[str], column_map: ColumnMap) -> bool:
    if not CANONICAL_PEPTIDE_COLUMNS.issubset(columns):
        return False
    for source, target in column_map.as_dict().items():
        if source != target and source in columns:
            return False
    return True


def protein_ids_need_resolution(
    frame: pl.DataFrame,
    *,
    protein_col: str = PROTEIN_ID,
) -> bool:
    """Return True when any protein ID contains a group delimiter."""
    if protein_col not in frame.columns:
        return False
    return bool(
        frame.select(
            pl.col(protein_col).str.contains(PROTEIN_GROUP_SEPARATOR).any()
        ).item()
    )


def resolve_protein_ids(
    frame: pl.DataFrame,
    *,
    protein_col: str = PROTEIN_ID,
) -> pl.DataFrame:
    """
    Collapse multi-accession protein groups to a representative ID.

    Parameters
    ----------
    frame
        Peptide table containing ``protein_col``.
    protein_col
        Protein identifier column.

    Returns
    -------
    polars.DataFrame
        Copy with representative protein IDs.
    """
    if protein_col not in frame.columns:
        return frame

    if not protein_ids_need_resolution(frame, protein_col=protein_col):
        return frame

    return frame.with_columns(_resolve_protein_ids_expr(protein_col))


def _resolve_protein_ids_expr(protein_col: str) -> pl.Expr:
    # The members of a group are stripped, and empty ones skipped: ";P1" and
    # "P1; Q22222" name P1 and Q22222. A group of empty members becomes null,
    # a missing ID. An ID without the separator is left as it is.
    column = pl.col(protein_col)
    parts = (
        column.str.split(PROTEIN_GROUP_SEPARATOR)
        .list.eval(pl.element().str.strip_chars())
        .list.eval(pl.element().filter(pl.element() != ""))
    )
    preferred = parts.list.eval(
        pl.element().filter(pl.element().str.len_chars() == PRIORITY_ACCESSION_LENGTH)
    ).list.first()
    representative = pl.coalesce(preferred, parts.list.first())
    is_group = column.str.contains(PROTEIN_GROUP_SEPARATOR, literal=True)
    return pl.when(is_group).then(representative).otherwise(column).alias(protein_col)


def resolve_protein_ids_lazy(
    lf: pl.LazyFrame,
    *,
    protein_col: str = PROTEIN_ID,
) -> pl.LazyFrame:
    """Lazy variant of :func:`resolve_protein_ids`."""
    schema = lf.collect_schema().names()
    if protein_col not in schema:
        return lf
    return lf.with_columns(_resolve_protein_ids_expr(protein_col))
