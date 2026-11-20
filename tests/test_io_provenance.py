"""Tests for provenance I/O."""

from __future__ import annotations

import polars as pl
import pytest

from proteoforge._exceptions import ProteoForgeValidationError
from proteoforge.io._provenance import (
    attach_provenance,
    coerce_provenance_columns,
    provenance_from_frame,
)


def test_provenance_from_frame() -> None:
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"],
            "peptide_id": ["A"],
            "sample_id": ["S1"],
            "is_real": [True],
        }
    )
    result = provenance_from_frame(frame)
    assert result.get_column("is_real").to_list() == [True]


def test_read_provenance_parquet(tmp_path) -> None:
    from proteoforge.io import read_provenance

    path = tmp_path / "prov.parquet"
    pl.DataFrame(
        {
            "protein_id": ["P1"],
            "peptide_id": ["A"],
            "sample_id": ["S1"],
            "is_real": [True],
            "is_complete_missing": [False],
            "weight": [1.0],
        }
    ).write_parquet(path)
    frame = read_provenance(path)
    assert frame.height == 1
    assert frame.get_column("weight").item() == 1.0


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([True, False, None], pl.Boolean),
        ([1, 0, None], pl.Int64),
        ([1.0, 0.0, None], pl.Float64),
        (["true", "FALSE", None], pl.String),
        ([" True ", "false", None], pl.String),
        (["true", "false", None], pl.Categorical),
    ],
    ids=["boolean", "integer", "float", "text", "text-with-spaces", "categorical"],
)
def test_coerce_provenance_columns_reads_a_mask_as_true_and_false(
    values: list[object], dtype: type[pl.DataType]
) -> None:
    frame = pl.DataFrame({"is_real": pl.Series(values, dtype=dtype)})

    typed = coerce_provenance_columns(frame)

    assert typed.schema["is_real"] == pl.Boolean
    # A null stays a null: where the mask is read decides whether it may be missing.
    assert typed.get_column("is_real").to_list() == [True, False, None]


@pytest.mark.parametrize(
    ("values", "found"),
    [
        (["yes", "no"], r"2 row\(s\) hold something else, such as \['yes', 'no'\]"),
        ([1, 2], r"1 row\(s\) hold something else, such as \[2\]"),
        ([1.0, 0.5], r"1 row\(s\) hold something else, such as \[0.5\]"),
    ],
    ids=["other-text", "other-integer", "fraction"],
)
def test_coerce_provenance_columns_rejects_a_mask_that_is_not_true_or_false(
    values: list[object], found: str
) -> None:
    # A plain cast reads every number but zero as true, and cannot read text.
    frame = pl.DataFrame({"is_complete_missing": values})

    message = f"Column 'is_complete_missing' must hold true or false, but {found}"
    with pytest.raises(ProteoForgeValidationError, match=message):
        coerce_provenance_columns(frame)


def test_coerce_provenance_columns_rejects_a_mask_of_another_type() -> None:
    frame = pl.DataFrame({"is_real": [[True], [False]]})

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"'is_real' must hold true or false, but it holds List\(Boolean\)",
    ):
        coerce_provenance_columns(frame)


def test_coerce_provenance_columns_reads_any_number_as_a_weight() -> None:
    frame = pl.DataFrame({"weight": pl.Series([1, 0, None], dtype=pl.Int32)})

    typed = coerce_provenance_columns(frame)

    assert typed.schema["weight"] == pl.Float64
    assert typed.get_column("weight").to_list() == [1.0, 0.0, None]


@pytest.mark.parametrize(
    ("values", "kind"), [(["high", "low"], "String"), ([True, False], "Boolean")]
)
def test_coerce_provenance_columns_rejects_a_weight_that_is_not_a_number(
    values: list[object], kind: str
) -> None:
    frame = pl.DataFrame({"weight": values})

    message = f"Column 'weight' must be numeric, but it holds {kind} values"
    with pytest.raises(ProteoForgeValidationError, match=message):
        coerce_provenance_columns(frame)


def test_coerce_provenance_columns_leaves_a_table_without_provenance_alone() -> None:
    frame = pl.DataFrame({"protein_id": ["P1"], "intensity": [1.0]})

    assert coerce_provenance_columns(frame) is frame


def test_read_provenance_names_a_mask_that_is_not_true_or_false(tmp_path) -> None:
    from proteoforge.io import read_provenance

    path = tmp_path / "provenance.csv"
    path.write_text(
        "protein_id,peptide_id,sample_id,is_real,is_complete_missing\nP1,A,S1,yes,no\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ProteoForgeValidationError, match="Column 'is_real' must hold true or false"
    ):
        read_provenance(path)


def test_attach_provenance_reads_text_masks_as_what_they_say(
    minimal_peptides_frame,
) -> None:
    # As text, "false" is not empty, and NumPy reads any text that is not
    # empty as true.
    keys = minimal_peptides_frame.select("protein_id", "peptide_id", "sample_id")
    provenance = keys.with_columns(
        is_real=pl.lit("false"), is_complete_missing=pl.lit("TRUE")
    )

    joined = attach_provenance(minimal_peptides_frame, provenance)

    assert joined.schema["is_real"] == pl.Boolean
    assert not joined.get_column("is_real").any()
    assert joined.get_column("is_complete_missing").all()


def test_read_provenance_missing_file(tmp_path) -> None:
    from proteoforge._exceptions import ProteoForgeIOError
    from proteoforge.io import read_provenance

    with pytest.raises(ProteoForgeIOError, match="not found"):
        read_provenance(tmp_path / "missing.parquet")


def test_attach_provenance_incomplete_coverage(minimal_peptides_frame) -> None:
    peptides = minimal_peptides_frame.head(8)
    provenance = (
        peptides.head(4)
        .select(
            "protein_id",
            "peptide_id",
            "sample_id",
        )
        .with_columns(
            pl.lit(True).alias("is_real"),
            pl.lit(False).alias("is_complete_missing"),
        )
    )
    with pytest.raises(ProteoForgeValidationError, match="without matching provenance"):
        attach_provenance(peptides, provenance)


def test_attach_provenance_rejects_columns_the_peptide_table_already_has(
    minimal_peptides_frame,
) -> None:
    # A join would keep the peptide table's masks and drop the given ones.
    keys = minimal_peptides_frame.select("protein_id", "peptide_id", "sample_id")
    peptides = minimal_peptides_frame.with_columns(
        is_real=pl.lit(False), is_complete_missing=pl.lit(False)
    )
    provenance = keys.with_columns(
        is_real=pl.lit(True), is_complete_missing=pl.lit(False)
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"both have the column\(s\) \['is_real', 'is_complete_missing'\]",
    ):
        attach_provenance(peptides, provenance)


def test_attach_provenance_names_a_missing_key_column(minimal_peptides_frame) -> None:
    provenance = minimal_peptides_frame.select(
        pl.col("protein_id").alias("Protein"),
        "peptide_id",
        "sample_id",
        is_real=pl.lit(True),
        is_complete_missing=pl.lit(False),
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Provenance table missing key columns: \['protein_id'\]",
    ):
        attach_provenance(minimal_peptides_frame, provenance)


def test_attach_provenance_mismatch(minimal_peptides_frame) -> None:
    peptides = minimal_peptides_frame.head(4)
    provenance = pl.DataFrame(
        {
            "protein_id": ["P99999"],
            "peptide_id": ["PEP1"],
            "sample_id": ["S1"],
            "is_real": [True],
        }
    )
    with pytest.raises(ProteoForgeValidationError, match="not present in peptide"):
        attach_provenance(peptides, provenance)


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".txt"])
def test_read_provenance_reads_delimited_ids_as_text(tmp_path, suffix: str) -> None:
    from proteoforge.io import read_provenance

    separator = "," if suffix == ".csv" else "\t"
    path = tmp_path / f"provenance{suffix}"
    rows = [
        ["protein_id", "peptide_id", "sample_id", "is_real", "weight"],
        ["007", "001", "01", "true", "1"],
        ["7", "1", "1", "false", "0.5"],
    ]
    path.write_text("".join(separator.join(row) + "\n" for row in rows))

    frame = read_provenance(path)

    assert frame.get_column("protein_id").to_list() == ["007", "7"]
    assert frame.get_column("peptide_id").to_list() == ["001", "1"]
    assert frame.get_column("sample_id").to_list() == ["01", "1"]
    assert frame.get_column("weight").to_list() == [1.0, 0.5]


def test_read_provenance_names_an_unreadable_file(tmp_path) -> None:
    from proteoforge._exceptions import ProteoForgeIOError
    from proteoforge.io import read_provenance

    path = tmp_path / "provenance.parquet"
    path.write_bytes(b"not parquet")

    with pytest.raises(ProteoForgeIOError, match="Cannot read provenance file"):
        read_provenance(path)


def test_attach_provenance_names_keys_on_more_than_one_row(
    minimal_peptides_frame,
) -> None:
    # A join on a repeated key would repeat the peptide table's row.
    keys = minimal_peptides_frame.select("protein_id", "peptide_id", "sample_id")
    provenance = pl.concat([keys, keys.head(1)]).with_columns(
        is_real=pl.lit(True), is_complete_missing=pl.lit(False)
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match=(
            r"The provenance table has 2 rows that share their protein, peptide, "
            r"and sample IDs with another row\. "
            r"Examples: \[\('P11111', 'PEP1', 'S1'\)\]"
        ),
    ):
        attach_provenance(minimal_peptides_frame, provenance)


def test_attach_provenance_says_the_keys_take_proteoforge_names(
    minimal_peptides_frame,
) -> None:
    provenance = minimal_peptides_frame.select(
        pl.col("protein_id").alias("prot"),
        "peptide_id",
        "sample_id",
        is_real=pl.lit(True),
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match="column_map does not apply to the provenance table",
    ):
        attach_provenance(minimal_peptides_frame, provenance)
