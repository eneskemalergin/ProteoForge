"""Tests for peptide matrix I/O."""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

from proteoforge import Config, ProteoForgeIOError, ProteoForgeValidationError
from proteoforge.io import materialize_peptide_table, read_peptides
from proteoforge.io._harmonize import select_representative_protein


def test_read_generic_parquet(fixtures_dir, minimal_config) -> None:
    frame = read_peptides(fixtures_dir / "minimal_long.parquet", minimal_config)
    assert set(frame.columns) >= {
        "protein_id",
        "peptide_id",
        "sample_id",
        "intensity",
    }
    assert frame.height == 32


def test_read_peptides_keeps_extra_columns(minimal_config, tmp_path) -> None:
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"] * 4,
            "peptide_id": ["A"] * 4,
            "sample_id": ["S1", "S2", "S3", "S4"],
            "intensity": [1.0, 2.0, 3.0, 4.0],
            "sequence": ["PEPTIDEK"] * 4,
        }
    )
    path = tmp_path / "peptides.parquet"
    frame.write_parquet(path)

    read = read_peptides(path, minimal_config)

    assert read.equals(frame)


def test_read_peptides_rejects_a_file_that_is_not_parquet(
    minimal_config, tmp_path
) -> None:
    path = tmp_path / "peptides.parquet"
    path.write_text("not a parquet file")

    with pytest.raises(ProteoForgeIOError, match="Cannot read peptide file"):
        read_peptides(path, minimal_config)


def test_read_peptides_names_the_missing_samples_of_a_file_with_other_samples(
    minimal_peptides_frame, minimal_config, tmp_path
) -> None:
    path = tmp_path / "peptides.parquet"
    other_runs = "run_" + pl.col("sample_id")
    minimal_peptides_frame.with_columns(sample_id=other_runs).write_parquet(path)

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Config lists 4 sample\(s\) missing from the peptide table",
    ):
        read_peptides(path, minimal_config)


def test_read_mapped_csv_via_column_map(fixtures_dir) -> None:
    config = Config.from_yaml_path(fixtures_dir / "minimal_config.yaml")
    column_map = replace(
        config.column_map,
        protein_id="prot",
        peptide_id="pep",
        sample_id="run",
        intensity="quant",
    )
    cfg = config.replace(column_map=column_map)
    frame = read_peptides(fixtures_dir / "minimal_mapped.csv", cfg)
    assert frame.get_column("protein_id").to_list()[0] == "P11111"


def test_select_representative_protein() -> None:
    assert select_representative_protein("P12345") == "P12345"
    assert select_representative_protein("A0A075B6K5;Q12345") == "Q12345"


def test_resolve_protein_ids_vectorized() -> None:
    from proteoforge.io._harmonize import resolve_protein_ids

    frame = pl.DataFrame(
        {
            "protein_id": ["P11111", "A0A075B6K5;Q12345", "P22222"],
            "peptide_id": ["A", "B", "C"],
        }
    )
    resolved = resolve_protein_ids(frame)
    assert resolved.get_column("protein_id").to_list() == ["P11111", "Q12345", "P22222"]


def test_materialize_peptide_table_applies_column_map(minimal_config) -> None:
    frame = pl.DataFrame(
        {
            "prot": ["P1"] * 4,
            "pep": ["A", "A", "A", "A"],
            "run": ["S1", "S2", "S3", "S4"],
            "quant": [1.0, 2.0, 3.0, 4.0],
        }
    )
    column_map = replace(
        minimal_config.column_map,
        protein_id="prot",
        peptide_id="pep",
        sample_id="run",
        intensity="quant",
    )
    cfg = minimal_config.replace(column_map=column_map)
    harmonized = materialize_peptide_table(frame, cfg)[0]
    assert "protein_id" in harmonized.columns


def test_read_peptides_reads_delimited_ids_as_text(minimal_config, tmp_path) -> None:
    path = tmp_path / "peptides.csv"
    path.write_text(
        "protein_id,peptide_id,sample_id,intensity,note\n"
        + "".join(f"7,00{i},S{i},{i}.5,{i}\n" for i in range(1, 5))
    )

    read = read_peptides(path, minimal_config)

    assert read.schema == {
        "protein_id": pl.String,
        "peptide_id": pl.String,
        "sample_id": pl.String,
        "intensity": pl.Float64,
        "note": pl.Int64,
    }
    assert read.get_column("peptide_id").to_list() == ["001", "002", "003", "004"]


@pytest.mark.parametrize(
    ("group", "representative"),
    [
        (";P1", "P1"),
        ("P1;", "P1"),
        ("P1; Q22222", "Q22222"),
        (" P1 ;;Q2", "P1"),
        (" ; ", ""),
        (" P1 ", " P1 "),
    ],
    ids=[
        "leading-separator",
        "trailing-separator",
        "space-after-separator",
        "empty-member",
        "only-empty-members",
        "no-group",
    ],
)
def test_select_representative_protein_skips_empty_members(
    group: str, representative: str
) -> None:
    assert select_representative_protein(group) == representative


@pytest.mark.parametrize("lazy", [False, True], ids=["frame", "scan"])
def test_prepare_keeps_proteins_written_with_a_leading_separator_apart(
    minimal_config, lazy: bool
) -> None:
    from proteoforge import prepare

    # Taking the first member of ";P0" would give every protein the ID "".
    frame = pl.DataFrame(
        {
            "protein_id": [f";P{p}" for p in range(2) for _ in range(16)],
            "peptide_id": [
                f"P{p}_{k}" for p in range(2) for k in range(4) for _ in "1234"
            ],
            "sample_id": ["S1", "S2", "S3", "S4"] * 8,
            "intensity": [100.0 + 10 * k for k in range(32)],
        }
    )

    dataset = prepare(frame.lazy() if lazy else frame, minimal_config)

    assert dataset.peptides.get_column("protein_id").unique().sort().to_list() == [
        "P0",
        "P1",
    ]


@pytest.mark.parametrize("lazy", [False, True], ids=["frame", "scan"])
def test_prepare_rejects_a_protein_group_of_empty_members(
    minimal_peptides_frame, minimal_config, lazy: bool
) -> None:
    from proteoforge import prepare

    frame = minimal_peptides_frame.with_columns(
        protein_id=pl.when(pl.col("peptide_id") == "PEP1")
        .then(pl.lit(" ; "))
        .otherwise(pl.col("protein_id"))
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Column 'protein_id' has 8 row\(s\) without a value",
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


@pytest.mark.parametrize("field", ["intensity", "protein_id", "weight"])
def test_read_peptides_names_a_column_map_entry_the_file_lacks(
    minimal_peptides_frame, minimal_config, tmp_path, field: str
) -> None:
    # The file has a column under the ProteoForge name, which would be used
    # in place of the one column_map names.
    path = tmp_path / "peptides.parquet"
    minimal_peptides_frame.write_parquet(path)
    column_map = replace(minimal_config.column_map, **{field: "quantt"})
    config = minimal_config.replace(column_map=column_map)

    with pytest.raises(
        ProteoForgeValidationError,
        match=(
            rf"column_map maps 'quantt' to '{field}', but the file peptides.parquet "
            r"has no column 'quantt'\."
        ),
    ):
        read_peptides(path, config)


def test_prepare_from_parquet_names_a_column_map_entry_the_file_lacks(
    minimal_peptides_frame, minimal_config, tmp_path
) -> None:
    from proteoforge import prepare_from_parquet

    path = tmp_path / "peptides.csv"
    minimal_peptides_frame.write_csv(path)
    column_map = replace(minimal_config.column_map, sample_id="run")

    with pytest.raises(ProteoForgeValidationError, match="no column 'run'"):
        prepare_from_parquet(path, minimal_config.replace(column_map=column_map))


def test_prepare_accepts_a_table_read_with_the_same_column_map(
    minimal_peptides_frame, minimal_config, tmp_path
) -> None:
    from proteoforge import prepare

    # read_peptides gives the columns their ProteoForge names, so the table it
    # returns no longer holds the names that column_map lists.
    path = tmp_path / "peptides.parquet"
    minimal_peptides_frame.rename({"intensity": "quant"}).write_parquet(path)
    column_map = replace(minimal_config.column_map, intensity="quant")
    config = minimal_config.replace(column_map=column_map)

    dataset = prepare(read_peptides(path, config), config)

    assert dataset.peptides.height == minimal_peptides_frame.height


def test_read_peptides_names_txt_among_the_extensions(minimal_config, tmp_path) -> None:
    path = tmp_path / "peptides.xlsx"
    path.write_bytes(b"")

    with pytest.raises(
        ProteoForgeIOError, match=r"Use \.parquet, \.csv, or \.tsv \(\.txt is read"
    ):
        read_peptides(path, minimal_config)
