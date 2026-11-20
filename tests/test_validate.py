"""Tests for validation and prepare pipeline."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from proteoforge import (
    Config,
    ProteoForgeInputWarning,
    ProteoForgeScopeWarning,
    prepare,
)
from proteoforge._exceptions import ProteoForgeValidationError


def _without_peptide(frame: pl.DataFrame, protein: str, peptide: str) -> pl.DataFrame:
    return frame.filter(
        ~((pl.col("protein_id") == protein) & (pl.col("peptide_id") == peptide))
    )


def _with_extra_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Add one column per case: protein, peptide, sample, nested, part null."""
    return frame.with_columns(
        pl.concat_str([pl.lit("GENE_"), pl.col("protein_id")]).alias("gene"),
        pl.col("peptide_id").str.strip_prefix("PEP").cast(pl.Int64).alias("start"),
        (pl.col("intensity") / 10.0).alias("retention_time"),
        pl.concat_list("intensity").alias("trace"),
        pl.when(pl.col("sample_id") == "S1")
        .then(None)
        .otherwise(pl.col("peptide_id"))
        .alias("part_null"),
    )


def test_prepare_happy_path(minimal_peptides_frame, minimal_config) -> None:
    dataset = prepare(minimal_peptides_frame, minimal_config)
    assert dataset.n_peptides == 8
    assert dataset.n_samples == 4
    assert dataset.n_proteins == 2
    assert dataset.condition_levels[0] == "control"
    assert dataset.peptides.height == 32
    assert "intensity_normalized" in dataset.peptides.columns


def test_prepare_drops_protein_below_min_peptides(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = _without_peptide(minimal_peptides_frame, "P22222", "PEP4")

    with pytest.warns(
        ProteoForgeScopeWarning,
        match=r"Dropped 1 protein\(s\) with fewer than 4 peptides; 1 protein",
    ):
        dataset = prepare(frame, minimal_config)

    assert dataset.dropped_proteins.schema == {
        "protein_id": pl.String,
        "n_peptides": pl.Int64,
    }
    assert dataset.dropped_proteins.rows() == [("P22222", 3)]
    assert dataset.peptides.get_column("protein_id").unique().to_list() == ["P11111"]
    assert dataset.n_proteins == 1
    assert dataset.n_peptides == 4
    assert dataset.metadata["n_proteins_dropped"] == 1


@pytest.mark.parametrize(
    ("min_peptides", "dropped"),
    [(2, []), (3, []), (4, ["P22222"])],
    ids=["above-threshold", "at-threshold", "one-below-threshold"],
)
def test_prepare_min_peptides_boundary(
    minimal_peptides_frame,
    minimal_config,
    min_peptides: int,
    dropped: list[str],
) -> None:
    # P11111 has four peptides and P22222 three.
    frame = _without_peptide(minimal_peptides_frame, "P22222", "PEP4")
    config = minimal_config.replace(min_peptides=min_peptides)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if dropped:
            warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        dataset = prepare(frame, config)

    assert dataset.dropped_proteins.get_column("protein_id").to_list() == dropped
    assert dataset.n_proteins == 2 - len(dropped)


def test_prepare_rejects_table_where_no_protein_reaches_min_peptides(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    config = minimal_config.replace(min_peptides=5)
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"No protein has at least 5 peptides: all 2 protein",
    ):
        prepare(minimal_peptides_frame, config)


def test_prepare_reports_nothing_left_out_for_a_clean_table(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = prepare(minimal_peptides_frame, minimal_config)

    assert dataset.dropped_proteins.is_empty()
    assert dataset.dropped_proteins.columns == ["protein_id", "n_peptides"]
    assert dataset.carried_peptide_columns.columns == ["protein_id", "peptide_id"]
    assert dataset.carried_peptide_columns.height == 8
    assert dataset.carried_protein_columns.to_dict(as_series=False) == {
        "protein_id": ["P11111", "P22222"]
    }
    assert dataset.metadata["extra_columns_left_out"] == {}


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_rejects_missing_required_column(
    minimal_peptides_frame,
    minimal_config,
    lazy: bool,
) -> None:
    frame = minimal_peptides_frame.drop("intensity")
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"missing required columns after harmonization: \['intensity'\]",
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


def test_prepare_rejects_null_intensity(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    bad = minimal_peptides_frame.with_columns(
        pl.when(pl.col("sample_id") == "S1")
        .then(None)
        .otherwise(pl.col("intensity"))
        .alias("intensity")
    )
    with pytest.raises(
        ProteoForgeValidationError, match="contains 8 null or non-finite"
    ):
        prepare(bad, minimal_config)


def test_prepare_places_extra_columns_by_grain(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = _with_extra_columns(minimal_peptides_frame)

    with pytest.warns(
        ProteoForgeScopeWarning,
        match=r"3 input column\(s\) are not carried into the results",
    ):
        dataset = prepare(frame, minimal_config)

    assert dataset.carried_protein_columns.to_dict(as_series=False) == {
        "protein_id": ["P11111", "P22222"],
        "gene": ["GENE_P11111", "GENE_P22222"],
    }
    peptide_columns = dataset.carried_peptide_columns
    assert peptide_columns.columns == ["protein_id", "peptide_id", "start"]
    assert (
        peptide_columns.get_column("peptide_id").to_list()
        == [
            "PEP1",
            "PEP2",
            "PEP3",
            "PEP4",
        ]
        * 2
    )
    assert peptide_columns.get_column("start").to_list() == [1, 2, 3, 4] * 2
    assert dataset.metadata["extra_columns_left_out"] == {
        "retention_time": "more than one value within a peptide",
        "trace": "nested or binary type",
        "part_null": "more than one value within a peptide",
    }
    assert "gene" not in dataset.peptides.columns


@pytest.mark.parametrize(
    ("column", "reason"),
    [
        (pl.concat_list("intensity").alias("trace"), "nested or binary type"),
        (
            (pl.col("intensity") / 10.0).alias("retention_time"),
            "more than one value within a peptide",
        ),
    ],
    ids=["nested", "per-sample"],
)
def test_prepare_carries_nothing_when_every_extra_column_is_left_out(
    minimal_peptides_frame,
    minimal_config,
    column: pl.Expr,
    reason: str,
) -> None:
    frame = minimal_peptides_frame.with_columns(column)

    with pytest.warns(ProteoForgeScopeWarning, match=r"1 input column\(s\) are not"):
        dataset = prepare(frame, minimal_config)

    assert dataset.carried_peptide_columns.columns == ["protein_id", "peptide_id"]
    assert dataset.carried_protein_columns.columns == ["protein_id"]
    assert list(dataset.metadata["extra_columns_left_out"].values()) == [reason]


@pytest.mark.parametrize("suffix", [".csv", ".tsv"])
def test_prepare_reports_a_text_file_with_a_header_and_no_rows_as_empty(
    tmp_path, minimal_config, suffix: str
) -> None:
    from proteoforge import prepare_from_parquet

    # Without a row, a delimited file gives every column the text type.
    separator = "," if suffix == ".csv" else "\t"
    path = tmp_path / f"peptides{suffix}"
    header = ["protein_id", "peptide_id", "sample_id", "intensity"]
    path.write_text(separator.join(header) + "\n", encoding="utf-8")

    with pytest.raises(ProteoForgeValidationError, match="Peptide table is empty"):
        prepare_from_parquet(path, minimal_config)


def test_prepare_reports_an_empty_frame_of_text_columns_as_empty(
    minimal_config,
) -> None:
    frame = pl.DataFrame(
        schema={
            "protein_id": pl.String,
            "peptide_id": pl.String,
            "sample_id": pl.String,
            "intensity": pl.String,
        }
    )

    with pytest.raises(ProteoForgeValidationError, match="Peptide table is empty"):
        prepare(frame, minimal_config)


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_prepare_names_the_missing_samples_of_a_file_with_other_samples(
    tmp_path, minimal_peptides_frame, minimal_config, suffix: str
) -> None:
    from proteoforge import prepare_from_parquet

    # The file has rows, and none of them belongs to a configured sample.
    other_runs = "run_" + pl.col("sample_id")
    renamed = minimal_peptides_frame.with_columns(sample_id=other_runs)
    path = tmp_path / f"peptides{suffix}"
    if suffix == ".parquet":
        renamed.write_parquet(path)
    else:
        renamed.write_csv(path)

    with (
        pytest.warns(ProteoForgeScopeWarning, match=r"Dropping 4 sample\(s\)"),
        pytest.raises(
            ProteoForgeValidationError,
            match=r"Config lists 4 sample\(s\) missing from the peptide table: "
            r"\['S1', 'S2', 'S3', 'S4'\]",
        ),
    ):
        prepare_from_parquet(path, minimal_config)


@pytest.mark.parametrize(
    ("table", "got"),
    [("peptides.csv", "got str"), ({"protein_id": ["P1"]}, "got dict")],
    ids=["path", "mapping"],
)
def test_prepare_rejects_a_table_that_is_not_a_polars_frame(
    minimal_config, table: object, got: str
) -> None:
    message = f"peptide table must be a Polars DataFrame or LazyFrame, {got}"
    with pytest.raises(ProteoForgeValidationError, match=message):
        prepare(table, minimal_config)  # type: ignore[arg-type]


def test_prepare_rejects_a_provenance_that_is_not_a_polars_frame(
    minimal_peptides_frame, minimal_config
) -> None:
    message = "provenance table must be a Polars DataFrame, got str"
    with pytest.raises(ProteoForgeValidationError, match=message):
        prepare(
            minimal_peptides_frame,
            minimal_config,
            provenance="provenance.csv",  # type: ignore[arg-type]
        )


def _input_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(entry.message)
        for entry in caught
        if issubclass(entry.category, ProteoForgeInputWarning)
    ]


def test_prepare_warns_when_log2_values_are_read_as_raw(
    minimal_peptides_frame, minimal_config
) -> None:
    # Without input_is_log2 the values are log-transformed a second time.
    log2 = minimal_peptides_frame.with_columns(pl.col("intensity").log(base=2))

    with pytest.warns(
        ProteoForgeInputWarning,
        match=r"Every intensity lies between 9\.\d+ and 10\.\d+, the range of log2 "
        r"values, but input_is_log2 is false",
    ) as caught:
        dataset = prepare(log2, minimal_config)

    assert dataset.n_peptides == 8
    assert caught[0].filename == __file__


def test_prepare_warns_when_raw_values_are_read_as_log2(
    minimal_peptides_frame, minimal_config
) -> None:
    with pytest.warns(
        ProteoForgeInputWarning,
        match=r"The largest intensity is 1\d{3}(\.\d+)?, far above any log2 value, "
        "but input_is_log2 is true",
    ):
        prepare(minimal_peptides_frame, minimal_config.replace(input_is_log2=True))


@pytest.mark.parametrize("input_is_log2", [False, True])
def test_prepare_says_nothing_when_the_scale_matches_the_config(
    minimal_peptides_frame, minimal_config, input_is_log2: bool
) -> None:
    frame = minimal_peptides_frame
    if input_is_log2:
        frame = frame.with_columns(pl.col("intensity").log(base=2))
    config = minimal_config.replace(input_is_log2=input_is_log2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepare(frame, config)

    assert _input_warnings(caught) == []


def test_prepare_checks_the_scale_of_the_rows_it_uses_only(
    minimal_peptides_frame, minimal_config
) -> None:
    # Raw values in a protein below min_peptides and in a sample outside the
    # design are left out before the check, so the log2 table passes.
    log2 = minimal_peptides_frame.with_columns(pl.col("intensity").log(base=2))
    small = pl.DataFrame(
        {
            "protein_id": ["P99999"] * 4,
            "peptide_id": ["PEP1", "PEP1", "PEP1", "PEP1"],
            "sample_id": ["S1", "S2", "S3", "S4"],
            "intensity": [1.0e6] * 4,
        }
    )
    extra = log2.filter(pl.col("sample_id") == "S1").with_columns(
        sample_id=pl.lit("S9"), intensity=pl.lit(1.0e6)
    )
    frame = pl.concat([log2, small, extra])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepare(frame, minimal_config.replace(input_is_log2=True))

    assert _input_warnings(caught) == []


def test_prepare_rejects_empty_table(minimal_peptides_frame, minimal_config) -> None:
    with pytest.raises(ProteoForgeValidationError, match="Peptide table is empty"):
        prepare(minimal_peptides_frame.head(0), minimal_config)


def test_prepare_puts_a_table_wide_constant_in_the_protein_columns(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(pl.lit("human").alias("species"))

    dataset = prepare(frame, minimal_config)

    assert dataset.carried_protein_columns.get_column("species").to_list() == [
        "human",
        "human",
    ]
    assert dataset.carried_peptide_columns.columns == ["protein_id", "peptide_id"]


def test_prepare_reads_extra_columns_over_configured_samples_only(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(pl.lit("batch-1").alias("batch"))
    other_sample = frame.filter(pl.col("sample_id") == "S1").with_columns(
        pl.lit("S9").alias("sample_id"), pl.lit("batch-2").alias("batch")
    )

    with pytest.warns(ProteoForgeScopeWarning, match="Dropping 1 sample"):
        dataset = prepare(pl.concat([frame, other_sample]), minimal_config)

    assert dataset.carried_protein_columns.get_column("batch").to_list() == [
        "batch-1",
        "batch-1",
    ]
    assert dataset.metadata["extra_columns_left_out"] == {}


def test_prepare_carries_no_column_of_a_dropped_protein(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = _without_peptide(
        minimal_peptides_frame.with_columns(
            pl.concat_str([pl.lit("GENE_"), pl.col("protein_id")]).alias("gene")
        ),
        "P22222",
        "PEP4",
    )

    with pytest.warns(ProteoForgeScopeWarning, match="Dropped 1 protein"):
        dataset = prepare(frame, minimal_config)

    assert dataset.carried_protein_columns.to_dict(as_series=False) == {
        "protein_id": ["P11111"],
        "gene": ["GENE_P11111"],
    }
    assert dataset.carried_peptide_columns.height == 4


def test_prepare_rejects_extra_column_named_like_a_result_column(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(pl.lit(1).alias("dpf_id"))
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"\['dpf_id'\] have the name of a result column",
    ):
        prepare(frame, minimal_config)


def test_prepare_carries_extra_columns_from_lazy_frame_and_file(
    minimal_peptides_frame,
    minimal_config,
    tmp_path,
) -> None:
    from proteoforge import prepare_from_parquet

    frame = _with_extra_columns(minimal_peptides_frame)
    path = tmp_path / "peptides.parquet"
    frame.write_parquet(path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        eager = prepare(frame, minimal_config)
        lazy = prepare(frame.lazy(), minimal_config)
        from_file = prepare_from_parquet(path, minimal_config)

    for other in (lazy, from_file):
        assert other.peptides.equals(eager.peptides)
        assert other.carried_peptide_columns.equals(eager.carried_peptide_columns)
        assert other.carried_protein_columns.equals(eager.carried_protein_columns)
    assert lazy.metadata == eager.metadata
    source = {
        "input_file": "peptides.parquet",
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert from_file.metadata == {**eager.metadata, **source}


def test_prepare_keeps_source_names_of_extra_columns(minimal_config) -> None:
    frame = pl.DataFrame(
        {
            "prot": ["P1"] * 16,
            "pep": [name for name in "ABCD" for _ in range(4)],
            "run": ["S1", "S2", "S3", "S4"] * 4,
            "quant": [float(value) for value in range(10, 26)],
            "Peptide Sequence": [name * 7 for name in "ABCD" for _ in range(4)],
        }
    )
    column_map = replace(
        minimal_config.column_map,
        protein_id="prot",
        peptide_id="pep",
        sample_id="run",
        intensity="quant",
    )

    config = minimal_config.replace(column_map=column_map, input_is_log2=True)
    dataset = prepare(frame, config)

    assert dataset.carried_peptide_columns.to_dict(as_series=False) == {
        "protein_id": ["P1"] * 4,
        "peptide_id": ["A", "B", "C", "D"],
        "Peptide Sequence": ["AAAAAAA", "BBBBBBB", "CCCCCCC", "DDDDDDD"],
    }


def test_prepare_rejects_duplicate_keys() -> None:
    config = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
    )
    frame = pl.DataFrame(
        {
            "protein_id": ["P1", "P1", "P1", "P1", "P1", "P1"],
            "peptide_id": ["A", "A", "B", "B", "B", "B"],
            "sample_id": ["S1", "S1", "S1", "S2", "S3", "S4"],
            "intensity": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    with pytest.raises(ProteoForgeValidationError, match="Duplicate peptide keys"):
        prepare(frame, config)


def test_prepare_filters_extra_samples(minimal_peptides_frame) -> None:
    extra = minimal_peptides_frame.filter(pl.col("sample_id") == "S1").with_columns(
        pl.lit("S9").alias("sample_id")
    )
    frame = pl.concat([minimal_peptides_frame, extra])
    config = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4")},
    )
    with pytest.warns(UserWarning, match="Dropping 1 sample"):
        dataset = prepare(frame, config)
    assert dataset.n_samples == 4
    assert dataset.metadata["samples_dropped"] == ("S9",)


def test_prepare_from_files(fixtures_dir) -> None:
    from proteoforge import Config, prepare_from_parquet
    from proteoforge.schema import NORMALIZED_INTENSITY

    config = Config.from_yaml_path(fixtures_dir / "minimal_config.yaml")
    dataset = prepare_from_parquet(fixtures_dir / "minimal_long.parquet", config)
    assert dataset.peptides.height == 32
    assert dataset.intensity_normalized.shape == (32,)
    control = dataset.peptides.filter(pl.col("sample_id").is_in(["S1", "S2"]))
    control_means = (
        control.group_by(["protein_id", "peptide_id"])
        .agg(pl.col(NORMALIZED_INTENSITY).mean())
        .get_column(NORMALIZED_INTENSITY)
        .to_numpy()
    )
    np.testing.assert_allclose(control_means, 0.0, atol=1e-10)


def test_prepare_read_peptides_then_prepare(fixtures_dir) -> None:
    from proteoforge import Config
    from proteoforge.io import read_peptides

    config = Config.from_yaml_path(fixtures_dir / "minimal_config.yaml")
    peptides = read_peptides(fixtures_dir / "minimal_long.parquet", config)
    dataset = prepare(peptides, config)
    assert dataset.peptides.height == 32
    assert dataset.intensity_normalized.shape == (32,)


def test_prepare_wls_requires_provenance(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    config = minimal_config.replace(model="wls")
    with pytest.raises(
        ProteoForgeValidationError,
        match="model='wls' requires",
    ):
        prepare(minimal_peptides_frame, config)


def test_prepare_wls_rejects_single_mask_column(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(pl.lit(True).alias("is_real"))
    config = minimal_config.replace(model="wls")
    with pytest.raises(ProteoForgeValidationError, match="both is_real"):
        prepare(frame, config)


def test_prepare_with_provenance_columns(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(
        pl.lit(True).alias("is_real"),
        pl.lit(False).alias("is_complete_missing"),
        pl.lit(1.0).alias("weight"),
    )
    config = minimal_config.replace(model="wls")
    dataset = prepare(frame, config)
    assert dataset.is_real is not None
    assert dataset.is_complete_missing is not None
    assert dataset.weight is not None
    assert dataset.is_real.shape == (dataset.peptides.height,)


@pytest.mark.parametrize(
    "bad",
    [None, float("nan"), float("inf"), -1.0],
    ids=["null", "nan", "infinite", "negative"],
)
def test_prepare_wls_rejects_a_weight_it_cannot_use(
    minimal_peptides_frame, minimal_config, bad: float | None
) -> None:
    # One such weight left every peptide of its protein without a p-value.
    first = pl.int_range(pl.len()) == 0
    frame = minimal_peptides_frame.with_columns(
        weight=pl.when(first).then(pl.lit(bad, dtype=pl.Float64)).otherwise(1.0)
    )

    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Column 'weight' has 1 value\(s\) that are missing, not finite, "
        "or negative",
    ):
        prepare(frame, minimal_config.replace(model="wls"))


def test_prepare_wls_accepts_a_weight_of_zero(
    minimal_peptides_frame, minimal_config
) -> None:
    first = pl.int_range(pl.len()) == 0
    frame = minimal_peptides_frame.with_columns(
        weight=pl.when(first).then(0.0).otherwise(1.0)
    )

    dataset = prepare(frame, minimal_config.replace(model="wls"))

    assert dataset.weight is not None
    assert (dataset.weight == 0.0).sum() == 1


@pytest.mark.parametrize("mask", ["is_real", "is_complete_missing"])
def test_prepare_wls_rejects_a_mask_without_a_value(
    minimal_peptides_frame, minimal_config, mask: str
) -> None:
    first = pl.int_range(pl.len()) == 0
    masks = {"is_real": pl.lit(True), "is_complete_missing": pl.lit(False)}
    masks[mask] = pl.when(first).then(None).otherwise(masks[mask])
    frame = minimal_peptides_frame.with_columns(**masks)

    with pytest.raises(
        ProteoForgeValidationError,
        match=rf"Column '{mask}' has 1 row\(s\) without a value",
    ):
        prepare(frame, minimal_config.replace(model="wls"))


def test_prepare_wls_does_not_read_the_masks_beside_a_weight(
    minimal_peptides_frame, minimal_config
) -> None:
    frame = minimal_peptides_frame.with_columns(
        is_real=pl.lit(None, dtype=pl.Boolean),
        is_complete_missing=pl.lit(None, dtype=pl.Boolean),
        weight=pl.lit(1.0),
    )

    dataset = prepare(frame, minimal_config.replace(model="wls"))

    assert dataset.weight is not None


def test_prepare_rlm_does_not_check_provenance_values(
    minimal_peptides_frame, minimal_config
) -> None:
    # The robust model reads none of them.
    frame = minimal_peptides_frame.with_columns(
        is_real=pl.lit(None, dtype=pl.Boolean),
        is_complete_missing=pl.lit(None, dtype=pl.Boolean),
        weight=pl.lit(-1.0),
    )

    dataset = prepare(frame, minimal_config)

    assert dataset.weight is None


def test_prepare_names_a_mask_that_is_not_true_or_false(
    minimal_peptides_frame, minimal_config
) -> None:
    frame = minimal_peptides_frame.with_columns(
        is_real=pl.lit("yes"), is_complete_missing=pl.lit("no")
    )

    with pytest.raises(
        ProteoForgeValidationError, match="Column 'is_real' must hold true or false"
    ):
        prepare(frame, minimal_config.replace(model="wls"))


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_prepare_reads_masks_written_as_numbers_or_text_from_a_file(
    tmp_path, minimal_peptides_frame, minimal_config, suffix: str
) -> None:
    from proteoforge import prepare_from_parquet

    imputed = pl.col("peptide_id") == "PEP1"
    frame = minimal_peptides_frame.with_columns(
        is_real=pl.when(imputed).then(0).otherwise(1),
        is_complete_missing=pl.when(imputed)
        .then(pl.lit("TRUE"))
        .otherwise(pl.lit("false")),
    )
    path = tmp_path / f"peptides{suffix}"
    if suffix == ".csv":
        frame.write_csv(path)
    else:
        frame.write_parquet(path)

    dataset = prepare_from_parquet(path, minimal_config.replace(model="wls"))

    assert dataset.is_real is not None
    assert dataset.is_complete_missing is not None
    is_imputed = (dataset.peptides.get_column("peptide_id") == "PEP1").to_numpy()
    assert (dataset.is_real == ~is_imputed).all()
    assert (dataset.is_complete_missing == is_imputed).all()


def test_prepare_rejects_a_provenance_that_is_lazy(
    minimal_peptides_frame, minimal_config
) -> None:
    provenance = minimal_peptides_frame.select(
        "protein_id", "peptide_id", "sample_id", weight=pl.lit(1.0)
    ).lazy()

    with pytest.raises(
        ProteoForgeValidationError,
        match=(
            r"provenance table must be a Polars DataFrame, got .*LazyFrame\. "
            r"Call \.collect\(\) on it first\.$"
        ),
    ):
        prepare(
            minimal_peptides_frame,
            minimal_config.replace(model="wls"),
            provenance=provenance,  # type: ignore[arg-type]
        )


def test_prepare_skips_provenance_for_rlm(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.with_columns(
        pl.lit(True).alias("is_real"),
        pl.lit(False).alias("is_complete_missing"),
    )
    dataset = prepare(frame, minimal_config)
    assert dataset.is_real is None
    assert dataset.is_complete_missing is None


def test_prepare_rejects_missing_config_sample(minimal_peptides_frame) -> None:
    config = Config(
        control_condition="control",
        conditions={"control": ("S1", "S2"), "treated": ("S3", "S4", "S5")},
    )
    with pytest.raises(ProteoForgeValidationError, match="missing from the peptide"):
        prepare(minimal_peptides_frame, config)


def test_prepare_rejects_non_finite_intensity(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    bad = minimal_peptides_frame.with_columns(
        pl.when(pl.col("sample_id") == "S1")
        .then(float("inf"))
        .otherwise(pl.col("intensity"))
        .alias("intensity")
    )
    with pytest.raises(ProteoForgeValidationError, match="non-finite"):
        prepare(bad, minimal_config)


def test_prepare_rejects_nan_intensity(minimal_config) -> None:
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"] * 4 + ["P2"] * 4,
            "peptide_id": ["A"] * 4 + ["B"] * 4,
            "sample_id": ["S1", "S2", "S3", "S4"] * 2,
            "intensity": [float("nan")] * 4 + [1.0, 2.0, 3.0, 4.0],
        }
    )
    with pytest.raises(ProteoForgeValidationError, match="non-finite"):
        prepare(frame, minimal_config)


def test_prepare_with_separate_provenance_frame(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    provenance = minimal_peptides_frame.select(
        "protein_id",
        "peptide_id",
        "sample_id",
    ).with_columns(
        pl.lit(True).alias("is_real"),
        pl.lit(False).alias("is_complete_missing"),
        pl.lit(1.0).alias("weight"),
    )
    config = minimal_config.replace(model="wls")
    dataset = prepare(minimal_peptides_frame, config, provenance=provenance)
    assert dataset.weight is not None
    assert dataset.is_real is not None


def test_prepare_lazy_frame_matches_eager(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    eager = prepare(minimal_peptides_frame, minimal_config)
    lazy = prepare(minimal_peptides_frame.lazy(), minimal_config)
    assert eager.peptides.equals(lazy.peptides)


def _pipeline_tables(dataset) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    from proteoforge import assign_proteoforms, run_cluster, run_discordance

    discordance = run_discordance(dataset, n_jobs=1)
    clusters = run_cluster(dataset, discordance)
    mapping = assign_proteoforms(dataset, discordance, clusters)
    return discordance.table, clusters.table, mapping.table


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_casts_ids_of_other_types_to_strings(
    minimal_peptides_frame,
    minimal_config,
    lazy: bool,
) -> None:
    as_text = minimal_peptides_frame.with_columns(
        pl.col("peptide_id").str.strip_prefix("PEP")
    )
    typed = as_text.with_columns(
        pl.col("protein_id").cast(pl.Categorical),
        pl.col("peptide_id").cast(pl.Int64),
        pl.col("sample_id").cast(pl.Enum(["S1", "S2", "S3", "S4"])),
        pl.col("intensity").cast(pl.Float32).cast(pl.Float64),
    )
    as_text = as_text.with_columns(
        pl.col("intensity").cast(pl.Float32).cast(pl.Float64)
    )
    expected = prepare(as_text, minimal_config)

    dataset = prepare(typed.lazy() if lazy else typed, minimal_config)

    assert dataset.peptides.equals(expected.peptides)
    assert dataset.carried_peptide_columns.schema == {
        "protein_id": pl.String,
        "peptide_id": pl.String,
    }
    for got, reference in zip(
        _pipeline_tables(dataset), _pipeline_tables(expected), strict=True
    ):
        assert got.equals(reference)


def test_prepare_from_delimited_file_keeps_ids_as_text(
    minimal_config, tmp_path
) -> None:
    from proteoforge import prepare_from_parquet

    rows = [
        {
            "protein_id": protein,
            "peptide_id": f"00{peptide}",
            "sample_id": f"0{sample}",
            "intensity": 1000.0 + 10 * peptide + sample + 100 * (protein == "P2"),
        }
        for protein in ("P1", "P2")
        for peptide in range(1, 5)
        for sample in range(1, 5)
    ]
    path = tmp_path / "peptides.tsv"
    pl.DataFrame(rows).write_csv(path, separator="\t")
    config = minimal_config.replace(
        conditions={"control": ("01", "02"), "treated": ("03", "04")}
    )

    dataset = prepare_from_parquet(path, config)

    assert dataset.sample_ids == ("01", "02", "03", "04")
    assert (
        dataset.carried_peptide_columns.get_column("peptide_id").to_list()
        == [
            "001",
            "002",
            "003",
            "004",
        ]
        * 2
    )


def test_prepare_from_delimited_file_reads_a_column_of_mixed_values(
    minimal_config, tmp_path
) -> None:
    from proteoforge import prepare_from_parquet

    # 128 rows: the last 18 values of "score" are text, beyond the 100 rows a
    # reader would use to guess the column type.
    rows = [
        {
            "protein_id": f"P{protein}",
            "peptide_id": f"PEP{peptide}",
            "sample_id": f"S{sample}",
            "intensity": 1000.0 + 37 * protein + 10 * peptide + sample,
        }
        for protein in range(8)
        for peptide in range(1, 5)
        for sample in range(1, 5)
    ]
    table = pl.DataFrame(rows).with_row_index("row")
    table = table.with_columns(
        pl.when(pl.col("row") < 110)
        .then(pl.col("row").cast(pl.String))
        .otherwise(pl.lit("NA"))
        .alias("score")
    ).drop("row")
    path = tmp_path / "peptides.csv"
    table.write_csv(path)

    with pytest.warns(ProteoForgeScopeWarning, match=r"\['score'\]"):
        dataset = prepare_from_parquet(path, minimal_config)

    assert dataset.n_peptides == 32
    assert dataset.metadata["extra_columns_left_out"] == {
        "score": "more than one value within a peptide"
    }


@pytest.mark.parametrize("column", ["protein_id", "peptide_id", "sample_id"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_rejects_null_ids(
    minimal_peptides_frame,
    minimal_config,
    column: str,
    lazy: bool,
) -> None:
    frame = minimal_peptides_frame.with_columns(
        pl.when(pl.int_range(pl.len()) < 2)
        .then(None)
        .otherwise(pl.col(column))
        .alias(column)
    )
    with pytest.raises(
        ProteoForgeValidationError,
        match=rf"Column '{column}' has 2 row\(s\) without a value",
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


@pytest.mark.parametrize("blank", ["", "  "], ids=["empty", "spaces"])
@pytest.mark.parametrize("column", ["protein_id", "peptide_id", "sample_id"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_rejects_blank_ids(
    minimal_peptides_frame,
    minimal_config,
    column: str,
    lazy: bool,
    blank: str,
) -> None:
    # An empty protein ID would be one protein holding the peptides of many.
    frame = minimal_peptides_frame.with_columns(
        pl.when(pl.int_range(pl.len()) < 2)
        .then(pl.lit(blank))
        .otherwise(pl.col(column))
        .alias(column)
    )
    with pytest.raises(
        ProteoForgeValidationError,
        match=rf"Column '{column}' has 2 row\(s\) without a value \(null, empty",
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_rejects_non_numeric_intensity(
    minimal_peptides_frame,
    minimal_config,
    lazy: bool,
) -> None:
    frame = minimal_peptides_frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit("NA"))
        .otherwise(pl.col("intensity").cast(pl.String))
        .alias("intensity")
    )
    with pytest.raises(
        ProteoForgeValidationError,
        match=r"Column 'intensity' must be numeric, but it holds String values",
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


def test_prepare_reports_a_table_that_cannot_be_read(minimal_config, tmp_path) -> None:
    from proteoforge import ProteoForgeIOError

    # A scan that guesses types from the first rows fails on the last line.
    lines = ["protein_id,peptide_id,sample_id,intensity"]
    lines += [
        f"P{protein},PEP{peptide},S{sample},{1000 + 10 * peptide + sample}"
        for protein in range(8)
        for peptide in range(1, 5)
        for sample in range(1, 5)
    ]
    lines[-1] = "P7,PEP4,S4,not-a-number"
    path = tmp_path / "peptides.csv"
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(ProteoForgeIOError, match="Cannot read the peptide table"):
        prepare(pl.scan_csv(path), minimal_config)


def test_prepare_rejects_column_map_target_that_already_exists(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    frame = minimal_peptides_frame.rename({"protein_id": "Protein"}).with_columns(
        pl.lit("other").alias("protein_id")
    )
    column_map = replace(minimal_config.column_map, protein_id="Protein")
    with pytest.raises(
        ProteoForgeValidationError,
        match="maps 'Protein' to 'protein_id', but the table already has",
    ):
        prepare(frame, minimal_config.replace(column_map=column_map))


@pytest.mark.parametrize(
    "broken",
    [
        lambda folder: pl.scan_parquet(folder / "missing.parquet"),
        lambda folder: pl.LazyFrame({"protein_id": ["P1"]}).select("no_such_column"),
    ],
    ids=["missing-file", "broken-query"],
)
def test_prepare_reports_a_lazy_table_without_a_readable_schema(
    minimal_config, tmp_path, broken
) -> None:
    from proteoforge import ProteoForgeIOError

    with pytest.raises(ProteoForgeIOError, match="Cannot read the peptide table"):
        prepare(broken(tmp_path), minimal_config)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_rejects_peptide_without_a_row_for_every_sample(
    minimal_peptides_frame,
    minimal_config,
    lazy: bool,
) -> None:
    frame = minimal_peptides_frame.filter(
        ~(
            (pl.col("protein_id") == "P22222")
            & (pl.col("peptide_id") == "PEP2")
            & pl.col("sample_id").is_in(["S3", "S4"])
        )
    )
    with pytest.raises(
        ProteoForgeValidationError,
        match=(
            r"1 peptide\(s\) have no row for at least one of the 4 configured "
            r"samples\. Examples: \['P22222/PEP2 \(2 of 4\)'\]"
        ),
    ):
        prepare(frame.lazy() if lazy else frame, minimal_config)


def test_prepare_accepts_peptide_missing_from_an_unconfigured_sample(
    minimal_peptides_frame,
    minimal_config,
) -> None:
    other_sample = minimal_peptides_frame.filter(
        (pl.col("sample_id") == "S1") & (pl.col("peptide_id") != "PEP2")
    ).with_columns(pl.lit("S9").alias("sample_id"))

    with pytest.warns(ProteoForgeScopeWarning, match="Dropping 1 sample"):
        dataset = prepare(
            pl.concat([minimal_peptides_frame, other_sample]), minimal_config
        )

    assert dataset.n_peptides == 8


def test_prepare_centers_each_peptide_as_config_centering_says() -> None:
    # Three conditions of unequal size, values already in log2.
    conditions = {"a": ("S1", "S2"), "b": ("S3", "S4", "S5"), "c": ("S6", "S7")}
    samples = [sample for group in conditions.values() for sample in group]
    rng = np.random.default_rng(5)
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"] * (4 * len(samples)),
            "peptide_id": np.repeat([f"PEP{i}" for i in range(4)], len(samples)),
            "sample_id": samples * 4,
            "intensity": rng.normal(20.0, 2.0, size=4 * len(samples)),
        }
    )
    config = Config(control_condition="a", conditions=conditions, input_is_log2=True)

    def condition_means(centering: str) -> pl.DataFrame:
        dataset = prepare(frame, replace(config, centering=centering))
        return (
            dataset.peptides.group_by(["peptide_id", "condition"])
            .agg(pl.col("intensity_normalized").mean().alias("mean"))
            .sort(["peptide_id", "condition"])
        )

    control = condition_means("control")
    grand = condition_means("grand_mean")

    of_control = control.filter(pl.col("condition") == "a").get_column("mean")
    np.testing.assert_allclose(of_control.to_numpy(), 0.0, atol=1e-12)
    of_all = grand.group_by("peptide_id").agg(pl.col("mean").mean()).get_column("mean")
    np.testing.assert_allclose(of_all.to_numpy(), 0.0, atol=1e-12)
    assert (
        np.abs(grand.filter(pl.col("condition") == "a")["mean"].to_numpy()).max() > 1e-3
    )
