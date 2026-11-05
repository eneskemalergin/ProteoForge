"""Tests for validation and prepare pipeline."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from proteoforge import Config, ProteoForgeScopeWarning, prepare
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

    dataset = prepare(frame, minimal_config.replace(column_map=column_map))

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
