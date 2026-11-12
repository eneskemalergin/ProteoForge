"""Tests for normalization."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from proteoforge._exceptions import ProteoForgeValidationError
from proteoforge._normalize import (
    normalize_control_relative,
    normalize_control_relative_long,
    normalize_grand_mean_long,
)
from proteoforge.schema import NORMALIZED_INTENSITY

SIX_SAMPLES = ["S1", "S2", "S3", "S4", "S5", "S6"]


def _one_protein(n_peptides: int = 6) -> tuple[pl.DataFrame, np.ndarray]:
    """One protein in long format, and its values as a peptide by sample matrix."""
    # Random log2 values: no sample column is constant.
    rng = np.random.default_rng(3)
    matrix = rng.normal(20.0, 2.0, size=(n_peptides, len(SIX_SAMPLES)))
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"] * matrix.size,
            "peptide_id": np.repeat(
                [f"PEP{i}" for i in range(n_peptides)], len(SIX_SAMPLES)
            ),
            "sample_id": SIX_SAMPLES * n_peptides,
            "intensity": matrix.ravel(),
        }
    )
    return frame, matrix


def _zscore_per_sample(matrix: np.ndarray) -> np.ndarray:
    return (matrix - matrix.mean(axis=0)) / matrix.std(axis=0, ddof=1)


def test_normalize_rejects_non_positive_when_log_required() -> None:
    intensity = np.array([[0.0, 1.0]], dtype=np.float64)
    control_idx = np.array([0], dtype=np.intp)
    with pytest.raises(ProteoForgeValidationError, match="Non-positive"):
        normalize_control_relative(
            intensity,
            control_column_indices=control_idx,
            input_is_log2=False,
        )


def test_normalize_rejects_zero_std_column() -> None:
    intensity = np.array([[10.0, 10.0], [10.0, 10.0]], dtype=np.float64)
    control_idx = np.array([0], dtype=np.intp)
    with pytest.raises(ProteoForgeValidationError, match="zero standard deviation"):
        normalize_control_relative(
            intensity,
            control_column_indices=control_idx,
            input_is_log2=True,
        )


def test_normalize_control_subtraction() -> None:
    rng = np.random.default_rng(0)
    intensity = rng.uniform(100, 200, size=(6, 4))
    control_idx = np.array([0, 1], dtype=np.intp)
    normalized = normalize_control_relative(
        intensity,
        control_column_indices=control_idx,
        input_is_log2=False,
    )
    control_mean = normalized[:, control_idx].mean(axis=1)
    np.testing.assert_allclose(control_mean, 0.0, atol=1e-12)


def test_long_normalize_matches_wide(minimal_peptides_frame, minimal_config) -> None:
    from proteoforge.io._design import attach_conditions

    frame = attach_conditions(minimal_peptides_frame, minimal_config.to_design_table())
    control_samples = minimal_config.to_design_table().condition_to_samples["control"]

    long_norm = normalize_control_relative_long(
        frame,
        control_sample_ids=control_samples,
        input_is_log2=False,
    )

    wide = frame.pivot(
        on="sample_id", index=["protein_id", "peptide_id"], values="intensity"
    ).sort(["protein_id", "peptide_id"])
    sample_cols = ["S1", "S2", "S3", "S4"]
    intensity = wide.select(sample_cols).to_numpy()
    wide_norm = normalize_control_relative(
        intensity,
        control_column_indices=np.array([0, 1], dtype=np.intp),
        input_is_log2=False,
    )

    long_as_wide = (
        long_norm.select(
            ["protein_id", "peptide_id", "sample_id", NORMALIZED_INTENSITY]
        )
        .pivot(
            on="sample_id",
            index=["protein_id", "peptide_id"],
            values=NORMALIZED_INTENSITY,
        )
        .sort(["protein_id", "peptide_id"])
        .select(sample_cols)
        .to_numpy()
    )
    np.testing.assert_allclose(long_as_wide, wide_norm, rtol=1e-10, atol=1e-11)


def test_long_normalize_preserves_row_order(
    minimal_peptides_frame, minimal_config
) -> None:
    from proteoforge.io._design import attach_conditions

    frame = attach_conditions(minimal_peptides_frame, minimal_config.to_design_table())
    control_samples = minimal_config.to_design_table().condition_to_samples["control"]
    keys = frame.select(["protein_id", "peptide_id", "sample_id"])

    long_norm = normalize_control_relative_long(
        frame,
        control_sample_ids=control_samples,
        input_is_log2=False,
    )

    assert keys.equals(long_norm.select(["protein_id", "peptide_id", "sample_id"]))


def test_long_normalize_is_bit_identical_across_runs() -> None:
    """Many peptide groups: the control mean must not depend on thread scheduling."""
    import polars as pl

    from proteoforge._normalize import normalize_control_relative_long

    rng = np.random.default_rng(7)
    samples = [f"S{i}" for i in range(10)]
    n_peptides = 30_000
    frame = pl.DataFrame(
        {
            "protein_id": np.repeat(
                [f"P{i // 6}" for i in range(n_peptides)], len(samples)
            ),
            "peptide_id": np.repeat([f"p{i}" for i in range(n_peptides)], len(samples)),
            "sample_id": np.tile(samples, n_peptides),
            "intensity": rng.lognormal(20.0, 1.5, size=n_peptides * len(samples)),
        }
    )
    runs = [
        normalize_control_relative_long(
            frame, control_sample_ids=tuple(samples[:5]), input_is_log2=False
        )[NORMALIZED_INTENSITY].to_numpy()
        for _ in range(4)
    ]
    for other in runs[1:]:
        np.testing.assert_array_equal(other, runs[0])


def test_grand_mean_centers_on_the_mean_of_condition_means() -> None:
    # Unbalanced on purpose: two control samples and four treated ones.
    conditions = {"control": ("S1", "S2"), "treated": ("S3", "S4", "S5", "S6")}
    frame, matrix = _one_protein()
    z = _zscore_per_sample(matrix)
    center = (z[:, :2].mean(axis=1) + z[:, 2:].mean(axis=1)) / 2.0

    normalized = normalize_grand_mean_long(
        frame, condition_sample_ids=conditions, input_is_log2=True
    )

    got = normalized[NORMALIZED_INTENSITY].to_numpy().reshape(matrix.shape)
    np.testing.assert_allclose(got, z - center[:, None], rtol=1e-12, atol=1e-12)
    condition_means = (got[:, :2].mean(axis=1) + got[:, 2:].mean(axis=1)) / 2.0
    np.testing.assert_allclose(condition_means, 0.0, atol=1e-12)
    # The larger condition does not pull the center: the mean over all six
    # samples, where it has twice the weight, is not zero.
    assert np.abs(got.mean(axis=1)).max() > 1e-3


def test_grand_mean_is_the_mean_over_samples_in_a_balanced_design() -> None:
    conditions = {"a": ("S1", "S2"), "b": ("S3", "S4"), "c": ("S5", "S6")}
    frame, matrix = _one_protein()
    z = _zscore_per_sample(matrix)

    normalized = normalize_grand_mean_long(
        frame, condition_sample_ids=conditions, input_is_log2=True
    )

    got = normalized[NORMALIZED_INTENSITY].to_numpy().reshape(matrix.shape)
    expected = z - z.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    assert normalized.columns == [*frame.columns, NORMALIZED_INTENSITY]


def test_grand_mean_rejects_non_positive_when_log_required() -> None:
    conditions = {"control": ("S1", "S2", "S3"), "treated": ("S4", "S5", "S6")}
    frame, _ = _one_protein()
    frame = frame.with_columns(pl.col("intensity") - 100.0)

    with pytest.raises(ProteoForgeValidationError, match="Non-positive"):
        normalize_grand_mean_long(
            frame, condition_sample_ids=conditions, input_is_log2=False
        )


def test_grand_mean_requires_a_condition_and_passes_an_empty_table_through() -> None:
    frame, _ = _one_protein()

    with pytest.raises(ProteoForgeValidationError, match="At least one condition"):
        normalize_grand_mean_long(frame, condition_sample_ids={}, input_is_log2=True)

    empty = normalize_grand_mean_long(
        frame.clear(), condition_sample_ids={"a": ("S1",)}, input_is_log2=True
    )
    assert empty.height == 0
    assert empty.columns == [*frame.columns, NORMALIZED_INTENSITY]


def test_grand_mean_normalize_is_bit_identical_across_runs() -> None:
    """Many peptide groups: the center must not depend on thread scheduling."""
    rng = np.random.default_rng(7)
    samples = [f"S{i}" for i in range(10)]
    conditions = {"a": tuple(samples[:3]), "b": tuple(samples[3:])}
    n_peptides = 30_000
    frame = pl.DataFrame(
        {
            "protein_id": np.repeat(
                [f"P{i // 6}" for i in range(n_peptides)], len(samples)
            ),
            "peptide_id": np.repeat([f"p{i}" for i in range(n_peptides)], len(samples)),
            "sample_id": np.tile(samples, n_peptides),
            "intensity": rng.lognormal(20.0, 1.5, size=n_peptides * len(samples)),
        }
    )

    runs = [
        normalize_grand_mean_long(
            frame, condition_sample_ids=conditions, input_is_log2=False
        )[NORMALIZED_INTENSITY].to_numpy()
        for _ in range(4)
    ]

    for other in runs[1:]:
        np.testing.assert_array_equal(other, runs[0])
