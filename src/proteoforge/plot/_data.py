"""The numbers behind the figures of one protein."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from proteoforge._exceptions import ProteoForgeValidationError
from proteoforge._results import SavedResults, peptide_profiles
from proteoforge.clustering._distance import condensed_to_square, euclidean_condensed
from proteoforge.schema import (
    CLUSTER_ID,
    CONDITION,
    DPF_ID,
    IS_DISCORDANT,
    MEDIAN_NORMALIZED,
    PEPTIDE_ID,
    PROTEIN_ID,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from proteoforge._discover import DiscoveryResult


@dataclass(frozen=True)
class ProteinFigureData:
    """
    What the figures show for one protein.

    Attributes
    ----------
    protein_id
        Protein identifier.
    peptide_ids
        The protein's tested peptides, sorted.
    condition_levels
        Conditions in the order of the run, the control first.
    profiles
        Median ``intensity_normalized`` of each peptide in each condition,
        shape ``(n_peptides, n_conditions)``: the profiles that were clustered.
    is_discordant
        Discordance call of each peptide.
    cluster_id
        Cluster of each peptide.
    dpf_id
        dPF of each peptide: 0 canonical, -1 a discordant peptide on its own,
        1 and up a dPF of several peptides.
    """

    protein_id: str
    peptide_ids: tuple[str, ...]
    condition_levels: tuple[str, ...]
    profiles: npt.NDArray[np.float64]
    is_discordant: npt.NDArray[np.bool_]
    cluster_id: npt.NDArray[np.int64]
    dpf_id: npt.NDArray[np.int64]


def protein_figure_data(
    result: DiscoveryResult | SavedResults, protein_id: str
) -> ProteinFigureData:
    """
    Collect one protein's profiles, calls, clusters, and dPFs.

    Parameters
    ----------
    result
        Results of one run, in memory or read back from its folder. Both give
        the same numbers.
    protein_id
        A protein of the run.

    Returns
    -------
    ProteinFigureData
        The protein's peptides in sorted order with their numbers.

    Raises
    ------
    ProteoForgeValidationError
        If the protein is not in the results.
    """
    of_protein = pl.col(PROTEIN_ID) == protein_id
    if isinstance(result, SavedResults):
        assigned = result.peptides.filter(of_protein).sort(PEPTIDE_ID)
        condition_levels = result.config.condition_levels
        medians = result.profiles.filter(of_protein)
    else:
        assigned = result.mapping.table.filter(of_protein).sort(PEPTIDE_ID)
        condition_levels = result.dataset.condition_levels
        # The numbers of the profile table that the results folder holds.
        medians = peptide_profiles(
            result.dataset.peptides.filter(of_protein),
            condition_levels=condition_levels,
            input_is_log2=result.dataset.config.input_is_log2,
        )
    if assigned.is_empty():
        raise ProteoForgeValidationError(_not_in_results(result, protein_id))

    peptide_ids = tuple(assigned.get_column(PEPTIDE_ID).to_list())
    profiles = _profile_matrix(
        medians.select(PEPTIDE_ID, CONDITION, MEDIAN_NORMALIZED),
        peptide_ids,
        condition_levels,
    )

    return ProteinFigureData(
        protein_id=protein_id,
        peptide_ids=peptide_ids,
        condition_levels=condition_levels,
        profiles=profiles,
        is_discordant=assigned.get_column(IS_DISCORDANT).to_numpy().astype(np.bool_),
        cluster_id=assigned.get_column(CLUSTER_ID).to_numpy().astype(np.int64),
        dpf_id=assigned.get_column(DPF_ID).to_numpy().astype(np.int64),
    )


def _profile_matrix(
    medians: pl.DataFrame,
    peptide_ids: tuple[str, ...],
    condition_levels: tuple[str, ...],
) -> npt.NDArray[np.float64]:
    """Place ``(peptide_id, condition, median)`` rows in a matrix."""
    row = {peptide: index for index, peptide in enumerate(peptide_ids)}
    column = {condition: index for index, condition in enumerate(condition_levels)}
    profiles = np.full((len(row), len(column)), np.nan, dtype=np.float64)
    for peptide, condition, value in medians.iter_rows():
        profiles[row[peptide], column[condition]] = value
    return profiles


def scaled_distances(profiles: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Euclidean distances between profiles, divided by the largest one.

    The distances are those the clustering starts from.

    Parameters
    ----------
    profiles
        Shape ``(n_peptides, n_conditions)``.

    Returns
    -------
    np.ndarray
        Symmetric matrix, shape ``(n_peptides, n_peptides)``, with values from
        0 to 1 and a zero diagonal. All zeros when every profile is the same.
    """
    distances = condensed_to_square(
        euclidean_condensed(profiles), n_samples=profiles.shape[0]
    )
    largest = float(distances.max())
    return distances / largest if largest > 0.0 else distances


def _not_in_results(result: DiscoveryResult | SavedResults, protein_id: str) -> str:
    if isinstance(result, SavedResults):
        config = result.config
        prepared = result.record.get("prepare", {})
        dropped = list(prepared.get("proteins_dropped", {}))
    else:
        config = result.dataset.config
        table = result.dataset.dropped_proteins
        dropped = [] if table is None else table.get_column(PROTEIN_ID).to_list()
    if protein_id in dropped:
        return (
            f"Protein '{protein_id}' was left out of the run: it has fewer than "
            f"{config.min_peptides} peptides (min_peptides)."
        )
    return f"Protein '{protein_id}' is not in the results."
