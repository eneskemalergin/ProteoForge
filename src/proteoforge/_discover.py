"""One call for the four stages, and the object that holds their results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from proteoforge._results import (
    peptide_result_table,
    profile_table,
    protein_result_table,
    save_results,
    shared_config,
)
from proteoforge.cluster import assign_proteoforms, run_cluster
from proteoforge.discordance import run_discordance
from proteoforge.prepare import prepare, prepare_from_parquet

if TYPE_CHECKING:
    import polars as pl

    from proteoforge._config import Config
    from proteoforge.types import (
        ClusterResult,
        DiscordanceResult,
        PreparedDataset,
        ProteoformMappingResult,
    )


@dataclass(frozen=True)
class DiscoveryResult:
    """
    The results of one run: the four stage results and the two result tables.

    Attributes
    ----------
    dataset
        Prepared dataset, from :func:`~proteoforge.prepare.prepare`.
    discordance
        Per-peptide p-values and calls, from
        :func:`~proteoforge.discordance.run_discordance`.
    clusters
        Peptide clusters per protein, from
        :func:`~proteoforge.cluster.run_cluster`.
    mapping
        dPF assignment of every peptide, from
        :func:`~proteoforge.cluster.assign_proteoforms`.

    Raises
    ------
    ProteoForgeValidationError
        If the four results have different configurations, so that they do
        not come from one run.
    """

    dataset: PreparedDataset
    discordance: DiscordanceResult
    clusters: ClusterResult
    mapping: ProteoformMappingResult

    def __post_init__(self) -> None:
        shared_config(self.dataset, self.discordance, self.clusters, self.mapping)

    @property
    def peptides(self) -> pl.DataFrame:
        """
        One row per tested peptide, sorted by ``(protein_id, peptide_id)``.

        The table that :meth:`save` writes as ``peptides.parquet``:
        ``protein_id``, ``peptide_id``, ``raw_p_value``, ``within_p_value``,
        ``adjusted_p_value``, ``is_discordant``, ``fit_status``,
        ``cluster_id``, and ``dpf_id``, then the carried per-peptide input
        columns.
        """
        return peptide_result_table(self.dataset, self.discordance, self.mapping)

    @property
    def proteins(self) -> pl.DataFrame:
        """
        One row per tested protein, sorted by ``protein_id``.

        The table that :meth:`save` writes as ``proteins.parquet``:
        ``protein_id``, ``n_peptides``, ``n_discordant``, ``n_clusters``,
        ``n_dpf``, ``n_singletons``, and ``is_differential``, then the carried
        per-protein input columns.
        """
        return protein_result_table(self.dataset, self.peptides)

    @property
    def profiles(self) -> pl.DataFrame:
        """
        One row per tested peptide and condition.

        The table that :meth:`save` writes as ``profiles.parquet``:
        ``protein_id``, ``peptide_id``, ``condition``, ``median_log2`` (the
        median log2 intensity of the peptide in the condition), and
        ``median_normalized`` (the median ``intensity_normalized``, the
        profile that was clustered). The rows of a peptide follow the
        conditions in the order of the run, the control first.
        """
        return profile_table(self.dataset)

    def save(self, out_dir: str | Path, *, overwrite: bool = False) -> Path:
        """
        Write the results folder of this run.

        The folder is the one :func:`~proteoforge.save_results` writes for the
        four results: the peptide, protein, and profile tables as Parquet and
        TSV, ``config.yaml``, and ``run.json``.

        Parameters
        ----------
        out_dir
            Folder to write. It is created when missing.
        overwrite
            When true, replace the files of an earlier results folder.

        Returns
        -------
        pathlib.Path
            The results folder.

        Raises
        ------
        ProteoForgeIOError
            If ``out_dir`` is a file, holds files but no ``run.json``, holds
            earlier results and ``overwrite`` is false, or cannot be written.
        """
        return save_results(
            out_dir,
            self.dataset,
            self.discordance,
            self.clusters,
            self.mapping,
            overwrite=overwrite,
        )


def discover(
    peptides: pl.DataFrame | pl.LazyFrame | str | Path,
    config: Config,
    *,
    provenance: pl.DataFrame | None = None,
    show_progress: bool = False,
) -> DiscoveryResult:
    """
    Run the four stages on a peptide table.

    Prepares the table, tests every peptide for discordance, clusters the
    peptides of each protein, and assigns dPF IDs. The results are those of
    :func:`~proteoforge.prepare.prepare` or
    :func:`~proteoforge.prepare.prepare_from_parquet`,
    :func:`~proteoforge.discordance.run_discordance`,
    :func:`~proteoforge.cluster.run_cluster`, and
    :func:`~proteoforge.cluster.assign_proteoforms`, called in that order.

    Parameters
    ----------
    peptides
        Long-format peptide table, one row per
        ``(protein_id, peptide_id, sample_id)``: a Polars frame or lazy frame,
        or the path of a Parquet, CSV, or TSV file. A path is scanned lazily,
        and its name and sha256 are recorded with the results.
    config
        Pipeline configuration with the design and the settings.
    provenance
        Optional provenance masks or weights, joined on the row key.
    show_progress
        When true, show progress bars while fitting and clustering.

    Returns
    -------
    DiscoveryResult
        The four stage results, with the per-peptide and per-protein tables
        and ``save()``.

    Raises
    ------
    ProteoForgeValidationError
        If the table or the configuration breaks an input rule of
        :func:`~proteoforge.prepare.prepare`.
    ProteoForgeIOError
        If the file or the lazy table cannot be read.

    Warns
    -----
    ProteoForgeScopeWarning
        For samples, proteins, and extra columns that are left out.
    ProteoForgeInputWarning
        When the intensities contradict ``config.input_is_log2``.
    ProteoForgeParallelFallbackWarning
        When fitting falls back to one process.
    """
    if isinstance(peptides, (str, Path)):
        dataset = prepare_from_parquet(peptides, config, provenance=provenance)
    else:
        dataset = prepare(peptides, config, provenance=provenance)
    discordance = run_discordance(dataset, show_progress=show_progress)
    clusters = run_cluster(dataset, discordance, show_progress=show_progress)
    mapping = assign_proteoforms(dataset, discordance, clusters)
    return DiscoveryResult(
        dataset=dataset,
        discordance=discordance,
        clusters=clusters,
        mapping=mapping,
    )
