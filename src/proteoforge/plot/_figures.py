"""The figure functions: check the extra, collect the numbers, draw."""

from __future__ import annotations

from typing import TYPE_CHECKING

from proteoforge._exceptions import ProteoForgeMissingExtraError
from proteoforge.plot._data import protein_figure_data

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from proteoforge._discover import DiscoveryResult
    from proteoforge._results import SavedResults


def peptide_profiles(result: DiscoveryResult | SavedResults, protein_id: str) -> Figure:
    """
    Draw the condition profiles of one protein's peptides, colored by dPF.

    One line per peptide through its median ``intensity_normalized`` in each
    condition, the profile that was clustered. Canonical peptides (``dPF_0``)
    are gray lines, ``dPF_1`` to ``dPF_7`` each have a color of their own and
    later dPFs share one, and discordant peptides on their own (``dPF_-1``)
    are black with diamond markers. A filled marker is a discordant peptide;
    an open one is a peptide that joined a dPF without being discordant
    itself.

    Parameters
    ----------
    result
        Results of one run, from :func:`~proteoforge.discover`, or a saved
        results folder from :func:`~proteoforge.read_results`.
    protein_id
        A protein of the run.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. A notebook shows it when it is the last value of a cell,
        and ``figure.savefig(path)`` writes it to a file.

    Raises
    ------
    ProteoForgeMissingExtraError
        If matplotlib is not installed. It comes with
        ``pip install "proteoforge[plots]"``.
    ProteoForgeValidationError
        If the protein is not in the results.
    """
    _require_matplotlib()
    from proteoforge.plot._draw import draw_profiles

    return draw_profiles(protein_figure_data(result, protein_id))


def peptide_clusters(result: DiscoveryResult | SavedResults, protein_id: str) -> Figure:
    """
    Draw the distances between one protein's peptide profiles, by cluster.

    A square map of the Euclidean distances between the peptides' condition
    profiles, the distances that were clustered, divided by the largest one.
    Peptides are ordered by cluster, a white gap separates two clusters, and
    the cluster numbers run along the top. The marker beside each row gives
    the peptide's dPF and call, as in :func:`peptide_profiles`.

    Parameters
    ----------
    result
        Results of one run, from :func:`~proteoforge.discover`, or a saved
        results folder from :func:`~proteoforge.read_results`.
    protein_id
        A protein of the run.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. A notebook shows it when it is the last value of a cell,
        and ``figure.savefig(path)`` writes it to a file.

    Raises
    ------
    ProteoForgeMissingExtraError
        If matplotlib is not installed. It comes with
        ``pip install "proteoforge[plots]"``.
    ProteoForgeValidationError
        If the protein is not in the results.
    """
    _require_matplotlib()
    from proteoforge.plot._draw import draw_clusters

    return draw_clusters(protein_figure_data(result, protein_id))


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401  only to see that it is installed
    except ModuleNotFoundError as error:
        # A matplotlib that is installed and fails to import keeps its own error.
        if error.name != "matplotlib":
            raise
        msg = (
            "proteoforge.plot needs matplotlib, which is not installed. "
            'Install it with: pip install "proteoforge[plots]"'
        )
        raise ProteoForgeMissingExtraError(msg) from error
