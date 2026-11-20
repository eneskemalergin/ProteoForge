"""Results folder: per-peptide and per-protein tables, config, and run record."""

from __future__ import annotations

import json
import platform
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from proteoforge._config import Config
from proteoforge._exceptions import ProteoForgeIOError, ProteoForgeValidationError
from proteoforge.schema import (
    CLUSTER_ID,
    CONDITION,
    DPF_ID,
    FIT_STATUS,
    INTENSITY,
    IS_DIFFERENTIAL,
    IS_DISCORDANT,
    MEDIAN_LOG2,
    MEDIAN_NORMALIZED,
    N_CLUSTERS,
    N_DISCORDANT,
    N_DPF,
    N_PEPTIDES,
    N_SINGLETONS,
    NORMALIZED_INTENSITY,
    PEPTIDE_ID,
    PEPTIDE_RESULT_COLUMNS,
    PEPTIDE_RESULT_SCHEMA,
    PROFILE_RESULT_SCHEMA,
    PROTEIN_ID,
    PROTEIN_RESULT_COLUMNS,
    PROTEIN_RESULT_SCHEMA,
    RESULTS_FORMAT_VERSION,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from proteoforge.types import (
        ClusterResult,
        DiscordanceResult,
        PreparedDataset,
        ProteoformMappingResult,
    )

PEPTIDES_PARQUET = "peptides.parquet"
PEPTIDES_TSV = "peptides.tsv"
PROTEINS_PARQUET = "proteins.parquet"
PROTEINS_TSV = "proteins.tsv"
PROFILES_PARQUET = "profiles.parquet"
PROFILES_TSV = "profiles.tsv"
CONFIG_YAML = "config.yaml"
RUN_JSON = "run.json"

# The settings that run.json repeats: every field of Config but the design
# (config.yaml holds it, and the record lists its samples), the names of the
# input columns, and the worker count.
RECORDED_SETTINGS = (
    "input_is_log2",
    "min_peptides",
    "model",
    "centering",
    "wls_biological_weight",
    "correction_within",
    "correction_global",
    "fdr",
    "cut",
    "hybrid_outlier_threshold",
    "fixed_n_clusters",
    "cluster_min_clusters",
    "cluster_max_clusters",
    "cluster_min_peptides",
    "linkage",
)

_PEPTIDE_KEY = (PROTEIN_ID, PEPTIDE_ID)


def save_results(
    out_dir: str | Path,
    dataset: PreparedDataset,
    discordance: DiscordanceResult,
    clusters: ClusterResult,
    mapping: ProteoformMappingResult,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Write the results of one run to a folder.

    The folder holds eight files:

    - ``peptides.parquet`` and ``peptides.tsv``: one row per tested peptide,
      sorted by ``(protein_id, peptide_id)``, with ``protein_id``,
      ``peptide_id``, ``raw_p_value``, ``within_p_value``,
      ``adjusted_p_value``, ``is_discordant``, ``fit_status``, ``cluster_id``,
      and ``dpf_id``, then the carried per-peptide input columns.
    - ``proteins.parquet`` and ``proteins.tsv``: one row per tested protein,
      sorted by ``protein_id``, with ``protein_id``, ``n_peptides``,
      ``n_discordant`` (discordant peptides), ``n_clusters``, ``n_dpf``
      (dPFs numbered 1 and up), ``n_singletons`` (peptides with ``dpf_id``
      -1), and ``is_differential`` (true when any peptide has a ``dpf_id``
      other than 0), then the carried per-protein input columns.
    - ``profiles.parquet`` and ``profiles.tsv``: one row per tested peptide
      and condition, sorted by protein, peptide, and the conditions in the
      order of the run, the control first, with ``protein_id``,
      ``peptide_id``, ``condition``, ``median_log2`` (the median log2
      intensity of the peptide in the condition), and ``median_normalized``
      (the median ``intensity_normalized``, the profile that was clustered).
    - ``config.yaml``: the configuration of the run. ``Config.from_yaml_path``
      reads it back to an equal ``Config``.
    - ``run.json``: the format version, the ProteoForge and dependency
      versions, the input file name and sha256 when the data came from a
      file, every setting of the analysis, the samples used and left out, the
      dropped proteins with their peptide counts, the carried and left-out
      input columns, and the result counts.

    The three tables and ``config.yaml`` are byte-identical for identical input,
    configuration, and package versions. What differs between runs is under
    the ``run`` key of ``run.json``.

    Parameters
    ----------
    out_dir
        Folder to write. It is created when missing. A folder that holds files
        but no ``run.json`` is refused.
    dataset
        Prepared dataset of the run.
    discordance
        Discordance result of the run.
    clusters
        Cluster result of the run.
    mapping
        dPF mapping of the run.
    overwrite
        When true, replace the files of an earlier results folder. Other
        files in the folder are left as they are.

    Returns
    -------
    pathlib.Path
        The results folder.

    Raises
    ------
    ProteoForgeValidationError
        If the four inputs do not come from one run: their configurations
        differ, or their tables do not hold the same peptides.
    ProteoForgeIOError
        If ``out_dir`` is a file, holds files but no ``run.json``, or holds
        earlier results and ``overwrite`` is false, or if the folder or one
        of the files cannot be written.

    Notes
    -----
    Reading rule: select columns and ``run.json`` keys by name and ignore the
    ones you do not know. ``format_version`` rises only when a file, column,
    or key is removed or changes meaning; additions keep it.

    Each file is written to a temporary folder inside ``out_dir`` and then
    moved into place. ``run.json`` is moved last, and when earlier results are
    replaced their ``run.json`` is removed first, so a folder with a
    ``run.json`` always holds one finished run. A save that stops early
    leaves a folder without it; empty that folder before saving there again.
    """
    config = shared_config(dataset, discordance, clusters, mapping)
    peptides = peptide_result_table(dataset, discordance, mapping)
    proteins = protein_result_table(dataset, peptides)
    profiles = profile_table(dataset)
    record = _run_record(config, dataset, discordance, peptides, proteins)

    folder = Path(out_dir)
    writers: list[tuple[str, Callable[[Path], object]]] = [
        (PEPTIDES_PARQUET, peptides.write_parquet),
        (PEPTIDES_TSV, lambda path: peptides.write_csv(path, separator="\t")),
        (PROTEINS_PARQUET, proteins.write_parquet),
        (PROTEINS_TSV, lambda path: proteins.write_csv(path, separator="\t")),
        (PROFILES_PARQUET, profiles.write_parquet),
        (PROFILES_TSV, lambda path: profiles.write_csv(path, separator="\t")),
        (CONFIG_YAML, lambda path: path.write_text(config.to_yaml(), encoding="utf-8")),
        (
            RUN_JSON,
            lambda path: path.write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            ),
        ),
    ]
    replaces_results = check_results_folder(folder, overwrite=overwrite)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".saving-") as staging:
            for name, write in writers:
                write(Path(staging) / name)
            if replaces_results:
                # Without run.json the folder is not a finished results folder,
                # so a save that stops between two moves cannot pass for one.
                (folder / RUN_JSON).unlink()
            for name, _ in writers:
                (Path(staging) / name).replace(folder / name)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise _unwritable(folder, exc) from exc
    return folder


def shared_config(
    dataset: PreparedDataset,
    discordance: DiscordanceResult,
    clusters: ClusterResult,
    mapping: ProteoformMappingResult,
) -> Config:
    """Return the configuration the four results share, or raise when they differ."""
    config = dataset.config
    if not (config == discordance.config == clusters.config == mapping.config):
        msg = (
            "The dataset, discordance, cluster, and mapping results have "
            "different configurations, so they do not come from one run."
        )
        raise ProteoForgeValidationError(msg)
    return config


def peptide_result_table(
    dataset: PreparedDataset,
    discordance: DiscordanceResult,
    mapping: ProteoformMappingResult,
) -> pl.DataFrame:
    """One row per tested peptide: calls, cluster, dPF, carried columns."""
    assigned = mapping.table.select(*_PEPTIDE_KEY, CLUSTER_ID, DPF_ID)
    table = discordance.table.join(
        assigned, on=_PEPTIDE_KEY, how="inner", validate="1:1"
    )
    if not table.height == discordance.table.height == assigned.height:
        msg = (
            "The discordance and mapping results do not hold the same peptides, "
            "so they do not come from one run."
        )
        raise ProteoForgeValidationError(msg)
    table = table.select(PEPTIDE_RESULT_COLUMNS).cast(PEPTIDE_RESULT_SCHEMA)

    carried = dataset.carried_peptide_columns
    if carried is not None:
        joined = table.join(carried, on=_PEPTIDE_KEY, how="inner", validate="1:1")
        if not joined.height == table.height == carried.height:
            msg = (
                "The dataset and the results do not hold the same peptides, "
                "so they do not come from one run."
            )
            raise ProteoForgeValidationError(msg)
        table = joined
    return table.sort(_PEPTIDE_KEY)


def protein_result_table(
    dataset: PreparedDataset,
    peptides: pl.DataFrame,
) -> pl.DataFrame:
    """One row per tested protein: counts, the differential flag, carried columns."""
    table = (
        peptides.group_by(PROTEIN_ID)
        .agg(
            pl.len().alias(N_PEPTIDES),
            pl.col(IS_DISCORDANT).sum().alias(N_DISCORDANT),
            pl.col(CLUSTER_ID).drop_nulls().n_unique().alias(N_CLUSTERS),
            pl.col(DPF_ID).filter(pl.col(DPF_ID) > 0).n_unique().alias(N_DPF),
            (pl.col(DPF_ID) == -1).sum().alias(N_SINGLETONS),
            (pl.col(DPF_ID) != 0).any().alias(IS_DIFFERENTIAL),
        )
        .select(PROTEIN_RESULT_COLUMNS)
        .cast(PROTEIN_RESULT_SCHEMA)
    )
    carried = dataset.carried_protein_columns
    if carried is not None:
        joined = table.join(carried, on=PROTEIN_ID, how="inner", validate="1:1")
        if not joined.height == table.height == carried.height:
            msg = (
                "The dataset and the results do not hold the same proteins, "
                "so they do not come from one run."
            )
            raise ProteoForgeValidationError(msg)
        table = joined
    return table.sort(PROTEIN_ID)


def profile_table(dataset: PreparedDataset) -> pl.DataFrame:
    """
    One row per tested peptide and condition: where the peptide stands there.

    Parameters
    ----------
    dataset
        Prepared dataset of the run.

    Returns
    -------
    polars.DataFrame
        ``protein_id``, ``peptide_id``, ``condition``, ``median_log2``, and
        ``median_normalized``, sorted by protein, peptide, and the conditions
        in the order of the run.
    """
    return peptide_profiles(
        dataset.peptides,
        condition_levels=dataset.condition_levels,
        input_is_log2=dataset.config.input_is_log2,
    )


def peptide_profiles(
    peptides: pl.DataFrame,
    *,
    condition_levels: tuple[str, ...],
    input_is_log2: bool,
) -> pl.DataFrame:
    """
    Median log2 and normalized intensity of each peptide in each condition.

    ``median_normalized`` is the profile that the clustering compares and the
    figures draw, computed the same way.

    Parameters
    ----------
    peptides
        Rows of a prepared dataset, with ``condition``, ``intensity``, and
        ``intensity_normalized``; any subset of its proteins.
    condition_levels
        Conditions in the order of the run, the control first.
    input_is_log2
        Whether ``intensity`` holds log2 values already.

    Returns
    -------
    polars.DataFrame
        One row per peptide and condition, in the schema of the profiles table.
    """
    log2 = pl.col(INTENSITY).cast(pl.Float64)
    if not input_is_log2:
        log2 = log2.log(base=2)
    order = pl.DataFrame(
        {CONDITION: list(condition_levels), "_order": range(len(condition_levels))},
        schema={CONDITION: pl.String, "_order": pl.Int64},
    )
    return (
        peptides.group_by((*_PEPTIDE_KEY, CONDITION))
        .agg(
            log2.median().alias(MEDIAN_LOG2),
            pl.col(NORMALIZED_INTENSITY).median().alias(MEDIAN_NORMALIZED),
        )
        .join(order, on=CONDITION, how="inner", validate="m:1")
        .sort([PROTEIN_ID, PEPTIDE_ID, "_order"])
        .select(PROFILE_RESULT_SCHEMA.names())
        .cast(PROFILE_RESULT_SCHEMA)
    )


def _run_record(
    config: Config,
    dataset: PreparedDataset,
    discordance: DiscordanceResult,
    peptides: pl.DataFrame,
    proteins: pl.DataFrame,
) -> dict[str, object]:
    # Imported here: the package imports this module while it is still loading.
    from proteoforge import __version__

    metadata = dataset.metadata
    input_file = metadata.get("input_file")
    dropped = dataset.dropped_proteins
    fit_status = peptides.group_by(FIT_STATUS).len().sort(FIT_STATUS)
    return {
        "format_version": RESULTS_FORMAT_VERSION,
        "proteoforge_version": __version__,
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "polars": pl.__version__,
            "numba": version("numba"),
        },
        "input": (
            None
            if input_file is None
            else {"file": input_file, "sha256": metadata.get("input_sha256")}
        ),
        "settings": {name: getattr(config, name) for name in RECORDED_SETTINGS},
        "prepare": {
            "samples_used": list(dataset.sample_ids),
            "samples_dropped": _strings(metadata.get("samples_dropped")),
            "proteins_dropped": (
                {}
                if dropped is None
                else dict(
                    zip(
                        dropped.get_column(PROTEIN_ID).to_list(),
                        dropped.get_column(N_PEPTIDES).to_list(),
                        strict=True,
                    )
                )
            ),
            "columns_carried": {
                "peptides": peptides.columns[len(PEPTIDE_RESULT_COLUMNS) :],
                "proteins": proteins.columns[len(PROTEIN_RESULT_COLUMNS) :],
            },
            "columns_left_out": metadata.get("extra_columns_left_out") or {},
        },
        "mapping": {
            "n_proteins": proteins.height,
            "n_peptides": peptides.height,
            "n_discordant_peptides": int(peptides.get_column(IS_DISCORDANT).sum()),
            "n_differential_proteins": int(proteins.get_column(IS_DIFFERENTIAL).sum()),
            "n_dpfs": int(proteins.get_column(N_DPF).sum()),
            "n_singletons": int(proteins.get_column(N_SINGLETONS).sum()),
        },
        "fit_status": dict(
            zip(
                fit_status.get_column(FIT_STATUS).to_list(),
                fit_status.get_column("len").to_list(),
                strict=True,
            )
        ),
        "run": {
            "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_jobs_effective": discordance.metadata.get("n_jobs_effective"),
        },
    }


@dataclass(frozen=True)
class SavedResults:
    """
    A results folder read back by :func:`read_results`.

    Attributes
    ----------
    folder
        The results folder.
    config
        The configuration of the run, from ``config.yaml``.
    peptides
        ``peptides.parquet``: one row per tested peptide.
    proteins
        ``proteins.parquet``: one row per tested protein.
    profiles
        ``profiles.parquet``: one row per tested peptide and condition.
    record
        ``run.json``: the record of the run.
    """

    folder: Path
    config: Config
    peptides: pl.DataFrame
    proteins: pl.DataFrame
    profiles: pl.DataFrame
    record: dict[str, Any]


def read_results(folder: str | Path) -> SavedResults:
    """
    Read a results folder that :func:`save_results` or ``proteoforge run`` wrote.

    The three tables are read from their Parquet files, so they keep their
    types and the carried columns. The figures of :mod:`proteoforge.plot` take
    the result, so a saved run can be drawn without being run again.

    Parameters
    ----------
    folder
        A results folder.

    Returns
    -------
    SavedResults
        The tables, the configuration, and the record of the run.

    Raises
    ------
    ProteoForgeIOError
        If ``folder`` holds no finished run, was written in a later format
        version, lacks one of the files, or holds a table that is not one of
        a results folder.
    ProteoForgeValidationError
        If its ``config.yaml`` is not a valid configuration.
    """
    path = Path(folder)
    record_path = path / RUN_JSON
    if not record_path.is_file():
        msg = f"{path} has no {RUN_JSON}, so it is not a finished results folder."
        raise ProteoForgeIOError(msg)
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Cannot read {record_path}: {exc}"
        raise ProteoForgeIOError(msg) from exc
    written = record.get("format_version") if isinstance(record, dict) else None
    if not isinstance(written, int) or isinstance(written, bool) or written < 1:
        msg = (
            f"{record_path} holds no format version, so {path} is not a results "
            "folder written by ProteoForge."
        )
        raise ProteoForgeIOError(msg)
    if written > RESULTS_FORMAT_VERSION:
        msg = (
            f"{path} was written in format version {written!r}, and this version "
            f"of ProteoForge reads version {RESULTS_FORMAT_VERSION}. Read it with "
            "the version that wrote it, named in its run.json."
        )
        raise ProteoForgeIOError(msg)
    missing = [
        name
        for name in (CONFIG_YAML, PEPTIDES_PARQUET, PROTEINS_PARQUET, PROFILES_PARQUET)
        if not (path / name).is_file()
    ]
    if missing:
        msg = (
            f"{path} lacks {missing}. A folder written before the profile table "
            "existed lacks profiles.parquet: run the analysis again to read it."
        )
        raise ProteoForgeIOError(msg)
    return SavedResults(
        folder=path,
        config=Config.from_yaml_path(path / CONFIG_YAML),
        peptides=_read_table(path / PEPTIDES_PARQUET, PEPTIDE_RESULT_SCHEMA),
        proteins=_read_table(path / PROTEINS_PARQUET, PROTEIN_RESULT_SCHEMA),
        profiles=_read_table(path / PROFILES_PARQUET, PROFILE_RESULT_SCHEMA),
        record=record,
    )


def _read_table(path: Path, fixed: pl.Schema) -> pl.DataFrame:
    """Read one table of a results folder and check its fixed columns."""
    try:
        table = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        detail = str(exc).strip().splitlines()
        msg = f"Cannot read {path}: {detail[0] if detail else exc!r}"
        raise ProteoForgeIOError(msg) from exc
    leading = pl.Schema(list(table.schema.items())[: len(fixed)])
    if leading != fixed:
        msg = (
            f"{path} is not a table of a results folder: its first columns are "
            f"{leading.names()}, where {fixed.names()} with their types belong."
        )
        raise ProteoForgeIOError(msg)
    return table


def _strings(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, (tuple, list)) else []


def check_results_folder(folder: Path, *, overwrite: bool) -> bool:
    """
    Check that results may be written into ``folder``.

    Parameters
    ----------
    folder
        Results folder. It may be missing or empty.
    overwrite
        Whether earlier results in the folder may be replaced.

    Returns
    -------
    bool
        True when the folder holds earlier results that a save will replace.

    Raises
    ------
    ProteoForgeIOError
        If ``folder`` is a file, cannot be listed, holds files but no
        ``run.json``, or holds earlier results and ``overwrite`` is false.
    """
    try:
        if folder.exists() and not folder.is_dir():
            msg = f"Results path is not a folder: {folder}"
            raise ProteoForgeIOError(msg)
        if not folder.is_dir() or not any(folder.iterdir()):
            return False
        has_results = (folder / RUN_JSON).is_file()
    except OSError as exc:
        raise _unwritable(folder, exc) from exc
    if not has_results:
        msg = (
            f"{folder} holds files but no {RUN_JSON}, so it is not a results "
            "folder. Choose a new or empty folder."
        )
        raise ProteoForgeIOError(msg)
    if not overwrite:
        msg = (
            f"{folder} already holds results. Pass overwrite=True, or "
            "--overwrite on the command line, to replace them."
        )
        raise ProteoForgeIOError(msg)
    return True


def _unwritable(folder: Path, exc: Exception) -> ProteoForgeIOError:
    lines = str(exc).strip().splitlines()
    detail = lines[0] if lines else type(exc).__name__
    return ProteoForgeIOError(f"Cannot write results to {folder}: {detail}")
