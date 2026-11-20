"""Tests for the results folder written by save_results."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import polars as pl
import pytest

import proteoforge as pf
from proteoforge import (
    Config,
    ProteoForgeIOError,
    ProteoForgeScopeWarning,
    ProteoForgeValidationError,
    assign_proteoforms,
    prepare,
    prepare_from_parquet,
    read_results,
    run_cluster,
    run_discordance,
    save_results,
)
from proteoforge._results import peptide_profiles, profile_table
from proteoforge.schema import (
    PEPTIDE_RESULT_SCHEMA,
    PROFILE_RESULT_SCHEMA,
    PROTEIN_RESULT_SCHEMA,
)

if TYPE_CHECKING:
    from pathlib import Path

    from proteoforge import (
        ClusterResult,
        DiscordanceResult,
        PreparedDataset,
        ProteoformMappingResult,
    )

CONDITIONS = {"control": ("S1", "S2", "S3"), "treated": ("S4", "S5", "S6")}
FILES = [
    "config.yaml",
    "peptides.parquet",
    "peptides.tsv",
    "profiles.parquet",
    "profiles.tsv",
    "proteins.parquet",
    "proteins.tsv",
    "run.json",
]


class Run(NamedTuple):
    dataset: PreparedDataset
    discordance: DiscordanceResult
    clusters: ClusterResult
    mapping: ProteoformMappingResult


def _frame() -> pl.DataFrame:
    """
    Four proteins with a known outcome at ``fdr=1e-6``.

    PA: no peptide moves. PB: one peptide moves alone. PC: two peptides move
    together. PD: two peptides only, under ``min_peptides``. ``gene`` has one
    value per protein, ``start`` one per peptide, ``retention_time`` one per
    sample.
    """
    rng = np.random.default_rng(7)
    shifted = {"PB": {0}, "PC": {0, 1}}
    rows: list[dict[str, object]] = []
    for protein, n_peptides in (("PA", 4), ("PB", 5), ("PC", 6), ("PD", 2)):
        for i in range(n_peptides):
            for condition, samples in CONDITIONS.items():
                for sample in samples:
                    value = 10.0 + i + rng.normal(scale=0.1)
                    if i in shifted.get(protein, ()) and condition == "treated":
                        value += 3.0
                    rows.append(
                        {
                            "protein_id": protein,
                            "peptide_id": f"PEP{i}",
                            "sample_id": sample,
                            "intensity": value,
                            "gene": f"GENE_{protein}",
                            "start": 10 * i + 1,
                            "retention_time": 2.0 * value,
                        }
                    )
    return pl.DataFrame(rows)


def _config() -> Config:
    return Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        fdr=1e-6,
        n_jobs=1,
    )


def _run(dataset: PreparedDataset) -> Run:
    discordance = run_discordance(dataset)
    clusters = run_cluster(dataset, discordance)
    return Run(
        dataset,
        discordance,
        clusters,
        assign_proteoforms(dataset, discordance, clusters),
    )


@pytest.fixture(scope="module")
def run() -> Run:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        return _run(prepare(_frame(), _config()))


def test_save_results_writes_every_file_and_returns_the_folder(
    run: Run, tmp_path: Path
) -> None:
    folder = save_results(tmp_path / "new" / "results", *run)

    assert folder == tmp_path / "new" / "results"
    assert sorted(path.name for path in folder.iterdir()) == FILES


def test_save_results_profile_table(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path, *run)
    profiles = pl.read_parquet(folder / "profiles.parquet")

    assert profiles.schema == PROFILE_RESULT_SCHEMA
    # One row per tested peptide and condition, the control first.
    assert profiles.height == 2 * run.dataset.n_peptides
    assert profiles.get_column("condition").to_list()[:4] == [
        "control",
        "treated",
        "control",
        "treated",
    ]
    keys = profiles.select("protein_id", "peptide_id")
    assert keys.equals(keys.sort("protein_id", "peptide_id", maintain_order=True))
    # PB's first peptide rises by 3 in the treated samples; its siblings stay.
    moved = profiles.filter(
        (pl.col("protein_id") == "PB") & (pl.col("peptide_id") == "PEP0")
    )
    change = moved.get_column("median_log2").diff().item(1)
    assert change == pytest.approx(3.0, abs=0.2)
    assert pl.read_csv(folder / "profiles.tsv", separator="\t").equals(profiles)


def test_profile_table_medians_are_the_clustered_profiles(run: Run) -> None:
    from proteoforge.clustering._profiles import build_profile_blocks

    profiles = profile_table(run.dataset)

    for block in build_profile_blocks(run.dataset, run.discordance):
        rows = profiles.filter(pl.col("protein_id") == block.protein_id)
        medians = rows.get_column("median_normalized").to_numpy()
        assert np.array_equal(medians.reshape(block.profiles.shape), block.profiles)


def test_profile_table_takes_the_log2_of_raw_intensities() -> None:
    frame = pl.DataFrame(
        {
            "protein_id": ["P1"] * 6,
            "peptide_id": ["A"] * 6,
            "condition": ["c", "c", "c", "t", "t", "t"],
            "intensity": [2.0, 4.0, 8.0, 16.0, 16.0, 64.0],
            "intensity_normalized": [0.0] * 6,
        }
    )

    raw = peptide_profiles(frame, condition_levels=("c", "t"), input_is_log2=False)
    log2 = peptide_profiles(frame, condition_levels=("c", "t"), input_is_log2=True)

    assert raw.get_column("median_log2").to_list() == [2.0, 4.0]
    assert log2.get_column("median_log2").to_list() == [4.0, 16.0]


def test_read_results_gives_back_what_was_saved(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path / "results", *run)

    saved = read_results(folder)

    assert saved.folder == folder
    assert saved.config == run.dataset.config
    for name in ("peptides", "proteins", "profiles"):
        expected = pl.read_parquet(folder / f"{name}.parquet")
        assert getattr(saved, name).equals(expected), name
    assert saved.record == json.loads((folder / "run.json").read_text())
    # The carried columns come back with their types.
    assert saved.peptides.get_column("start").dtype == pl.Int64
    assert saved.proteins.get_column("gene").to_list()[0] == "GENE_PA"


def test_read_results_takes_a_folder_as_text(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path / "results", *run)

    assert read_results(str(folder)).folder == folder


def test_read_results_refuses_a_folder_without_a_finished_run(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("not a run")

    with pytest.raises(ProteoForgeIOError, match=r"has no run\.json"):
        read_results(tmp_path)


def test_read_results_refuses_a_later_format_version(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path / "results", *run)
    record = json.loads((folder / "run.json").read_text())
    record["format_version"] = 2
    (folder / "run.json").write_text(json.dumps(record))

    with pytest.raises(ProteoForgeIOError, match="written in format version 2"):
        read_results(folder)


@pytest.mark.parametrize(
    "record",
    ["[1, 2]", "{}", '{"format_version": true}', '{"format_version": "1"}'],
    ids=["list", "no-version", "boolean", "text"],
)
def test_read_results_refuses_a_run_record_without_a_format_version(
    run: Run, tmp_path: Path, record: str
) -> None:
    folder = save_results(tmp_path / "results", *run)
    (folder / "run.json").write_text(record)

    with pytest.raises(
        ProteoForgeIOError,
        match=r"run\.json holds no format version, so .* is not a results folder",
    ):
        read_results(folder)


def test_read_results_names_a_missing_file(run: Run, tmp_path: Path) -> None:
    # A folder written before the profile table existed has no profiles.parquet.
    folder = save_results(tmp_path / "results", *run)
    (folder / "profiles.parquet").unlink()

    with pytest.raises(ProteoForgeIOError, match=r"lacks \['profiles\.parquet'\]"):
        read_results(folder)


def test_read_results_refuses_a_table_of_another_kind(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path / "results", *run)
    pl.DataFrame({"protein_id": ["PA"], "score": [1.0]}).write_parquet(
        folder / "proteins.parquet"
    )

    with pytest.raises(ProteoForgeIOError, match="is not a table of a results folder"):
        read_results(folder)


def test_save_results_peptide_table(run: Run, tmp_path: Path) -> None:
    peptides = pl.read_parquet(save_results(tmp_path, *run) / "peptides.parquet")

    fixed = list(PEPTIDE_RESULT_SCHEMA)
    assert peptides.columns == [*fixed, "start"]
    assert peptides.select(fixed).schema == PEPTIDE_RESULT_SCHEMA
    assert peptides.height == run.dataset.n_peptides == 15
    assert peptides.equals(peptides.sort("protein_id", "peptide_id"))
    assert peptides.select(run.discordance.table.columns).equals(
        run.discordance.table.sort("protein_id", "peptide_id")
    )
    assert peptides.select(run.mapping.table.columns).equals(
        run.mapping.table.sort("protein_id", "peptide_id")
    )
    assert peptides.filter(pl.col("protein_id") == "PB")["start"].to_list() == [
        1,
        11,
        21,
        31,
        41,
    ]
    discordant = peptides.filter("is_discordant").select("protein_id", "peptide_id")
    assert discordant.rows() == [("PB", "PEP0"), ("PC", "PEP0"), ("PC", "PEP1")]


def test_save_results_protein_table(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path, *run)
    proteins = pl.read_parquet(folder / "proteins.parquet")
    peptides = pl.read_parquet(folder / "peptides.parquet")

    fixed = list(PROTEIN_RESULT_SCHEMA)
    assert proteins.columns == [*fixed, "gene"]
    assert proteins.select(fixed).schema == PROTEIN_RESULT_SCHEMA
    # PA is canonical, PB has one singleton, PC has one two-peptide dPF.
    assert proteins.rows() == [
        ("PA", 4, 0, 2, 0, 0, False, "GENE_PA"),
        ("PB", 5, 1, 2, 0, 1, True, "GENE_PB"),
        ("PC", 6, 2, 2, 1, 0, True, "GENE_PC"),
    ]
    # The same counts, taken row by row from the peptide table.
    for (
        protein,
        n_peptides,
        n_discordant,
        n_clusters,
        n_dpf,
        n_singletons,
        *_,
    ) in proteins.rows():
        rows = peptides.filter(pl.col("protein_id") == protein).to_dicts()
        assert n_peptides == len(rows)
        assert n_discordant == sum(row["is_discordant"] for row in rows)
        assert n_clusters == len({row["cluster_id"] for row in rows})
        assert n_dpf == len({row["dpf_id"] for row in rows if row["dpf_id"] > 0})
        assert n_singletons == sum(row["dpf_id"] == -1 for row in rows)


@pytest.mark.parametrize("table", ["peptides", "proteins"])
def test_save_results_tsv_holds_the_parquet_values(
    run: Run, tmp_path: Path, table: str
) -> None:
    folder = save_results(tmp_path, *run)
    from_parquet = pl.read_parquet(folder / f"{table}.parquet")

    from_tsv = pl.read_csv(
        folder / f"{table}.tsv", separator="\t", schema=from_parquet.schema
    )

    assert from_tsv.equals(from_parquet)


def test_save_results_config_reads_back_equal(run: Run, tmp_path: Path) -> None:
    folder = save_results(tmp_path, *run)

    assert Config.from_yaml_path(folder / "config.yaml") == run.dataset.config


def test_run_record_repeats_every_setting_of_the_analysis(
    run: Run, tmp_path: Path
) -> None:
    record = json.loads((save_results(tmp_path, *run) / "run.json").read_text())

    # The design is in config.yaml. The names of the input columns and the
    # worker count decide no number in the tables.
    not_settings = {"conditions", "control_condition", "column_map", "n_jobs"}
    fields = {field.name for field in dataclasses.fields(Config)}
    assert set(record["settings"]) == fields - not_settings


def test_save_results_run_record(run: Run, tmp_path: Path) -> None:
    record = json.loads((save_results(tmp_path, *run) / "run.json").read_text())

    assert list(record) == [
        "format_version",
        "proteoforge_version",
        "dependencies",
        "input",
        "settings",
        "prepare",
        "mapping",
        "fit_status",
        "run",
    ]
    assert record["format_version"] == 1
    assert record["proteoforge_version"] == pf.__version__
    assert sorted(record["dependencies"]) == ["numba", "numpy", "polars", "python"]
    assert record["input"] is None
    assert record["settings"] == {
        "input_is_log2": True,
        "min_peptides": 4,
        "model": "rlm",
        "centering": "control",
        "wls_biological_weight": 0.5,
        "correction_within": "bonferroni",
        "correction_global": "fdr_bh",
        "fdr": 1e-6,
        "cut": "hybrid_outlier",
        "hybrid_outlier_threshold": 0.05,
        "fixed_n_clusters": 2,
        "cluster_min_clusters": 1,
        "cluster_max_clusters": None,
        "cluster_min_peptides": 2,
        "linkage": "ward",
    }
    assert record["prepare"] == {
        "samples_used": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "samples_dropped": [],
        "proteins_dropped": {"PD": 2},
        "columns_carried": {"peptides": ["start"], "proteins": ["gene"]},
        "columns_left_out": {"retention_time": "more than one value within a peptide"},
    }
    assert record["mapping"] == {
        "n_proteins": 3,
        "n_peptides": 15,
        "n_discordant_peptides": 3,
        "n_differential_proteins": 2,
        "n_dpfs": 1,
        "n_singletons": 1,
    }
    assert record["fit_status"] == {"ok": 15}
    assert sorted(record["run"]) == ["n_jobs_effective", "written_at"]


def test_save_results_records_the_input_file(tmp_path: Path) -> None:
    source = tmp_path / "input.parquet"
    _frame().write_parquet(source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        from_file = _run(prepare_from_parquet(source, _config()))

    record = json.loads(
        (save_results(tmp_path / "results", *from_file) / "run.json").read_text()
    )

    assert record["input"] == {
        "file": "input.parquet",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def test_save_results_is_reproducible(run: Run, tmp_path: Path) -> None:
    first = save_results(tmp_path / "first", *run)
    second = save_results(tmp_path / "second", *run)

    for name in FILES[:-1]:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    records = [
        json.loads((folder / "run.json").read_text()) for folder in (first, second)
    ]
    for record in records:
        del record["run"]
    assert records[0] == records[1]


def test_save_results_refuses_a_folder_that_is_not_a_results_folder(
    run: Run, tmp_path: Path
) -> None:
    (tmp_path / "notes.txt").write_text("mine")

    with pytest.raises(ProteoForgeIOError, match=r"holds files but no run\.json"):
        save_results(tmp_path, *run)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["notes.txt"]


def test_save_results_refuses_a_file_path(run: Run, tmp_path: Path) -> None:
    target = tmp_path / "results"
    target.write_text("a file")

    with pytest.raises(ProteoForgeIOError, match="is not a folder"):
        save_results(target, *run)


def test_save_results_replaces_earlier_results_only_when_asked(
    run: Run, tmp_path: Path
) -> None:
    save_results(tmp_path, *run)
    (tmp_path / "notes.txt").write_text("mine")
    (tmp_path / "peptides.tsv").write_text("stale")

    with pytest.raises(ProteoForgeIOError, match="already holds results"):
        save_results(tmp_path, *run)
    assert (tmp_path / "peptides.tsv").read_text() == "stale"

    save_results(tmp_path, *run, overwrite=True)

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [*FILES, "notes.txt"]
    )
    assert (tmp_path / "notes.txt").read_text() == "mine"
    assert (tmp_path / "peptides.tsv").read_text().startswith("protein_id\t")


def test_save_results_rejects_results_with_different_configs(
    run: Run, tmp_path: Path
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        other = prepare(_frame(), _config().replace(fdr=0.01))

    with pytest.raises(ProteoForgeValidationError, match="different configurations"):
        save_results(tmp_path, other, run.discordance, run.clusters, run.mapping)

    assert list(tmp_path.iterdir()) == []


def test_save_results_rejects_a_dataset_of_other_peptides(
    run: Run, tmp_path: Path
) -> None:
    without_pa = _frame().filter(pl.col("protein_id") != "PA")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        other = prepare(without_pa, _config())

    with pytest.raises(ProteoForgeValidationError, match="do not hold the same"):
        save_results(tmp_path, other, run.discordance, run.clusters, run.mapping)


def test_save_results_rejects_a_mapping_of_other_peptides(
    run: Run, tmp_path: Path
) -> None:
    without_pa = _frame().filter(pl.col("protein_id") != "PA")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProteoForgeScopeWarning)
        other = _run(prepare(without_pa, _config()))

    with pytest.raises(
        ProteoForgeValidationError,
        match="discordance and mapping results do not hold the same peptides",
    ):
        save_results(
            tmp_path, run.dataset, run.discordance, run.clusters, other.mapping
        )


def test_save_results_rejects_carried_protein_columns_of_other_proteins(
    run: Run, tmp_path: Path
) -> None:
    from dataclasses import replace

    carried = run.dataset.carried_protein_columns
    assert carried is not None
    broken = replace(run.dataset, carried_protein_columns=carried.head(1))

    with pytest.raises(
        ProteoForgeValidationError, match="do not hold the same proteins"
    ):
        save_results(tmp_path, broken, run.discordance, run.clusters, run.mapping)


def test_save_results_accepts_a_dataset_built_without_carried_columns(
    run: Run, tmp_path: Path
) -> None:
    from dataclasses import replace

    bare = replace(
        run.dataset,
        dropped_proteins=None,
        carried_peptide_columns=None,
        carried_protein_columns=None,
    )

    folder = save_results(tmp_path, bare, run.discordance, run.clusters, run.mapping)

    assert pl.read_parquet(folder / "peptides.parquet").columns == list(
        PEPTIDE_RESULT_SCHEMA
    )
    assert pl.read_parquet(folder / "proteins.parquet").columns == list(
        PROTEIN_RESULT_SCHEMA
    )
    record = json.loads((folder / "run.json").read_text())
    assert record["prepare"]["proteins_dropped"] == {}


def test_save_results_reports_a_folder_it_cannot_create(
    run: Run, tmp_path: Path
) -> None:
    blocker = tmp_path / "config.yaml"
    blocker.write_text("a file, not a folder")

    with pytest.raises(ProteoForgeIOError, match="Cannot write results to"):
        save_results(blocker / "results", *run)


def test_save_results_interrupted_overwrite_leaves_no_run_record(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path as PathClass

    save_results(tmp_path, *run)
    move = PathClass.replace
    n_moves = 0

    def move_until_the_third(self: PathClass, target: PathClass) -> PathClass:
        nonlocal n_moves
        n_moves += 1
        if n_moves == 3:
            raise OSError("no space left on device")
        return move(self, target)

    monkeypatch.setattr(PathClass, "replace", move_until_the_third)
    with pytest.raises(ProteoForgeIOError, match=r"Cannot write results to .*no space"):
        save_results(tmp_path, *run, overwrite=True)
    monkeypatch.undo()

    assert sorted(path.name for path in tmp_path.iterdir()) == FILES[:-1]
    with pytest.raises(ProteoForgeIOError, match=r"holds files but no run\.json"):
        save_results(tmp_path, *run, overwrite=True)
