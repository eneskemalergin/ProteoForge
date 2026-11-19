"""Tests for the CLI entry point."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl
import pytest

from proteoforge import (
    Config,
    assign_proteoforms,
    prepare_from_parquet,
    run_cluster,
    run_discordance,
    save_results,
)
from proteoforge.__main__ import main

if TYPE_CHECKING:
    from pathlib import Path

TABLES = [
    "peptides.parquet",
    "peptides.tsv",
    "profiles.parquet",
    "profiles.tsv",
    "proteins.parquet",
    "proteins.tsv",
]


def _arguments(fixtures_dir: Path, out: Path, *extra: str) -> list[str]:
    return [
        "run",
        str(fixtures_dir / "minimal_long.parquet"),
        "--config",
        str(fixtures_dir / "minimal_config.yaml"),
        "--out",
        str(out),
        *extra,
    ]


def test_main_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "proteoforge" in captured.out


def test_main_prints_help_without_args(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    captured = capsys.readouterr()
    assert "run the four stages on a peptide table" in captured.out
    assert "save_results" in captured.out
    assert "discover()" in captured.out
    assert "not implemented" not in captured.out


def test_run_help_names_the_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for word in ("peptides", "--config", "--out", "--overwrite", "run.json"):
        assert word in out


def test_run_requires_config_and_out(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run", "peptides.parquet"])
    assert exc.value.code == 2
    assert "--config" in capsys.readouterr().err


def test_run_writes_the_same_tables_as_the_python_calls(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = Config.from_yaml_path(fixtures_dir / "minimal_config.yaml")
    dataset = prepare_from_parquet(fixtures_dir / "minimal_long.parquet", config)
    discordance = run_discordance(dataset)
    clusters = run_cluster(dataset, discordance)
    mapping = assign_proteoforms(dataset, discordance, clusters)
    expected = save_results(tmp_path / "api", dataset, discordance, clusters, mapping)

    code = main(_arguments(fixtures_dir, tmp_path / "cli"))

    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == (
        f"Wrote {tmp_path / 'cli'}: 2 proteins, 8 peptides, 0 discordant peptides.\n"
    )
    for name in [*TABLES, "config.yaml"]:
        assert (tmp_path / "cli" / name).read_bytes() == (expected / name).read_bytes()
    records = [
        json.loads((folder / "run.json").read_text())
        for folder in (tmp_path / "cli", expected)
    ]
    for record in records:
        del record["run"]
    assert records[0] == records[1]
    assert records[0]["input"]["file"] == "minimal_long.parquet"


def test_run_refuses_earlier_results_without_overwrite(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_arguments(fixtures_dir, tmp_path)) == 0
    capsys.readouterr()

    assert main(_arguments(fixtures_dir, tmp_path)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("proteoforge: error: ")
    assert "--overwrite" in captured.err

    assert main(_arguments(fixtures_dir, tmp_path, "--overwrite")) == 0


@pytest.mark.parametrize(
    ("peptides", "config", "message"),
    [
        ("missing.parquet", "valid", "Peptide file not found"),
        ("broken.parquet", "valid", "Cannot read peptide file"),
        ("valid", "missing.yaml", "Config file not found"),
        ("valid", "broken.yaml", "Config is not valid YAML"),
        ("valid", "wrong_value.yaml", "Config value 'fdr' must be a number"),
        ("valid", "list_for_model.yaml", "model '['rlm']' is not supported"),
        ("valid", "other_samples.yaml", "missing from the peptide table"),
    ],
    ids=[
        "missing-table",
        "unreadable-table",
        "missing-config",
        "unreadable-config",
        "wrong-config-value",
        "list-for-a-name",
        "validation-error",
    ],
)
def test_run_reports_one_error_line_and_exits_nonzero(
    fixtures_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    peptides: str,
    config: str,
    message: str,
) -> None:
    (tmp_path / "broken.parquet").write_text("not a parquet file")
    (tmp_path / "broken.yaml").write_text("control_condition: [unclosed\n")
    (tmp_path / "wrong_value.yaml").write_text(
        "control_condition: control\n"
        "conditions:\n  control: [S1, S2]\n  treated: [S3, S4]\n"
        "fdr: high\n"
    )
    (tmp_path / "list_for_model.yaml").write_text(
        "control_condition: control\n"
        "conditions:\n  control: [S1, S2]\n  treated: [S3, S4]\n"
        "model: [rlm]\n"
    )
    (tmp_path / "other_samples.yaml").write_text(
        "control_condition: control\n"
        "conditions:\n  control: [S1, S2]\n  treated: [S3, S4, S9]\n"
    )
    peptides_path = (
        fixtures_dir / "minimal_long.parquet"
        if peptides == "valid"
        else tmp_path / peptides
    )
    config_path = (
        fixtures_dir / "minimal_config.yaml" if config == "valid" else tmp_path / config
    )
    out = tmp_path / "results"

    code = main(
        ["run", str(peptides_path), "--config", str(config_path), "--out", str(out)]
    )

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("proteoforge: error: ")
    assert message in captured.err
    assert "Traceback" not in captured.err
    assert captured.err.count("\n") == 1
    assert not out.exists()


def test_run_leaves_warnings_of_other_packages_in_the_standard_form(
    fixtures_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warnings

    def prepare_with_a_foreign_warning(*args: object, **kwargs: object) -> object:
        warnings.warn("from another package", RuntimeWarning, stacklevel=1)
        return prepare_from_parquet(*args, **kwargs)

    monkeypatch.setattr(
        "proteoforge._discover.prepare_from_parquet", prepare_with_a_foreign_warning
    )

    with pytest.warns(RuntimeWarning, match="from another package"):
        code = main(_arguments(fixtures_dir, tmp_path))

    assert code == 0
    assert "from another package" not in capsys.readouterr().err


def test_run_checks_the_output_folder_before_it_reads_the_input(
    fixtures_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.txt").write_text("not a results folder")

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the input was read before the folder was checked")

    monkeypatch.setattr("proteoforge._discover.prepare_from_parquet", fail)

    assert main(_arguments(fixtures_dir, tmp_path)) == 1
    assert "holds files but no run.json" in capsys.readouterr().err


def test_run_reports_an_output_folder_it_cannot_create(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "config.yaml"
    blocker.write_text("a file, not a folder")

    code = main(_arguments(fixtures_dir, blocker / "results"))

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("proteoforge: error: Cannot write results to ")
    assert captured.err.count("\n") == 1
    assert "Traceback" not in captured.err


def test_run_names_the_missing_samples_of_a_table_with_other_samples(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table = pl.read_parquet(fixtures_dir / "minimal_long.parquet")
    renamed = table.with_columns(sample_id="run_" + pl.col("sample_id"))
    renamed.write_csv(tmp_path / "peptides.csv")

    code = main(
        [
            "run",
            str(tmp_path / "peptides.csv"),
            "--config",
            str(fixtures_dir / "minimal_config.yaml"),
            "--out",
            str(tmp_path / "results"),
        ]
    )

    assert code == 1
    warning, error = capsys.readouterr().err.splitlines()
    assert warning.startswith("proteoforge: warning: Dropping 4 sample(s) not listed")
    assert error.startswith(
        "proteoforge: error: Config lists 4 sample(s) missing from the peptide table"
    )
    assert not (tmp_path / "results").exists()


def test_run_names_a_weight_it_cannot_use(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table = pl.read_parquet(fixtures_dir / "minimal_long.parquet")
    first = pl.int_range(pl.len()) == 0
    weighted = table.with_columns(weight=pl.when(first).then(-0.5).otherwise(1.0))
    weighted.write_csv(tmp_path / "peptides.csv")
    (tmp_path / "config.yaml").write_text(
        "control_condition: control\n"
        "conditions:\n  control: [S1, S2]\n  treated: [S3, S4]\n"
        "model: wls\n"
    )

    code = main(
        [
            "run",
            str(tmp_path / "peptides.csv"),
            "--config",
            str(tmp_path / "config.yaml"),
            "--out",
            str(tmp_path / "results"),
        ]
    )

    assert code == 1
    error = capsys.readouterr().err
    assert error.startswith("proteoforge: error: Column 'weight' has 1 value(s)")
    assert error.count("\n") == 1
    assert not (tmp_path / "results").exists()


def test_run_warns_in_one_line_when_log2_values_are_read_as_raw(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table = pl.read_parquet(fixtures_dir / "minimal_long.parquet")
    log2 = table.with_columns(pl.col("intensity").log(base=2))
    log2.write_parquet(tmp_path / "peptides.parquet")

    code = main(
        [
            "run",
            str(tmp_path / "peptides.parquet"),
            "--config",
            str(fixtures_dir / "minimal_config.yaml"),
            "--out",
            str(tmp_path / "results"),
        ]
    )

    assert code == 0
    error = capsys.readouterr().err
    assert error.startswith("proteoforge: warning: Every intensity lies between")
    assert "Set input_is_log2 to true if they are already log2." in error
    assert error.count("\n") == 1


def test_run_prints_scope_warnings_as_one_line_each(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "config.yaml").write_text(
        "control_condition: control\n"
        "conditions:\n  control: [S1, S2]\n  treated: [S3, S4]\n"
        "min_peptides: 4\n"
    )
    table = pl.read_parquet(fixtures_dir / "minimal_long.parquet")
    smaller = table.filter(
        ~((pl.col("protein_id") == "P22222") & (pl.col("peptide_id") == "PEP4"))
    )
    smaller.write_parquet(tmp_path / "peptides.parquet")

    code = main(
        [
            "run",
            str(tmp_path / "peptides.parquet"),
            "--config",
            str(tmp_path / "config.yaml"),
            "--out",
            str(tmp_path / "results"),
        ]
    )

    assert code == 0
    captured = capsys.readouterr()
    assert captured.err == (
        "proteoforge: warning: Dropped 1 protein(s) with fewer than 4 peptides; "
        "1 protein(s) remain. Examples: ['P22222']. "
        "PreparedDataset.dropped_proteins lists all of them.\n"
    )
    record = json.loads((tmp_path / "results" / "run.json").read_text())
    assert record["prepare"]["proteins_dropped"] == {"P22222": 3}
