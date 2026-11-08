"""Command-line entry point for ProteoForge."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import TextIO

from proteoforge import (
    Config,
    ProteoForgeScopeWarning,
    __version__,
    assign_proteoforms,
    prepare_from_parquet,
    run_cluster,
    run_discordance,
    save_results,
)
from proteoforge._exceptions import ProteoForgeError
from proteoforge._results import check_results_folder


def build_parser() -> argparse.ArgumentParser:
    """Build the root argument parser for ``proteoforge``."""
    parser = argparse.ArgumentParser(
        prog="proteoforge",
        description=(
            "ProteoForge differential proteoform discovery. The run command "
            "takes a peptide table and a config file and writes a results "
            "folder. The Python API has the same steps: prepare, "
            "run_discordance, run_cluster, assign_proteoforms, save_results."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command", metavar="command")
    run = commands.add_parser(
        "run",
        help="run the four stages on a peptide table and write a results folder",
        description=(
            "Prepare the peptide table, test every peptide for discordance, "
            "cluster the peptides of each protein, assign dPF IDs, and write "
            "peptides.parquet, peptides.tsv, proteins.parquet, proteins.tsv, "
            "config.yaml, and run.json to the results folder."
        ),
    )
    run.add_argument(
        "peptides",
        type=Path,
        help="long-format peptide table (.parquet, .csv, or .tsv)",
    )
    run.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML file with the design and the settings",
    )
    run.add_argument(
        "--out",
        type=Path,
        required=True,
        help="results folder to write; created when missing",
    )
    run.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the files of an earlier results folder",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Run the ProteoForge CLI.

    Parameters
    ----------
    argv
        Optional argument list. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code: 0 on success, 1 when the input, the config, or the
        results folder is rejected. Usage errors exit with 2 through argparse.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return _run(args.peptides, args.config, args.out, overwrite=args.overwrite)
    except ProteoForgeError as error:
        print(f"proteoforge: error: {error}", file=sys.stderr)
        return 1


def _run(peptides: Path, config_path: Path, out: Path, *, overwrite: bool) -> int:
    """Run the four stages and write the results folder."""
    # Checked first, so a folder that will be refused costs no run.
    check_results_folder(out, overwrite=overwrite)
    with warnings.catch_warnings():
        warnings.simplefilter("always", ProteoForgeScopeWarning)
        show_standard = warnings.showwarning

        def show(
            message: Warning | str,
            category: type[Warning],
            filename: str,
            lineno: int,
            file: TextIO | None = None,
            line: str | None = None,
        ) -> None:
            # ProteoForge's own warnings become one line; a warning from
            # another package keeps its category and source line.
            if category.__module__.partition(".")[0] == "proteoforge":
                print(f"proteoforge: warning: {message}", file=sys.stderr)
            else:
                show_standard(message, category, filename, lineno, file, line)

        # Restored by catch_warnings on exit.
        warnings.showwarning = show
        config = Config.from_yaml_path(config_path)
        dataset = prepare_from_parquet(peptides, config)
        discordance = run_discordance(dataset, show_progress=True)
        clusters = run_cluster(dataset, discordance, show_progress=True)
        mapping = assign_proteoforms(dataset, discordance, clusters)
        folder = save_results(
            out, dataset, discordance, clusters, mapping, overwrite=overwrite
        )
    print(
        f"Wrote {folder}: {dataset.n_proteins} proteins, {dataset.n_peptides} "
        f"peptides, {discordance.n_discordant} discordant peptides."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
