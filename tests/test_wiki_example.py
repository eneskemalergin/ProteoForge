"""The example of the wiki's Quick start gives the result the wiki describes."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from proteoforge import Config, ProteoForgeScopeWarning, discover

QUICK_START = Path(__file__).resolve().parents[1] / "wiki" / "Quick-Start.md"

pytestmark = pytest.mark.skipif(
    not QUICK_START.is_file(),
    reason="the wiki is not part of the source distribution",
)

# A file the page tells the reader to save: a marker line, then a fenced block.
_FILE_BLOCK = re.compile(r"<!-- file: (\S+) -->\n```\w*\n(.*?)```", re.DOTALL)


def test_quick_start_example_finds_the_three_planted_peptides(tmp_path: Path) -> None:
    files = dict(_FILE_BLOCK.findall(QUICK_START.read_text(encoding="utf-8")))
    for name in ("matrix.csv", "reshape.py", "config.yaml"):
        (tmp_path / name).write_text(files[name], encoding="utf-8")
    subprocess.run([sys.executable, "reshape.py"], cwd=tmp_path, check=True)
    config = Config.from_yaml_path(tmp_path / "config.yaml").replace(n_jobs=1)

    with pytest.warns(ProteoForgeScopeWarning, match=r"Examples: \['PROT_D'\]"):
        result = discover(tmp_path / "peptides.csv", config)

    peptides = result.peptides
    called = peptides.filter("is_discordant")
    assert called.get_column("peptide_id").to_list() == ["A2", "A5", "B3"]
    assert called.get_column("dpf_id").to_list() == [1, 1, -1]
    assert peptides.filter(~pl.col("is_discordant"))["dpf_id"].unique().to_list() == [0]
    # The calls are far from the threshold, so they hold on any platform.
    assert called.get_column("adjusted_p_value").max() < 1e-10
    assert peptides.filter(~pl.col("is_discordant"))["adjusted_p_value"].min() > 0.1
    assert result.proteins.select(
        "protein_id",
        "n_peptides",
        "n_discordant",
        "n_clusters",
        "n_dpf",
        "n_singletons",
    ).rows() == [
        ("PROT_A", 6, 2, 2, 1, 0),
        ("PROT_B", 5, 1, 2, 0, 1),
        ("PROT_C", 4, 0, 2, 0, 0),
    ]
