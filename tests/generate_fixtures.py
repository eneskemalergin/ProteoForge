"""Generate committed test fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def main(fixtures: Path = FIXTURES) -> None:
    """Write every fixture file into ``fixtures``."""
    fixtures.mkdir(parents=True, exist_ok=True)

    design = pl.DataFrame(
        {
            "sample_id": ["S1", "S2", "S3", "S4"],
            "condition": ["control", "control", "treated", "treated"],
        }
    )
    design.write_csv(fixtures / "minimal_design.csv")

    config_text = """\
control_condition: control

conditions:
  control:
    - S1
    - S2
  treated:
    - S3
    - S4

min_peptides: 4
input_is_log2: false

column_map:
  protein_id: protein_id
  peptide_id: peptide_id
  sample_id: sample_id
  intensity: intensity
"""
    (fixtures / "minimal_config.yaml").write_text(config_text, encoding="utf-8")

    rng = np.random.default_rng(42)
    proteins = ["P11111", "P22222"]
    peptides = [f"PEP{i}" for i in range(1, 5)]
    samples = ["S1", "S2", "S3", "S4"]
    rows: list[dict[str, object]] = []
    base = 1000.0
    for protein in proteins:
        for peptide in peptides:
            for sample_idx, sample in enumerate(samples):
                intensity = base + rng.uniform(-50, 50) + sample_idx * 25
                rows.append(
                    {
                        "protein_id": protein,
                        "peptide_id": peptide,
                        "sample_id": sample,
                        "intensity": float(intensity),
                    }
                )
                base += 1.5

    peptides_frame = pl.DataFrame(rows)
    peptides_frame.write_parquet(fixtures / "minimal_long.parquet")

    mapped = peptides_frame.rename(
        {
            "protein_id": "prot",
            "peptide_id": "pep",
            "sample_id": "run",
            "intensity": "quant",
        }
    )
    mapped.write_csv(fixtures / "minimal_mapped.csv")

    fasta_path = fixtures / "minimal.fasta"
    fasta_path.write_text(
        ">sp|P11111|AAA1_HUMAN Short test protein 1 OS=Homo sapiens OX=9606 "
        "GN=AAA1 PE=1 SV=1\nACDEFGHIK\n"
        ">sp|P22222|BBB2_HUMAN Short test protein 2 OS=Homo sapiens OX=9606 "
        "GN=BBB2 PE=1 SV=1\nLMNPQRSTV\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
