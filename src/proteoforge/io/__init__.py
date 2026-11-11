"""Readers and helpers for peptide tables, provenance, and design."""

from __future__ import annotations

from proteoforge.io._design import attach_conditions, design_from_frame
from proteoforge.io._ingest import materialize_peptide_table
from proteoforge.io._peptides import read_peptides
from proteoforge.io._provenance import attach_provenance, read_provenance

__all__ = [
    "attach_conditions",
    "attach_provenance",
    "design_from_frame",
    "materialize_peptide_table",
    "read_peptides",
    "read_provenance",
]
