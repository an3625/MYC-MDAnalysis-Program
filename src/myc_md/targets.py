"""Read-only contracts for derived 1.8 tables that can be replayed in isolation."""

import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import _npz_headers


TABLE_CONTRACTS = json.loads((files("myc_md") / "table_contracts.json").read_text())


def check_target(path: Path, relative: str, *, frames: int, molecules: int,
                 residues: int, start: int) -> tuple[bool, str]:
    """Check schema, dimensions and contact-matrix value bounds, not provenance."""
    if relative not in TABLE_CONTRACTS:
        return False, "unsupported output target"
    path = Path(path)
    if not path.is_file():
        return False, "missing"
    contract = TABLE_CONTRACTS[relative]
    try:
        if contract["format"] == "csv":
            table = pd.read_csv(path)
            if table.columns.tolist() != contract["columns"]:
                return False, "CSV columns differ from saved output contract"
            expected_rows = {
                "tables/biological_residue_mapping.csv": residues,
                "tables/pbc_molecule_cogs.csv": frames * molecules,
                "tables/cog_cluster_metrics_by_frame.csv": frames,
            }.get(relative)
            if expected_rows is not None and len(table) != expected_rows:
                return False, f"CSV rows {len(table)} != expected {expected_rows}"
            if relative == "tables/biological_residue_mapping.csv":
                if not np.array_equal(table["MYC residue position"], np.arange(start, start + residues)):
                    return False, "residue positions differ from construct"
            if "Frame" in table.columns and relative in {
                    "tables/cog_cluster_metrics_by_frame.csv", "tables/pbc_molecule_cogs.csv"}:
                if int(table["Frame"].min()) < 0:
                    return False, "negative frame index"
            return True, "valid structure"

        headers = _npz_headers(path)
        expected = {"residue_positions": (residues,)}
        for cutoff in (5, 6):
            for metric in ("persistence", "breadth", "pooled_frequency"):
                expected[f"{metric}_{cutoff}A"] = (residues, residues)
        for key, shape in expected.items():
            if key not in headers or headers[key][0] != shape:
                return False, f"NPZ {key} missing or has wrong shape"
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["residue_positions"], np.arange(start, start + residues)):
                return False, "NPZ residue positions differ from construct"
            for key in expected:
                if key == "residue_positions":
                    continue
                matrix = data[key]
                if not np.issubdtype(matrix.dtype, np.number) or not np.all(np.isfinite(matrix)):
                    return False, f"NPZ {key} is non-numeric or contains non-finite values"
                if np.any(matrix < -1e-9) or np.any(matrix > 100.0 + 1e-9):
                    return False, f"NPZ {key} lies outside percentage bounds"
        return True, "valid structure"
    except Exception as error:
        return False, f"unreadable output: {type(error).__name__}: {error}"
