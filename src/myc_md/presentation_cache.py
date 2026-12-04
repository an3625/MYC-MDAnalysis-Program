"""Discover and load existing per-construct results for 2.0 presentation.

This is the saved-output lookup from the staged 2.0 notebook. It does not open
PDB/DCD trajectories or change any numerical analysis method.
"""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd


SYSTEM_PATTERN = re.compile(r"^MYC_(\d+)-(\d+)$")


def parse_system_range(system_id):
    match = SYSTEM_PATTERN.match(system_id)
    if not match:
        raise ValueError(system_id)
    start, end = map(int, match.groups())
    return start, end


def matrix_key(metric, cutoff):
    # Version 1.8 saves keys with decimal points replaced by p.
    cutoff_key = f"{float(cutoff):g}".replace(".", "p")
    candidates = [
        f"{metric}_{cutoff_key}A",
        f"{metric}_{float(cutoff):g}A",
        f"{metric}_{cutoff_key}",
    ]
    return candidates


def get_matrix(npz_dict, metric, cutoff):
    for key in matrix_key(metric, cutoff):
        if key in npz_dict:
            return np.asarray(npz_dict[key], dtype=float)
    # More tolerant fallback for version naming changes.
    metric_token = metric.lower().replace(" ", "_")
    cutoff_token = f"{float(cutoff):g}".replace(".", "p")
    for key in npz_dict:
        low = key.lower()
        if metric_token in low and cutoff_token in low:
            return np.asarray(npz_dict[key], dtype=float)
    raise KeyError(f"Could not find matrix '{metric}' at {cutoff} Å. Available keys: {list(npz_dict)}")


class CachedPresentationData:
    """Use the historical cache-root precedence and table-loading rules."""

    def __init__(self, cached_output_roots, full_length_system):
        self.roots = list(cached_output_roots)
        self.full_length_system = full_length_system
        candidates = defaultdict(list)
        for root in self.roots:
            if not root.exists():
                continue
            for candidate in root.iterdir():
                if candidate.is_dir() and SYSTEM_PATTERN.match(candidate.name):
                    candidates[candidate.name].append(candidate.resolve())
        if not candidates:
            raise FileNotFoundError(
                "No cached MYC_* result folders were found. This presentation workflow expects the "
                "completed Multi_frame_analysis_1.8_batch_outputs and/or "
                "Multi_frame_analysis_1.8_outputs folders in the current project directory."
            )
        self.system_root_candidates = candidates
        self.system_ids = sorted(candidates, key=self.system_sort_key)

    def system_sort_key(self, system_id):
        start, end = parse_system_range(system_id)
        # Full-length first, then windows in sequence order.
        return (0, start, end) if system_id == self.full_length_system else (1, start, end)

    def resolve_cached_file(self, system_id, relative_path):
        relative_path = Path(relative_path)
        for root in self.system_root_candidates[system_id]:
            candidate = root / relative_path
            if candidate.exists():
                return candidate
        return None

    def require_cached_file(self, system_id, relative_path):
        path = self.resolve_cached_file(system_id, relative_path)
        if path is None:
            searched = [str(root / relative_path) for root in self.system_root_candidates[system_id]]
            raise FileNotFoundError(
                f"Required cached file missing for {system_id}: {relative_path}\nSearched:\n" +
                "\n".join(searched)
            )
        return path

    def audit(self, window_s, full_length_s):
        rows = []
        for system_id in self.system_ids:
            start, end = parse_system_range(system_id)
            lcp_s = full_length_s if system_id == self.full_length_system else window_s
            rows.append({
                "Construct": system_id,
                "Residues": f"{start}-{end}",
                "Cached roots found": len(self.system_root_candidates[system_id]),
                "Cluster metrics": self.resolve_cached_file(system_id, "tables/cog_cluster_metrics_by_frame.csv") is not None,
                "DSSP": self.resolve_cached_file(system_id, "tables/dssp_per_residue_propensity.csv") is not None,
                "Inter contacts": self.resolve_cached_file(system_id, "tables/inter_residue_pair_persistence_breadth_frequency.csv") is not None,
                "Intra contacts": self.resolve_cached_file(system_id, "tables/intramolecular_residue_pair_occupancy.csv") is not None,
                f"LCP s={lcp_s}": self.resolve_cached_file(system_id, f"cache/lcp_ca_separation_{lcp_s}.npz") is not None,
            })
        return pd.DataFrame(rows)

    def read_csv_optional(self, system_id, relative_path):
        path = self.resolve_cached_file(system_id, relative_path)
        return pd.read_csv(path) if path is not None else pd.DataFrame()

    def read_csv_required(self, system_id, relative_path):
        return pd.read_csv(self.require_cached_file(system_id, relative_path))

    def load_npz_optional(self, system_id, relative_path):
        path = self.resolve_cached_file(system_id, relative_path)
        if path is None:
            return {}
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def load_bundles(self):
        bundles = {}
        for system_id in self.system_ids:
            start, end = parse_system_range(system_id)
            bundle = {
                "system_id": system_id,
                "start": start,
                "end": end,
                "length": end - start + 1,
                "is_full_length": system_id == self.full_length_system,
                "cluster": self.read_csv_required(system_id, "tables/cog_cluster_metrics_by_frame.csv"),
                "cluster_rg": self.read_csv_required(system_id, "tables/cluster_rg_against_size.csv"),
                "chain_rg": self.read_csv_required(system_id, "tables/single_chain_rg_by_population.csv"),
                "residue_map": self.read_csv_required(system_id, "tables/biological_residue_mapping.csv"),
                "dssp_summary": self.read_csv_optional(system_id, "tables/dssp_population_summary.csv"),
                "dssp_residue": self.read_csv_optional(system_id, "tables/dssp_per_residue_propensity.csv"),
                "dssp_bins": self.read_csv_optional(system_id, "tables/dssp_propensity_against_cluster_size_bins_assembly_weighted.csv"),
                "pair_metrics": self.read_csv_optional(system_id, "tables/inter_residue_pair_persistence_breadth_frequency.csv"),
                "residue_occupancy": self.read_csv_optional(system_id, "tables/inter_per_residue_copy_frame_occupancy.csv"),
                "contact_matrices": self.load_npz_optional(system_id, "tables/inter_contact_matrices.npz"),
                "intra_metrics": self.read_csv_optional(system_id, "tables/intramolecular_residue_pair_occupancy.csv"),
            }
            # molecule count from the cluster table; no topology reread is required.
            first = bundle["cluster"].iloc[0]
            bundle["number_of_molecules"] = int(
                first["Monomer count"] + first["Molecules in non-monomer clusters"]
            )
            bundles[system_id] = bundle
        return bundles
