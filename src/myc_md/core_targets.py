"""Explicit core-cache repair contracts for the copied 1.8 worker.

Each witness is an already saved derived table. A rebuilt cache is eligible
for replacement only when the copied worker reproduces these tables from it.
The scientific calculations themselves remain in the validated worker copy.
"""

from pathlib import Path

import numpy as np

from .artifacts import CORE_CACHE_KEYS


CORE_REPAIR_CONTRACTS = {
    "cache/pbc_molecule_cogs.npz": {
        "writer_cell": 8,
        "witnesses": ("tables/pbc_molecule_cogs.csv",),
    },
    "cache/cog_cluster_assignments.npz": {
        "writer_cell": 10,
        "witnesses": ("tables/molecule_cog_cluster_assignments.csv",
                      "tables/cog_cluster_metrics_by_frame.csv"),
    },
    "cache/cluster_and_chain_rg.npz": {
        "writer_cell": 14,
        "witnesses": ("tables/cluster_rg_against_size.csv",
                      "tables/cluster_rg_size_summary.csv",
                      "tables/single_chain_rg_by_population.csv"),
    },
    "cache/dssp_codes_step_1.npz": {
        "writer_cell": 17,
        "witnesses": ("tables/dssp_population_summary.csv",
                      "tables/dssp_per_residue_propensity.csv"),
    },
    "cache/inter_contact_frame_arrays.npz": {
        "writer_cell": 28,
        "witnesses": ("tables/inter_residue_pair_persistence_breadth_frequency.csv",
                      "tables/inter_per_residue_copy_frame_occupancy.csv"),
    },
    "cache/intramolecular_contact_counts.npz": {
        "writer_cell": 38,
        "witnesses": ("tables/intramolecular_residue_pair_occupancy.csv",),
    },
}


def check_core_target(path: Path, relative: str, *, frames, molecules: int,
                      residues: int, cutoffs=(5.0, 6.0)) -> tuple[bool, str]:
    """Read one explicitly selected cache and check its historical content contract.

    This is deliberately deeper than the fast batch audit: it reads the array
    payload so NaNs, impossible labels and damaged compressed data are found.
    """
    if relative not in CORE_REPAIR_CONTRACTS:
        return False, "unsupported core cache"
    path = Path(path)
    if not path.is_file():
        return False, "missing"
    frames = np.asarray(frames)
    frame_count = len(frames)
    cutoff_count = len(cutoffs)
    shapes = {
        "cache/pbc_molecule_cogs.npz": {
            "frames": (frame_count,), "cogs": (frame_count, molecules, 3),
            "box_dimensions": (frame_count, 6), "molecule_sites": (),
        },
        "cache/cog_cluster_assignments.npz": {
            "frames": (frame_count,), "labels": (frame_count, molecules),
            "size_by_molecule": (frame_count, molecules),
        },
        "cache/cluster_and_chain_rg.npz": {
            "frames": (frame_count,), "chain_rg": (frame_count, molecules),
        },
        "cache/dssp_codes_step_1.npz": {
            "frames": (frame_count,), "codes": (molecules, frame_count, residues),
        },
        "cache/inter_contact_frame_arrays.npz": {
            "frames": (frame_count,), "cutoffs": (cutoff_count,),
            "pair_counts": (cutoff_count, frame_count, residues, residues),
            "engaged_copy_counts": (cutoff_count, frame_count, residues),
            "direct_pair_counts": (cutoff_count, frame_count),
            "global_direct_pair_counts": (cutoff_count, frame_count),
        },
        "cache/intramolecular_contact_counts.npz": {
            "frames": (frame_count,), "cutoffs": (cutoff_count,),
            "event_counts": (cutoff_count, 3, residues, residues),
            "denominators": (3,),
        },
    }[relative]
    try:
        with np.load(path, allow_pickle=False) as data:
            expected_keys = set(CORE_CACHE_KEYS[Path(relative).name])
            if set(data.files) != expected_keys:
                return False, f"keys {sorted(data.files)} differ from {sorted(expected_keys)}"
            for key, shape in shapes.items():
                value = data[key]
                if value.shape != shape:
                    return False, f"{key} shape {value.shape} != {shape}"
                expected_kinds = ("iu" if key in {
                    "frames", "molecule_sites", "labels", "size_by_molecule",
                    "pair_counts", "engaged_copy_counts", "direct_pair_counts",
                    "global_direct_pair_counts", "event_counts", "denominators",
                } else "US" if key == "codes" else "f")
                if value.dtype.kind not in expected_kinds:
                    return False, f"{key} has unexpected data type {value.dtype}"
                if value.dtype.kind in "if" and not np.all(np.isfinite(value)):
                    return False, f"{key} contains non-finite values"
            if not np.array_equal(data["frames"], frames):
                return False, "frame selection differs"
            if "cutoffs" in data.files and not np.array_equal(data["cutoffs"], cutoffs):
                return False, "contact cutoffs differ"
            if relative.endswith("pbc_molecule_cogs.npz"):
                if np.any(data["box_dimensions"][:, :3] <= 0) or int(data["molecule_sites"]) <= 0:
                    return False, "box lengths or molecule-site count invalid"
            elif relative.endswith("cog_cluster_assignments.npz"):
                labels = data["labels"]
                sizes = data["size_by_molecule"]
                if labels.dtype.kind not in "iu" or sizes.dtype.kind not in "iu":
                    return False, "cluster labels and sizes must be integers"
                if np.any(labels < 0) or np.any(labels >= molecules):
                    return False, "cluster labels outside molecule range"
                if np.any(sizes < 1) or np.any(sizes > molecules):
                    return False, "cluster sizes outside molecule range"
                for frame_labels, frame_sizes in zip(labels, sizes):
                    if not np.array_equal(np.bincount(frame_labels)[frame_labels], frame_sizes):
                        return False, "cluster sizes disagree with labels"
            elif relative.endswith("cluster_and_chain_rg.npz"):
                if np.any(data["chain_rg"] < 0):
                    return False, "negative chain Rg"
            elif relative.endswith("dssp_codes_step_1.npz"):
                if not np.isin(data["codes"], ("H", "E", "-")).all():
                    return False, "DSSP codes outside H/E/coil states"
            elif relative.endswith("inter_contact_frame_arrays.npz"):
                for key in ("pair_counts", "engaged_copy_counts", "direct_pair_counts",
                            "global_direct_pair_counts"):
                    if data[key].dtype.kind not in "iu" or np.any(data[key] < 0):
                        return False, f"{key} must contain nonnegative integer counts"
            elif relative.endswith("intramolecular_contact_counts.npz"):
                for key in ("event_counts", "denominators"):
                    if data[key].dtype.kind not in "iu" or np.any(data[key] < 0):
                        return False, f"{key} must contain nonnegative integer counts"
        return True, "valid core target"
    except Exception as error:
        return False, f"unreadable core cache: {type(error).__name__}: {error}"
