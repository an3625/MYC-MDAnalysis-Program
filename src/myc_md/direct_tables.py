"""Rebuild one established 1.8 table from validated caches without notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .clustering import cluster_summary_tables
from .contact_metrics import (build_inter_contact_metrics,
                              build_intra_contact_metrics,
                              intra_monomer_clustered_comparison)
from .dssp_analysis import dssp_summary_tables, exact_cluster_size_tables
from .rg import cluster_rg_tables


COG = "cache/pbc_molecule_cogs.npz"
CLUSTER = "cache/cog_cluster_assignments.npz"
RG = "cache/cluster_and_chain_rg.npz"
DSSP = "cache/dssp_codes_step_1.npz"
INTER = "cache/inter_contact_frame_arrays.npz"
INTRA = "cache/intramolecular_contact_counts.npz"

TABLE_DEPENDENCIES = {
    "tables/biological_residue_mapping.csv": (),
    "tables/pbc_molecule_cogs.csv": (COG,),
    "tables/cog_cluster_metrics_by_frame.csv": (CLUSTER,),
    "tables/cluster_rg_against_size.csv": (COG, CLUSTER, RG),
    "tables/cluster_rg_size_summary.csv": (COG, CLUSTER, RG),
    "tables/single_chain_rg_by_population.csv": (COG, CLUSTER, RG),
    "tables/dssp_population_summary.csv": (CLUSTER, DSSP),
    "tables/dssp_per_residue_propensity.csv": (CLUSTER, DSSP),
    "tables/dssp_propensity_against_exact_cluster_size_assembly_weighted.csv": (CLUSTER, DSSP),
    "tables/inter_residue_pair_persistence_breadth_frequency.csv": (CLUSTER, INTER),
    "tables/inter_per_residue_copy_frame_occupancy.csv": (CLUSTER, INTER),
    "tables/inter_contact_matrices.npz": (CLUSTER, INTER),
    "tables/intramolecular_residue_pair_occupancy.csv": (INTRA,),
    "tables/intramolecular_monomer_clustered_comparison.csv": (INTRA,),
}


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HSD": "H", "HSE": "H", "HSP": "H",
}


def _residue_coordinates(manifest: dict):
    start, end = manifest["construct_start_residue"], manifest["construct_end_residue"]
    positions = np.arange(start, end + 1, dtype=int)
    sequence = manifest["biological_sequence"]
    if len(sequence) != len(positions):
        raise ValueError("Manifest biological sequence length differs from construct")
    labels = np.asarray([f"{letter}{position}" for letter, position in zip(sequence, positions)])
    return positions, labels


def _cluster_population(labels_by_frame: np.ndarray, selected_frame_indices: np.ndarray):
    selected_cluster_count = np.zeros(len(selected_frame_indices), dtype=np.int32)
    selected_molecule_count = np.zeros(len(selected_frame_indices), dtype=np.int32)
    eligible_pairs = np.zeros(len(selected_frame_indices), dtype=np.int64)
    for contact_index, frame_index in enumerate(selected_frame_indices):
        sizes = np.bincount(labels_by_frame[frame_index])
        selected_sizes = sizes[sizes >= 2]
        selected_cluster_count[contact_index] = len(selected_sizes)
        selected_molecule_count[contact_index] = int(selected_sizes.sum()) if len(selected_sizes) else 0
        eligible_pairs[contact_index] = int(sum(int(size) * (int(size) - 1) // 2
                                                for size in selected_sizes))
    return selected_cluster_count, selected_molecule_count, eligible_pairs


def _mapping_from_pdb(pdb_path: Path, manifest: dict) -> pd.DataFrame:
    import MDAnalysis as mda

    universe = mda.Universe(str(pdb_path))
    molecules = int(manifest["number_of_molecules"])
    if universe.residues.n_residues % molecules != 0:
        raise ValueError("PDB residues cannot be divided among molecule copies")
    topology_residues = universe.residues.n_residues // molecules
    caps = set(manifest["terminal_caps_excluded"])
    expected = manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1
    reference = universe.residues[:topology_residues]
    reference_names = [name for name in reference.resnames if name not in caps]
    if len(reference_names) != expected:
        raise ValueError("PDB biological residue count differs from manifest")
    for molecule_index in range(1, molecules):
        first = molecule_index * topology_residues
        names = [name for name in universe.residues[first:first + topology_residues].resnames
                 if name not in caps]
        if names != reference_names:
            raise ValueError(f"Biological sequence mismatch in molecule {molecule_index + 1}")
    letters = np.asarray([THREE_TO_ONE.get(name, "X") for name in reference_names])
    if "".join(letters.tolist()) != manifest["biological_sequence"]:
        raise ValueError("PDB sequence differs from saved manifest")
    positions = np.arange(manifest["construct_start_residue"],
                          manifest["construct_end_residue"] + 1, dtype=int)
    labels = np.asarray([f"{letter}{position}" for letter, position in zip(letters, positions)])
    return pd.DataFrame({
        "Local index": np.arange(expected),
        "MYC residue position": positions,
        "Residue name": reference_names,
        "One-letter code": letters,
        "Display label": labels,
    })


def generate_table(root: Path, manifest: dict, target: str, destination: Path,
                   *, pdb_path: Path | None = None) -> None:
    """Write exactly one requested table or contact-matrix NPZ to a scratch path."""
    if target not in TABLE_DEPENDENCIES:
        raise ValueError(f"Unsupported direct table target: {target}")
    root = Path(root)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(manifest["analysis_frames"], dtype=int)
    interval = float(manifest["retained_frame_interval_ns"])
    molecules = int(manifest["number_of_molecules"])
    positions, labels = _residue_coordinates(manifest)
    molecule_ids = [f"Molecule_{index + 1}" for index in range(molecules)]
    frame_times = [float(int(frame)) * interval for frame in frames]

    if target == "tables/biological_residue_mapping.csv":
        if pdb_path is None:
            raise ValueError("PDB path required for biological residue mapping")
        table = _mapping_from_pdb(Path(pdb_path), manifest)
    elif target == "tables/pbc_molecule_cogs.csv":
        with np.load(root / COG, allow_pickle=False) as cached:
            cog_coordinates = cached["cogs"]
        records = []
        for local_frame_index, frame in enumerate(frames):
            for molecule_index, molecule_id in enumerate(molecule_ids):
                x, y, z = cog_coordinates[local_frame_index, molecule_index]
                records.append({
                    "Frame": int(frame), "Time (ns)": frame_times[local_frame_index],
                    "Molecule index": molecule_index, "Molecule ID": molecule_id,
                    "COG x (Å)": float(x), "COG y (Å)": float(y), "COG z (Å)": float(z),
                })
        table = pd.DataFrame(records)
    elif target == "tables/cog_cluster_metrics_by_frame.csv":
        with np.load(root / CLUSTER, allow_pickle=False) as cached:
            label_array = cached["labels"].astype(int)
        table = cluster_summary_tables(frames, frame_times, molecule_ids,
                                       label_array, molecules)[2]
    elif target in {
        "tables/cluster_rg_against_size.csv", "tables/cluster_rg_size_summary.csv",
        "tables/single_chain_rg_by_population.csv",
    }:
        with (np.load(root / COG, allow_pickle=False) as cogs,
              np.load(root / CLUSTER, allow_pickle=False) as clusters,
              np.load(root / RG, allow_pickle=False) as radii):
            tables = cluster_rg_tables(
                frames, frame_times, clusters["labels"].astype(int), cogs["cogs"],
                cogs["box_dimensions"], radii["chain_rg"],
                clusters["size_by_molecule"].astype(int),
            )
        index = {
            "tables/cluster_rg_against_size.csv": 0,
            "tables/cluster_rg_size_summary.csv": 1,
            "tables/single_chain_rg_by_population.csv": 2,
        }[target]
        table = tables[index]
    elif target in {
        "tables/dssp_population_summary.csv", "tables/dssp_per_residue_propensity.csv",
        "tables/dssp_propensity_against_exact_cluster_size_assembly_weighted.csv",
    }:
        with (np.load(root / CLUSTER, allow_pickle=False) as clusters,
              np.load(root / DSSP, allow_pickle=False) as dssp):
            dssp_frames, codes = dssp["frames"], dssp["codes"]
            lookup = {int(frame): index for index, frame in enumerate(frames)}
            indices = np.asarray([lookup[int(frame)] for frame in dssp_frames], dtype=int)
            sizes = clusters["size_by_molecule"][indices].T
            cluster_labels = clusters["labels"][indices].T
        if target.endswith("exact_cluster_size_assembly_weighted.csv"):
            table = exact_cluster_size_tables(codes, dssp_frames, sizes,
                                              cluster_labels, interval)[3]
        else:
            population, residue, _ = dssp_summary_tables(
                codes, dssp_frames, interval, float(manifest["late_window_start_ns"]),
                sizes == 1, sizes >= 2, positions, labels,
            )
            table = (population if target.endswith("dssp_population_summary.csv") else residue)
    elif target in {
        "tables/inter_residue_pair_persistence_breadth_frequency.csv",
        "tables/inter_per_residue_copy_frame_occupancy.csv",
        "tables/inter_contact_matrices.npz",
    }:
        with (np.load(root / CLUSTER, allow_pickle=False) as clusters,
              np.load(root / INTER, allow_pickle=False) as contact):
            contact_frames = contact["frames"]
            lookup = {int(frame): index for index, frame in enumerate(frames)}
            indices = np.asarray([lookup[int(frame)] for frame in contact_frames], dtype=int)
            _, selected_molecules, eligible_pairs = _cluster_population(
                clusters["labels"].astype(int), indices,
            )
            cutoffs = contact["cutoffs"]
            metrics = build_inter_contact_metrics(
                cutoffs, contact_frames, contact["pair_counts"],
                contact["engaged_copy_counts"], contact["direct_pair_counts"],
                contact["global_direct_pair_counts"], eligible_pairs,
                selected_molecules, positions, labels, interval,
            )
        if target.endswith("inter_contact_matrices.npz"):
            export = {"residue_positions": positions}
            for cutoff in cutoffs:
                suffix = f"{cutoff:g}A".replace(".", "p")
                export[f"persistence_{suffix}"] = metrics[0][float(cutoff)]
                export[f"breadth_{suffix}"] = metrics[1][float(cutoff)]
                export[f"pooled_frequency_{suffix}"] = metrics[2][float(cutoff)]
            np.savez_compressed(destination, **export)
            return
        table = metrics[5 if target.endswith("inter_residue_pair_persistence_breadth_frequency.csv") else 6]
    elif target in {
        "tables/intramolecular_residue_pair_occupancy.csv",
        "tables/intramolecular_monomer_clustered_comparison.csv",
    }:
        with np.load(root / INTRA, allow_pickle=False) as cached:
            _, pair_table, _ = build_intra_contact_metrics(
                cached["cutoffs"],
                ["All MYC copies", "COG monomers", "Non-monomer COG clusters"],
                cached["event_counts"], cached["denominators"], labels,
            )
        if target.endswith("intramolecular_monomer_clustered_comparison.csv"):
            table = intra_monomer_clustered_comparison(
                pair_table, manifest["contact_primary_cutoff_A"],
                manifest["intra_near_diagonal_mask"],
            )
        else:
            table = pair_table
    else:
        raise AssertionError(target)
    table.to_csv(destination, index=False)
