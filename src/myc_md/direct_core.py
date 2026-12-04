"""Rebuild one 1.8 core cache with extracted modules and saved witness tables."""

from pathlib import Path

import numpy as np

from .clustering import cluster_cog_frames, cluster_summary_tables
from .contacts import (load_or_calculate_inter_contacts,
                       load_or_calculate_intra_contacts,
                       prepare_contact_population)
from .direct_tables import (CLUSTER, COG, DSSP, INTER, INTRA, RG,
                            generate_table)
from .dssp_analysis import load_or_calculate_codes
from .geometry import molecule_cogs_from_raw_positions
from .lcp import ca_indices_from_universe
from .rg import chain_rg_frame


CORE_DEPENDENCIES = {
    COG: (),
    CLUSTER: (COG,),
    RG: (COG, CLUSTER),
    DSSP: (CLUSTER,),
    INTER: (COG, CLUSTER),
    INTRA: (COG, CLUSTER),
}


def _box_dimensions(ts, manual_dimensions):
    dimensions = None if ts.dimensions is None else np.asarray(ts.dimensions, dtype=float)
    valid = (dimensions is not None and dimensions.shape == (6,)
             and np.all(np.isfinite(dimensions)) and np.all(dimensions[:3] > 0))
    return dimensions if valid else manual_dimensions.astype(float)


def _molecule_groups(universe, manifest):
    molecules = int(manifest["number_of_molecules"])
    residues = universe.residues
    if residues.n_residues % molecules:
        raise ValueError("Topology residue count is not divisible by molecule count")
    per_molecule = residues.n_residues // molecules
    caps = set(manifest["terminal_caps_excluded"])
    biological_count = manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1
    groups, biological = [], []
    for molecule_index in range(molecules):
        group = residues[molecule_index * per_molecule:(molecule_index + 1) * per_molecule]
        uncapped = group[np.asarray([name not in caps for name in group.resnames], dtype=bool)]
        if len(uncapped) != biological_count:
            raise ValueError(f"Molecule {molecule_index + 1} biological residue count differs")
        groups.append(group.atoms)
        biological.append(uncapped)
    return groups, biological


def _contact_frames(root: Path, target: str, analysis_frames: np.ndarray) -> np.ndarray:
    sibling = INTRA if target == INTER else INTER
    sibling_path = root / sibling
    if sibling_path.is_file():
        with np.load(sibling_path, allow_pickle=False) as cached:
            return cached["frames"]
    return analysis_frames


def rebuild_core_cache(root: Path, manifest: dict, target: str,
                       pdb_path: Path | None, dcd_path: Path | None) -> None:
    """Write only the requested cache in an isolated output root.

    Established batch settings are PBC on, orthorhombic fallback angles 90°,
    DBSCAN min_samples=1, and DSSP/contact selection from saved frame lists.
    """
    root = Path(root)
    frames = np.asarray(manifest["analysis_frames"], dtype=int)
    molecules = int(manifest["number_of_molecules"])
    residues = int(manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1)
    manual = np.asarray([*manifest["manual_box_lengths_A"], 90.0, 90.0, 90.0], dtype=np.float32)
    checkpoint = root / target
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if target == CLUSTER:
        with np.load(root / COG, allow_pickle=False) as cached:
            labels, sizes = cluster_cog_frames(
                cached["cogs"], cached["box_dimensions"],
                float(manifest["cog_cluster_cutoff_A"]), 1,
                use_periodic_boundaries=True,
            )
        np.savez_compressed(checkpoint, frames=frames, labels=labels,
                            size_by_molecule=sizes)
        return

    if pdb_path is None or dcd_path is None:
        raise ValueError("Raw PDB and DCD are required for this core cache")
    import MDAnalysis as mda
    universe = mda.Universe(str(pdb_path), str(dcd_path))
    if len(universe.trajectory) != int(manifest["trajectory_frames"]):
        raise ValueError("Raw trajectory frame count differs from saved manifest")
    molecule_groups, biological = _molecule_groups(universe, manifest)

    if target == COG:
        atom_indices = np.stack([np.asarray(group.indices, dtype=int)
                                 for group in molecule_groups], axis=0)
        if len(set(group.n_atoms for group in molecule_groups)) != 1:
            raise ValueError("Molecule copies have different HyRes site counts")
        cogs = np.zeros((len(frames), molecules, 3), dtype=np.float32)
        boxes = np.zeros((len(frames), 6), dtype=np.float32)
        for local_index, frame in enumerate(frames):
            universe.trajectory[int(frame)]
            dimensions = _box_dimensions(universe.trajectory.ts, manual)
            boxes[local_index] = dimensions
            raw = np.asarray(universe.atoms.positions[atom_indices], dtype=np.float32)
            cogs[local_index] = molecule_cogs_from_raw_positions(
                raw, dimensions[:3], use_periodic_boundaries=True,
            )
        np.savez_compressed(checkpoint, frames=frames, cogs=cogs,
                            box_dimensions=boxes,
                            molecule_sites=np.array(atom_indices.shape[1], dtype=np.int32))
    elif target == RG:
        ca_indices = ca_indices_from_universe(universe, molecules, residues)
        radii = np.zeros((len(frames), molecules), dtype=np.float32)
        for local_index, frame in enumerate(frames):
            universe.trajectory[int(frame)]
            raw = np.asarray(universe.atoms.positions[ca_indices], dtype=float)
            lengths = _box_dimensions(universe.trajectory.ts, manual)[:3]
            radii[local_index] = chain_rg_frame(raw, lengths,
                                                use_periodic_boundaries=True)
        np.savez_compressed(checkpoint, frames=frames, chain_rg=radii)
    elif target == DSSP:
        # Reuse molecule checkpoints if they match; otherwise the extracted
        # module recomputes only the missing molecules from the raw trajectory.
        molecule_dir = root / "cache/dssp_molecule_checkpoints_step_1"
        saved_through_time = root / "tables/dssp_propensity_through_time.csv"
        dssp_frames = frames
        if saved_through_time.is_file():
            import pandas as pd
            dssp_frames = np.sort(pd.read_csv(saved_through_time)["Frame"].unique())
        load_or_calculate_codes(molecule_groups, dssp_frames, residues, checkpoint,
                                molecule_dir, load_existing=True)
    elif target in (INTER, INTRA):
        contact_frames = _contact_frames(root, target, frames)
        with (np.load(root / CLUSTER, allow_pickle=False) as clusters,
              np.load(root / COG, allow_pickle=False) as cogs):
            prepared = prepare_contact_population(
                biological, set(manifest["contact_site_exclusion_names"]),
                frames, contact_frames, clusters["labels"],
                clusters["size_by_molecule"], cogs["box_dimensions"],
                manifest["contact_population"], residues,
                manifest["contact_cutoffs_A"],
            )
        (site_indices, site_molecule, site_residue, cluster_labels,
         cluster_sizes, boxes, *_) = prepared
        if target == INTER:
            load_or_calculate_inter_contacts(
                universe, contact_frames, manifest["contact_cutoffs_A"],
                residues, molecules, site_indices, site_molecule, site_residue,
                cluster_labels, boxes, checkpoint,
                use_periodic_boundaries=True, load_existing=False,
            )
        else:
            load_or_calculate_intra_contacts(
                universe, contact_frames, manifest["contact_cutoffs_A"],
                residues, molecules, site_indices, site_molecule, site_residue,
                cluster_sizes, boxes, checkpoint,
                use_periodic_boundaries=True, load_existing=False,
            )
    else:
        raise ValueError(f"Unsupported core target: {target}")
    universe.trajectory.close()


def rebuild_witness_tables(root: Path, manifest: dict, core_target: str,
                           witness_names: tuple[str, ...]) -> None:
    """Build saved numerical witnesses from the newly written cache."""
    root = Path(root)
    frames = np.asarray(manifest["analysis_frames"], dtype=int)
    interval = float(manifest["retained_frame_interval_ns"])
    molecules = int(manifest["number_of_molecules"])
    if core_target == CLUSTER:
        with np.load(root / CLUSTER, allow_pickle=False) as cached:
            labels = cached["labels"].astype(int)
        names = [f"Molecule_{i + 1}" for i in range(molecules)]
        copy_table, _, metric_table = cluster_summary_tables(
            frames, [float(int(frame)) * interval for frame in frames],
            names, labels, molecules,
        )
        copy_table.to_csv(root / "tables/molecule_cog_cluster_assignments.csv", index=False)
        metric_table.to_csv(root / "tables/cog_cluster_metrics_by_frame.csv", index=False)
        return
    for name in witness_names:
        generate_table(root, manifest, name, root / name)
