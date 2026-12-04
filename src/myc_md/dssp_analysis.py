"""DSSP calculation and basic summaries extracted from the 1.8 worker."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def tracked_final_cluster_propensity(dssp_codes: np.ndarray,
                                     tracked_final_cluster_molecule_sets,
                                     secondary_structure_frames: np.ndarray,
                                     frame_times_ns) -> pd.DataFrame:
    """DSSP H/E/coil through time for molecules in the four final clusters."""
    tracked_dssp_records = []
    for rank, member_set in enumerate(tracked_final_cluster_molecule_sets, start=1):
        members = np.asarray(sorted(member_set), dtype=int)
        for dssp_frame_index, frame in enumerate(secondary_structure_frames):
            selected = dssp_codes[members, dssp_frame_index, :]
            tracked_dssp_records.append({
                "Final cluster rank": rank,
                "Final cluster size": len(members),
                "Frame": int(frame),
                "Time (ns)": frame_times_ns[dssp_frame_index],
                "Helix propensity (%)": 100.0 * np.mean(selected == "H"),
                "Beta propensity (%)": 100.0 * np.mean(selected == "E"),
                "Coil propensity (%)": 100.0 * np.mean(selected == "-"),
            })
    return pd.DataFrame(tracked_dssp_records)


def load_or_calculate_codes(molecule_groups, frames: np.ndarray, residues: int,
                            checkpoint: Path, molecule_checkpoint_dir: Path,
                            *, load_existing: bool = True, progress=None) -> np.ndarray:
    """Preserve the worker's whole-cache and molecule-wise checkpoint policy."""
    frames = np.asarray(frames)
    checkpoint = Path(checkpoint)
    molecule_checkpoint_dir = Path(molecule_checkpoint_dir)
    molecule_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    molecules = len(molecule_groups)
    expected_shape = (molecules, len(frames), residues)
    codes = None
    if load_existing and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as cached:
            if np.array_equal(cached["frames"], frames) and cached["codes"].shape == expected_shape:
                codes = cached["codes"].astype("U1")
                print(f"Loaded complete DSSP checkpoint: {checkpoint}")
            else:
                warnings.warn("The complete DSSP checkpoint does not match this run and will be rebuilt.")
    if codes is not None:
        return codes

    codes = np.empty(expected_shape, dtype="U1")
    iterator = range(molecules)
    if progress is not None:
        iterator = progress(iterator, desc="DSSP by molecule")
    for molecule_index in iterator:
        molecule_checkpoint = molecule_checkpoint_dir / f"molecule_{molecule_index:04d}.npz"
        loaded_molecule_checkpoint = False
        if load_existing and molecule_checkpoint.exists():
            with np.load(molecule_checkpoint, allow_pickle=False) as cached_molecule:
                if (np.array_equal(cached_molecule["frames"], frames)
                        and cached_molecule["codes"].shape == (len(frames), residues)):
                    codes[molecule_index] = cached_molecule["codes"].astype("U1")
                    loaded_molecule_checkpoint = True
        if not loaded_molecule_checkpoint:
            from MDAnalysis.analysis import dssp

            # Full capped molecule: DSSP ignores AMN/CBX and returns biological residues.
            result = dssp.DSSP(molecule_groups[molecule_index], guess_hydrogens=True).run(
                frames=frames.tolist()
            )
            molecule_codes = np.asarray(result.results.dssp).astype("U1")
            if molecule_codes.shape != (len(frames), residues):
                raise ValueError(
                    f"Unexpected DSSP shape for molecule {molecule_index + 1}: "
                    f"{molecule_codes.shape}; expected ({len(frames)}, {residues})."
                )
            molecule_codes[~np.isin(molecule_codes, ["H", "E"])] = "-"
            codes[molecule_index] = molecule_codes
            np.savez_compressed(molecule_checkpoint, frames=frames, codes=molecule_codes)
    np.savez_compressed(checkpoint, frames=frames, codes=codes)
    print(f"Saved complete DSSP checkpoint: {checkpoint}")
    return codes


def dssp_summary_tables(dssp_codes: np.ndarray, frames: np.ndarray,
                        retained_frame_interval_ns: float, late_window_start_ns: float,
                        dssp_monomer_mask: np.ndarray, dssp_clustered_mask: np.ndarray,
                        residue_positions: np.ndarray, residue_labels: np.ndarray
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Preserve the worker's five populations and time/per-residue percentages."""
    number_of_molecules = dssp_codes.shape[0]
    number_of_biological_residues = dssp_codes.shape[2]
    dssp_population_masks = {
        "All MYC copies": np.ones_like(dssp_clustered_mask, dtype=bool),
        "COG monomers": dssp_monomer_mask,
        "Non-monomer COG clusters": dssp_clustered_mask,
    }
    late_frame_selector = np.asarray(
        [float(int(frame)) * retained_frame_interval_ns >= late_window_start_ns
         for frame in frames], dtype=bool,
    )
    late_mask = np.broadcast_to(late_frame_selector[None, :], dssp_clustered_mask.shape)
    dssp_population_masks[f"Monomers, ≥{late_window_start_ns:g} ns"] = dssp_monomer_mask & late_mask
    dssp_population_masks[f"Clusters, ≥{late_window_start_ns:g} ns"] = dssp_clustered_mask & late_mask

    dssp_overall_records = []
    dssp_residue_records = []
    for population_name, mask in dssp_population_masks.items():
        selected = dssp_codes[mask]
        if selected.size == 0:
            continue
        dssp_overall_records.append({
            "Population": population_name,
            "Molecule-frame observations": int(selected.shape[0]),
            "Helix propensity (%)": 100.0 * np.mean(selected == "H"),
            "Beta propensity (%)": 100.0 * np.mean(selected == "E"),
            "Coil propensity (%)": 100.0 * np.mean(selected == "-"),
        })
        for residue_index in range(number_of_biological_residues):
            column = selected[:, residue_index]
            dssp_residue_records.append({
                "Population": population_name,
                "Residue index": residue_index,
                "Residue position": int(residue_positions[residue_index]),
                "Residue": residue_labels[residue_index],
                "Helix propensity (%)": 100.0 * np.mean(column == "H"),
                "Beta propensity (%)": 100.0 * np.mean(column == "E"),
                "Coil propensity (%)": 100.0 * np.mean(column == "-"),
                "Molecule-frame observations": int(len(column)),
            })
    overall = pd.DataFrame(dssp_overall_records)
    residue = pd.DataFrame(dssp_residue_records)

    dssp_time_records = []
    for dssp_frame_index, frame in enumerate(frames):
        for population_name, frame_mask in {
            "All MYC copies": np.ones(number_of_molecules, dtype=bool),
            "COG monomers": dssp_monomer_mask[:, dssp_frame_index],
            "Non-monomer COG clusters": dssp_clustered_mask[:, dssp_frame_index],
        }.items():
            selected = dssp_codes[frame_mask, dssp_frame_index, :]
            if selected.size == 0:
                continue
            dssp_time_records.append({
                "Frame": int(frame),
                "Time (ns)": float(int(frame)) * retained_frame_interval_ns,
                "Population": population_name,
                "Molecules": int(selected.shape[0]),
                "Helix propensity (%)": 100.0 * np.mean(selected == "H"),
                "Beta propensity (%)": 100.0 * np.mean(selected == "E"),
                "Coil propensity (%)": 100.0 * np.mean(selected == "-"),
            })
    through_time = pd.DataFrame(dssp_time_records)
    return overall, residue, through_time


def exact_cluster_size_tables(dssp_codes: np.ndarray, secondary_structure_frames: np.ndarray,
                              dssp_cluster_sizes: np.ndarray, dssp_cluster_labels: np.ndarray,
                              retained_frame_interval_ns: float):
    """Preserve molecule-weighted and assembly-weighted exact-size summaries."""
    number_of_molecules = dssp_codes.shape[0]
    chain_helix_fraction = np.mean(dssp_codes == "H", axis=2)
    chain_beta_fraction = np.mean(dssp_codes == "E", axis=2)
    chain_coil_fraction = np.mean(dssp_codes == "-", axis=2)

    molecule_index_grid = np.repeat(
        np.arange(number_of_molecules, dtype=int),
        len(secondary_structure_frames),
    )
    frame_grid = np.tile(
        np.asarray(secondary_structure_frames, dtype=int),
        number_of_molecules,
    )

    dssp_cluster_size_observation_df = pd.DataFrame(
        {
            "Molecule index": molecule_index_grid,
            "Frame": frame_grid,
            "Time (ns)": [float(int(frame)) * retained_frame_interval_ns for frame in frame_grid],
            "Cluster size": dssp_cluster_sizes.ravel().astype(int),
            "Helix propensity (%)": 100.0 * chain_helix_fraction.ravel(),
            "Beta propensity (%)": 100.0 * chain_beta_fraction.ravel(),
            "Coil propensity (%)": 100.0 * chain_coil_fraction.ravel(),
        }
    )

    assembly_records = []
    for dssp_frame_index, frame in enumerate(secondary_structure_frames):
        labels = dssp_cluster_labels[:, dssp_frame_index]
        for cluster_label in np.unique(labels):
            members = np.flatnonzero(labels == cluster_label)
            assembly_records.append(
                {
                    "Frame": int(frame),
                    "Time (ns)": float(int(frame)) * retained_frame_interval_ns,
                    "COG cluster label": int(cluster_label),
                    "Cluster size": int(len(members)),
                    "Helix propensity (%)": float(
                        100.0 * np.mean(chain_helix_fraction[members, dssp_frame_index])
                    ),
                    "Beta propensity (%)": float(
                        100.0 * np.mean(chain_beta_fraction[members, dssp_frame_index])
                    ),
                    "Coil propensity (%)": float(
                        100.0 * np.mean(chain_coil_fraction[members, dssp_frame_index])
                    ),
                }
            )
    dssp_cluster_frame_observation_df = pd.DataFrame(assembly_records)

    def summarise_cluster_size_propensity(dataframe, observation_column_name):
        records = []
        for cluster_size, group in dataframe.groupby("Cluster size", sort=True):
            record = {
                "Cluster size": int(cluster_size),
                observation_column_name: int(len(group)),
            }
            for structure in ("Helix", "Beta", "Coil"):
                values = group[f"{structure} propensity (%)"].to_numpy(dtype=float)
                record[f"mean_{structure.lower()}_propensity_percent"] = float(
                    np.mean(values)
                )
                record[f"median_{structure.lower()}_propensity_percent"] = float(
                    np.median(values)
                )
                record[f"SD_{structure.lower()}_propensity_percent"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
                )
                record[f"SEM_{structure.lower()}_propensity_percent"] = (
                    float(np.std(values, ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1
                    else np.nan
                )
            records.append(record)
        return pd.DataFrame(records).sort_values("Cluster size").reset_index(drop=True)

    secondary_structure_by_cluster_size_molecule_weighted_df = (
        summarise_cluster_size_propensity(
            dssp_cluster_size_observation_df,
            "molecule_frame_observations",
        )
    )
    secondary_structure_by_cluster_size_assembly_weighted_df = (
        summarise_cluster_size_propensity(
            dssp_cluster_frame_observation_df,
            "cluster_frame_observations",
        )
    )
    return (dssp_cluster_size_observation_df, dssp_cluster_frame_observation_df,
            secondary_structure_by_cluster_size_molecule_weighted_df,
            secondary_structure_by_cluster_size_assembly_weighted_df)


def binned_cluster_size_tables(dssp_cluster_size_observation_df: pd.DataFrame,
                               dssp_cluster_frame_observation_df: pd.DataFrame,
                               dssp_codes: np.ndarray, dssp_cluster_sizes: np.ndarray,
                               dssp_cluster_size_bins, dssp_cluster_size_bin_labels,
                               residue_positions: np.ndarray, residue_labels: np.ndarray):
    """Preserve size-bin boundaries, weighting and per-residue propensities."""
    number_of_biological_residues = len(residue_positions)
    # Binned summaries are more stable when exact sizes are sparsely sampled.
    molecule_binned = dssp_cluster_size_observation_df.copy()
    assembly_binned = dssp_cluster_frame_observation_df.copy()
    for dataframe in (molecule_binned, assembly_binned):
        dataframe["Cluster-size bin"] = pd.cut(
            dataframe["Cluster size"],
            bins=dssp_cluster_size_bins,
            labels=dssp_cluster_size_bin_labels,
            include_lowest=True,
            right=True,
        )

    def summarise_bins(dataframe, observation_name):
        return (
            dataframe.groupby("Cluster-size bin", observed=True, as_index=False)
            .agg(
                **{
                    observation_name: ("Cluster size", "size"),
                    "minimum_cluster_size": ("Cluster size", "min"),
                    "maximum_cluster_size": ("Cluster size", "max"),
                    "helix_propensity_percent": ("Helix propensity (%)", "mean"),
                    "beta_propensity_percent": ("Beta propensity (%)", "mean"),
                    "coil_propensity_percent": ("Coil propensity (%)", "mean"),
                }
            )
        )

    secondary_structure_by_cluster_size_bin_df = summarise_bins(
        molecule_binned,
        "molecule_frame_observations",
    )
    secondary_structure_by_cluster_size_bin_assembly_weighted_df = summarise_bins(
        assembly_binned,
        "cluster_frame_observations",
    )

    # Per-residue helix and beta propensities in molecule-weighted size bins.
    per_residue_bin_records = []
    flattened_sizes = dssp_cluster_sizes.ravel()
    flattened_codes = dssp_codes.reshape(-1, number_of_biological_residues)
    size_bins = pd.cut(
        flattened_sizes,
        bins=dssp_cluster_size_bins,
        labels=dssp_cluster_size_bin_labels,
        include_lowest=True,
        right=True,
    )
    for bin_label in dssp_cluster_size_bin_labels:
        mask = np.asarray(size_bins == bin_label)
        selected = flattened_codes[mask]
        if selected.size == 0:
            continue
        for residue_index in range(number_of_biological_residues):
            column = selected[:, residue_index]
            per_residue_bin_records.append(
                {
                    "Cluster-size bin": bin_label,
                    "Residue index": residue_index,
                    "Residue position": int(residue_positions[residue_index]),
                    "Residue": residue_labels[residue_index],
                    "Helix propensity (%)": 100.0 * np.mean(column == "H"),
                    "Beta propensity (%)": 100.0 * np.mean(column == "E"),
                    "Observations": int(len(column)),
                }
            )

    dssp_residue_by_cluster_size_bin_df = pd.DataFrame(per_residue_bin_records)
    return (secondary_structure_by_cluster_size_bin_df,
            secondary_structure_by_cluster_size_bin_assembly_weighted_df,
            dssp_residue_by_cluster_size_bin_df)
