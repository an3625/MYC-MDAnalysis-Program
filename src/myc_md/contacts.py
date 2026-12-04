"""Frame-level contact searches extracted from the validated 1.8 worker.

The original cutoff comparisons, periodic boxes, population selection,
deduplication keys, count dtypes and cache contents are retained.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def prepare_contact_population(biological_residues_by_molecule,
                               contact_site_exclusion_names,
                               analysis_frames, contact_frames,
                               cluster_labels_by_frame,
                               cluster_size_by_frame_molecule,
                               box_dimensions_by_analysis_frame,
                               contact_population, number_of_biological_residues,
                               contact_cutoffs_A):
    """Original heavy-site mapping and current COG contact population."""
    contact_site_indices_list = []
    contact_site_molecule_list = []
    contact_site_residue_list = []
    contact_sites_per_molecule = []
    for molecule_index, residues in enumerate(biological_residues_by_molecule):
        molecule_count = 0
        for residue_index, residue in enumerate(residues):
            names = np.asarray(residue.atoms.names)
            keep = ~np.isin(names, list(contact_site_exclusion_names))
            indices = np.asarray(residue.atoms.indices[keep], dtype=int)
            contact_site_indices_list.append(indices)
            contact_site_molecule_list.append(np.full(len(indices), molecule_index, dtype=np.int32))
            contact_site_residue_list.append(np.full(len(indices), residue_index, dtype=np.int32))
            molecule_count += len(indices)
        contact_sites_per_molecule.append(molecule_count)
    contact_site_indices = np.concatenate(contact_site_indices_list)
    contact_site_molecule = np.concatenate(contact_site_molecule_list)
    contact_site_residue = np.concatenate(contact_site_residue_list)
    if len(set(contact_sites_per_molecule)) != 1:
        raise ValueError(
            "Molecule copies do not contain the same number of retained contact sites: "
            f"{sorted(set(contact_sites_per_molecule))}"
        )
    analysis_frame_lookup = {int(frame): index for index, frame in enumerate(analysis_frames)}
    contact_analysis_indices = np.asarray(
        [analysis_frame_lookup[int(frame)] for frame in contact_frames], dtype=int
    )
    contact_cluster_labels = cluster_labels_by_frame[contact_analysis_indices]
    contact_cluster_sizes_by_molecule = cluster_size_by_frame_molecule[contact_analysis_indices]
    contact_box_dimensions = box_dimensions_by_analysis_frame[contact_analysis_indices]
    contact_selected_cluster_count_per_frame = np.zeros(len(contact_frames), dtype=np.int32)
    contact_selected_molecule_count_per_frame = np.zeros(len(contact_frames), dtype=np.int32)
    contact_eligible_pairs_per_frame = np.zeros(len(contact_frames), dtype=np.int64)
    contact_has_selected_population_per_frame = np.zeros(len(contact_frames), dtype=bool)
    for frame_index in range(len(contact_frames)):
        labels = contact_cluster_labels[frame_index]
        sizes = np.bincount(labels)
        selected_sizes = sizes[sizes >= 2]
        contact_selected_cluster_count_per_frame[frame_index] = len(selected_sizes)
        contact_selected_molecule_count_per_frame[frame_index] = (
            int(selected_sizes.sum()) if len(selected_sizes) else 0
        )
        contact_eligible_pairs_per_frame[frame_index] = int(
            sum(int(size) * (int(size) - 1) // 2 for size in selected_sizes)
        )
        contact_has_selected_population_per_frame[frame_index] = len(selected_sizes) > 0
    contact_preparation_summary_df = pd.DataFrame({
        "Property": [
            "Contact population", "Biological residues", "Retained sites per molecule",
            "Total retained sites", "Excluded site names", "Contact cutoffs (Å)",
            "Contact frames", "Frames with selected population",
            "Total eligible molecule pair-frames", "Total clustered molecule copy-frames",
        ],
        "Value": [
            contact_population, number_of_biological_residues,
            contact_sites_per_molecule[0], len(contact_site_indices),
            ", ".join(sorted(contact_site_exclusion_names)),
            ", ".join(f"{cutoff:g}" for cutoff in contact_cutoffs_A),
            len(contact_frames), int(contact_has_selected_population_per_frame.sum()),
            int(contact_eligible_pairs_per_frame.sum()),
            int(contact_selected_molecule_count_per_frame.sum()),
        ],
    })
    return (
        contact_site_indices, contact_site_molecule, contact_site_residue,
        contact_cluster_labels, contact_cluster_sizes_by_molecule, contact_box_dimensions,
        contact_selected_cluster_count_per_frame, contact_selected_molecule_count_per_frame,
        contact_eligible_pairs_per_frame, contact_has_selected_population_per_frame,
        contact_preparation_summary_df,
    )


def _matrix_from_upper_counts(upper_matrix: np.ndarray) -> np.ndarray:
    upper_matrix = np.asarray(upper_matrix)
    return upper_matrix + upper_matrix.T - np.diag(np.diag(upper_matrix))


def load_or_calculate_inter_contacts(
    universe, frames: np.ndarray, contact_cutoffs_A, residues: int, molecules: int,
    contact_site_indices: np.ndarray, contact_site_molecule: np.ndarray,
    contact_site_residue: np.ndarray, contact_cluster_labels: np.ndarray,
    contact_box_dimensions: np.ndarray, checkpoint: Path,
    *, use_periodic_boundaries: bool = True, load_existing: bool = True,
    progress=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return pair counts, engaged-copy counts and two direct-pair counts."""
    from MDAnalysis.lib.distances import self_capped_distance

    frames = np.asarray(frames)
    cutoffs = np.asarray(contact_cutoffs_A, dtype=float)
    number_of_cutoffs = len(cutoffs)
    maximum_cutoff = float(np.max(cutoffs))
    checkpoint = Path(checkpoint)

    def event_matrix_from_keys(keys: np.ndarray) -> np.ndarray:
        if len(keys) == 0:
            return np.zeros((residues, residues), dtype=np.int32)
        residue_j = keys % residues
        temporary = keys // residues
        residue_i = temporary % residues
        upper = np.bincount(
            residue_i * residues + residue_j, minlength=residues**2,
        ).reshape(residues, residues)
        return _matrix_from_upper_counts(upper.astype(np.int32))

    if load_existing and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as cached:
            expected_pair_shape = (number_of_cutoffs, len(frames), residues, residues)
            expected_copy_shape = (number_of_cutoffs, len(frames), residues)
            expected_direct_shape = (number_of_cutoffs, len(frames))
            checkpoint_matches = (
                np.array_equal(cached["frames"], frames)
                and np.allclose(cached["cutoffs"], cutoffs)
                and cached["pair_counts"].shape == expected_pair_shape
                and cached["engaged_copy_counts"].shape == expected_copy_shape
                and cached["direct_pair_counts"].shape == expected_direct_shape
                and cached["global_direct_pair_counts"].shape == expected_direct_shape
            )
            if not checkpoint_matches:
                raise ValueError(
                    "Inter-contact checkpoint frames, cutoffs, residue dimensions or "
                    "molecule-copy dimensions do not match this run. Delete the checkpoint "
                    "or use a distinct run_label/output directory."
                )
            result = (
                cached["pair_counts"].astype(np.int32),
                cached["engaged_copy_counts"].astype(np.int32),
                cached["direct_pair_counts"].astype(np.int32),
                cached["global_direct_pair_counts"].astype(np.int32),
            )
        print(f"Loaded intermolecular-contact checkpoint: {checkpoint}")
        return result

    pair_counts = np.zeros(
        (number_of_cutoffs, len(frames), residues, residues), dtype=np.int32,
    )
    engaged_copy_counts = np.zeros(
        (number_of_cutoffs, len(frames), residues), dtype=np.int32,
    )
    direct_pair_counts = np.zeros((number_of_cutoffs, len(frames)), dtype=np.int32)
    global_direct_pair_counts = np.zeros_like(direct_pair_counts)

    iterator = frames
    if progress is not None:
        iterator = progress(frames, desc="Inter-MYC heavy-site contacts")
    for contact_frame_index, frame in enumerate(iterator):
        universe.trajectory[int(frame)]
        positions = np.asarray(universe.atoms.positions[contact_site_indices], dtype=np.float32)
        dimensions = contact_box_dimensions[contact_frame_index] if use_periodic_boundaries else None
        pairs, distances = self_capped_distance(
            positions, max_cutoff=maximum_cutoff, box=dimensions,
            return_distances=True, method="nsgrid",
        )
        if len(pairs) == 0:
            continue
        first_site = pairs[:, 0]
        second_site = pairs[:, 1]
        first_molecule = contact_site_molecule[first_site]
        second_molecule = contact_site_molecule[second_site]
        inter_mask = first_molecule != second_molecule
        if not np.any(inter_mask):
            continue
        first_site = first_site[inter_mask]
        second_site = second_site[inter_mask]
        distances = distances[inter_mask]
        first_molecule = first_molecule[inter_mask]
        second_molecule = second_molecule[inter_mask]
        first_residue = contact_site_residue[first_site]
        second_residue = contact_site_residue[second_site]
        labels = contact_cluster_labels[contact_frame_index]
        sizes = np.bincount(labels)
        same_selected_cluster = (
            (labels[first_molecule] == labels[second_molecule])
            & (sizes[labels[first_molecule]] >= 2)
        )
        molecule_lo = np.minimum(first_molecule, second_molecule).astype(np.int64)
        molecule_hi = np.maximum(first_molecule, second_molecule).astype(np.int64)
        global_molecule_pair_key = molecule_lo * molecules + molecule_hi

        for cutoff_index, cutoff in enumerate(cutoffs):
            within_cutoff = distances <= cutoff
            global_direct_keys = np.unique(global_molecule_pair_key[within_cutoff])
            global_direct_pair_counts[cutoff_index, contact_frame_index] = len(global_direct_keys)
            selected = within_cutoff & same_selected_cluster
            if not np.any(selected):
                continue
            ma = first_molecule[selected]
            mb = second_molecule[selected]
            ra = first_residue[selected]
            rb = second_residue[selected]
            mol_lo = np.minimum(ma, mb).astype(np.int64)
            mol_hi = np.maximum(ma, mb).astype(np.int64)
            res_lo = np.minimum(ra, rb).astype(np.int64)
            res_hi = np.maximum(ra, rb).astype(np.int64)
            event_keys = (((mol_lo * molecules + mol_hi) * residues + res_lo)
                          * residues + res_hi)
            unique_event_keys = np.unique(event_keys)
            pair_counts[cutoff_index, contact_frame_index] = event_matrix_from_keys(unique_event_keys)
            direct_pair_keys = np.unique(mol_lo * molecules + mol_hi)
            direct_pair_counts[cutoff_index, contact_frame_index] = len(direct_pair_keys)
            engaged_keys = np.unique(np.concatenate([
                ma.astype(np.int64) * residues + ra,
                mb.astype(np.int64) * residues + rb,
            ]))
            engaged_residue_indices = engaged_keys % residues
            engaged_copy_counts[cutoff_index, contact_frame_index] = np.bincount(
                engaged_residue_indices, minlength=residues,
            ).astype(np.int32)

    np.savez_compressed(
        checkpoint, frames=frames, cutoffs=cutoffs, pair_counts=pair_counts,
        engaged_copy_counts=engaged_copy_counts,
        direct_pair_counts=direct_pair_counts,
        global_direct_pair_counts=global_direct_pair_counts,
    )
    return pair_counts, engaged_copy_counts, direct_pair_counts, global_direct_pair_counts


def load_or_calculate_intra_contacts(
    universe, frames: np.ndarray, contact_cutoffs_A, residues: int, molecules: int,
    contact_site_indices: np.ndarray, contact_site_molecule: np.ndarray,
    contact_site_residue: np.ndarray, contact_cluster_sizes_by_molecule: np.ndarray,
    contact_box_dimensions: np.ndarray, checkpoint: Path,
    *, use_periodic_boundaries: bool = True, load_existing: bool = True,
    progress=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the worker's intra-copy event counts and population denominators."""
    from MDAnalysis.lib.distances import self_capped_distance

    frames = np.asarray(frames)
    intra_cutoffs = np.asarray(contact_cutoffs_A, dtype=float)
    checkpoint = Path(checkpoint)
    intra_population_names = ["All MYC copies", "COG monomers", "Non-monomer COG clusters"]
    contact_site_indices_by_molecule = [
        contact_site_indices[contact_site_molecule == molecule_index]
        for molecule_index in range(molecules)
    ]
    contact_site_residue_by_molecule = [
        contact_site_residue[contact_site_molecule == molecule_index]
        for molecule_index in range(molecules)
    ]

    if load_existing and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as cached:
            expected_event_shape = (len(intra_cutoffs), len(intra_population_names), residues, residues)
            expected_denominator_shape = (len(intra_population_names),)
            checkpoint_matches = (
                np.array_equal(cached["frames"], frames)
                and np.allclose(cached["cutoffs"], intra_cutoffs)
                and cached["event_counts"].shape == expected_event_shape
                and cached["denominators"].shape == expected_denominator_shape
            )
            if not checkpoint_matches:
                raise ValueError(
                    "Intramolecular-contact checkpoint does not match the configured "
                    "frames, cutoffs, populations or residue dimensions."
                )
            result = (cached["event_counts"].astype(np.int64),
                      cached["denominators"].astype(np.int64))
        print(f"Loaded intramolecular-contact checkpoint: {checkpoint}")
        return result

    event_counts = np.zeros(
        (len(intra_cutoffs), len(intra_population_names), residues, residues),
        dtype=np.int64,
    )
    denominators = np.zeros(len(intra_population_names), dtype=np.int64)
    iterator = frames
    if progress is not None:
        iterator = progress(frames, desc="Intramolecular heavy-site contacts")
    for contact_frame_index, frame in enumerate(iterator):
        universe.trajectory[int(frame)]
        dimensions = contact_box_dimensions[contact_frame_index] if use_periodic_boundaries else None
        cluster_sizes = contact_cluster_sizes_by_molecule[contact_frame_index]
        denominators[0] += molecules
        denominators[1] += int(np.sum(cluster_sizes == 1))
        denominators[2] += int(np.sum(cluster_sizes >= 2))
        for molecule_index in range(molecules):
            site_indices = contact_site_indices_by_molecule[molecule_index]
            site_residues = contact_site_residue_by_molecule[molecule_index]
            positions = np.asarray(universe.atoms.positions[site_indices], dtype=np.float32)
            pairs, distances = self_capped_distance(
                positions, max_cutoff=float(np.max(intra_cutoffs)),
                box=dimensions, return_distances=True, method="nsgrid",
            )
            if len(pairs) == 0:
                continue
            first_residue = site_residues[pairs[:, 0]]
            second_residue = site_residues[pairs[:, 1]]
            nonself_residue = first_residue != second_residue
            first_residue = first_residue[nonself_residue]
            second_residue = second_residue[nonself_residue]
            distances = distances[nonself_residue]
            state_indices = [0, 1 if cluster_sizes[molecule_index] == 1 else 2]
            for cutoff_index, cutoff in enumerate(intra_cutoffs):
                within = distances <= cutoff
                if not np.any(within):
                    continue
                res_lo = np.minimum(first_residue[within], second_residue[within]).astype(np.int64)
                res_hi = np.maximum(first_residue[within], second_residue[within]).astype(np.int64)
                pair_keys = np.unique(res_lo * residues + res_hi)
                upper = np.bincount(pair_keys, minlength=residues**2).reshape(residues, residues)
                binary_matrix = _matrix_from_upper_counts(upper.astype(np.int64))
                for state_index in state_indices:
                    event_counts[cutoff_index, state_index] += binary_matrix

    np.savez_compressed(
        checkpoint, frames=frames, cutoffs=intra_cutoffs,
        event_counts=event_counts, denominators=denominators,
    )
    return event_counts, denominators
