"""Orthorhombic periodic geometry copied from the validated 1.8 worker.

The operation order and float32 storage are intentionally preserved. This is
an implementation extraction, not a change to the simulation methodology.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def minimum_image_delta(delta: np.ndarray, box_lengths: Sequence[float],
                        *, use_periodic_boundaries: bool = True) -> np.ndarray:
    """Apply the worker's orthorhombic minimum-image convention."""
    delta = np.asarray(delta, dtype=float)
    lengths = np.asarray(box_lengths, dtype=float)
    if not use_periodic_boundaries:
        return delta
    return delta - lengths * np.round(delta / lengths)


def pbc_distance_matrix(positions: np.ndarray, box_lengths: Sequence[float],
                        *, use_periodic_boundaries: bool = True) -> np.ndarray:
    """Reproduce the worker's pairwise COG distances."""
    positions = np.asarray(positions, dtype=float)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = minimum_image_delta(delta, box_lengths,
                                use_periodic_boundaries=use_periodic_boundaries)
    return np.linalg.norm(delta, axis=-1)


def unwrap_point_cluster(points: np.ndarray, box_lengths: Sequence[float],
                         *, use_periodic_boundaries: bool = True) -> np.ndarray:
    """Place a cluster's points in one periodic image around its first point."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return points.copy()
    reference = points[0]
    return reference + minimum_image_delta(
        points - reference, box_lengths,
        use_periodic_boundaries=use_periodic_boundaries,
    )


def molecule_cogs_from_raw_positions(raw_positions: np.ndarray,
                                     box_lengths: Sequence[float],
                                     *, use_periodic_boundaries: bool = True) -> np.ndarray:
    """Reproduce one frame of the worker's topology-order COG calculation.

    Input axes are molecule, HyRes site, Cartesian coordinate. The worker reads
    positions as float32, calculates minimum-image increments in float64,
    stores unwrapped positions in float32, then averages them in float32.
    """
    raw_positions = np.asarray(raw_positions, dtype=np.float32)
    increments = minimum_image_delta(
        raw_positions[:, 1:, :] - raw_positions[:, :-1, :], box_lengths,
        use_periodic_boundaries=use_periodic_boundaries,
    )
    unwrapped_positions = np.empty_like(raw_positions, dtype=np.float32)
    unwrapped_positions[:, 0, :] = raw_positions[:, 0, :]
    unwrapped_positions[:, 1:, :] = raw_positions[:, :1, :] + np.cumsum(increments, axis=1)
    return unwrapped_positions.mean(axis=1)


def cog_cutoff_diagnostics(cog_coordinates: np.ndarray,
                           box_dimensions_by_analysis_frame: np.ndarray,
                           molecule_ids: Sequence[str],
                           cog_cluster_cutoff_A: float,
                           *, use_periodic_boundaries: bool = True):
    """Worker cell 9's distance samples, displacement and two QC tables."""
    number_of_molecules = cog_coordinates.shape[1]
    nearest_neighbour_distances = []
    all_pair_distances = []
    for local_frame_index in range(len(cog_coordinates)):
        distances = pbc_distance_matrix(
            cog_coordinates[local_frame_index],
            box_dimensions_by_analysis_frame[local_frame_index, :3],
            use_periodic_boundaries=use_periodic_boundaries,
        )
        np.fill_diagonal(distances, np.inf)
        nearest_neighbour_distances.extend(np.min(distances, axis=1).tolist())
        upper = np.triu_indices(number_of_molecules, k=1)
        all_pair_distances.extend(distances[upper].tolist())
    nearest_neighbour_distances = np.asarray(nearest_neighbour_distances, dtype=float)
    all_pair_distances = np.asarray(all_pair_distances, dtype=float)
    first_to_last_delta = minimum_image_delta(
        cog_coordinates[-1] - cog_coordinates[0],
        box_dimensions_by_analysis_frame[0, :3],
        use_periodic_boundaries=use_periodic_boundaries,
    )
    first_to_last_displacement = np.linalg.norm(first_to_last_delta, axis=1)
    cog_displacement_df = pd.DataFrame({
        "Molecule index": np.arange(number_of_molecules),
        "Molecule ID": molecule_ids,
        "First-to-last minimum-image displacement (Å)": first_to_last_displacement,
    }).sort_values("First-to-last minimum-image displacement (Å)", ascending=False)
    cog_cutoff_diagnostic_df = pd.DataFrame({
        "Metric": [
            "Median nearest-neighbour COG distance (Å)",
            "Nearest-neighbour distances ≤ cutoff (%)",
            "All molecule-pair distances ≤ cutoff (%)",
            "Median first-to-last COG displacement (Å)",
        ],
        "Value": [
            np.median(nearest_neighbour_distances),
            100.0 * np.mean(nearest_neighbour_distances <= cog_cluster_cutoff_A),
            100.0 * np.mean(all_pair_distances <= cog_cluster_cutoff_A),
            np.median(first_to_last_displacement),
        ],
    })
    return nearest_neighbour_distances, all_pair_distances, cog_displacement_df, cog_cutoff_diagnostic_df
