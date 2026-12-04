"""Radius-of-gyration calculations extracted from the validated 1.8 worker.

No frame selection, periodic geometry, population definition, dtype, or
summary rule is changed by this extraction.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .geometry import minimum_image_delta, unwrap_point_cluster


def chain_rg_frame(raw_ca_positions: np.ndarray, box_lengths: Sequence[float],
                   *, use_periodic_boundaries: bool = True) -> np.ndarray:
    """Single-chain CA Rg for every molecule in one selected frame."""
    raw = np.asarray(raw_ca_positions, dtype=float)
    increments = minimum_image_delta(
        raw[:, 1:, :] - raw[:, :-1, :], box_lengths,
        use_periodic_boundaries=use_periodic_boundaries,
    )
    unwrapped = np.empty_like(raw)
    unwrapped[:, 0, :] = raw[:, 0, :]
    unwrapped[:, 1:, :] = raw[:, :1, :] + np.cumsum(increments, axis=1)
    centres = unwrapped.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(np.sum((unwrapped - centres) ** 2, axis=2), axis=1))


def cluster_rg_tables(analysis_frames: np.ndarray, frame_times_ns: Sequence[float],
                      cluster_labels_by_frame: np.ndarray,
                      cog_coordinates: np.ndarray,
                      box_dimensions_by_analysis_frame: np.ndarray,
                      chain_rg_by_frame_molecule: np.ndarray,
                      cluster_size_by_frame_molecule: np.ndarray,
                      *, use_periodic_boundaries: bool = True
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the worker's cluster Rg and chain-population summary tables."""
    cluster_rg_records = []
    for local_frame_index, frame in enumerate(analysis_frames):
        labels = cluster_labels_by_frame[local_frame_index]
        lengths = box_dimensions_by_analysis_frame[local_frame_index, :3]
        for cluster_label in np.unique(labels):
            members = np.flatnonzero(labels == cluster_label)
            if len(members) < 2:
                continue
            points = unwrap_point_cluster(
                cog_coordinates[local_frame_index, members], lengths,
                use_periodic_boundaries=use_periodic_boundaries,
            )
            centre = points.mean(axis=0)
            assembly_rg = np.sqrt(np.mean(np.sum((points - centre) ** 2, axis=1)))
            chain_values = chain_rg_by_frame_molecule[local_frame_index, members]
            cluster_rg_records.append(
                {
                    "Frame": int(frame),
                    "Time (ns)": frame_times_ns[local_frame_index],
                    "COG cluster label": int(cluster_label),
                    "Cluster size": int(len(members)),
                    "Assembly COG Rg (Å)": float(assembly_rg),
                    "Median single-chain CA Rg (Å)": float(np.median(chain_values)),
                    "Single-chain CA Rg Q1 (Å)": float(np.quantile(chain_values, 0.25)),
                    "Single-chain CA Rg Q3 (Å)": float(np.quantile(chain_values, 0.75)),
                    "Simple density proxy n/Rg^3": (
                        float(len(members) / assembly_rg**3) if assembly_rg > 0 else np.nan
                    ),
                }
            )
    cluster_rg_df = pd.DataFrame(cluster_rg_records)
    size_rg_summary_df = (
        cluster_rg_df.groupby("Cluster size", as_index=False)
        .agg(
            cluster_observations=("Assembly COG Rg (Å)", "size"),
            median_assembly_rg_A=("Assembly COG Rg (Å)", "median"),
            median_chain_rg_A=("Median single-chain CA Rg (Å)", "median"),
        )
    )
    clustered_mask_all_frames = cluster_size_by_frame_molecule >= 2
    chain_rg_population_df = pd.DataFrame(
        {
            "Population": np.where(clustered_mask_all_frames.ravel(), "Clustered", "Monomer"),
            "Single-chain CA Rg (Å)": chain_rg_by_frame_molecule.ravel(),
        }
    )
    chain_rg_population_summary_df = (
        chain_rg_population_df.groupby("Population")["Single-chain CA Rg (Å)"]
        .agg(["count", "median", "mean", "std"])
        .reset_index()
    )
    return cluster_rg_df, size_rg_summary_df, chain_rg_population_summary_df
