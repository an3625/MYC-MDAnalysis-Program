"""COG DBSCAN clustering and per-frame summaries from the 1.8 worker."""

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from .geometry import pbc_distance_matrix


def cluster_cog_frames(cog_coordinates: np.ndarray,
                       box_dimensions_by_analysis_frame: np.ndarray,
                       cutoff_A: float, min_samples: int,
                       *, use_periodic_boundaries: bool = True, progress=None
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Preserve precomputed PBC distances, DBSCAN and label-dependent sizes."""
    frames, molecules = cog_coordinates.shape[:2]
    labels_by_frame = np.zeros((frames, molecules), dtype=np.int32)
    size_by_frame_molecule = np.zeros_like(labels_by_frame)
    iterator = range(frames)
    if progress is not None:
        iterator = progress(iterator, desc="COG DBSCAN")
    for local_frame_index in iterator:
        distance_matrix = pbc_distance_matrix(
            cog_coordinates[local_frame_index],
            box_dimensions_by_analysis_frame[local_frame_index, :3],
            use_periodic_boundaries=use_periodic_boundaries,
        )
        labels = DBSCAN(
            eps=cutoff_A, min_samples=min_samples, metric="precomputed",
        ).fit_predict(distance_matrix)
        sizes = np.bincount(labels)
        labels_by_frame[local_frame_index] = labels
        size_by_frame_molecule[local_frame_index] = sizes[labels]
    return labels_by_frame, size_by_frame_molecule


def cluster_summary_tables(analysis_frames: np.ndarray, frame_times_ns: Sequence[float],
                           molecule_ids: Sequence[str], labels_by_frame: np.ndarray,
                           number_of_molecules: int
                           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build unchanged copy assignments, cluster observations and frame metrics."""
    molecule_cluster_records = []
    cluster_observation_records = []
    cluster_metric_records = []
    for local_frame_index, frame in enumerate(analysis_frames):
        labels = labels_by_frame[local_frame_index]
        sizes = np.bincount(labels)
        sorted_sizes = np.sort(sizes)[::-1]
        nonmonomer_sizes = sizes[sizes >= 2]
        for molecule_index, molecule_id in enumerate(molecule_ids):
            molecule_cluster_records.append({
                "Frame": int(frame),
                "Time (ns)": frame_times_ns[local_frame_index],
                "Molecule index": molecule_index,
                "Molecule ID": molecule_id,
                "COG cluster label": int(labels[molecule_index]),
                "COG cluster size": int(sizes[labels[molecule_index]]),
                "Population": "Clustered" if sizes[labels[molecule_index]] >= 2 else "Monomer",
            })
        for cluster_label, size in enumerate(sizes):
            cluster_observation_records.append({
                "Frame": int(frame),
                "Time (ns)": frame_times_ns[local_frame_index],
                "COG cluster label": int(cluster_label),
                "Cluster size": int(size),
                "Population": "Cluster" if size >= 2 else "Monomer",
            })
        selected_molecules = int(nonmonomer_sizes.sum()) if len(nonmonomer_sizes) else 0
        eligible_pairs = int(sum(int(size) * (int(size) - 1) // 2 for size in nonmonomer_sizes))
        cluster_metric_records.append({
            "Frame": int(frame),
            "Time (ns)": frame_times_ns[local_frame_index],
            "Largest cluster size": int(sorted_sizes[0]),
            "Second-largest cluster size": int(sorted_sizes[1]) if len(sorted_sizes) > 1 else 0,
            "Non-monomer cluster count": int(np.sum(sizes >= 2)),
            "Monomer count": int(np.sum(sizes == 1)),
            "Molecules in non-monomer clusters": selected_molecules,
            "Fraction of molecules clustered (%)": 100.0 * selected_molecules / number_of_molecules,
            "Eligible same-cluster molecule pairs": eligible_pairs,
        })
    return (pd.DataFrame(molecule_cluster_records),
            pd.DataFrame(cluster_observation_records),
            pd.DataFrame(cluster_metric_records))


def cluster_population_summary(cluster_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Seven unchanged first/last/max and opportunity counts from worker cell 11."""
    return pd.DataFrame({
        "Metric": [
            "Largest cluster at first analysed frame",
            "Largest cluster at last analysed frame",
            "Maximum largest-cluster size",
            "Clustered molecules at last analysed frame",
            "Eligible molecule pairs at last analysed frame",
            "Total eligible pair-frame observations",
            "Total clustered copy-frame observations",
        ],
        "Value": [
            int(cluster_metrics_df.iloc[0]["Largest cluster size"]),
            int(cluster_metrics_df.iloc[-1]["Largest cluster size"]),
            int(cluster_metrics_df["Largest cluster size"].max()),
            int(cluster_metrics_df.iloc[-1]["Molecules in non-monomer clusters"]),
            int(cluster_metrics_df.iloc[-1]["Eligible same-cluster molecule pairs"]),
            int(cluster_metrics_df["Eligible same-cluster molecule pairs"].sum()),
            int(cluster_metrics_df["Molecules in non-monomer clusters"].sum()),
        ],
    })


def track_final_clusters(cluster_labels_by_frame: np.ndarray,
                         analysis_frames: np.ndarray,
                         frame_times_ns: Sequence[float]
                         ) -> tuple[list[set[int]], pd.DataFrame]:
    """Backtrack four largest final clusters with the original label tie order."""
    final_labels = cluster_labels_by_frame[-1]
    final_sizes = np.bincount(final_labels)
    final_cluster_order = np.argsort(final_sizes)[::-1]
    number_to_track = min(4, len(final_cluster_order))
    tracked_final_cluster_molecule_sets = []
    tracked_records = []
    for rank, final_cluster_label in enumerate(final_cluster_order[:number_to_track], start=1):
        members = np.flatnonzero(final_labels == final_cluster_label)
        tracked_final_cluster_molecule_sets.append(set(members.tolist()))
        for local_frame_index, frame in enumerate(analysis_frames):
            labels = cluster_labels_by_frame[local_frame_index]
            member_labels = labels[members]
            counts = Counter(member_labels.tolist())
            dominant_label, dominant_overlap = counts.most_common(1)[0]
            current_cluster_members = np.flatnonzero(labels == dominant_label)
            union_size = len(set(members.tolist()) | set(current_cluster_members.tolist()))
            jaccard = dominant_overlap / union_size if union_size else np.nan
            tracked_records.append({
                "Final cluster rank": rank,
                "Final cluster label": int(final_cluster_label),
                "Final cluster size": int(len(members)),
                "Frame": int(frame),
                "Time (ns)": frame_times_ns[local_frame_index],
                "Dominant ancestor cluster label": int(dominant_label),
                "Tracked final members in dominant ancestor": int(dominant_overlap),
                "Fraction of final members together (%)": 100.0 * dominant_overlap / len(members),
                "Dominant ancestor total size": int(len(current_cluster_members)),
                "Jaccard overlap": float(jaccard),
            })
    return tracked_final_cluster_molecule_sets, pd.DataFrame(tracked_records)
