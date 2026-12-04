"""Established PBC distance and DBSCAN arithmetic for epsilon sensitivity."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

def minimum_image_delta(delta, box_lengths):
    delta = np.asarray(delta, dtype=float)
    lengths = np.asarray(box_lengths, dtype=float)
    return delta - lengths * np.round(delta / lengths)

def pbc_distance_matrix(points, box_lengths):
    points = np.asarray(points, dtype=float)
    delta = points[:, None, :] - points[None, :, :]
    delta = minimum_image_delta(delta, box_lengths)
    return np.linalg.norm(delta, axis=-1)

def frame_time_mapping(info, frames):
    """Return one physical time value for each cached frame."""
    frames = np.asarray(frames, dtype=int)

    # Best source: the already-exported COG table.
    if info["cog_csv"] is not None:
        table = pd.read_csv(info["cog_csv"], usecols=lambda c: c in {"Frame", "Time (ns)"})
        if {"Frame", "Time (ns)"}.issubset(table.columns):
            mapping = (
                table[["Frame", "Time (ns)"]]
                .drop_duplicates("Frame")
                .set_index("Frame")["Time (ns)"]
            )
            times = np.array([mapping.get(int(frame), np.nan) for frame in frames], dtype=float)
            if np.all(np.isfinite(times)):
                return times

    # Fallback: manifest retained-frame interval.
    if info["manifest"] is not None:
        with open(info["manifest"], "r") as handle:
            manifest = json.load(handle)
        interval = manifest.get("retained_frame_interval_ns", None)
        if interval is not None:
            return frames.astype(float) * float(interval)

    raise RuntimeError(
        f"{info['system_id']}: could not reconstruct physical time from cached outputs."
    )

def dbscan_cluster_metrics(distance_matrix, eps_A, min_samples, number_of_molecules):
    labels = DBSCAN(
        eps=float(eps_A),
        min_samples=int(min_samples),
        metric="precomputed",
    ).fit_predict(distance_matrix)

    # Real DBSCAN clusters have labels >= 0. Noise (-1) is treated as monomeric.
    real_labels = labels[labels >= 0]
    if len(real_labels):
        _, counts = np.unique(real_labels, return_counts=True)
    else:
        counts = np.array([], dtype=int)

    nonmonomer_counts = counts[counts >= 2]
    clustered_molecules = int(nonmonomer_counts.sum()) if len(nonmonomer_counts) else 0
    clustered_percent = 100.0 * clustered_molecules / int(number_of_molecules)

    # If no non-monomer assembly exists, the largest physical population is a monomer.
    largest_cluster_size = int(nonmonomer_counts.max()) if len(nonmonomer_counts) else 1
    largest_cluster_percent = 100.0 * largest_cluster_size / int(number_of_molecules)

    return clustered_percent, largest_cluster_percent, largest_cluster_size, labels
