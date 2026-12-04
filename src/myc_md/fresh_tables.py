"""Write established per-system numerical tables from direct core caches."""

from pathlib import Path

import numpy as np
import pandas as pd

from .clustering import cluster_population_summary, cluster_summary_tables, track_final_clusters
from .contact_metrics import (build_inter_contact_metrics, build_intra_contact_metrics,
                              inter_contact_population_table, persistence_breadth_landscape,
                              selected_pair_timeline, temporal_contact_blocks,
                              top_contact_pairs, top_contact_partners)
from .contacts import prepare_contact_population
from .direct_core import _molecule_groups
from .direct_tables import (CLUSTER, COG, DSSP, INTER, INTRA,
                            TABLE_DEPENDENCIES, generate_table, _residue_coordinates)
from .dssp_analysis import (binned_cluster_size_tables, dssp_summary_tables,
                            exact_cluster_size_tables, tracked_final_cluster_propensity)
from .geometry import cog_cutoff_diagnostics
from .lcp import final_cluster_profiles, lcp_summary


def write_tables(root: Path, manifest: dict, pdb_path: Path) -> list[str]:
    """Write the full historical numerical table set without running a notebook."""
    root = Path(root)
    table_dir = root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(manifest["analysis_frames"], dtype=int)
    interval = float(manifest["retained_frame_interval_ns"])
    times = [float(int(frame)) * interval for frame in frames]
    molecules = int(manifest["number_of_molecules"])
    molecule_ids = [f"Molecule_{index + 1}" for index in range(molecules)]
    positions, labels = _residue_coordinates(manifest)
    residues = len(positions)
    written = []

    def csv(name: str, table: pd.DataFrame) -> None:
        table.to_csv(table_dir / name, index=False)
        written.append(name)

    for target in TABLE_DEPENDENCIES:
        generate_table(root, manifest, target, root / target, pdb_path=pdb_path)
        written.append(Path(target).name)

    with (np.load(root / COG, allow_pickle=False) as cogs,
          np.load(root / CLUSTER, allow_pickle=False) as clusters):
        cog_array = cogs["cogs"]
        boxes = cogs["box_dimensions"]
        cluster_labels = clusters["labels"].astype(int)
        cluster_sizes = clusters["size_by_molecule"].astype(int)
    (_, _, displacement, diagnostics) = cog_cutoff_diagnostics(
        cog_array, boxes, molecule_ids, float(manifest["cog_cluster_cutoff_A"]),
        use_periodic_boundaries=True,
    )
    csv("cog_first_to_last_displacement.csv", displacement)
    csv("cog_cutoff_diagnostics.csv", diagnostics)
    molecule_clusters, observations, cluster_metrics = cluster_summary_tables(
        frames, times, molecule_ids, cluster_labels, molecules,
    )
    csv("molecule_cog_cluster_assignments.csv", molecule_clusters)
    csv("cog_cluster_observations.csv", observations)
    csv("cluster_population_summary.csv", cluster_population_summary(cluster_metrics))
    tracked, backtracking = track_final_clusters(cluster_labels, frames, times)
    csv("final_four_cluster_backtracking.csv", backtracking)

    with np.load(root / DSSP, allow_pickle=False) as cache:
        dssp_frames = cache["frames"]
        codes = cache["codes"]
    lookup = {int(frame): index for index, frame in enumerate(frames)}
    dssp_indices = np.asarray([lookup[int(frame)] for frame in dssp_frames], dtype=int)
    dssp_sizes = cluster_sizes[dssp_indices].T
    dssp_labels = cluster_labels[dssp_indices].T
    _, _, by_molecule = dssp_summary_tables(
        codes, dssp_frames, interval, float(manifest["late_window_start_ns"]),
        dssp_sizes == 1, dssp_sizes >= 2, positions, labels,
    )
    csv("dssp_propensity_through_time.csv", by_molecule)
    (size_observations, frame_observations, molecule_weighted,
     _) = exact_cluster_size_tables(
        codes, dssp_frames, dssp_sizes, dssp_labels, interval,
    )
    csv("dssp_propensity_against_exact_cluster_size_molecule_weighted.csv", molecule_weighted)
    csv("dssp_propensity_by_cluster_frame.csv", frame_observations)
    bins = [0, 1, 5, 10, 20, np.inf]
    bin_labels = ["Monomer (1)", "2–5", "6–10", "11–20", ">20"]
    bin_molecule, bin_assembly, bin_residue = binned_cluster_size_tables(
        size_observations, frame_observations, codes, dssp_sizes,
        bins, bin_labels, positions, labels,
    )
    csv("dssp_propensity_against_cluster_size_bins_molecule_weighted.csv", bin_molecule)
    csv("dssp_propensity_against_cluster_size_bins_assembly_weighted.csv", bin_assembly)
    csv("dssp_per_residue_by_cluster_size_bin.csv", bin_residue)
    csv("dssp_tracked_final_clusters_through_time.csv", tracked_final_cluster_propensity(
        codes, tracked, dssp_frames, [float(int(frame)) * interval for frame in dssp_frames],
    ))

    s = int(manifest["lcp_sequence_separation"])
    with np.load(root / f"cache/lcp_ca_separation_{s}.npz", allow_pickle=False) as cache:
        lcp_distances = cache["distances"]
    lcp_starts = positions[:-s]
    lcp_ends = positions[s:]
    csv("lcp_summary.csv", lcp_summary(lcp_distances, s, len(frames), molecules, len(lcp_starts)))
    flattened = lcp_distances.reshape(-1, len(lcp_starts))
    csv(f"lcp_profile_s{s}.csv", pd.DataFrame({
        "Start residue": lcp_starts, "End residue": lcp_ends,
        "Median LCP distance (Å)": np.median(flattened, axis=0),
        "Q1 LCP distance (Å)": np.quantile(flattened, 0.25, axis=0),
        "Q3 LCP distance (Å)": np.quantile(flattened, 0.75, axis=0),
        "Molecule-frame observations": len(flattened),
    }))
    _, final_profiles = final_cluster_profiles(lcp_distances, tracked, lcp_starts, lcp_ends)
    csv("lcp_final_four_cluster_profiles.csv", final_profiles)

    import MDAnalysis as mda
    universe = mda.Universe(str(pdb_path))
    _, biological = _molecule_groups(universe, manifest)
    with np.load(root / INTER, allow_pickle=False) as inter:
        contact_frames = inter["frames"]
        pair_counts = inter["pair_counts"]
        engaged = inter["engaged_copy_counts"]
        direct = inter["direct_pair_counts"]
        global_direct = inter["global_direct_pair_counts"]
        cutoffs = inter["cutoffs"]
    prepared = prepare_contact_population(
        biological, set(manifest["contact_site_exclusion_names"]),
        frames, contact_frames, cluster_labels, cluster_sizes, boxes,
        manifest["contact_population"], residues, cutoffs,
    )
    (_, _, _, _, _, _, selected_clusters, selected_molecules, eligible_pairs,
     selected_present, preparation_summary) = prepared
    csv("inter_contact_preparation_summary.csv", preparation_summary)
    metrics = build_inter_contact_metrics(
        cutoffs, contact_frames, pair_counts, engaged, direct, global_direct,
        eligible_pairs, selected_molecules, positions, labels, interval,
    )
    (_, _, pooled, _, _, pair_table, _,
     analysis_summary, _) = metrics
    csv("inter_contact_analysis_summary.csv", analysis_summary)
    csv("inter_contact_population_by_frame.csv", inter_contact_population_table(
        contact_frames, [float(int(frame)) * interval for frame in contact_frames],
        selected_clusters, selected_molecules, molecules, eligible_pairs,
        cutoffs, direct, global_direct,
    ))
    primary = float(manifest["contact_primary_cutoff_A"])
    primary_pairs, _, _, _, landscape, _ = persistence_breadth_landscape(pair_table, primary)
    csv("inter_contact_persistence_breadth_landscape.csv", landscape)
    csv("top_20_inter_pairs_primary_cutoff.csv", top_contact_pairs(primary_pairs, 20))
    timeline, _, stem, _, _ = selected_pair_timeline(
        primary_pairs, None, manifest["construct_start_residue"], residues,
        cutoffs, primary, pair_counts, eligible_pairs, contact_frames,
        [float(int(frame)) * interval for frame in contact_frames],
        selected_clusters, selected_molecules, selected_present,
    )
    csv(f"selected_pair_timeline_{stem}.csv", timeline)
    csv("inter_top_three_partners_per_residue.csv", top_contact_partners(
        primary_pairs, residues, labels, positions,
    ))
    blocks, _, _, late_indices, full_matrix, late_matrix = temporal_contact_blocks(
        cutoffs, primary, pair_counts, eligible_pairs, contact_frames,
        [float(int(frame)) * interval for frame in contact_frames],
        residues, labels, float(manifest["late_window_start_ns"]), pooled,
    )
    csv("inter_contact_primary_cutoff_temporal_blocks.csv", blocks)
    if len(late_indices):
        np.savez_compressed(table_dir / "inter_contact_full_and_late_matrices.npz",
                            residue_positions=positions, full_matrix=full_matrix,
                            late_matrix=late_matrix,
                            late_window_start_ns=float(manifest["late_window_start_ns"]))
        written.append("inter_contact_full_and_late_matrices.npz")

    with np.load(root / INTRA, allow_pickle=False) as cache:
        _, _, intra_summary = build_intra_contact_metrics(
            cache["cutoffs"],
            ["All MYC copies", "COG monomers", "Non-monomer COG clusters"],
            cache["event_counts"], cache["denominators"], labels,
        )
    csv("intramolecular_population_denominators.csv", intra_summary)
    # The direct contract already writes the pair and comparison tables.
    return written
