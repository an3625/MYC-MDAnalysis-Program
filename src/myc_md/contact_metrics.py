"""Intermolecular contact summaries extracted from the validated 1.8 worker."""

import re

import numpy as np
import pandas as pd


def build_inter_contact_metrics(
    contact_cutoffs_A, contact_frames, contact_frame_pair_count_arrays,
    contact_frame_residue_engaged_copy_counts,
    contact_direct_pair_counts_per_frame,
    contact_global_direct_pair_counts_per_frame,
    contact_eligible_pairs_per_frame, contact_selected_molecule_count_per_frame,
    residue_positions, residue_labels, retained_frame_interval_ns,
):
    """Preserve persistence, breadth, frequency and occupancy definitions."""
    number_of_biological_residues = len(residue_positions)
    myc_contact_persistence_matrix_by_cutoff = {}
    myc_contact_breadth_matrix_by_cutoff = {}
    myc_contact_pair_frequency_matrix_by_cutoff = {}
    myc_contact_equal_frame_prevalence_matrix_by_cutoff = {}
    myc_contact_count_matrix_by_cutoff = {}

    pair_metric_records = []
    residue_metric_records = []
    contact_analysis_summary_records = []

    eligible = contact_eligible_pairs_per_frame.astype(float)
    selected_molecules = contact_selected_molecule_count_per_frame.astype(float)
    eligible_frame_mask = eligible > 0
    selected_copy_frame_mask = selected_molecules > 0
    eligible_frame_count = int(eligible_frame_mask.sum())
    total_eligible_pair_frames = float(eligible.sum())
    total_selected_copy_frames = float(selected_molecules.sum())

    for cutoff_index, cutoff in enumerate(contact_cutoffs_A):
        counts = contact_frame_pair_count_arrays[cutoff_index].astype(float)
        presence = counts > 0
        aggregate_counts = counts.sum(axis=0)
        frame_counts = presence.sum(axis=0)

        per_frame_prevalence = np.divide(
            counts,
            eligible[:, None, None],
            out=np.full_like(counts, np.nan, dtype=float),
            where=eligible[:, None, None] > 0,
        )
        positive_and_eligible = presence & eligible_frame_mask[:, None, None]
        positive_frame_counts = positive_and_eligible.sum(axis=0)
        breadth_sum = np.nansum(
            np.where(positive_and_eligible, per_frame_prevalence, np.nan), axis=0
        )
        breadth = np.divide(
            breadth_sum,
            positive_frame_counts,
            out=np.zeros_like(breadth_sum),
            where=positive_frame_counts > 0,
        )

        equal_frame_prevalence = np.nanmean(
            per_frame_prevalence[eligible_frame_mask], axis=0
        ) if eligible_frame_count else np.zeros_like(aggregate_counts)
        persistence_all = frame_counts / len(contact_frames)
        persistence_eligible = (
            positive_frame_counts / eligible_frame_count
            if eligible_frame_count
            else np.zeros_like(frame_counts, dtype=float)
        )
        pooled_frequency = (
            aggregate_counts / total_eligible_pair_frames
            if total_eligible_pair_frames
            else np.zeros_like(aggregate_counts)
        )

        myc_contact_count_matrix_by_cutoff[float(cutoff)] = aggregate_counts
        myc_contact_persistence_matrix_by_cutoff[float(cutoff)] = 100.0 * persistence_all
        myc_contact_breadth_matrix_by_cutoff[float(cutoff)] = 100.0 * breadth
        myc_contact_pair_frequency_matrix_by_cutoff[float(cutoff)] = 100.0 * pooled_frequency
        myc_contact_equal_frame_prevalence_matrix_by_cutoff[float(cutoff)] = 100.0 * equal_frame_prevalence

        total_direct_pair_frames = float(
            contact_direct_pair_counts_per_frame[cutoff_index].sum()
        )

        for residue_i in range(number_of_biological_residues):
            for residue_j in range(residue_i, number_of_biological_residues):
                positive_indices = np.flatnonzero(presence[:, residue_i, residue_j])
                count_series = counts[:, residue_i, residue_j]
                first_index = int(positive_indices[0]) if len(positive_indices) else None
                last_index = int(positive_indices[-1]) if len(positive_indices) else None
                pair_metric_records.append(
                    {
                        "Cutoff (Å)": float(cutoff),
                        "Residue i index": residue_i,
                        "Residue j index": residue_j,
                        "Residue i position": int(residue_positions[residue_i]),
                        "Residue j position": int(residue_positions[residue_j]),
                        "Residue i": residue_labels[residue_i],
                        "Residue j": residue_labels[residue_j],
                        "Pair label": f"{residue_labels[residue_i]}–{residue_labels[residue_j]}",
                        "Pair-frame event count": int(aggregate_counts[residue_i, residue_j]),
                        "Frames with contact": int(frame_counts[residue_i, residue_j]),
                        "Total analysed frames": len(contact_frames),
                        "Eligible-population frames": eligible_frame_count,
                        "Persistence across all frames (%)": 100.0 * persistence_all[residue_i, residue_j],
                        "Persistence across eligible frames (%)": 100.0 * persistence_eligible[residue_i, residue_j],
                        "Breadth when present (%)": 100.0 * breadth[residue_i, residue_j],
                        "Pooled pair-frame frequency (%)": 100.0 * pooled_frequency[residue_i, residue_j],
                        "Equal-frame pair prevalence (%)": 100.0 * equal_frame_prevalence[residue_i, residue_j],
                        "Frequency among directly contacting pair-frames (%)": (
                            100.0 * aggregate_counts[residue_i, residue_j] / total_direct_pair_frames
                            if total_direct_pair_frames else np.nan
                        ),
                        "Mean molecule-pair count when present": (
                            float(np.mean(count_series[positive_indices]))
                            if len(positive_indices) else 0.0
                        ),
                        "Maximum molecule pairs in one frame": int(np.max(count_series)),
                        "First detected frame": (
                            int(contact_frames[first_index]) if first_index is not None else np.nan
                        ),
                        "First detected time (ns)": (
                            float(int(contact_frames[first_index])) * retained_frame_interval_ns
                            if first_index is not None else np.nan
                        ),
                        "Last detected frame": (
                            int(contact_frames[last_index]) if last_index is not None else np.nan
                        ),
                        "Last detected time (ns)": (
                            float(int(contact_frames[last_index])) * retained_frame_interval_ns
                            if last_index is not None else np.nan
                        ),
                    }
                )

        engaged = contact_frame_residue_engaged_copy_counts[cutoff_index].astype(float)
        pooled_copy_occupancy = (
            engaged.sum(axis=0) / total_selected_copy_frames
            if total_selected_copy_frames else np.zeros(number_of_biological_residues)
        )
        per_frame_copy_prevalence = np.divide(
            engaged,
            selected_molecules[:, None],
            out=np.full_like(engaged, np.nan),
            where=selected_molecules[:, None] > 0,
        )
        equal_frame_copy_prevalence = (
            np.nanmean(per_frame_copy_prevalence[selected_copy_frame_mask], axis=0)
            if np.any(selected_copy_frame_mask)
            else np.zeros(number_of_biological_residues)
        )

        for residue_index in range(number_of_biological_residues):
            residue_metric_records.append(
                {
                    "Cutoff (Å)": float(cutoff),
                    "Residue index": residue_index,
                    "Residue position": int(residue_positions[residue_index]),
                    "Residue": residue_labels[residue_index],
                    "Engaged clustered copy-frame count": int(engaged[:, residue_index].sum()),
                    "Clustered copy-frame denominator": int(total_selected_copy_frames),
                    "Pooled copy-frame occupancy (%)": 100.0 * pooled_copy_occupancy[residue_index],
                    "Equal-frame copy prevalence (%)": 100.0 * equal_frame_copy_prevalence[residue_index],
                    "Frames engaged somewhere": int(np.sum(engaged[:, residue_index] > 0)),
                    "System frame occupancy (%)": 100.0 * np.mean(engaged[:, residue_index] > 0),
                }
            )

        global_direct = int(contact_global_direct_pair_counts_per_frame[cutoff_index].sum())
        same_cluster_direct = int(contact_direct_pair_counts_per_frame[cutoff_index].sum())
        contact_analysis_summary_records.append(
            {
                "Cutoff (Å)": float(cutoff),
                "Analysed frames": len(contact_frames),
                "Frames with selected population": eligible_frame_count,
                "Eligible same-cluster pair-frames": int(total_eligible_pair_frames),
                "Clustered copy-frames": int(total_selected_copy_frames),
                "Same-cluster directly contacting pair-frames": same_cluster_direct,
                "Global directly contacting pair-frames": global_direct,
                "Direct-contact capture by COG population (%)": (
                    100.0 * same_cluster_direct / global_direct if global_direct else np.nan
                ),
            }
        )

    myc_residue_pair_contact_metrics_df = pd.DataFrame(pair_metric_records)
    myc_per_residue_contact_occupancy_df = pd.DataFrame(residue_metric_records)
    myc_contact_analysis_summary_df = pd.DataFrame(contact_analysis_summary_records)
    return (
        myc_contact_persistence_matrix_by_cutoff,
        myc_contact_breadth_matrix_by_cutoff,
        myc_contact_pair_frequency_matrix_by_cutoff,
        myc_contact_equal_frame_prevalence_matrix_by_cutoff,
        myc_contact_count_matrix_by_cutoff,
        myc_residue_pair_contact_metrics_df,
        myc_per_residue_contact_occupancy_df,
        myc_contact_analysis_summary_df,
        total_eligible_pair_frames,
    )


def build_intra_contact_metrics(intra_cutoffs, intra_population_names,
                                intra_contact_event_counts,
                                intra_population_denominators, residue_labels):
    """Build the worker's intra-copy occupancy maps and pair/population tables."""
    number_of_biological_residues = len(residue_labels)
    intra_contact_frequency_matrices = {}
    intra_pair_records = []
    for cutoff_index, cutoff in enumerate(intra_cutoffs):
        for population_index, population_name in enumerate(intra_population_names):
            denominator = int(intra_population_denominators[population_index])
            frequency_matrix = (
                100.0 * intra_contact_event_counts[cutoff_index, population_index] / denominator
                if denominator else np.zeros(
                    (number_of_biological_residues, number_of_biological_residues)
                )
            )
            intra_contact_frequency_matrices[(float(cutoff), population_name)] = frequency_matrix
            for residue_i in range(number_of_biological_residues):
                for residue_j in range(residue_i + 1, number_of_biological_residues):
                    intra_pair_records.append(
                        {
                            "Cutoff (Å)": float(cutoff),
                            "Population": population_name,
                            "Residue i index": residue_i,
                            "Residue j index": residue_j,
                            "Residue i": residue_labels[residue_i],
                            "Residue j": residue_labels[residue_j],
                            "Pair label": f"{residue_labels[residue_i]}–{residue_labels[residue_j]}",
                            "Molecule-frame observations": denominator,
                            "Molecule-frames containing contact": int(
                                intra_contact_event_counts[
                                    cutoff_index, population_index, residue_i, residue_j
                                ]
                            ),
                            "Intramolecular molecule-frame occupancy (%)": frequency_matrix[
                                residue_i, residue_j
                            ],
                            "Sequence separation": residue_j - residue_i,
                        }
                    )
    intra_residue_pair_metrics_df = pd.DataFrame(intra_pair_records)
    intra_population_summary_df = pd.DataFrame(
        {
            "Population": intra_population_names,
            "Molecule-frame observations": intra_population_denominators,
        }
    )
    return (intra_contact_frequency_matrices, intra_residue_pair_metrics_df,
            intra_population_summary_df)


def inter_contact_population_table(contact_frames, frame_times_ns,
                                   contact_selected_cluster_count_per_frame,
                                   contact_selected_molecule_count_per_frame,
                                   number_of_molecules, contact_eligible_pairs_per_frame,
                                   contact_cutoffs_A, contact_direct_pair_counts_per_frame,
                                   contact_global_direct_pair_counts_per_frame):
    """Per-frame COG capture table from worker cell 29."""
    table = pd.DataFrame({
        "Frame": contact_frames,
        "Time (ns)": frame_times_ns,
        "Selected non-monomer clusters": contact_selected_cluster_count_per_frame,
        "Selected molecules": contact_selected_molecule_count_per_frame,
        "Fraction of all molecules selected (%)": 100.0 * contact_selected_molecule_count_per_frame / number_of_molecules,
        "Eligible same-cluster molecule pairs": contact_eligible_pairs_per_frame,
    })
    for cutoff_index, cutoff in enumerate(contact_cutoffs_A):
        table[f"Directly contacting selected pairs at {cutoff:g} Å"] = contact_direct_pair_counts_per_frame[cutoff_index]
        table[f"Global directly contacting pairs at {cutoff:g} Å"] = contact_global_direct_pair_counts_per_frame[cutoff_index]
        table[f"COG-excluded directly contacting pairs at {cutoff:g} Å"] = (
            contact_global_direct_pair_counts_per_frame[cutoff_index]
            - contact_direct_pair_counts_per_frame[cutoff_index]
        )
    return table


def persistence_breadth_landscape(myc_residue_pair_contact_metrics_df,
                                  contact_primary_cutoff_A):
    """Observed pair subset, exact 75th-percentile classes and quadrant summary."""
    primary_pair_df = myc_residue_pair_contact_metrics_df[
        myc_residue_pair_contact_metrics_df["Cutoff (Å)"] == contact_primary_cutoff_A
    ].copy()
    observed_pair_df = primary_pair_df[
        primary_pair_df["Pair-frame event count"] > 0
    ].copy()
    x = observed_pair_df["Persistence across all frames (%)"].to_numpy()
    y = observed_pair_df["Breadth when present (%)"].to_numpy()
    persistence_q75 = float(np.quantile(x, 0.75))
    breadth_q75 = float(np.quantile(y, 0.75))
    persistence_breadth_quadrant_df = observed_pair_df.assign(**{
        "Persistence class": np.where(
            observed_pair_df["Persistence across all frames (%)"] >= persistence_q75,
            "High persistence", "Lower persistence",
        ),
        "Breadth class": np.where(
            observed_pair_df["Breadth when present (%)"] >= breadth_q75,
            "High breadth", "Lower breadth",
        ),
    })
    quadrant_summary_df = (
        persistence_breadth_quadrant_df.groupby(
            ["Persistence class", "Breadth class"], as_index=False
        ).agg(
            residue_pairs=("Pair label", "size"),
            median_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "median"),
            maximum_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "max"),
        )
    )
    return (primary_pair_df, observed_pair_df, persistence_q75,
            breadth_q75, persistence_breadth_quadrant_df, quadrant_summary_df)


def top_contact_pairs(primary_pair_df, contact_top_n_pairs):
    """Rank top pairs by pooled frequency then persistence."""
    return (primary_pair_df.sort_values(
        ["Pooled pair-frame frequency (%)", "Persistence across all frames (%)"],
        ascending=False,
    ).head(contact_top_n_pairs).copy())


def selected_pair_timeline(primary_pair_df, selected_contact_pair,
                           construct_start_residue, number_of_biological_residues,
                           contact_cutoffs_A, contact_primary_cutoff_A,
                           contact_frame_pair_count_arrays,
                           contact_eligible_pairs_per_frame, contact_frames,
                           frame_times_ns, contact_selected_cluster_count_per_frame,
                           contact_selected_molecule_count_per_frame,
                           contact_has_selected_population_per_frame):
    """Select one residue pair and retain the worker's prevalence denominator."""
    primary_cutoff_index = list(contact_cutoffs_A).index(contact_primary_cutoff_A)
    if selected_contact_pair is None:
        selected_pair_row = primary_pair_df.sort_values(
            "Pooled pair-frame frequency (%)", ascending=False,
        ).iloc[0]
        selected_i = int(selected_pair_row["Residue i index"])
        selected_j = int(selected_pair_row["Residue j index"])
    else:
        first_position, second_position = map(int, selected_contact_pair)
        selected_i = first_position - construct_start_residue
        selected_j = second_position - construct_start_residue
        if not (0 <= selected_i < number_of_biological_residues
                and 0 <= selected_j < number_of_biological_residues):
            raise ValueError("selected_contact_pair is outside this construct.")
        selected_i, selected_j = min(selected_i, selected_j), max(selected_i, selected_j)
        selected_pair_row = primary_pair_df[
            (primary_pair_df["Residue i index"] == selected_i)
            & (primary_pair_df["Residue j index"] == selected_j)
        ].iloc[0]
    selected_pair_label = selected_pair_row["Pair label"]
    selected_pair_counts = contact_frame_pair_count_arrays[
        primary_cutoff_index, :, selected_i, selected_j
    ].astype(int)
    selected_pair_presence = selected_pair_counts > 0
    selected_pair_prevalence = np.divide(
        100.0 * selected_pair_counts,
        contact_eligible_pairs_per_frame,
        out=np.zeros(len(contact_frames), dtype=float),
        where=contact_eligible_pairs_per_frame > 0,
    )
    table = pd.DataFrame({
        "Frame": contact_frames,
        "Time (ns)": frame_times_ns,
        "Pair label": selected_pair_label,
        "Contact present somewhere": selected_pair_presence,
        "Molecule pairs containing contact": selected_pair_counts,
        "Eligible same-cluster molecule pairs": contact_eligible_pairs_per_frame,
        "Per-frame pair prevalence (%)": selected_pair_prevalence,
        "Selected non-monomer clusters": contact_selected_cluster_count_per_frame,
        "Selected molecules": contact_selected_molecule_count_per_frame,
        "Selected population present": contact_has_selected_population_per_frame,
    })
    safe_pair_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", selected_pair_label)
    return (table, selected_pair_label, safe_pair_stem,
            selected_pair_presence, selected_pair_prevalence)


def top_contact_partners(primary_pair_df, number_of_biological_residues,
                         residue_labels, residue_positions):
    """Three partners per source residue with original pooled-frequency ranking."""
    partner_records = []
    for source_index in range(number_of_biological_residues):
        rows = primary_pair_df[
            (primary_pair_df["Residue i index"] == source_index)
            | (primary_pair_df["Residue j index"] == source_index)
        ].copy()
        rows["Partner index"] = np.where(
            rows["Residue i index"] == source_index,
            rows["Residue j index"], rows["Residue i index"],
        ).astype(int)
        rows = rows.sort_values(
            ["Pooled pair-frame frequency (%)", "Persistence across all frames (%)"],
            ascending=False,
        ).head(3)
        for rank, (_, row) in enumerate(rows.iterrows(), start=1):
            partner_index = int(row["Partner index"])
            partner_records.append({
                "Source residue": residue_labels[source_index],
                "Source position": int(residue_positions[source_index]),
                "Partner rank": rank,
                "Partner residue": residue_labels[partner_index],
                "Partner position": int(residue_positions[partner_index]),
                "Pair label": row["Pair label"],
                "Persistence (%)": row["Persistence across all frames (%)"],
                "Breadth when present (%)": row["Breadth when present (%)"],
                "Pooled pair-frame frequency (%)": row["Pooled pair-frame frequency (%)"],
            })
    return pd.DataFrame(partner_records)


def temporal_contact_blocks(contact_cutoffs_A, contact_primary_cutoff_A,
                            contact_frame_pair_count_arrays,
                            contact_eligible_pairs_per_frame, contact_frames,
                            frame_times_ns, number_of_biological_residues,
                            residue_labels, late_window_start_ns,
                            myc_contact_pair_frequency_matrix_by_cutoff):
    """Four contiguous blocks and late-window matrix with saved denominators."""
    primary_cutoff_index = list(contact_cutoffs_A).index(contact_primary_cutoff_A)
    primary_counts = contact_frame_pair_count_arrays[primary_cutoff_index].astype(float)
    block_indices = [indices for indices in np.array_split(np.arange(len(contact_frames)), 4) if len(indices)]
    block_metric_records = []
    block_matrices = {}
    for block_number, indices in enumerate(block_indices, start=1):
        denominator = float(contact_eligible_pairs_per_frame[indices].sum())
        block_matrix = (
            100.0 * primary_counts[indices].sum(axis=0) / denominator
            if denominator else np.zeros((number_of_biological_residues, number_of_biological_residues))
        )
        block_matrices[block_number] = block_matrix
        for residue_i in range(number_of_biological_residues):
            for residue_j in range(residue_i, number_of_biological_residues):
                block_metric_records.append({
                    "Block": block_number,
                    "First frame": int(contact_frames[indices[0]]),
                    "Last frame": int(contact_frames[indices[-1]]),
                    "First time (ns)": frame_times_ns[indices[0]],
                    "Last time (ns)": frame_times_ns[indices[-1]],
                    "Eligible pair-frame denominator": int(denominator),
                    "Pair label": f"{residue_labels[residue_i]}–{residue_labels[residue_j]}",
                    "Residue i index": residue_i,
                    "Residue j index": residue_j,
                    "Pooled pair-frame frequency (%)": block_matrix[residue_i, residue_j],
                })
    contact_block_metrics_df = pd.DataFrame(block_metric_records)
    contact_time_values = np.asarray(frame_times_ns)
    late_indices = np.flatnonzero(contact_time_values >= late_window_start_ns)
    full_matrix = myc_contact_pair_frequency_matrix_by_cutoff[float(contact_primary_cutoff_A)]
    late_matrix = None
    if len(late_indices):
        late_denominator = float(contact_eligible_pairs_per_frame[late_indices].sum())
        late_matrix = (
            100.0 * primary_counts[late_indices].sum(axis=0) / late_denominator
            if late_denominator else np.zeros_like(full_matrix)
        )
    return contact_block_metrics_df, block_indices, block_matrices, late_indices, full_matrix, late_matrix


def intra_monomer_clustered_comparison(intra_residue_pair_metrics_df,
                                       contact_primary_cutoff_A,
                                       intra_near_diagonal_mask):
    """Original pivot, difference and ranking for occupancy comparison."""
    cutoff = float(contact_primary_cutoff_A)
    comparison_df = intra_residue_pair_metrics_df[
        (intra_residue_pair_metrics_df["Cutoff (Å)"] == cutoff)
        & (intra_residue_pair_metrics_df["Sequence separation"] > intra_near_diagonal_mask)
    ].pivot_table(
        index=["Pair label", "Residue i index", "Residue j index"],
        columns="Population",
        values="Intramolecular molecule-frame occupancy (%)",
    ).reset_index()
    comparison_df["Clustered minus monomer (percentage points)"] = (
        comparison_df["Non-monomer COG clusters"] - comparison_df["COG monomers"]
    )
    comparison_df["Absolute change (percentage points)"] = np.abs(
        comparison_df["Clustered minus monomer (percentage points)"]
    )
    return comparison_df.sort_values("Absolute change (percentage points)", ascending=False)


def intra_comparison_map_data(intra_contact_frequency_matrices,
                              contact_primary_cutoff_A,
                              number_of_biological_residues,
                              intra_near_diagonal_mask):
    """Original near-diagonal exclusion, shared colour scale and difference map."""
    cutoff = float(contact_primary_cutoff_A)
    monomer_matrix = intra_contact_frequency_matrices[(cutoff, "COG monomers")].copy()
    clustered_matrix = intra_contact_frequency_matrices[(cutoff, "Non-monomer COG clusters")].copy()
    sequence_distance = np.abs(
        np.arange(number_of_biological_residues)[:, None]
        - np.arange(number_of_biological_residues)[None, :]
    )
    near_diagonal = sequence_distance <= intra_near_diagonal_mask
    triangle_mask = np.tril(np.ones_like(near_diagonal, dtype=bool), k=-1)
    display_mask = near_diagonal | triangle_mask
    shared_vmax = max(
        float(np.nanmax(np.where(near_diagonal, np.nan, monomer_matrix))),
        float(np.nanmax(np.where(near_diagonal, np.nan, clustered_matrix))),
    )
    shared_vmax = max(shared_vmax, np.finfo(float).eps)
    difference = clustered_matrix - monomer_matrix
    absolute_limit = float(np.nanmax(np.abs(np.where(display_mask, np.nan, difference))))
    absolute_limit = max(absolute_limit, np.finfo(float).eps)
    return monomer_matrix, clustered_matrix, display_mask, shared_vmax, difference, absolute_limit
