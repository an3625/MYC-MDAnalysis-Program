"""Build the established 2.0 cross-construct tables from saved outputs.

The calculations and CSV formatting are copied without changing their order or
scientific thresholds. The 75th percentile is a within-window ranking only.
"""

import numpy as np
import pandas as pd


def build_consensus(bundles, system_ids, *, table_dir, full_length_system,
                    window_length, primary_contact_cutoff_A,
                    hotspot_percentile_within_window,
                    residue_letter_from_label, select_primary_rows):
    TABLE_DIR = table_dir
    FULL_LENGTH_SYSTEM = full_length_system
    WINDOW_LENGTH = window_length
    PRIMARY_CONTACT_CUTOFF_A = primary_contact_cutoff_A
    HOTSPOT_PERCENTILE_WITHIN_WINDOW = hotspot_percentile_within_window

    def get_sequence_map():
        # Prefer full-length mapping because it provides one authoritative sequence.
        sequence = {}
        order = [FULL_LENGTH_SYSTEM] + [
            sid for sid in system_ids
            if sid != FULL_LENGTH_SYSTEM
        ]

        for sid in order:
            if sid not in bundles:
                continue

            rm = bundles[sid]["residue_map"]

            # Version 1.8 biological_residue_mapping.csv uses
            # "MYC residue position".
            if "MYC residue position" in rm.columns:
                position_column = "MYC residue position"
            elif "Residue position" in rm.columns:
                position_column = "Residue position"
            else:
                raise KeyError(
                    f"{sid}: could not identify residue-position column. "
                    f"Available columns: {list(rm.columns)}"
                )

            for _, row in rm.iterrows():
                pos = int(row[position_column])

                label = str(
                    row.get(
                        "Display label",
                        row.get("Residue", "X")
                    )
                )

                letter = residue_letter_from_label(label)

                if letter == "X" and "One-letter code" in rm.columns:
                    letter = str(row["One-letter code"]).strip().upper()

                sequence.setdefault(pos, letter)

        return sequence

    sequence_by_position = get_sequence_map()

    # ---------- Per-residue intermolecular engagement across constructs ----------
    occupancy_records = []
    for sid, bundle in bundles.items():
        df = bundle["residue_occupancy"]
        if df.empty:
            continue
        df = df[np.isclose(df["Cutoff (Å)"].astype(float), PRIMARY_CONTACT_CUTOFF_A)].copy()
        for _, row in df.iterrows():
            occupancy_records.append({
                "Construct": sid,
                "Construct start": bundle["start"],
                "Construct end": bundle["end"],
                "Construct length": bundle["length"],
                "Full length": bundle["is_full_length"],
                "Residue position": int(row["Residue position"]),
                "Residue": row["Residue"],
                "Pooled copy-frame occupancy (%)": float(row["Pooled copy-frame occupancy (%)"]),
                "System-level frame occupancy (%)": float(row.get("System-level frame occupancy (%)", np.nan)),
            })
    all_residue_occupancy_df = pd.DataFrame(occupancy_records)
    all_residue_occupancy_df.to_csv(TABLE_DIR / "cross_construct_per_residue_occupancy.csv", index=False)

    window_occupancy_df = all_residue_occupancy_df[
        (~all_residue_occupancy_df["Full length"])
        & (all_residue_occupancy_df["Construct length"] == WINDOW_LENGTH)
    ].copy()

    # Within-window percentile = recurrence/ranking descriptor ONLY, never an absolute occupancy filter.
    window_occupancy_df["Window hotspot"] = False
    for sid, group in window_occupancy_df.groupby("Construct"):
        threshold = np.nanpercentile(
            group["Pooled copy-frame occupancy (%)"], HOTSPOT_PERCENTILE_WITHIN_WINDOW
        )
        window_occupancy_df.loc[group.index, "Window hotspot"] = (
            group["Pooled copy-frame occupancy (%)"] >= threshold
        )

    consensus_records = []
    for position, group in window_occupancy_df.groupby("Residue position"):
        values = group["Pooled copy-frame occupancy (%)"].to_numpy(float)
        consensus_records.append({
            "Residue position": int(position),
            "Residue": f"{sequence_by_position.get(int(position), 'X')}{int(position)}",
            "Covering windows": int(group["Construct"].nunique()),
            "Median pooled copy-frame occupancy (%)": float(np.nanmedian(values)),
            "Q1 occupancy (%)": float(np.nanquantile(values, 0.25)),
            "Q3 occupancy (%)": float(np.nanquantile(values, 0.75)),
            "Hotspot-supporting windows": int(group.loc[group["Window hotspot"], "Construct"].nunique()),
        })
    consensus_profile_df = pd.DataFrame(consensus_records).sort_values("Residue position")
    consensus_profile_df.to_csv(TABLE_DIR / "stitched_window_contact_consensus.csv", index=False)

    # ---------- Per-residue DSSP difference consensus ----------
    dssp_difference_records = []
    for sid, bundle in bundles.items():
        if bundle["is_full_length"] or bundle["length"] != WINDOW_LENGTH:
            continue
        df = bundle["dssp_residue"]
        if df.empty:
            continue
        mono = df[df["Population"] == "COG monomers"].copy()
        clus = df[df["Population"] == "Non-monomer COG clusters"].copy()
        if mono.empty or clus.empty:
            continue
        merged = mono.merge(clus, on=["Residue index", "Residue position", "Residue"], suffixes=("_monomer", "_clustered"))
        for _, row in merged.iterrows():
            dssp_difference_records.append({
                "Construct": sid,
                "Residue position": int(row["Residue position"]),
                "Helix change (pp)": float(row["Helix propensity (%)_clustered"] - row["Helix propensity (%)_monomer"]),
                "Beta change (pp)": float(row["Beta propensity (%)_clustered"] - row["Beta propensity (%)_monomer"]),
            })
    dssp_difference_df = pd.DataFrame(dssp_difference_records)
    dssp_difference_df.to_csv(TABLE_DIR / "cross_window_dssp_residue_changes.csv", index=False)

    # ---------- Cross-window residue-pair consensus ----------
    pair_records = []
    for sid, bundle in bundles.items():
        if bundle["is_full_length"] or bundle["length"] != WINDOW_LENGTH:
            continue
        df = select_primary_rows(bundle["pair_metrics"])
        if df.empty:
            continue
        temp = df.copy()
        temp["Construct"] = sid
        pair_records.append(temp)
    window_pair_df = pd.concat(pair_records, ignore_index=True) if pair_records else pd.DataFrame()
    if not window_pair_df.empty:
        pair_consensus_df = window_pair_df.groupby(
            ["Residue i position", "Residue j position", "Residue i", "Residue j", "Pair label"],
            as_index=False,
        ).agg(
            covering_windows=("Construct", "nunique"),
            median_persistence_percent=("Persistence across all frames (%)", "median"),
            median_breadth_percent=("Breadth when present (%)", "median"),
            median_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "median"),
            max_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "max"),
        )
    else:
        pair_consensus_df = pd.DataFrame()
    pair_consensus_df.to_csv(TABLE_DIR / "cross_window_residue_pair_consensus.csv", index=False)

    print("Consensus tables built without applying any absolute >=70% contact threshold.")

    return (sequence_by_position, all_residue_occupancy_df,
            consensus_profile_df, dssp_difference_df, pair_consensus_df)
