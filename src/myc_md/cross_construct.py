"""Established 1.9 cross-construct numerical summaries from saved 1.8 outputs."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY_CONTACT_CUTOFF_A = 5.0
LATE_WINDOW_START_NS = 350.0
WINDOW_LENGTH_FOR_CONSENSUS = 70
HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW = 75.0
MINIMUM_WINDOW_SUPPORT_FOR_AUTO_REGION = 2
AUTO_REGION_MINIMUM_LENGTH = 3
AUTO_REGION_MAXIMUM_GAP = 2
TOP_PAIRS_IN_DETAILED_FIGURE = 12
APPENDIX_TOP_N_PAIRS = 5

# Retain the historical user-curated row as an output-compatibility input.
# Its placeholder text still needs author review before publication.
REGION_DEFINITIONS = ({
    "Region": "CR1", "Start": 91, "End": 160,
    "Experimental findings": "Lab-identified CR1 region; replace with the exact experimental finding.",
    "Experimental source": "ADD LAB DATASET OR CITATION",
    "Proposed sticker/spacer role": "To be interpreted after integrating experiment and simulation.",
},)


def _csv(table_dir: Path, name: str, *, required: bool) -> pd.DataFrame:
    path = table_dir / name
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(path)


def load_bundles(output_base: Path) -> dict[str, dict]:
    """Load one result bundle per construct in the original range order."""
    import json

    output_base = Path(output_base)
    systems = []
    for root in output_base.glob("MYC_*"):
        manifest_path = root / "analysis_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        systems.append((int(manifest["construct_start_residue"]),
                        int(manifest["construct_end_residue"]), root.name, root, manifest))
    if not systems:
        raise FileNotFoundError(f"No per-system output bundles under {output_base}")
    bundles = {}
    for start, end, system_id, root, manifest in sorted(systems):
        table_dir = root / "tables"
        bundle = {
            "system_id": system_id,
            "construct_start": start, "construct_end": end,
            "construct_length": end - start + 1,
            "number_of_molecules": int(manifest["number_of_molecules"]),
            "fallback_box_length_A": float(manifest["manual_box_lengths_A"][0]),
            "is_full_length": (start, end) == (1, 350),
            "output_root": root, "table_dir": table_dir,
            "cluster_metrics": _csv(table_dir, "cog_cluster_metrics_by_frame.csv", required=True),
            "cluster_rg": _csv(table_dir, "cluster_rg_against_size.csv", required=True),
            "cluster_rg_summary": _csv(table_dir, "cluster_rg_size_summary.csv", required=True),
            "chain_rg_summary": _csv(table_dir, "single_chain_rg_by_population.csv", required=True),
            "residue_mapping": _csv(table_dir, "biological_residue_mapping.csv", required=True),
            "dssp_summary": _csv(table_dir, "dssp_population_summary.csv", required=False),
            "dssp_residue": _csv(table_dir, "dssp_per_residue_propensity.csv", required=False),
            "dssp_cluster_size": _csv(
                table_dir, "dssp_propensity_against_exact_cluster_size_assembly_weighted.csv",
                required=False),
            "pair_metrics": _csv(
                table_dir, "inter_residue_pair_persistence_breadth_frequency.csv", required=False),
            "residue_occupancy": _csv(
                table_dir, "inter_per_residue_copy_frame_occupancy.csv", required=False),
            "intra_metrics": _csv(
                table_dir, "intramolecular_residue_pair_occupancy.csv", required=False),
        }
        timelines = sorted(table_dir.glob("selected_pair_timeline_*.csv"))
        bundle["selected_pair_timeline"] = pd.read_csv(timelines[0]) if timelines else pd.DataFrame()
        matrices = table_dir / "inter_contact_matrices.npz"
        with np.load(matrices, allow_pickle=False) as data:
            bundle["contact_matrices"] = {key: np.array(data[key]) for key in data.files}
        bundles[system_id] = bundle
    return bundles


def _dssp_population_row(dataframe: pd.DataFrame, prefix: str, fallback: str):
    if dataframe.empty:
        return None
    matching = dataframe[dataframe["Population"].astype(str).str.startswith(prefix)]
    if len(matching):
        return matching.iloc[0]
    exact = dataframe[dataframe["Population"] == fallback]
    return exact.iloc[0] if len(exact) else None


def simulation_summary(bundles: dict[str, dict]) -> pd.DataFrame:
    """Reproduce 1.9 Table 2, including its descriptive tertile classes."""
    records = []
    for system_id, bundle in bundles.items():
        cluster = bundle["cluster_metrics"].copy()
        maximum_time = float(cluster["Time (ns)"].max())
        late = cluster[cluster["Time (ns)"] >= LATE_WINDOW_START_NS]
        late_note = f"≥{LATE_WINDOW_START_NS:g} ns"
        if late.empty:
            fallback_start = float(cluster["Time (ns)"].quantile(0.75))
            late = cluster[cluster["Time (ns)"] >= fallback_start]
            late_note = f"final quartile (≥{fallback_start:.1f} ns)"
        rg = bundle["chain_rg_summary"]
        monomer_rg_rows = rg[rg["Population"] == "Monomer"]
        clustered_rg_rows = rg[rg["Population"] == "Clustered"]
        monomer_rg = float(monomer_rg_rows.iloc[0]["median"]) if len(monomer_rg_rows) else np.nan
        clustered_rg = float(clustered_rg_rows.iloc[0]["median"]) if len(clustered_rg_rows) else np.nan
        dssp = bundle["dssp_summary"]
        monomer_dssp = _dssp_population_row(dssp, "Monomers,", "COG monomers")
        cluster_dssp = _dssp_population_row(dssp, "Clusters,", "Non-monomer COG clusters")
        monomer_helix = float(monomer_dssp["Helix propensity (%)"]) if monomer_dssp is not None else np.nan
        cluster_helix = float(cluster_dssp["Helix propensity (%)"]) if cluster_dssp is not None else np.nan
        monomer_beta = float(monomer_dssp["Beta propensity (%)"]) if monomer_dssp is not None else np.nan
        cluster_beta = float(cluster_dssp["Beta propensity (%)"]) if cluster_dssp is not None else np.nan
        pairs = bundle["pair_metrics"]
        primary = pairs[pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A].copy() if not pairs.empty else pd.DataFrame()
        primary = primary[primary["Pair-frame event count"] > 0] if not primary.empty else primary
        if len(primary):
            top = primary.sort_values("Pooled pair-frame frequency (%)", ascending=False).iloc[0]
            pair_label = top["Pair label"]
            persistence = float(top["Persistence across all frames (%)"])
            breadth = float(top["Breadth when present (%)"])
            pooled = float(top["Pooled pair-frame frequency (%)"])
        else:
            pair_label = "Not available"
            persistence = breadth = pooled = np.nan
        molecules = int(bundle["number_of_molecules"])
        late_clustered = float(late["Fraction of molecules clustered (%)"].median())
        late_largest = float(late["Largest cluster size"].median())
        records.append({
            "Construct": system_id,
            "Residue range": f"{bundle['construct_start']}–{bundle['construct_end']}",
            "Construct start": bundle["construct_start"],
            "Construct end": bundle["construct_end"],
            "Construct length": bundle["construct_length"],
            "Molecules": molecules,
            "Fallback box length (Å)": bundle["fallback_box_length_A"],
            "Analysed trajectory interval (ns)": f"0–{maximum_time:g}",
            "Late analysis interval": late_note,
            "Late median molecules clustered (%)": late_clustered,
            "Late median largest cluster (molecules)": late_largest,
            "Late median largest cluster (% molecules)": 100.0 * late_largest / molecules,
            "Median monomer CA Rg (Å)": monomer_rg,
            "Median clustered-chain CA Rg (Å)": clustered_rg,
            "Clustered minus monomer CA Rg (Å)": clustered_rg - monomer_rg,
            "Late monomer helix propensity (%)": monomer_helix,
            "Late clustered helix propensity (%)": cluster_helix,
            "Clustered minus monomer helix (percentage points)": cluster_helix - monomer_helix,
            "Late monomer beta propensity (%)": monomer_beta,
            "Late clustered beta propensity (%)": cluster_beta,
            "Clustered minus monomer beta (percentage points)": cluster_beta - monomer_beta,
            "Strongest residue pair": pair_label,
            "Strongest-pair persistence (%)": persistence,
            "Strongest-pair breadth when present (%)": breadth,
            "Strongest-pair pooled frequency (%)": pooled,
            "Full-length concentration caveat": (
                "Full-length system is not concentration matched to 70-residue windows"
                if bundle["is_full_length"] else ""),
        })
    table = pd.DataFrame(records).sort_values(
        ["Construct start", "Construct end", "Construct"]).reset_index(drop=True)
    source = table[~table["Full-length concentration caveat"].astype(bool)]
    if len(source) >= 3:
        lower = float(source["Late median molecules clustered (%)"].quantile(1 / 3))
        upper = float(source["Late median molecules clustered (%)"].quantile(2 / 3))
    else:
        lower = float(table["Late median molecules clustered (%)"].min())
        upper = float(table["Late median molecules clustered (%)"].max())
    table["Assembly classification"] = table["Late median molecules clustered (%)"].map(
        lambda value: "Weak" if value <= lower else "Strong" if value >= upper else "Intermediate")
    front = [
        "Construct", "Residue range", "Analysed trajectory interval (ns)",
        "Late analysis interval", "Late median molecules clustered (%)",
        "Late median largest cluster (molecules)", "Late median largest cluster (% molecules)",
        "Median monomer CA Rg (Å)", "Median clustered-chain CA Rg (Å)",
        "Clustered minus monomer helix (percentage points)",
        "Clustered minus monomer beta (percentage points)", "Strongest residue pair",
        "Strongest-pair persistence (%)", "Strongest-pair breadth when present (%)",
        "Strongest-pair pooled frequency (%)", "Assembly classification",
    ]
    return table[front + [column for column in table if column not in front]]


def detailed_construct_id(summary: pd.DataFrame) -> str:
    windows = summary[summary["Construct length"] == WINDOW_LENGTH_FOR_CONSENSUS]
    pool = windows if len(windows) else summary
    ordered = pool.sort_values("Late median molecules clustered (%)", ascending=False)
    top_third = ordered.head(max(1, math.ceil(len(ordered) / 3)))
    return str(top_third.iloc[len(top_third) // 2]["Construct"])


def detailed_top_pairs(bundles: dict[str, dict], construct: str) -> pd.DataFrame:
    pairs = bundles[construct]["pair_metrics"]
    pairs = pairs[(pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A)
                  & (pairs["Pair-frame event count"] > 0)].copy()
    return pairs.sort_values("Pooled pair-frame frequency (%)", ascending=False).head(
        TOP_PAIRS_IN_DETAILED_FIGURE).copy()


def amino_acid_from_label(label: str) -> str:
    match = re.match(r"([A-Z])", str(label))
    return match.group(1) if match else "X"


def residue_chemistry(amino_acid: str) -> str:
    aa = amino_acid.upper()
    if aa in {"D", "E"}: return "acidic"
    if aa in {"K", "R"}: return "basic"
    if aa in {"F", "Y", "W", "H"}: return "aromatic"
    if aa in {"A", "V", "I", "L", "M", "P", "G", "C"}: return "hydrophobic/nonpolar"
    if aa in {"S", "T", "N", "Q"}: return "polar"
    return "other"


def interaction_chemistry(pair_label: str) -> str:
    parts = re.split(r"[–-]", str(pair_label))
    if len(parts) != 2:
        return "mixed/other"
    classes = {residue_chemistry(amino_acid_from_label(part)) for part in parts}
    if classes == {"acidic", "basic"}: return "acidic–basic / electrostatic"
    if "aromatic" in classes: return "aromatic-involving"
    if classes == {"hydrophobic/nonpolar"}: return "hydrophobic/nonpolar"
    if classes == {"acidic"} or classes == {"basic"}: return "like-charge class"
    if "polar" in classes: return "polar/mixed"
    return "mixed/other"


def occupancy_consensus(bundles: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, str]]:
    records = []
    letters = {}
    for system_id, bundle in bundles.items():
        occupancy = bundle["residue_occupancy"]
        if occupancy.empty:
            continue
        selected = occupancy[occupancy["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A].copy()
        for _, row in selected.iterrows():
            position = int(row["Residue position"])
            label = str(row["Residue"])
            records.append({
                "Construct": system_id, "Construct length": bundle["construct_length"],
                "Full length": bundle["is_full_length"], "Residue position": position,
                "Residue": label,
                "Pooled copy-frame occupancy (%)": float(row["Pooled copy-frame occupancy (%)"]),
            })
            letters[position] = amino_acid_from_label(label)
    all_occupancy = pd.DataFrame(records)
    windows = all_occupancy[(all_occupancy["Construct length"] == WINDOW_LENGTH_FOR_CONSENSUS)
                            & (~all_occupancy["Full length"])].copy()
    if windows.empty:
        windows = all_occupancy[~all_occupancy["Full length"]].copy()
    windows["Hotspot threshold (%)"] = windows.groupby("Construct")[
        "Pooled copy-frame occupancy (%)"].transform(
            lambda values: np.percentile(values, HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW))
    windows["Window hotspot"] = (
        windows["Pooled copy-frame occupancy (%)"] >= windows["Hotspot threshold (%)"])
    consensus_records = []
    for position, group in windows.groupby("Residue position", sort=True):
        values = group["Pooled copy-frame occupancy (%)"].to_numpy(dtype=float)
        support = int(group.loc[group["Window hotspot"], "Construct"].nunique())
        coverage = int(group["Construct"].nunique())
        consensus_records.append({
            "Residue position": int(position), "Residue": group["Residue"].iloc[0],
            "Windows containing residue": coverage,
            "Median pooled copy-frame occupancy (%)": float(np.median(values)),
            "Q1 occupancy (%)": float(np.quantile(values, 0.25)),
            "Q3 occupancy (%)": float(np.quantile(values, 0.75)),
            "Hotspot-supporting windows": support,
            "Hotspot support fraction (%)": 100.0 * support / coverage,
        })
    consensus = pd.DataFrame(consensus_records).sort_values("Residue position")
    return all_occupancy, windows, consensus, letters


def pair_consensus(bundles: dict[str, dict]) -> pd.DataFrame:
    records = []
    for system_id, bundle in bundles.items():
        if bundle["construct_length"] != WINDOW_LENGTH_FOR_CONSENSUS or bundle["is_full_length"]:
            continue
        pairs = bundle["pair_metrics"]
        if pairs.empty:
            continue
        selected = pairs[(pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A)
                         & (pairs["Pair-frame event count"] > 0)].copy()
        selected["Construct"] = system_id
        records.append(selected)
    joined = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if joined.empty:
        return pd.DataFrame()
    return joined.groupby([
        "Residue i position", "Residue j position", "Residue i", "Residue j", "Pair label",
    ], as_index=False).agg(
        covering_windows=("Construct", "nunique"),
        median_persistence_percent=("Persistence across all frames (%)", "median"),
        median_breadth_percent=("Breadth when present (%)", "median"),
        median_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "median"),
        maximum_pooled_frequency_percent=("Pooled pair-frame frequency (%)", "max"),
    )


def merge_positions_into_regions(positions: list[int], maximum_gap: int,
                                 minimum_length: int) -> list[tuple[int, int]]:
    if not positions:
        return []
    ordered = sorted(set(positions))
    regions = []
    start = previous = ordered[0]
    for position in ordered[1:]:
        if position - previous <= maximum_gap + 1:
            previous = position
            continue
        if previous - start + 1 >= minimum_length:
            regions.append((start, previous))
        start = previous = position
    if previous - start + 1 >= minimum_length:
        regions.append((start, previous))
    return regions


def region_tables(consensus: pd.DataFrame, windows: pd.DataFrame,
                  pairs: pd.DataFrame, letters: dict[int, str],
                  region_definitions=REGION_DEFINITIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold = float(np.percentile(
        consensus["Median pooled copy-frame occupancy (%)"],
        HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW))
    candidates = consensus.loc[
        (consensus["Median pooled copy-frame occupancy (%)"] >= threshold)
        & (consensus["Hotspot-supporting windows"] >= MINIMUM_WINDOW_SUPPORT_FOR_AUTO_REGION),
        "Residue position"].astype(int).tolist()
    auto_regions = merge_positions_into_regions(
        candidates, AUTO_REGION_MAXIMUM_GAP, AUTO_REGION_MINIMUM_LENGTH)
    detected = pd.DataFrame([{
        "Region": f"Simulation hotspot {index}", "Start": start, "End": end,
        "Detection rule": (
            f"Median occupancy ≥ {HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW:g}th percentile "
            f"and support from ≥{MINIMUM_WINDOW_SUPPORT_FOR_AUTO_REGION} windows"),
    } for index, (start, end) in enumerate(auto_regions, start=1)])
    regions = [dict(region) for region in region_definitions]
    named_ranges = [(int(region["Start"]), int(region["End"])) for region in regions]
    for row in detected.to_dict("records"):
        start, end = int(row["Start"]), int(row["End"])
        auto_set = set(range(start, end + 1))
        overlaps_named = any(
            len(auto_set & set(range(a, b + 1))) / max(1, min(len(auto_set), b - a + 1)) >= 0.5
            for a, b in named_ranges)
        if not overlaps_named:
            regions.append({
                "Region": row["Region"], "Start": start, "End": end,
                "Experimental findings": "No experimental assignment supplied; simulation-derived candidate region.",
                "Experimental source": "Not applicable / requires validation",
                "Proposed sticker/spacer role": "Candidate sticker-rich region; provisional simulation-derived interpretation.",
            })

    def chemistry(positions: list[int]) -> str:
        counts = Counter(residue_chemistry(letters.get(int(position), "X")) for position in positions)
        return "; ".join(f"{key}: {value}" for key, value in counts.most_common())

    records = []
    for region in regions:
        start, end = int(region["Start"]), int(region["End"])
        profile = consensus[consensus["Residue position"].between(start, end)].copy()
        profile = profile.sort_values("Median pooled copy-frame occupancy (%)", ascending=False)
        key_positions = profile.head(5)["Residue position"].astype(int).tolist()
        key_residues = ", ".join(f"{letters.get(int(position), 'X')}{int(position)}"
                                 for position in key_positions) if key_positions else "Not covered"
        covering = sorted(windows[windows["Residue position"].between(start, end)]["Construct"].unique())
        supporting = sorted(windows[
            windows["Residue position"].between(start, end) & windows["Window hotspot"]
        ]["Construct"].unique())
        representative = None
        if not pairs.empty:
            regional = pairs[
                pairs["Residue i position"].between(start, end)
                | pairs["Residue j position"].between(start, end)
            ].sort_values("median_pooled_frequency_percent", ascending=False)
            if len(regional):
                representative = regional.iloc[0]
        if representative is None:
            main_partners = "Not available"
            persistence = breadth = pooled = np.nan
        else:
            main_partners = representative["Pair label"]
            persistence = float(representative["median_persistence_percent"])
            breadth = float(representative["median_breadth_percent"])
            pooled = float(representative["median_pooled_frequency_percent"])
        median_occupancy = float(profile["Median pooled copy-frame occupancy (%)"].median()) if len(profile) else np.nan
        maximum_occupancy = float(profile["Median pooled copy-frame occupancy (%)"].max()) if len(profile) else np.nan
        evidence = (
            f"{len(supporting)}/{len(covering)} covering windows contained at least one "
            f"within-window top-quartile hotspot; median residue occupancy {median_occupancy:.3g}%"
            if covering else "Region not covered by the concentration-matched windows")
        records.append({
            "Region": region["Region"], "Residue boundaries": f"{start}–{end}",
            "Experimental findings": region.get("Experimental findings", "ADD EXPERIMENTAL FINDING"),
            "Experimental source": region.get("Experimental source", "ADD CITATION"),
            "Simulation evidence": evidence,
            "Windows covering region": ", ".join(covering),
            "Windows supporting region": ", ".join(supporting),
            "Key simulation hotspot residues": key_residues,
            "Main interaction partners / representative pair": main_partners,
            "Median regional residue occupancy (%)": median_occupancy,
            "Maximum consensus residue occupancy (%)": maximum_occupancy,
            "Representative-pair persistence (%)": persistence,
            "Representative-pair breadth when present (%)": breadth,
            "Representative-pair pooled frequency (%)": pooled,
            "Dominant chemistry of key residues": chemistry(key_positions),
            "Proposed sticker/spacer role": region.get(
                "Proposed sticker/spacer role", "Candidate role requires experiment-informed interpretation"),
            "Interpretation / limitations": (
                "Metrics are derived from concentration-matched 70-residue windows at 5 Å. "
                "Proposed sticker roles are hypotheses, not direct experimental assignments."),
        })
    return detected, pd.DataFrame(records)


def supplementary_top_pairs(bundles: dict[str, dict], summary: pd.DataFrame) -> pd.DataFrame:
    records = []
    for system_id in summary["Construct"]:
        pairs = bundles[system_id]["pair_metrics"]
        selected = pairs[
            (pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A)
            & (pairs["Pair-frame event count"] > 0)
        ].sort_values("Pooled pair-frame frequency (%)", ascending=False)
        for rank, (_, row) in enumerate(selected.head(APPENDIX_TOP_N_PAIRS).iterrows(), start=1):
            records.append({
                "Construct": system_id, "Rank": rank, "Residue pair": row["Pair label"],
                "Persistence (%)": row["Persistence across all frames (%)"],
                "Breadth when present (%)": row["Breadth when present (%)"],
                "Pooled pair-frame frequency (%)": row["Pooled pair-frame frequency (%)"],
                "Sequence-based chemical category": interaction_chemistry(row["Pair label"]),
            })
    return pd.DataFrame(records)


def contact_metric_definitions() -> pd.DataFrame:
    return pd.DataFrame([
        {"Quantity": "Persistence", "Definition": "Percentage of analysed frames in which at least one eligible same-cluster MYC pair contained the residue-pair contact."},
        {"Quantity": "Breadth when present", "Definition": "Mean percentage of eligible same-cluster MYC pairs containing the contact, conditional on the contact being present in that frame."},
        {"Quantity": "Pooled pair-frame frequency", "Definition": "Total molecule-pair/frame contact events divided by all eligible same-cluster molecule-pair/frame opportunities."},
        {"Quantity": "Per-residue copy-frame occupancy", "Definition": "Percentage of clustered molecule-copy/frame observations in which the residue contacted at least one partner MYC."},
    ])


def build_tables(bundles: dict[str, dict]) -> dict[str, pd.DataFrame]:
    """Return the nine 1.9 scientific/report tables, without figures or batch execution."""
    summary = simulation_summary(bundles)
    all_occupancy, windows, consensus, letters = occupancy_consensus(bundles)
    pairs = pair_consensus(bundles)
    detected, regions = region_tables(consensus, windows, pairs, letters)
    detailed = detailed_construct_id(summary)
    return {
        "Table_2_simulation_summary.csv": summary,
        "Figure_3_top_pair_metrics.csv": detailed_top_pairs(bundles, detailed),
        "cross_construct_per_residue_occupancy.csv": all_occupancy,
        "stitched_window_consensus_profile.csv": consensus,
        "cross_window_residue_pair_consensus.csv": pairs,
        "simulation_detected_hotspot_regions.csv": detected,
        "Table_1_comprehensive_region_summary.csv": regions,
        f"Supplementary_top_{APPENDIX_TOP_N_PAIRS}_pairs_all_constructs.csv": supplementary_top_pairs(bundles, summary),
        "contact_metric_definitions.csv": contact_metric_definitions(),
    }
