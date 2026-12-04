"""Direct epsilon sensitivity from existing PBC molecule-COG caches.

The calculation and presentation statements come from the validated 2.1
notebook, with its scientific parameters unchanged. No trajectory is opened.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from .sensitivity_core import pbc_distance_matrix, frame_time_mapping, dbscan_cluster_metrics

EPSILON_VALUES_A = np.array([40.0, 45.0, 50.0, 55.0, 60.0], dtype=float)
PRIMARY_EPSILON_A = 50.0
DBSCAN_MIN_SAMPLES = 1
LATE_WINDOW_START_NS = 350.0
FIGURE_DPI = 300

def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def run_sensitivity(source_root: Path, output_root: Path, selected_systems: tuple[str, ...] | None = None) -> list[Path]:
    """Recompute only COG DBSCAN clustering for the established epsilon sweep."""
    source_root=Path(source_root).resolve()
    output_root=Path(output_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    CACHE_ROOT_CANDIDATES=[
        source_root,
        source_root.parent/"Multi_frame_analysis_1.8_outputs",
    ]
    for root in CACHE_ROOT_CANDIDATES:
        root=root.resolve()
        if output_root==root or output_root.is_relative_to(root) or root.is_relative_to(output_root):
            raise ValueError("Sensitivity output must be separate from cached inputs")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Choose a new, empty output directory: {output_root}")
    source_files=sorted(
        path for root in CACHE_ROOT_CANDIDATES if root.is_dir()
        for path in root.rglob("*")
        if path.is_file() and (
            path.name=="analysis_manifest.json"
            or path.name in {"pbc_molecule_cogs.npz","pbc_molecule_cogs.csv","cog_cluster_metrics_by_frame.csv"}
        )
    )
    input_digests={str(path):_sha256(path) for path in source_files}
    OUTPUT_ROOT=output_root
    FIGURE_DIR=OUTPUT_ROOT/"figures"
    TABLE_DIR=OUTPUT_ROOT/"tables"
    for folder in (OUTPUT_ROOT,FIGURE_DIR,TABLE_DIR):
        folder.mkdir(parents=True,exist_ok=True)
    SAVE_PDF=True
    pd.set_option("display.max_columns",100)
    pd.set_option("display.width",180)

    # Original calculation section 3
    # ============================================================
    # 2. DISCOVER CACHED SYSTEMS
    # ============================================================

    def parse_system_range(system_id):
        match = re.fullmatch(r"MYC_(\d+)-(\d+)", str(system_id))
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2))


    def system_sort_key(system_id):
        bounds = parse_system_range(system_id)
        if bounds is None:
            return (2, 10**9, 10**9)
        start, end = bounds
        # Full-length comparator first, then sliding windows in sequence order.
        if start == 1 and end == 350:
            return (0, start, end)
        return (1, start, end)


    def discover_cached_systems():
        roots = [root for root in CACHE_ROOT_CANDIDATES if root.exists()]
        if not roots:
            raise FileNotFoundError(
                "Could not find Multi_frame_analysis_1.8_batch_outputs or "
                "Multi_frame_analysis_1.8_outputs in the current project folder."
            )

        discovered = {}

        # Root order establishes preference: batch outputs first.
        for root in roots:
            for npz_path in root.rglob("pbc_molecule_cogs.npz"):
                system_id = next(
                    (part for part in npz_path.parts if re.fullmatch(r"MYC_\d+-\d+", part)),
                    None,
                )
                if system_id is None or system_id in discovered:
                    continue

                system_dir = next(
                    (parent for parent in [npz_path.parent, *npz_path.parents]
                     if parent.name == system_id),
                    None,
                )
                if system_dir is None:
                    continue

                cog_csv = system_dir / "tables" / "pbc_molecule_cogs.csv"
                manifest = system_dir / "analysis_manifest.json"
                old_metrics = system_dir / "tables" / "cog_cluster_metrics_by_frame.csv"

                discovered[system_id] = {
                    "system_id": system_id,
                    "system_dir": system_dir,
                    "cog_npz": npz_path,
                    "cog_csv": cog_csv if cog_csv.exists() else None,
                    "manifest": manifest if manifest.exists() else None,
                    "old_metrics": old_metrics if old_metrics.exists() else None,
                    "source_root": root,
                }

        if not discovered:
            raise FileNotFoundError(
                "No cached pbc_molecule_cogs.npz files were found. "
                "This notebook deliberately does not reopen trajectories."
            )

        return dict(sorted(discovered.items(), key=lambda item: system_sort_key(item[0])))


    systems = discover_cached_systems()
    if selected_systems is not None:
        unknown = [system_id for system_id in selected_systems if system_id not in systems]
        if unknown:
            raise ValueError(f"Unknown cached construct(s): {unknown}")
        if not selected_systems or len(set(selected_systems)) != len(selected_systems):
            raise ValueError("Select one or more unique cached constructs")
        systems = {system_id: info for system_id, info in systems.items()
                   if system_id in selected_systems}

    system_discovery_df = pd.DataFrame([
        {
            "Construct": sid,
            "COG cache": str(info["cog_npz"]),
            "Frame/time CSV found": info["cog_csv"] is not None,
            "Manifest found": info["manifest"] is not None,
            "Existing 50 Å metrics found": info["old_metrics"] is not None,
        }
        for sid, info in systems.items()
    ])

    system_discovery_df.to_csv(TABLE_DIR / "discovered_cached_cog_systems.csv", index=False)
    print(f"\nDiscovered {len(systems)} cached systems.")

    # Original calculation section 5
    # ============================================================
    # 3. HELPERS: TIME MAPPING, PBC DISTANCES, CLUSTER METRICS
    # ============================================================








    # Original calculation section 6
    # ============================================================
    # 4. RUN EPSILON SENSITIVITY FROM CACHED COGS ONLY
    # ============================================================

    per_frame_records = []
    cache_audit_records = []

    for system_number, (system_id, info) in enumerate(systems.items(), start=1):
        print(f"[{system_number}/{len(systems)}] {system_id}")

        cached = np.load(info["cog_npz"])
        required_keys = {"frames", "cogs", "box_dimensions"}
        missing = required_keys.difference(cached.files)
        if missing:
            raise KeyError(f"{system_id}: COG cache is missing keys: {sorted(missing)}")

        frames = np.asarray(cached["frames"], dtype=int)
        cogs = np.asarray(cached["cogs"], dtype=float)
        box_dimensions = np.asarray(cached["box_dimensions"], dtype=float)

        if cogs.ndim != 3 or cogs.shape[2] != 3:
            raise ValueError(f"{system_id}: unexpected COG shape {cogs.shape}")
        if len(frames) != cogs.shape[0] or box_dimensions.shape[0] != cogs.shape[0]:
            raise ValueError(f"{system_id}: frame/COG/box cache lengths do not agree")

        number_of_molecules = int(cogs.shape[1])
        times_ns = frame_time_mapping(info, frames)

        cache_audit_records.append({
            "Construct": system_id,
            "Frames": int(len(frames)),
            "Molecules": number_of_molecules,
            "First time (ns)": float(times_ns[0]),
            "Last time (ns)": float(times_ns[-1]),
            "Late frames >=350 ns": int(np.sum(times_ns >= LATE_WINDOW_START_NS)),
        })

        if not np.any(times_ns >= LATE_WINDOW_START_NS):
            warnings.warn(f"{system_id}: no frames >= {LATE_WINDOW_START_NS:g} ns; late summary will be unavailable.")

        # Distance matrix depends on coordinates/box, not on epsilon. Compute once per frame.
        for local_index, (frame, time_ns) in enumerate(zip(frames, times_ns)):
            lengths = box_dimensions[local_index, :3]
            if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0):
                raise ValueError(f"{system_id}, frame {frame}: invalid cached box lengths {lengths}")

            distance_matrix = pbc_distance_matrix(cogs[local_index], lengths)

            for eps_A in EPSILON_VALUES_A:
                clustered_pct, largest_pct, largest_n, _ = dbscan_cluster_metrics(
                    distance_matrix,
                    eps_A=eps_A,
                    min_samples=DBSCAN_MIN_SAMPLES,
                    number_of_molecules=number_of_molecules,
                )

                per_frame_records.append({
                    "Construct": system_id,
                    "Epsilon (Å)": float(eps_A),
                    "DBSCAN min_samples": int(DBSCAN_MIN_SAMPLES),
                    "Frame": int(frame),
                    "Time (ns)": float(time_ns),
                    "Molecules": number_of_molecules,
                    "Molecules clustered (%)": float(clustered_pct),
                    "Largest cluster size (molecules)": int(largest_n),
                    "Largest cluster (% of molecules)": float(largest_pct),
                })

        print("  complete")

    cache_audit_df = pd.DataFrame(cache_audit_records)
    per_frame_df = pd.DataFrame(per_frame_records)

    cache_audit_df.to_csv(TABLE_DIR / "epsilon_sensitivity_cache_audit.csv", index=False)
    per_frame_df.to_csv(TABLE_DIR / "epsilon_sensitivity_per_frame.csv", index=False)

    print(f"\nCalculated {len(per_frame_df):,} construct/epsilon/frame records from cached COGs.")

    # Original calculation section 8
    # ============================================================
    # 5. LATE-TRAJECTORY MEDIAN + IQR
    # ============================================================

    late_df = per_frame_df.loc[
        per_frame_df["Time (ns)"] >= LATE_WINDOW_START_NS
    ].copy()

    if late_df.empty:
        raise RuntimeError(f"No cached frames occur at or after {LATE_WINDOW_START_NS:g} ns.")

    summary_records = []
    for (system_id, eps_A), group in late_df.groupby(["Construct", "Epsilon (Å)"], sort=False):
        clustered = group["Molecules clustered (%)"].to_numpy(float)
        largest = group["Largest cluster (% of molecules)"].to_numpy(float)

        summary_records.append({
            "Construct": system_id,
            "Epsilon (Å)": float(eps_A),
            "DBSCAN min_samples": int(DBSCAN_MIN_SAMPLES),
            "Late frames": int(len(group)),
            "Median molecules clustered (%)": float(np.nanmedian(clustered)),
            "Q1 molecules clustered (%)": float(np.nanquantile(clustered, 0.25)),
            "Q3 molecules clustered (%)": float(np.nanquantile(clustered, 0.75)),
            "Median largest cluster (% of molecules)": float(np.nanmedian(largest)),
            "Q1 largest cluster (% of molecules)": float(np.nanquantile(largest, 0.25)),
            "Q3 largest cluster (% of molecules)": float(np.nanquantile(largest, 0.75)),
        })

    late_summary_df = pd.DataFrame(summary_records)
    late_summary_df["_sort"] = late_summary_df["Construct"].map(
        {sid: i for i, sid in enumerate(systems.keys())}
    )
    late_summary_df = late_summary_df.sort_values(["_sort", "Epsilon (Å)"]).drop(columns="_sort")

    late_summary_df.to_csv(TABLE_DIR / "epsilon_sensitivity_late_summary.csv", index=False)

    clustered_matrix_df = late_summary_df.pivot(
        index="Construct", columns="Epsilon (Å)", values="Median molecules clustered (%)"
    ).reindex(index=list(systems.keys()), columns=EPSILON_VALUES_A)

    largest_matrix_df = late_summary_df.pivot(
        index="Construct", columns="Epsilon (Å)", values="Median largest cluster (% of molecules)"
    ).reindex(index=list(systems.keys()), columns=EPSILON_VALUES_A)

    clustered_matrix_df.to_csv(TABLE_DIR / "epsilon_sensitivity_clustered_population_matrix.csv")
    largest_matrix_df.to_csv(TABLE_DIR / "epsilon_sensitivity_largest_cluster_matrix.csv")

    # Original calculation section 9
    # ============================================================
    # 6. SUPPLEMENTARY FIGURE — TWO HEATMAPS
    # ============================================================

    constructs = list(systems.keys())
    eps_values = EPSILON_VALUES_A.astype(float)

    clustered_matrix = clustered_matrix_df.to_numpy(float)
    largest_matrix = largest_matrix_df.to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, max(5.5, 0.48 * len(constructs) + 2.4)), constrained_layout=True)

    panel_specs = [
        (
            axes[0],
            clustered_matrix,
            "A. Median late-trajectory clustered population",
            "Molecules clustered (%)",
            100.0,
        ),
        (
            axes[1],
            largest_matrix,
            "B. Median late-trajectory largest cluster",
            "Largest cluster (% of molecules)",
            max(5.0, float(np.nanmax(largest_matrix)) * 1.05),
        ),
    ]

    for axis, matrix, title, colourbar_label, vmax in panel_specs:
        image = axis.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=vmax,
            cmap="viridis",
        )

        axis.set_xticks(np.arange(len(eps_values)))
        axis.set_xticklabels([f"{eps:g}" for eps in eps_values])
        axis.set_yticks(np.arange(len(constructs)))
        axis.set_yticklabels([sid.replace("MYC_", "MYC(").replace("-", "–") + ")" for sid in constructs])
        axis.set_xlabel("DBSCAN ε (Å)")
        axis.set_title(title)

        # Annotate every value.
        midpoint = vmax / 2.0
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                if np.isfinite(value):
                    axis.text(
                        col,
                        row,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value > midpoint else "black",
                    )

        # Highlight the chosen 50 Å column without altering the data.
        primary_col = int(np.where(np.isclose(eps_values, PRIMARY_EPSILON_A))[0][0])
        axis.add_patch(
            patches.Rectangle(
                (primary_col - 0.5, -0.5),
                1.0,
                len(constructs),
                fill=False,
                edgecolor="black",
                linewidth=2.2,
                clip_on=False,
            )
        )
        tick_labels = axis.get_xticklabels()
        tick_labels[primary_col].set_fontweight("bold")

        colourbar = fig.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
        colourbar.set_label(colourbar_label)

    fig.suptitle(
        f"Sensitivity of MYC COG clustering to DBSCAN distance threshold\n"
        f"late-trajectory median (frames ≥ {LATE_WINDOW_START_NS:g} ns); min_samples = {DBSCAN_MIN_SAMPLES}",
        fontsize=15,
    )

    png_path = FIGURE_DIR / "Supplementary_DBSCAN_epsilon_sensitivity.png"
    pdf_path = FIGURE_DIR / "Supplementary_DBSCAN_epsilon_sensitivity.pdf"
    fig.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    if SAVE_PDF:
        print(f"Saved: {pdf_path}")

    # Original calculation section 11
    # ============================================================
    # 7. RANK-STABILITY AND 61–130 vs 71–140 CHECKS
    # ============================================================

    def rank_correlation_against_primary(matrix_df, metric_name):
        if PRIMARY_EPSILON_A not in matrix_df.columns:
            return pd.DataFrame()
        baseline = matrix_df[PRIMARY_EPSILON_A]
        records = []
        for eps_A in matrix_df.columns:
            current = matrix_df[eps_A]
            common = baseline.notna() & current.notna()
            if int(common.sum()) >= 2:
                rho = baseline[common].rank().corr(current[common].rank())
            else:
                rho = np.nan
            records.append({
                "Metric": metric_name,
                "Epsilon (Å)": float(eps_A),
                "Spearman-like rank correlation vs 50 Å": float(rho) if np.isfinite(rho) else np.nan,
                "Constructs compared": int(common.sum()),
            })
        return pd.DataFrame(records)

    rank_stability_df = pd.concat([
        rank_correlation_against_primary(clustered_matrix_df, "Median molecules clustered (%)"),
        rank_correlation_against_primary(largest_matrix_df, "Median largest cluster (% of molecules)"),
    ], ignore_index=True)
    rank_stability_df.to_csv(TABLE_DIR / "epsilon_sensitivity_rank_stability_vs_50A.csv", index=False)

    focus_a = "MYC_61-130"
    focus_b = "MYC_71-140"
    focus_records = []

    if focus_a in clustered_matrix_df.index and focus_b in clustered_matrix_df.index:
        for eps_A in eps_values:
            a_clustered = float(clustered_matrix_df.loc[focus_a, eps_A])
            b_clustered = float(clustered_matrix_df.loc[focus_b, eps_A])
            a_largest = float(largest_matrix_df.loc[focus_a, eps_A])
            b_largest = float(largest_matrix_df.loc[focus_b, eps_A])
            focus_records.append({
                "Epsilon (Å)": float(eps_A),
                "MYC_61-130 clustered (%)": a_clustered,
                "MYC_71-140 clustered (%)": b_clustered,
                "Clustered difference 61-130 minus 71-140 (pp)": a_clustered - b_clustered,
                "61-130 more clustered": bool(a_clustered > b_clustered),
                "MYC_61-130 largest cluster (%)": a_largest,
                "MYC_71-140 largest cluster (%)": b_largest,
                "Largest-cluster difference 61-130 minus 71-140 (pp)": a_largest - b_largest,
                "61-130 larger largest-cluster": bool(a_largest > b_largest),
            })

    focus_comparison_df = pd.DataFrame(focus_records)
    if not focus_comparison_df.empty:
        focus_comparison_df.to_csv(TABLE_DIR / "epsilon_sensitivity_MYC_61-130_vs_71-140.csv", index=False)

        clustered_stable = bool(focus_comparison_df["61-130 more clustered"].all())
        largest_stable = bool(focus_comparison_df["61-130 larger largest-cluster"].all())

        print("\nDirect contrast across all tested epsilon values:")
        print(f"  MYC(61–130) more clustered than MYC(71–140): {clustered_stable}")
        print(f"  MYC(61–130) has larger largest cluster than MYC(71–140): {largest_stable}")
    else:
        clustered_stable = False
        largest_stable = False
        print("MYC_61-130 and/or MYC_71-140 was not found; direct contrast check skipped.")

    # Original calculation section 12
    # ============================================================
    # 8. DATA-DRIVEN WORDING HELPERS + OUTPUT INVENTORY
    # ============================================================

    # Build conservative, data-dependent suggested wording.
    all_rank_values = rank_stability_df.loc[
        ~np.isclose(rank_stability_df["Epsilon (Å)"], PRIMARY_EPSILON_A),
        "Spearman-like rank correlation vs 50 Å"
    ].dropna()

    minimum_rank_agreement = float(all_rank_values.min()) if len(all_rank_values) else np.nan

    if clustered_stable and largest_stable:
        results_sentence = (
            "The marked construct-dependent differences in assembly were retained across "
            "DBSCAN ε values of 40–60 Å, including the contrasting behaviour of "
            "MYC(61–130) and MYC(71–140) (Supplementary Fig. X)."
        )
    elif clustered_stable:
        results_sentence = (
            "The reduced clustering of MYC(71–140) relative to MYC(61–130) was retained "
            "across DBSCAN ε values of 40–60 Å, although the largest-cluster metric showed "
            "greater threshold dependence (Supplementary Fig. X)."
        )
    else:
        results_sentence = (
            "DBSCAN ε sensitivity altered the relative clustering of selected constructs; "
            "the threshold dependence is therefore reported explicitly in Supplementary Fig. X."
        )

    methods_sentence = (
        f"Sensitivity of COG-defined clustering to the DBSCAN distance threshold was assessed "
        f"across ε = 40–60 Å in 5 Å increments while holding all other clustering parameters "
        f"constant (min_samples = {DBSCAN_MIN_SAMPLES}). Late-trajectory values were summarised "
        f"as the median across analysed frames ≥{LATE_WINDOW_START_NS:g} ns."
    )

    legend_text = (
        "Supplementary Figure X. Sensitivity of MYC clustering to the DBSCAN distance threshold. "
        f"(A) Median percentage of molecules assigned to non-monomeric clusters across analysed "
        f"frames ≥{LATE_WINDOW_START_NS:g} ns using DBSCAN ε values of 40–60 Å. "
        "(B) Median largest cluster size, expressed as a percentage of total molecules, across "
        f"the same ε values. All other clustering parameters were held constant "
        f"(min_samples = {DBSCAN_MIN_SAMPLES}). The ε = 50 Å threshold used for the primary "
        "analysis is indicated."
    )

    print("METHODS SENTENCE\n", methods_sentence)
    print("\nRESULTS SENTENCE\n", results_sentence)
    print("\nSUPPLEMENTARY FIGURE LEGEND\n", legend_text)
    if np.isfinite(minimum_rank_agreement):
        print(f"\nMinimum construct-rank agreement with 50 Å across tested thresholds: {minimum_rank_agreement:.3f}")

    with open(TABLE_DIR / "epsilon_sensitivity_suggested_wording.txt", "w") as handle:
        handle.write("METHODS\n" + methods_sentence + "\n\n")
        handle.write("RESULTS\n" + results_sentence + "\n\n")
        handle.write("LEGEND\n" + legend_text + "\n")

    inventory = []
    for folder in (FIGURE_DIR, TABLE_DIR):
        for path in sorted(folder.glob("*")):
            if path.is_file():
                inventory.append({
                    "Category": folder.name,
                    "File": path.name,
                    "Size (bytes)": path.stat().st_size,
                })
    output_inventory_df = pd.DataFrame(inventory)
    output_inventory_df.to_csv(OUTPUT_ROOT / "output_inventory.csv", index=False)
    if {str(path):_sha256(path) for path in source_files} != input_digests:
        raise RuntimeError("Cached COG inputs changed during sensitivity analysis")
    files=sorted(path for path in output_root.rglob("*") if path.is_file())
    record={
        "engine":"direct cached-COG epsilon sensitivity",
        "source_root":str(source_root),
        "epsilon_values_A":EPSILON_VALUES_A.tolist(),
        "primary_epsilon_A":PRIMARY_EPSILON_A,
        "min_samples":DBSCAN_MIN_SAMPLES,
        "late_window_start_ns":LATE_WINDOW_START_NS,
        "systems":list(systems),
        "inputs":input_digests,
        "outputs":{str(path.relative_to(output_root)):_sha256(path) for path in files},
    }
    manifest=output_root/"sensitivity_run.json"
    manifest.write_text(json.dumps(record,indent=2)+"\n")
    return files+[manifest]
