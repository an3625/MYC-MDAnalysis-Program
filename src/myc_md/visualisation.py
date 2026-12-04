"""Render the established 1.9 figures from saved tables and contact caches.

The plotting statements were transferred from the integrated 1.9 notebook.
Scientific summary and consensus tables come from the validated direct report.
No PDB/DCD or worker notebook is opened.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import warnings
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from .cross_construct import detailed_construct_id, load_bundles

PRIMARY_CONTACT_CUTOFF_A = 5.0
WINDOW_LENGTH_FOR_CONSENSUS = 70
FULL_LENGTH_RANGE = (1, 350)
TOP_PAIRS_IN_DETAILED_FIGURE = 12
HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW = 75.0
FIGURE_STEMS = {
    1: "Figure_1_assembly_behaviour",
    2: "Figure_2_conformation_and_secondary_structure",
    3: "Figure_3_detailed_contact_metrics",
    4: "Figure_4_consensus_hotspot_landscape",
    6: "Figure_6_optional_intra_inter_redistribution",
}

def parse_figure_selection(value: str) -> tuple[int, ...]:
    raw = value.strip().lower()
    if raw == "all":
        return tuple(FIGURE_STEMS)
    if raw == "none":
        return ()
    if not raw:
        raise ValueError("Choose figure numbers such as 1,4, all, or none.")
    pieces = [x.strip() for x in raw.split(",")]
    if any(not x.isdigit() for x in pieces):
        raise ValueError("Enter comma-separated figure numbers such as 1,4 or all.")
    numbers = [int(x) for x in pieces]
    if 5 in numbers:
        raise ValueError("Figure 5 is manual; see the README for VMD and Inkscape guidance.")
    if any(x not in FIGURE_STEMS for x in numbers):
        raise ValueError("Choose only 1,2,3,4,6 or all.")
    if len(set(numbers)) != len(numbers):
        raise ValueError("List each figure once.")
    return tuple(numbers)

def parse_appendix_selection(value: str, available: list[str]) -> tuple[str, ...]:
    raw = value.strip()
    if raw.lower() == "none":
        return ()
    if raw.lower() == "all":
        return tuple(available)
    if not raw:
        raise ValueError("Choose none, all, or construct IDs such as MYC_1-70,MYC_231-300.")
    chosen = [x.strip() for x in raw.split(",")]
    unknown = [x for x in chosen if x not in available]
    if unknown:
        raise ValueError(f"Unknown appendix construct(s): {unknown}. Available: {', '.join(available)}")
    if len(set(chosen)) != len(chosen):
        raise ValueError("List each appendix construct once.")
    return tuple(chosen)

def matrix_key(metric: str, cutoff_A: float) -> str:
    return f"{metric}_{cutoff_A:g}A".replace(".", "p")

def upper_triangle_mask(matrix: np.ndarray, include_diagonal: bool = True) -> np.ndarray:
    return np.tril(np.ones_like(matrix, dtype=bool), k=-1 if include_diagonal else 0)

def residue_ticks(positions: np.ndarray) -> tuple[np.ndarray, list[str]]:
    positions = np.asarray(positions, dtype=int)
    step = 5 if len(positions) <= 90 else 20
    indices = np.arange(0, len(positions), step, dtype=int)
    if len(positions) and indices[-1] != len(positions)-1:
        indices = np.append(indices, len(positions)-1)
    return indices, [str(int(positions[i])) for i in indices]

def _read_report(root: Path, name: str) -> pd.DataFrame:
    path = root / name
    if not path.is_file():
        path = root / "tables" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_report_inputs(source_root: Path, report_root: Path) -> None:
    """Check direct-report provenance before rendering, when its record exists."""
    manifest_path = report_root / "report_run.json"
    if not manifest_path.is_file():
        warnings.warn("No direct report_run.json found; cross-construct source provenance is unverified.")
        return
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest["inputs"].items():
        path = source_root / name
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Saved analysis output changed since report generation: {path}")
    for name, expected in manifest["outputs"].items():
        path = report_root / name
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Saved cross-construct report changed: {path}")

def _representatives(summary: pd.DataFrame) -> list[str]:
    pool = summary[summary["Construct length"] == 70]
    if pool.empty:
        pool = summary
    values = pool["Late median molecules clustered (%)"]
    weak = pool.sort_values("Late median molecules clustered (%)").iloc[0]["Construct"]
    intermediate = pool.iloc[(values - float(values.median())).abs().argmin()]["Construct"]
    strong = pool.sort_values("Late median molecules clustered (%)").iloc[-1]["Construct"]
    return list(dict.fromkeys([weak, intermediate, strong]))

def render_cached_figures(source_root: Path, report_root: Path, output_root: Path,
                          numbers: tuple[int, ...], appendix_ids: tuple[str, ...],
                          *, dpi: int = 220, pdf_copies: bool = True) -> list[Path]:
    """Render selected figures into a new directory using saved analysis outputs."""
    source_root, report_root, output_root = map(Path, (source_root, report_root, output_root))
    output_resolved = output_root.resolve()
    for input_root in (source_root.resolve(), report_root.resolve()):
        if output_resolved == input_root or output_resolved.is_relative_to(input_root) or input_root.is_relative_to(output_resolved):
            raise ValueError("Visualisation output must be separate from saved input and report roots")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Choose a new, empty output directory: {output_root}")
    if not numbers and not appendix_ids:
        raise ValueError("Choose at least one figure or appendix page")
    validate_report_inputs(source_root, report_root)
    simulation_summary_df = _read_report(report_root, "Table_2_simulation_summary.csv")
    system_bundles = load_bundles(source_root)
    if set(simulation_summary_df["Construct"]) != set(system_bundles):
        raise ValueError("Report constructs and cached-output constructs differ")
    if any(x not in system_bundles for x in appendix_ids):
        raise ValueError("An appendix construct is missing from the saved outputs")
    if any(x not in FIGURE_STEMS for x in numbers):
        raise ValueError("Choose only Figures 1,2,3,4,6")
    representative_constructs = _representatives(simulation_summary_df)
    detailed_construct = detailed_construct_id(simulation_summary_df)
    GENERATE_OPTIONAL_FIGURE_6 = True
    THESIS_FIGURE_DIR = output_root / "figures"
    THESIS_APPENDIX_DIR = output_root / "appendix_pages"
    FIGURE_DPI = dpi
    THESIS_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if appendix_ids:
        THESIS_APPENDIX_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
        png = THESIS_FIGURE_DIR / f"{stem}.png"
        fig.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight")
        paths.append(png)
        if pdf_copies:
            pdf = THESIS_FIGURE_DIR / f"{stem}.pdf"
            fig.savefig(pdf, bbox_inches="tight")
            paths.append(pdf)

    def figure_1():
        # ============================================================
        # 8. FIGURE 1 — ASSEMBLY BEHAVIOUR ACROSS SIMULATIONS
        # ============================================================

        ordered_ids = simulation_summary_df["Construct"].tolist()
        maximum_time = max(float(system_bundles[system_id]["cluster_metrics"]["Time (ns)"].max()) for system_id in ordered_ids)
        maximum_points = max(len(system_bundles[system_id]["cluster_metrics"]) for system_id in ordered_ids)
        time_grid = np.linspace(0.0, maximum_time, max(80, maximum_points))
        cluster_fraction_matrix = np.full((len(ordered_ids), len(time_grid)), np.nan, dtype=float)

        for row_index, system_id in enumerate(ordered_ids):
            data = system_bundles[system_id]["cluster_metrics"].sort_values("Time (ns)")
            times = data["Time (ns)"].to_numpy(dtype=float)
            values = data["Fraction of molecules clustered (%)"].to_numpy(dtype=float)
            inside = (time_grid >= times.min()) & (time_grid <= times.max())
            cluster_fraction_matrix[row_index, inside] = np.interp(time_grid[inside], times, values)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11))

        # A. Clustered population heatmap.
        image = axes[0, 0].imshow(
            cluster_fraction_matrix,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=[time_grid.min(), time_grid.max(), len(ordered_ids) - 0.5, -0.5],
            vmin=0,
            vmax=100,
            cmap="viridis",
        )
        axes[0, 0].set_yticks(np.arange(len(ordered_ids)), ordered_ids)
        axes[0, 0].set_xlabel("Elapsed time (ns)")
        axes[0, 0].set_title("A. Molecules in non-monomer COG clusters")
        colourbar = fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)
        colourbar.set_label("Molecules clustered (%)")

        # B. Late clustered population.
        x = np.arange(len(simulation_summary_df))
        axes[0, 1].bar(x, simulation_summary_df["Late median molecules clustered (%)"])
        axes[0, 1].set_xticks(x, simulation_summary_df["Construct"], rotation=70, ha="right")
        axes[0, 1].set_ylim(0, 100)
        axes[0, 1].set_ylabel("Late median molecules clustered (%)")
        axes[0, 1].set_title("B. Late-trajectory clustered population")
        axes[0, 1].grid(axis="y", alpha=0.22)

        # C. Largest cluster as a percentage of the simulated molecules.
        axes[1, 0].bar(x, simulation_summary_df["Late median largest cluster (% molecules)"])
        axes[1, 0].set_xticks(x, simulation_summary_df["Construct"], rotation=70, ha="right")
        axes[1, 0].set_ylabel("Late median largest cluster (% of molecules)")
        axes[1, 0].set_title("C. Late-trajectory largest cluster")
        axes[1, 0].grid(axis="y", alpha=0.22)

        # D. Assembly Rg versus cluster size for objective representatives.
        for system_id in representative_constructs:
            data = system_bundles[system_id]["cluster_rg_summary"].sort_values("Cluster size")
            axes[1, 1].plot(
                data["Cluster size"],
                data["median_assembly_rg_A"],
                marker="o",
                linewidth=1.4,
                markersize=3,
                label=system_id,
            )
        axes[1, 1].set_xlabel("COG cluster size (molecules)")
        axes[1, 1].set_ylabel("Median assembly COG Rg (Å)")
        axes[1, 1].set_title("D. Assembly size–dimension relationship")
        axes[1, 1].grid(alpha=0.22)
        axes[1, 1].legend(fontsize=8)

        fig.suptitle("Figure 1. Sequence-dependent assembly behaviour across MYC simulations", fontsize=15, y=1.01)
        fig.tight_layout()
        save_figure(fig, "Figure_1_assembly_behaviour")
        plt.close(fig)

    def figure_2():
        # ============================================================
        # 9. FIGURE 2 — CONFORMATIONAL AND SECONDARY-STRUCTURE CHANGES
        # ============================================================

        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        x = np.arange(len(simulation_summary_df))
        labels = simulation_summary_df["Construct"].tolist()

        # A. Paired monomer and clustered-chain Rg.
        for index, row in simulation_summary_df.iterrows():
            monomer = row["Median monomer CA Rg (Å)"]
            clustered = row["Median clustered-chain CA Rg (Å)"]
            axes[0, 0].plot([index, index], [monomer, clustered], linewidth=1.0, alpha=0.6)
            axes[0, 0].scatter(index, monomer, marker="o", s=36)
            axes[0, 0].scatter(index, clustered, marker="s", s=36)
        axes[0, 0].set_xticks(x, labels, rotation=70, ha="right")
        axes[0, 0].set_ylabel("Median single-chain Cα Rg (Å)")
        axes[0, 0].set_title("A. Monomer versus clustered-chain dimensions")
        axes[0, 0].grid(axis="y", alpha=0.22)
        axes[0, 0].scatter([], [], marker="o", label="Monomer")
        axes[0, 0].scatter([], [], marker="s", label="Clustered")
        axes[0, 0].legend(fontsize=8)

        # B. Helix change.
        axes[0, 1].axhline(0, linewidth=0.8)
        axes[0, 1].bar(x, simulation_summary_df["Clustered minus monomer helix (percentage points)"])
        axes[0, 1].set_xticks(x, labels, rotation=70, ha="right")
        axes[0, 1].set_ylabel("Clustered − monomer helix (percentage points)")
        axes[0, 1].set_title("B. Change in helix propensity upon clustering")
        axes[0, 1].grid(axis="y", alpha=0.22)

        # C. Beta change.
        axes[1, 0].axhline(0, linewidth=0.8)
        axes[1, 0].bar(x, simulation_summary_df["Clustered minus monomer beta (percentage points)"])
        axes[1, 0].set_xticks(x, labels, rotation=70, ha="right")
        axes[1, 0].set_ylabel("Clustered − monomer β propensity (percentage points)")
        axes[1, 0].set_title("C. Change in β-structure propensity upon clustering")
        axes[1, 0].grid(axis="y", alpha=0.22)

        # D. Assembly-weighted secondary structure against exact cluster size.
        for system_id in representative_constructs:
            data = system_bundles[system_id]["dssp_cluster_size"].sort_values("Cluster size")
            if data.empty:
                continue
            axes[1, 1].plot(
                data["Cluster size"],
                data["mean_helix_propensity_percent"],
                marker="o",
                markersize=3,
                linewidth=1.3,
                label=f"{system_id} helix",
            )
            axes[1, 1].plot(
                data["Cluster size"],
                data["mean_beta_propensity_percent"],
                marker="x",
                markersize=3,
                linewidth=1.0,
                linestyle="--",
                label=f"{system_id} β",
            )
        axes[1, 1].set_xlabel("Current COG cluster size (molecules)")
        axes[1, 1].set_ylabel("Assembly-weighted residue propensity (%)")
        axes[1, 1].set_title("D. Secondary structure against cluster size")
        axes[1, 1].grid(alpha=0.22)
        axes[1, 1].legend(fontsize=7, ncol=2)

        fig.suptitle("Figure 2. Conformational response to MYC clustering", fontsize=15, y=1.01)
        fig.tight_layout()
        save_figure(fig, "Figure_2_conformation_and_secondary_structure")
        plt.close(fig)

    def figure_3():
        # ============================================================
        # 10. FIGURE 3 — DETAILED PERSISTENCE, BREADTH AND FREQUENCY
        # ============================================================

        bundle = system_bundles[detailed_construct]
        matrices = bundle["contact_matrices"]
        positions = matrices["residue_positions"].astype(int)
        pooled_matrix = matrices[matrix_key("pooled_frequency", PRIMARY_CONTACT_CUTOFF_A)]
        pair_metrics = bundle["pair_metrics"]
        pair_metrics = pair_metrics[
            (pair_metrics["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A)
            & (pair_metrics["Pair-frame event count"] > 0)
        ].copy()
        pair_metrics = pair_metrics.sort_values("Pooled pair-frame frequency (%)", ascending=False)
        top_pairs = pair_metrics.head(TOP_PAIRS_IN_DETAILED_FIGURE).copy()

        timeline = bundle["selected_pair_timeline"].copy()
        if timeline.empty:
            warnings.warn(f"No selected-pair timeline found for {detailed_construct}.")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # A. Pooled pair-frame frequency map.
        mask = upper_triangle_mask(pooled_matrix, include_diagonal=True)
        image = axes[0, 0].imshow(
            np.ma.array(pooled_matrix, mask=mask),
            origin="lower",
            interpolation="nearest",
            aspect="equal",
            vmin=0,
            vmax=max(float(np.nanmax(pooled_matrix)), np.finfo(float).eps),
            cmap="magma",
        )
        tick_indices, tick_labels = residue_ticks(positions)
        axes[0, 0].set_xticks(tick_indices, tick_labels, rotation=90)
        axes[0, 0].set_yticks(tick_indices, tick_labels)
        axes[0, 0].set_xlabel("MYC residue")
        axes[0, 0].set_ylabel("Partner MYC residue")
        axes[0, 0].set_title("A. Pooled pair-frame frequency")
        colourbar = fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)
        colourbar.set_label("Eligible pair-frames containing contact (%)")

        # B. Persistence–breadth landscape.
        scatter = axes[0, 1].scatter(
            pair_metrics["Persistence across all frames (%)"],
            pair_metrics["Breadth when present (%)"],
            c=pair_metrics["Pooled pair-frame frequency (%)"],
            s=20 + 100 * pair_metrics["Pooled pair-frame frequency (%)"] / max(
                pair_metrics["Pooled pair-frame frequency (%)"].max(), np.finfo(float).eps
            ),
            cmap="viridis",
            alpha=0.75,
        )
        for _, row in top_pairs.head(10).iterrows():
            axes[0, 1].annotate(
                row["Pair label"],
                (row["Persistence across all frames (%)"], row["Breadth when present (%)"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
        axes[0, 1].set_xlabel("Persistence across analysed frames (%)")
        axes[0, 1].set_ylabel("Breadth when present (% of eligible MYC pairs)")
        axes[0, 1].set_title("B. Persistence–breadth interaction landscape")
        axes[0, 1].grid(alpha=0.20)
        colourbar = fig.colorbar(scatter, ax=axes[0, 1], fraction=0.046, pad=0.04)
        colourbar.set_label("Pooled pair-frame frequency (%)")

        # C. Three metrics for leading residue pairs.
        ordered = top_pairs.iloc[::-1]
        y = np.arange(len(ordered))
        height = 0.25
        axes[1, 0].barh(y - height, ordered["Persistence across all frames (%)"], height=height, label="Persistence")
        axes[1, 0].barh(y, ordered["Breadth when present (%)"], height=height, label="Breadth when present")
        axes[1, 0].barh(y + height, ordered["Pooled pair-frame frequency (%)"], height=height, label="Pooled frequency")
        axes[1, 0].set_yticks(y, ordered["Pair label"])
        axes[1, 0].set_xlabel("Percentage")
        axes[1, 0].set_title("C. Leading residue-pair metrics")
        axes[1, 0].grid(axis="x", alpha=0.20)
        axes[1, 0].legend(fontsize=8)

        # D. Selected-pair timeline.
        if not timeline.empty:
            times = timeline["Time (ns)"].to_numpy(dtype=float)
            present = timeline["Contact present somewhere"].astype(bool).to_numpy()
            population = timeline["Selected population present"].astype(bool).to_numpy()
            pair_label = str(timeline["Pair label"].iloc[0])
            axes[1, 1].scatter(times[present], np.ones(np.sum(present)), marker="s", s=30, label="Present")
            axes[1, 1].scatter(
                times[~present & population],
                np.zeros(np.sum(~present & population)),
                marker="s",
                s=30,
                label="Absent",
            )
            if np.any(~population):
                axes[1, 1].scatter(
                    times[~population],
                    np.full(np.sum(~population), 0.5),
                    marker="x",
                    s=35,
                    label="No eligible population",
                )
            prevalence = timeline["Per-frame pair prevalence (%)"].to_numpy(dtype=float)
            secondary_axis = axes[1, 1].twinx()
            secondary_axis.plot(times, prevalence, marker="o", markersize=3, linewidth=1.0, alpha=0.65)
            secondary_axis.set_ylabel("Eligible MYC pairs containing contact (%)")
            axes[1, 1].set_yticks([0, 1], ["Absent", "Present"])
            axes[1, 1].set_xlabel("Elapsed time (ns)")
            axes[1, 1].set_title(f"D. Frame occurrence and prevalence: {pair_label}")
            axes[1, 1].legend(fontsize=7, loc="upper left")
            axes[1, 1].grid(alpha=0.18)
        else:
            axes[1, 1].text(0.5, 0.5, "Selected-pair timeline unavailable", ha="center", va="center")
            axes[1, 1].set_axis_off()

        fig.suptitle(
            f"Figure 3. Intermolecular contact persistence, breadth and abundance — {detailed_construct}",
            fontsize=15,
            y=1.01,
        )
        fig.tight_layout()
        save_figure(fig, "Figure_3_detailed_contact_metrics")
        plt.close(fig)

    def figure_4():
        all_residue_occupancy_df = _read_report(report_root, "cross_construct_per_residue_occupancy.csv")
        consensus_profile_df = _read_report(report_root, "stitched_window_consensus_profile.csv")
        minimum_position = int(all_residue_occupancy_df["Residue position"].min())
        maximum_position = int(all_residue_occupancy_df["Residue position"].max())
        all_positions = np.arange(minimum_position, maximum_position + 1, dtype=int)
        construct_order = simulation_summary_df["Construct"].tolist()
        occupancy_matrix = np.full((len(construct_order), len(all_positions)), np.nan)
        position_to_column = {position: index for index, position in enumerate(all_positions)}
        for row_index, system_id in enumerate(construct_order):
            subset = all_residue_occupancy_df[all_residue_occupancy_df["Construct"] == system_id]
            for _, row in subset.iterrows():
                occupancy_matrix[row_index, position_to_column[int(row["Residue position"])]] = float(
                    row["Pooled copy-frame occupancy (%)"])

        fig, axes = plt.subplots(2, 2, figsize=(17, 11))

        # A. Construct-by-residue heatmap.
        window_values = all_residue_occupancy_df[~all_residue_occupancy_df["Full length"]][
            "Pooled copy-frame occupancy (%)"
        ]
        shared_vmax = max(float(window_values.max()), np.finfo(float).eps)
        image = axes[0, 0].imshow(
            occupancy_matrix,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=[all_positions[0] - 0.5, all_positions[-1] + 0.5, len(construct_order) - 0.5, -0.5],
            vmin=0,
            vmax=shared_vmax,
            cmap="magma",
        )
        axes[0, 0].set_yticks(np.arange(len(construct_order)), construct_order)
        axes[0, 0].set_xlabel("Absolute MYC residue position")
        axes[0, 0].set_title("A. Per-residue intermolecular engagement")
        colourbar = fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)
        colourbar.set_label("Clustered copy-frame occupancy (%)")

        # B. Stitched median and IQR.
        axes[0, 1].plot(
            consensus_profile_df["Residue position"],
            consensus_profile_df["Median pooled copy-frame occupancy (%)"],
            linewidth=1.5,
        )
        axes[0, 1].fill_between(
            consensus_profile_df["Residue position"],
            consensus_profile_df["Q1 occupancy (%)"],
            consensus_profile_df["Q3 occupancy (%)"],
            alpha=0.25,
            label="Interquartile range across covering windows",
        )
        axes[0, 1].set_xlabel("Absolute MYC residue position")
        axes[0, 1].set_ylabel("Median pooled copy-frame occupancy (%)")
        axes[0, 1].set_title("B. Stitched concentration-matched window consensus")
        axes[0, 1].grid(alpha=0.20)
        axes[0, 1].legend(fontsize=8)

        # C. Number of windows supporting each residue as a within-window hotspot.
        axes[1, 0].bar(
            consensus_profile_df["Residue position"],
            consensus_profile_df["Hotspot-supporting windows"],
            width=1.0,
        )
        axes[1, 0].set_xlabel("Absolute MYC residue position")
        axes[1, 0].set_ylabel("Supporting windows")
        axes[1, 0].set_title(
            f"C. Hotspot recurrence (≥{HOTSPOT_SUPPORT_PERCENTILE_WITHIN_WINDOW:g}th percentile within each window)"
        )
        axes[1, 0].grid(axis="y", alpha=0.20)

        # D. Pattern-only comparison with full-length simulation.
        full_length_rows = simulation_summary_df[
            (simulation_summary_df["Construct start"] == FULL_LENGTH_RANGE[0])
            & (simulation_summary_df["Construct end"] == FULL_LENGTH_RANGE[1])
        ]
        if len(full_length_rows):
            full_id = full_length_rows.iloc[0]["Construct"]
            full_profile = all_residue_occupancy_df[all_residue_occupancy_df["Construct"] == full_id].sort_values(
                "Residue position"
            )
            consensus_values = consensus_profile_df["Median pooled copy-frame occupancy (%)"].to_numpy(dtype=float)
            full_values = full_profile["Pooled copy-frame occupancy (%)"].to_numpy(dtype=float)
            consensus_norm = consensus_values / max(float(np.nanmax(consensus_values)), np.finfo(float).eps)
            full_norm = full_values / max(float(np.nanmax(full_values)), np.finfo(float).eps)
            axes[1, 1].plot(consensus_profile_df["Residue position"], consensus_norm, label="Window consensus")
            axes[1, 1].plot(full_profile["Residue position"], full_norm, label=f"{full_id} pattern")
            axes[1, 1].set_ylabel("Within-profile normalized engagement")
            axes[1, 1].set_title("D. Pattern-only comparison with full-length MYC")
            axes[1, 1].legend(fontsize=8)
            axes[1, 1].grid(alpha=0.20)
        else:
            axes[1, 1].text(0.5, 0.5, "No MYC(1–350) output available", ha="center", va="center")
            axes[1, 1].set_title("D. Full-length pattern comparison")
            axes[1, 1].set_axis_off()
        axes[1, 1].set_xlabel("Absolute MYC residue position")

        fig.suptitle("Figure 4. Consensus MYC intermolecular-interaction landscape", fontsize=15, y=1.01)
        fig.tight_layout()
        save_figure(fig, "Figure_4_consensus_hotspot_landscape")
        plt.close(fig)

    def figure_6():
        # ============================================================
        # 13. OPTIONAL FIGURE 6 — INTRAMOLECULAR TO INTERMOLECULAR REDISTRIBUTION
        # ============================================================

        if GENERATE_OPTIONAL_FIGURE_6:
            bundle = system_bundles[detailed_construct]
            intra = bundle["intra_metrics"].copy()
            if intra.empty:
                print("Optional Figure 6 skipped: intramolecular outputs are unavailable.")
            else:
                intra = intra[intra["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A]
                positions = bundle["contact_matrices"]["residue_positions"].astype(int)
                n_residues = len(positions)

                def intra_matrix_for_population(population: str) -> np.ndarray:
                    selected = intra[intra["Population"] == population]
                    matrix = np.zeros((n_residues, n_residues), dtype=float)
                    for _, row in selected.iterrows():
                        i = int(row["Residue i index"])
                        j = int(row["Residue j index"])
                        value = float(row["Intramolecular molecule-frame occupancy (%)"])
                        matrix[i, j] = value
                        matrix[j, i] = value
                    return matrix

                monomer_matrix = intra_matrix_for_population("COG monomers")
                clustered_matrix = intra_matrix_for_population("Non-monomer COG clusters")
                difference_matrix = clustered_matrix - monomer_matrix
                inter_matrix = bundle["contact_matrices"][matrix_key("pooled_frequency", PRIMARY_CONTACT_CUTOFF_A)]

                separation = np.abs(np.arange(n_residues)[:, None] - np.arange(n_residues)[None, :])
                near_diagonal = separation <= 3
                triangle = np.tril(np.ones((n_residues, n_residues), dtype=bool), k=-1)
                intra_mask = near_diagonal | triangle
                inter_mask = triangle
                shared_intra_vmax = max(
                    float(np.nanmax(np.where(near_diagonal, np.nan, monomer_matrix))),
                    float(np.nanmax(np.where(near_diagonal, np.nan, clustered_matrix))),
                    np.finfo(float).eps,
                )
                difference_limit = max(
                    float(np.nanmax(np.abs(np.where(near_diagonal, np.nan, difference_matrix)))),
                    np.finfo(float).eps,
                )

                fig, axes = plt.subplots(2, 2, figsize=(15, 13))
                tick_indices, tick_labels = residue_ticks(positions)

                for axis, matrix, title in [
                    (axes[0, 0], monomer_matrix, "A. Monomer intramolecular contacts"),
                    (axes[0, 1], clustered_matrix, "B. Clustered-chain intramolecular contacts"),
                ]:
                    image = axis.imshow(
                        np.ma.array(matrix, mask=intra_mask),
                        origin="lower",
                        interpolation="nearest",
                        aspect="equal",
                        vmin=0,
                        vmax=shared_intra_vmax,
                        cmap="magma",
                    )
                    axis.set_xticks(tick_indices, tick_labels, rotation=90)
                    axis.set_yticks(tick_indices, tick_labels)
                    axis.set_xlabel("MYC residue")
                    axis.set_ylabel("MYC residue")
                    axis.set_title(title)
                colourbar = fig.colorbar(image, ax=[axes[0, 0], axes[0, 1]], fraction=0.025, pad=0.03)
                colourbar.set_label("Molecule-frame occupancy (%)")

                image = axes[1, 0].imshow(
                    np.ma.array(difference_matrix, mask=intra_mask),
                    origin="lower",
                    interpolation="nearest",
                    aspect="equal",
                    vmin=-difference_limit,
                    vmax=difference_limit,
                    cmap="coolwarm",
                )
                axes[1, 0].set_xticks(tick_indices, tick_labels, rotation=90)
                axes[1, 0].set_yticks(tick_indices, tick_labels)
                axes[1, 0].set_xlabel("MYC residue")
                axes[1, 0].set_ylabel("MYC residue")
                axes[1, 0].set_title("C. Clustered minus monomer intramolecular occupancy")
                colourbar = fig.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)
                colourbar.set_label("Change (percentage points)")

                image = axes[1, 1].imshow(
                    np.ma.array(inter_matrix, mask=inter_mask),
                    origin="lower",
                    interpolation="nearest",
                    aspect="equal",
                    vmin=0,
                    vmax=max(float(np.nanmax(inter_matrix)), np.finfo(float).eps),
                    cmap="magma",
                )
                axes[1, 1].set_xticks(tick_indices, tick_labels, rotation=90)
                axes[1, 1].set_yticks(tick_indices, tick_labels)
                axes[1, 1].set_xlabel("MYC residue")
                axes[1, 1].set_ylabel("Partner MYC residue")
                axes[1, 1].set_title("D. Intermolecular pooled pair-frame frequency")
                colourbar = fig.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)
                colourbar.set_label("Eligible pair-frames containing contact (%)")

                fig.suptitle(
                    f"Figure 6. Intramolecular and intermolecular contact redistribution — {detailed_construct}",
                    fontsize=15,
                    y=1.01,
                )
                fig.tight_layout()
                save_figure(fig, "Figure_6_optional_intra_inter_redistribution")
                plt.close(fig)
        else:
            print("Optional Figure 6 disabled in Cell 2.")

    def appendix_pages():
        # ============================================================
        # 14. GENERATE APPENDIX PAGES AND TOP-FIVE-PAIR SUPPLEMENTARY TABLE
        # ============================================================

        # Shared window scales preserve visual comparability.
        window_matrix_maxima = []
        window_breadth_maxima = []
        for system_id, bundle in system_bundles.items():
            if bundle["construct_length"] == WINDOW_LENGTH_FOR_CONSENSUS and not bundle["is_full_length"]:
                matrices = bundle["contact_matrices"]
                key = matrix_key("pooled_frequency", PRIMARY_CONTACT_CUTOFF_A)
                if key in matrices:
                    window_matrix_maxima.append(float(np.nanmax(matrices[key])))
                pairs = bundle["pair_metrics"]
                if not pairs.empty:
                    selected = pairs[pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A]
                    if len(selected):
                        window_breadth_maxima.append(float(selected["Breadth when present (%)"].max()))
        shared_window_matrix_vmax = max(window_matrix_maxima + [np.finfo(float).eps])
        shared_window_breadth_ymax = max(window_breadth_maxima + [1.0])

        combined_pdf_path = THESIS_APPENDIX_DIR / "Appendix_standardised_simulation_pages.pdf"
        with PdfPages(combined_pdf_path) as pdf:
            for system_id in appendix_ids:
                bundle = system_bundles[system_id]
                summary_row = simulation_summary_df[simulation_summary_df["Construct"] == system_id].iloc[0]
                cluster = bundle["cluster_metrics"].sort_values("Time (ns)")
                matrices = bundle["contact_matrices"]
                pooled = matrices[matrix_key("pooled_frequency", PRIMARY_CONTACT_CUTOFF_A)]
                positions = matrices["residue_positions"].astype(int)
                pairs = bundle["pair_metrics"]
                pairs = pairs[
                    (pairs["Cutoff (Å)"] == PRIMARY_CONTACT_CUTOFF_A)
                    & (pairs["Pair-frame event count"] > 0)
                ].sort_values("Pooled pair-frame frequency (%)", ascending=False)

                fig, axes = plt.subplots(2, 2, figsize=(13, 10))

                # A. Cluster population and largest cluster.
                axes[0, 0].plot(
                    cluster["Time (ns)"],
                    cluster["Fraction of molecules clustered (%)"],
                    marker="o",
                    markersize=2.5,
                    label="Molecules clustered (%)",
                )
                axes[0, 0].set_xlabel("Elapsed time (ns)")
                axes[0, 0].set_ylabel("Molecules clustered (%)")
                axes[0, 0].set_ylim(0, 100)
                second_axis = axes[0, 0].twinx()
                second_axis.plot(
                    cluster["Time (ns)"],
                    cluster["Largest cluster size"],
                    linewidth=1.0,
                    alpha=0.65,
                    label="Largest cluster",
                )
                second_axis.set_ylabel("Largest cluster (molecules)")
                axes[0, 0].set_title("A. Assembly through time")
                axes[0, 0].grid(alpha=0.18)

                # B. Rg and secondary-structure changes.
                rg_values = [
                    summary_row["Median monomer CA Rg (Å)"],
                    summary_row["Median clustered-chain CA Rg (Å)"],
                ]
                axes[0, 1].bar([0, 1], rg_values)
                axes[0, 1].set_xticks([0, 1], ["Monomer", "Clustered"])
                axes[0, 1].set_ylabel("Median single-chain Cα Rg (Å)")
                axes[0, 1].set_title("B. Chain dimensions and DSSP change")
                axes[0, 1].text(
                    0.03,
                    0.97,
                    (
                        f"Δ helix = {summary_row['Clustered minus monomer helix (percentage points)']:.3g} pp\n"
                        f"Δ β = {summary_row['Clustered minus monomer beta (percentage points)']:.3g} pp"
                    ),
                    transform=axes[0, 1].transAxes,
                    va="top",
                    bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
                )
                axes[0, 1].grid(axis="y", alpha=0.18)

                # C. Pooled contact map.
                mask = upper_triangle_mask(pooled, include_diagonal=True)
                vmax = shared_window_matrix_vmax if not bundle["is_full_length"] else shared_window_matrix_vmax
                image = axes[1, 0].imshow(
                    np.ma.array(pooled, mask=mask),
                    origin="lower",
                    interpolation="nearest",
                    aspect="equal",
                    vmin=0,
                    vmax=vmax,
                    cmap="magma",
                )
                tick_indices, tick_labels = residue_ticks(positions)
                axes[1, 0].set_xticks(tick_indices, tick_labels, rotation=90)
                axes[1, 0].set_yticks(tick_indices, tick_labels)
                axes[1, 0].set_xlabel("MYC residue")
                axes[1, 0].set_ylabel("Partner residue")
                axes[1, 0].set_title("C. 5 Å pooled contact frequency")
                colourbar = fig.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)
                colourbar.set_label("Eligible pair-frames (%)")

                # D. Persistence–breadth landscape.
                scatter = axes[1, 1].scatter(
                    pairs["Persistence across all frames (%)"],
                    pairs["Breadth when present (%)"],
                    c=pairs["Pooled pair-frame frequency (%)"],
                    s=18,
                    cmap="viridis",
                    alpha=0.7,
                )
                for _, row in pairs.head(5).iterrows():
                    axes[1, 1].annotate(
                        row["Pair label"],
                        (row["Persistence across all frames (%)"], row["Breadth when present (%)"]),
                        fontsize=6.5,
                        xytext=(2, 2),
                        textcoords="offset points",
                    )
                axes[1, 1].set_xlim(0, 100)
                axes[1, 1].set_ylim(0, shared_window_breadth_ymax * 1.05)
                axes[1, 1].set_xlabel("Persistence (%)")
                axes[1, 1].set_ylabel("Breadth when present (%)")
                axes[1, 1].set_title("D. Persistence–breadth landscape")
                axes[1, 1].grid(alpha=0.18)
                colourbar = fig.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.04)
                colourbar.set_label("Pooled frequency (%)")

                caveat = " — full-length concentration differs from windows" if bundle["is_full_length"] else ""
                fig.suptitle(f"Appendix simulation summary: {system_id}{caveat}", fontsize=14, y=1.01)
                fig.tight_layout()
                png_path = THESIS_APPENDIX_DIR / f"Appendix_{system_id}.png"
                fig.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight")
                paths.append(png_path)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

        paths.append(combined_pdf_path)

    if 1 in numbers: figure_1()
    if 2 in numbers: figure_2()
    if 3 in numbers: figure_3()
    if 4 in numbers: figure_4()
    if 6 in numbers: figure_6()
    if appendix_ids: appendix_pages()
    record = {
        "engine": "cached-output 1.9 visualisation module",
        "source_root": str(source_root.resolve()),
        "report_root": str(report_root.resolve()),
        "figures": list(numbers),
        "appendix_constructs": list(appendix_ids),
        "dpi": dpi,
        "pdf_copies": pdf_copies,
        "outputs": {str(path.relative_to(output_root)): _sha256(path) for path in paths},
    }
    record_path = output_root / "visualisation_run.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    paths.append(record_path)
    return paths
