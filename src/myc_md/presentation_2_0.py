"""Cached-output presentation panels transferred from the staged 2.0 notebook.

This module keeps the established computations and plotting statements in direct
Python functions. The selected panels read existing CSV/NPZ analysis outputs.
The original 2.0 notebook and its saved outputs are never modified.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.backends.backend_pdf import PdfPages
from .presentation_cache import CachedPresentationData, parse_system_range, get_matrix
from .presentation_consensus import build_consensus
from .presentation_lcp import load_lcp_profile as load_cached_lcp_profile, standardise_lcp_columns

MAIN_PANELS = (
    "assembly", "conformation", "contacts-61-130", "contacts-91-160",
    "hotspot-landscape", "sequence-map",
)
OPTIONAL_PANELS = (
    "sequence-map-plain", "secondary-structure", "lcp-landscape",
    "full-length-hotspots", "full-length-contact-strip", "cr1-case-study", "lcp-61-130",
    "tables", "supplementary",
)
PANEL_OPTIONS = MAIN_PANELS + OPTIONAL_PANELS

def parse_panel_selection(value: str) -> tuple[str, ...]:
    raw = value.strip().lower()
    if raw == "all":
        return MAIN_PANELS
    if raw == "none":
        return ()
    names = [x.strip() for x in raw.split(",")]
    if any(not x for x in names):
        raise ValueError("Enter panel names separated by commas, all, or none")
    unknown = [x for x in names if x not in PANEL_OPTIONS]
    if unknown:
        raise ValueError(f"Unknown panels: {unknown}. Choose from: {', '.join(PANEL_OPTIONS)}")
    if len(names) != len(set(names)):
        raise ValueError("List each panel once")
    return tuple(names)

def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def _input_digests(roots: tuple[Path, ...]) -> dict[str, str]:
    files = sorted(
        path for root in roots if root.is_dir() for path in root.rglob("*")
        if path.is_file() and (
            path.name == "analysis_manifest.json"
            or path.parent.name in {"tables", "cache"} and path.suffix in {".csv", ".npz"}
        )
    )
    return {str(path): _sha256(path) for path in files}

def render_presentation(source_root: Path, output_root: Path, panels: tuple[str, ...]) -> list[Path]:
    """Render selected 2.0 presentation panels without opening trajectories."""
    source_root=Path(source_root).resolve()
    output_root=Path(output_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    input_roots = (source_root, source_root.parent / "Multi_frame_analysis_1.8_outputs")
    for input_root in input_roots:
        input_root = input_root.resolve()
        if output_root == input_root or output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
            raise ValueError("Presentation output must be separate from saved inputs")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Choose a new, empty output directory: {output_root}")
    if not panels or any(x not in PANEL_OPTIONS for x in panels):
        raise ValueError("Choose one or more known presentation panels")
    input_digests = _input_digests(input_roots)
    plt.style.use("default")
    pd.set_option("display.max_columns",80)
    pd.set_option("display.max_rows",200)

    # Source cell 2
    # ============================================================
    # 2. CENTRAL PRESENTATION CONFIGURATION — EDIT ONLY IF NEEDED
    # ============================================================

    PROJECT_DIR = source_root.parent.resolve()

    # Search all of these for already-computed version-1.8 results. Files can be
    # split between roots: the loader uses whichever existing cached file it finds.
    CACHED_OUTPUT_ROOTS = list(input_roots)

    PRESENTATION_OUTPUT_ROOT = output_root
    FIGURE_DIR = PRESENTATION_OUTPUT_ROOT / "figures"
    TABLE_DIR = PRESENTATION_OUTPUT_ROOT / "tables"
    SUPPLEMENTARY_DIR = PRESENTATION_OUTPUT_ROOT / "supplementary"
    for folder in (PRESENTATION_OUTPUT_ROOT, FIGURE_DIR, TABLE_DIR, SUPPLEMENTARY_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    SAVE_PDF_COPIES = True
    FIGURE_DPI = 240
    PRIMARY_CONTACT_CUTOFF_A = 5.0
    LATE_WINDOW_START_NS = 350.0
    WINDOW_LENGTH = 70
    FULL_LENGTH_SYSTEM = "MYC_1-350"

    # Figure 1D: user-selected constructs for the cluster-size versus assembly-Rg comparison.
    FIGURE_1D_CONSTRUCTS = [
        "MYC_41-110",
        "MYC_51-120",
        "MYC_61-130",
        "MYC_91-160",
        "MYC_101-170",
    ]

    # Produce a complete Figure 3 for BOTH constructs.
    FIGURE_3_CONSTRUCTS = ["MYC_61-130", "MYC_91-160"]
    TOP_N_INTERACTIONS = 15
    NETWORK_TOP_N_EDGES = 15

    # Recurrence is a WITHIN-WINDOW RANKING definition only. It is NOT a hard
    # contact-occupancy or persistence cutoff.
    HOTSPOT_PERCENTILE_WITHIN_WINDOW = 75.0
    RECURRENT_HOTSPOT_MIN_WINDOWS = 2

    # Local compaction: the notebook loads these caches only; it never recalculates them.
    LCP_WINDOW_SEQUENCE_SEPARATION = 8
    LCP_FULL_LENGTH_SEQUENCE_SEPARATION = 40
    LCP_RANDOM_SEED = 42
    LCP_TRACE_ALPHA = 0.50
    LCP_TRACE_LINEWIDTH = 0.06
    LCP_MAX_TRACES = 2500

    # Optional experimentally implicated residues within CR1. Leave empty until you
    # have the exact lab/literature residue list. Region boundaries alone are already
    # shown in the CR1 figure.
    CR1_EXPERIMENTAL_RESIDUES = []

    # User-supplied lab/literature boundaries. The notebook does NOT invent the
    # experimental finding or citation: add those later to the exported Table 1.
    REGION_DEFINITIONS = [
        {"Region": "AD-1",  "Start": 12,  "End": 32,  "Category": "Activation domain"},
        {"Region": "AD-2",  "Start": 93,  "End": 138, "Category": "Activation domain"},
        {"Region": "AD-3",  "Start": 176, "End": 197, "Category": "Activation domain"},
        {"Region": "CR1",   "Start": 91,  "End": 160, "Category": "Conserved region"},
        {"Region": "CR2",   "Start": 171, "End": 220, "Category": "Conserved region"},
        {"Region": "MB0",   "Start": 16,  "End": 33,  "Category": "Myc box"},
        {"Region": "MBI",   "Start": 45,  "End": 63,  "Category": "Myc box"},
        {"Region": "MBII",  "Start": 128, "End": 143, "Category": "Myc box"},
        {"Region": "MBIIIa","Start": 188, "End": 199, "Category": "Myc box"},
        {"Region": "MBIIIb","Start": 259, "End": 270, "Category": "Myc box"},
        {"Region": "MBIV",  "Start": 304, "End": 324, "Category": "Myc box"},
    ]

    print("Project directory:", PROJECT_DIR)
    print("Presentation outputs:", PRESENTATION_OUTPUT_ROOT)
    print("IMPORTANT: no >=70% contact filter is configured or used.")

    # Saved-output discovery and loading, transferred without changing lookup order.
    cached = CachedPresentationData(CACHED_OUTPUT_ROOTS, FULL_LENGTH_SYSTEM)
    system_ids = cached.system_ids
    system_sort_key = cached.system_sort_key
    resolve_cached_file = cached.resolve_cached_file
    cache_audit_df = cached.audit(
        LCP_WINDOW_SEQUENCE_SEPARATION, LCP_FULL_LENGTH_SEQUENCE_SEPARATION
    )
    cache_audit_df.to_csv(TABLE_DIR / "cached_output_audit.csv", index=False)

    print(f"Discovered {len(system_ids)} cached systems.")
    print("Missing LCP caches will be reported and skipped; trajectories will NOT be reopened.")

    bundles = cached.load_bundles()
    print(f"Loaded cached result bundles for {len(bundles)} constructs.")

    # Source cell 6
    # ============================================================
    # 5. SHARED HELPERS, CONSENSUS TABLES, AND CHEMISTRY LABELS
    # ============================================================


    def save_figure(fig, stem):
        png = FIGURE_DIR / f"{stem}.png"
        fig.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight")
        if SAVE_PDF_COPIES:
            fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
        return png


    def residue_letter_from_label(label):
        text = str(label).replace("–", "-")
        match = re.match(r"([A-Za-z])\d+", text)
        return match.group(1).upper() if match else "X"


    def residue_position_from_label(label):
        match = re.search(r"(\d+)", str(label))
        return int(match.group(1)) if match else None


    ACIDIC = set("DE")
    BASIC = set("KR")
    AROMATIC = set("FYW")
    HYDROPHOBIC = set("AVILMPC")
    POLAR = set("STNQ")


    def residue_chemistry(letter):
        if letter in ACIDIC: return "acidic"
        if letter in BASIC: return "basic"
        if letter in AROMATIC: return "aromatic"
        if letter == "H": return "aromatic/ionisable"
        if letter in HYDROPHOBIC: return "hydrophobic"
        if letter in POLAR: return "polar"
        if letter == "G": return "glycine"
        return "other"


    def interaction_chemistry(pair_label):
        parts = re.split(r"[-–]", str(pair_label))
        if len(parts) < 2:
            return "mixed/other"
        a, b = residue_letter_from_label(parts[0]), residue_letter_from_label(parts[1])
        pair = {a, b}
        if (a in ACIDIC and b in BASIC) or (b in ACIDIC and a in BASIC):
            return "acidic–basic (electrostatic-compatible)"
        if a in AROMATIC and b in AROMATIC:
            return "aromatic–aromatic (possible π-associated)"
        if (a in AROMATIC and b in BASIC) or (b in AROMATIC and a in BASIC):
            return "aromatic–basic (possible cation–π)"
        if a in HYDROPHOBIC and b in HYDROPHOBIC:
            return "hydrophobic–hydrophobic"
        if a in POLAR and b in POLAR:
            return "polar–polar"
        if a in ACIDIC and b in ACIDIC:
            return "acidic–acidic"
        if a in BASIC and b in BASIC:
            return "basic–basic"
        return f"{residue_chemistry(a)}–{residue_chemistry(b)}"


    def lighten_colour(colour, amount=0.55):
        rgb = np.array(mcolors.to_rgb(colour))
        return tuple(rgb + (1.0 - rgb) * amount)


    def select_primary_rows(df):
        if df.empty:
            return df.copy()
        selected = df[np.isclose(df["Cutoff (Å)"].astype(float), PRIMARY_CONTACT_CUTOFF_A)].copy()
        if "Pair-frame event count" in selected.columns:
            selected = selected[selected["Pair-frame event count"] > 0]
        return selected


    def population_row(df, preferred_names):
        if df.empty:
            return None
        for name in preferred_names:
            exact = df[df["Population"].astype(str) == name]
            if len(exact):
                return exact.iloc[0]
        for name in preferred_names:
            starts = df[df["Population"].astype(str).str.startswith(name)]
            if len(starts):
                return starts.iloc[0]
        return None


    # Cross-construct tables use the unchanged saved-output calculations.
    (sequence_by_position, all_residue_occupancy_df,
     consensus_profile_df, dssp_difference_df, pair_consensus_df) = build_consensus(
        bundles, system_ids, table_dir=TABLE_DIR,
        full_length_system=FULL_LENGTH_SYSTEM, window_length=WINDOW_LENGTH,
        primary_contact_cutoff_A=PRIMARY_CONTACT_CUTOFF_A,
        hotspot_percentile_within_window=HOTSPOT_PERCENTILE_WITHIN_WINDOW,
        residue_letter_from_label=residue_letter_from_label,
        select_primary_rows=select_primary_rows,
    )

    # Shared LCP presentation helpers now live in presentation_lcp.py.
    def load_lcp_profile(sid, separation):
        return load_cached_lcp_profile(sid, separation, resolve_cached_file, bundles)

    # Shared helper lifted from source cell 14
    def draw_network(
        axis,
        dataframe,
        title,
        experimental_residues=None,
        top_n_edges=15,
    ):
        """
        Thesis-style homotypic MYC-MYC interaction network.

        Left column  = residue on generic MYC_i
        Right column = partner residue on generic MYC_j

        Nodes:
            coloured by residue chemistry

        Edges:
            width = pooled pair-frame frequency
            opacity = persistence

        No hard persistence/occupancy threshold is applied.
        Only top_n_edges controls how many interactions are DRAWN.
        """

        experimental_residues = set(experimental_residues or [])

        # --------------------------------------------------------
        # Residue chemistry
        # --------------------------------------------------------

        acidic = {"D", "E"}
        basic = {"K", "R", "H"}
        aromatic = {"F", "W", "Y"}
        polar = {"S", "T", "N", "Q", "C"}
        hydrophobic = {"A", "V", "I", "L", "M", "P", "G"}

        chemistry_colours = {
            "Acidic": "#D95F5F",
            "Basic": "#4C78A8",
            "Aromatic": "#8E63A9",
            "Polar": "#59A14F",
            "Hydrophobic": "#B8B8B8",
            "Other": "#D9D9D9",
        }

        def residue_class(letter):

            letter = str(letter).upper()

            if letter in acidic:
                return "Acidic"

            if letter in basic:
                return "Basic"

            if letter in aromatic:
                return "Aromatic"

            if letter in polar:
                return "Polar"

            if letter in hydrophobic:
                return "Hydrophobic"

            return "Other"

        # --------------------------------------------------------
        # Select top interactions
        # --------------------------------------------------------

        network_df = (
            dataframe
            .sort_values(
                "Pooled pair-frame frequency (%)",
                ascending=False
            )
            .head(top_n_edges)
            .copy()
        )

        if network_df.empty:

            axis.text(
                0.5,
                0.5,
                "No contact edges",
                ha="center",
                va="center",
                transform=axis.transAxes
            )

            axis.axis("off")
            return

        # --------------------------------------------------------
        # Build interaction list
        # --------------------------------------------------------

        interactions = []

        for _, row in network_df.iterrows():

            residue_i = int(row["Residue i position"])
            residue_j = int(row["Residue j position"])

            frequency = float(
                row["Pooled pair-frame frequency (%)"]
            )

            persistence = float(
                row["Persistence across all frames (%)"]
            )

            interactions.append({
                "i": residue_i,
                "j": residue_j,
                "frequency": frequency,
                "persistence": persistence,
            })

        left_nodes = sorted(
            set(item["i"] for item in interactions)
        )

        right_nodes = sorted(
            set(item["j"] for item in interactions)
        )

        # --------------------------------------------------------
        # Vertical node coordinates
        #
        # Sequence order is maintained from top to bottom.
        # --------------------------------------------------------

        left_y = np.linspace(
            0.90,
            0.10,
            len(left_nodes)
        )

        right_y = np.linspace(
            0.90,
            0.10,
            len(right_nodes)
        )

        left_coords = {
            residue: (0.18, y)
            for residue, y
            in zip(left_nodes, left_y)
        }

        right_coords = {
            residue: (0.82, y)
            for residue, y
            in zip(right_nodes, right_y)
        }

        # --------------------------------------------------------
        # Edge scaling
        # --------------------------------------------------------

        frequencies = np.array(
            [
                interaction["frequency"]
                for interaction in interactions
            ],
            dtype=float
        )

        minimum_frequency = float(
            np.nanmin(frequencies)
        )

        maximum_frequency = float(
            np.nanmax(frequencies)
        )

        frequency_range = (
            maximum_frequency - minimum_frequency
        )

        if frequency_range <= 0:
            frequency_range = 1.0

        # --------------------------------------------------------
        # Draw interactions first
        # --------------------------------------------------------

        for edge_number, interaction in enumerate(interactions):

            residue_i = interaction["i"]
            residue_j = interaction["j"]

            frequency = interaction["frequency"]
            persistence = interaction["persistence"]

            x1, y1 = left_coords[residue_i]
            x2, y2 = right_coords[residue_j]

            normalised_frequency = (
                frequency - minimum_frequency
            ) / frequency_range

            linewidth = (
                1.0
                + 4.5 * normalised_frequency
            )

            # Persistence controls transparency,
            # but all selected edges remain clearly visible.
            alpha = (
                0.35
                + 0.60 * np.clip(
                    persistence / 100.0,
                    0,
                    1
                )
            )

            # Alternate gentle curvature direction.
            # This separates otherwise overlapping edges.
            curvature = (
                0.10
                + 0.035 * (edge_number % 4)
            )

            if edge_number % 2:
                curvature *= -1

            connection = FancyArrowPatch(
                (x1 + 0.025, y1),
                (x2 - 0.025, y2),
                arrowstyle="-",
                connectionstyle=f"arc3,rad={curvature}",
                linewidth=linewidth,
                color="#666666",
                alpha=alpha,
                zorder=1,
                capstyle="round",
            )

            axis.add_patch(connection)

        # --------------------------------------------------------
        # Draw nodes
        # --------------------------------------------------------

        def draw_node(
            residue,
            x,
            y,
            side
        ):

            letter = sequence_by_position.get(
                residue,
                "X"
            )

            residue_type = residue_class(letter)

            node_colour = chemistry_colours[
                residue_type
            ]

            is_experimental = (
                residue in experimental_residues
            )

            axis.scatter(
                [x],
                [y],
                s=330 if is_experimental else 260,
                facecolor=node_colour,
                edgecolor=(
                    "#D62728"
                    if is_experimental
                    else "#222222"
                ),
                linewidth=(
                    2.5
                    if is_experimental
                    else 1.2
                ),
                zorder=3,
            )

            # Keep residue labels OUTSIDE nodes.
            if side == "left":

                text_x = x - 0.045
                horizontal_alignment = "right"

            else:

                text_x = x + 0.045
                horizontal_alignment = "left"

            axis.text(
                text_x,
                y,
                f"{letter}{residue}",
                ha=horizontal_alignment,
                va="center",
                fontsize=9,
                fontweight=(
                    "bold"
                    if is_experimental
                    else "normal"
                ),
                zorder=4,
            )

        for residue in left_nodes:

            x, y = left_coords[residue]

            draw_node(
                residue,
                x,
                y,
                "left"
            )

        for residue in right_nodes:

            x, y = right_coords[residue]

            draw_node(
                residue,
                x,
                y,
                "right"
            )

        # --------------------------------------------------------
        # MYC chain labels
        # --------------------------------------------------------

        axis.text(
            0.18,
            0.98,
            r"MYC$_i$",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        axis.text(
            0.82,
            0.98,
            r"MYC$_j$",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        # Subtle vertical guides.
        axis.plot(
            [0.18, 0.18],
            [0.06, 0.94],
            color="#D0D0D0",
            linewidth=1,
            zorder=0,
        )

        axis.plot(
            [0.82, 0.82],
            [0.06, 0.94],
            color="#D0D0D0",
            linewidth=1,
            zorder=0,
        )

        # --------------------------------------------------------
        # Chemistry legend
        # --------------------------------------------------------

        chemistry_classes_present = set()

        for residue in set(
            left_nodes + right_nodes
        ):

            letter = sequence_by_position.get(
                residue,
                "X"
            )

            chemistry_classes_present.add(
                residue_class(letter)
            )

        legend_handles = []

        chemistry_order = [
            "Acidic",
            "Basic",
            "Aromatic",
            "Polar",
            "Hydrophobic",
            "Other",
        ]

        for chemistry in chemistry_order:

            if chemistry not in chemistry_classes_present:
                continue

            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markerfacecolor=chemistry_colours[
                        chemistry
                    ],
                    markeredgecolor="#222222",
                    markersize=7,
                    label=chemistry,
                )
            )

        if experimental_residues:

            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markerfacecolor="white",
                    markeredgecolor="#D62728",
                    markeredgewidth=2,
                    markersize=8,
                    label="Experimentally implicated",
                )
            )

        axis.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.03),
            frameon=False,
            ncol=min(
                3,
                len(legend_handles)
            ),
            fontsize=8,
        )

        # --------------------------------------------------------
        # Formatting
        # --------------------------------------------------------

        axis.set_xlim(
            0,
            1
        )

        axis.set_ylim(
            0,
            1.05
        )

        axis.set_title(
            title,
            pad=12
        )

        axis.set_aspect(
            "auto"
        )

        axis.axis(
            "off"
        )

    ordered_ids=sorted(bundles,key=system_sort_key)
    full_profile=all_residue_occupancy_df[
        all_residue_occupancy_df["Construct"]==FULL_LENGTH_SYSTEM
    ].sort_values("Residue position").copy()
    if not full_profile.empty:
        values=full_profile["Pooled copy-frame occupancy (%)"]
        full_profile["normalized"]=values/max(float(values.max()),1e-12)
    def assembly():
        # ============================================================
        # 6. FIGURE 1 — SEQUENCE-DEPENDENT ASSEMBLY BEHAVIOUR
        # ============================================================

        ordered_ids = sorted(bundles, key=system_sort_key)

        # A. Common time grid for the heatmap.
        max_time = max(float(bundles[sid]["cluster"]["Time (ns)"].max()) for sid in ordered_ids)
        max_points = max(len(bundles[sid]["cluster"]) for sid in ordered_ids)
        time_grid = np.linspace(0.0, max_time, max(100, max_points))
        heat = np.full((len(ordered_ids), len(time_grid)), np.nan)
        for r, sid in enumerate(ordered_ids):
            df = bundles[sid]["cluster"].sort_values("Time (ns)")
            x = df["Time (ns)"].to_numpy(float)
            y = df["Fraction of molecules clustered (%)"].to_numpy(float)
            inside = (time_grid >= x.min()) & (time_grid <= x.max())
            heat[r, inside] = np.interp(time_grid[inside], x, y)

        # B/C late summaries with median + IQR.
        late_rows = []
        for sid in ordered_ids:
            bundle = bundles[sid]
            df = bundle["cluster"]
            late = df[df["Time (ns)"] >= LATE_WINDOW_START_NS]
            if late.empty:
                late = df.iloc[max(0, int(len(df) * 0.75)):]
            clustered = late["Fraction of molecules clustered (%)"].to_numpy(float)
            largest_pct = 100.0 * late["Largest cluster size"].to_numpy(float) / bundle["number_of_molecules"]
            late_rows.append({
                "Construct": sid,
                "clustered_median": np.median(clustered),
                "clustered_q1": np.quantile(clustered, .25),
                "clustered_q3": np.quantile(clustered, .75),
                "largest_median": np.median(largest_pct),
                "largest_q1": np.quantile(largest_pct, .25),
                "largest_q3": np.quantile(largest_pct, .75),
            })
        late_df = pd.DataFrame(late_rows)
        late_df.to_csv(TABLE_DIR / "Figure_1_late_trajectory_summary.csv", index=False)

        fig = plt.figure(figsize=(16.5, 11.2))
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1.08, 1], hspace=0.40, wspace=0.28)

        # A
        #ax = fig.add_subplot(gs[0, 0])
        #image = ax.imshow(
        #    heat,
        #    aspect="auto",
        #    origin="upper",
        #    extent=[time_grid.min(), time_grid.max(), len(ordered_ids)-0.5, -0.5],
        #    vmin=0,
        #    vmax=100,
        #)
        #ax.set_yticks(np.arange(len(ordered_ids)), ordered_ids)
        #ax.set_xlabel("Elapsed time (ns)")
        #ax.set_title("A. Molecules in non-monomer COG clusters")
        #cb = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.035)
        #cb.set_label("Molecules clustered (%)")

        # x positions with a visual gap after the full-length comparator.
        bar_ids = ordered_ids
        xpos = np.arange(len(bar_ids), dtype=float)
        if FULL_LENGTH_SYSTEM in bar_ids and bar_ids[0] == FULL_LENGTH_SYSTEM and len(xpos) > 1:
            xpos[1:] += 0.55

        # A - clearer bounds and interpolation for the heatmap.
        ax = fig.add_subplot(gs[0, 0])
        y_positions = np.arange(len(ordered_ids))

        image = ax.imshow(
            heat,
            aspect="auto",
            origin="upper",
            interpolation="nearest",   # this makes the rows look like 1.9
            cmap="viridis",
            extent=[time_grid.min(), time_grid.max(), len(ordered_ids) - 0.5, -0.5],
            vmin=0,
            vmax=100,
        )

        ax.set_yticks(y_positions, ordered_ids)
        ax.set_ylim(len(ordered_ids) - 0.5, -0.5)
        ax.set_xlabel("Elapsed time (ns)")
        ax.set_title("A. Molecules in non-monomer COG clusters")

        cb = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.035)
        cb.set_label("Molecules clustered (%)")

        # B
        ax = fig.add_subplot(gs[0, 1])
        summary = late_df.set_index("Construct").loc[bar_ids]
        y = summary["clustered_median"].to_numpy(float)
        yerr = np.vstack([y-summary["clustered_q1"].to_numpy(float), summary["clustered_q3"].to_numpy(float)-y])
        bars = ax.bar(xpos, y, yerr=yerr, capsize=3)
        ax.set_xticks(xpos, bar_ids, rotation=65, ha="right")
        ax.set_ylabel("Late median molecules clustered (%)")
        ax.set_ylim(0, max(105, np.nanmax(summary["clustered_q3"]) + 9))
        ax.set_title("B. Late-trajectory clustered population")
        ax.grid(axis="y", alpha=.2)
        #for rect, value in zip(bars, y):
        #    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+1.6, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
        for rect, value, q3 in zip(bars, y, summary["clustered_q3"].to_numpy(float)):
            ax.text(
                rect.get_x() + rect.get_width()/2,
                q3 + 1.5,   # places label above the top of the IQR error bar
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8
            )

        # C
        ax = fig.add_subplot(gs[1, 0])
        y = summary["largest_median"].to_numpy(float)
        yerr = np.vstack([y-summary["largest_q1"].to_numpy(float), summary["largest_q3"].to_numpy(float)-y])
        bars = ax.bar(xpos, y, yerr=yerr, capsize=3)
        ax.set_xticks(xpos, bar_ids, rotation=65, ha="right")
        ax.set_ylabel("Late median largest cluster (% of molecules)")
        ax.set_ylim(0, np.nanmax(summary["largest_q3"]) + 7)
        ax.set_title("C. Late-trajectory largest cluster")
        ax.grid(axis="y", alpha=.2)
        #for rect, value in zip(bars, y):
        #    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.7, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
        for rect, value, q3 in zip(bars, y, summary["largest_q3"].to_numpy(float)):
            ax.text(
                rect.get_x() + rect.get_width()/2,
                q3 + 0.7,   # places label above the top of the IQR error bar
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8
            )

        # D
        ax = fig.add_subplot(gs[1, 1])
        missing_fig1d = [sid for sid in FIGURE_1D_CONSTRUCTS if sid not in bundles]
        if missing_fig1d:
            warnings.warn(f"Figure 1D constructs not found and will be skipped: {missing_fig1d}")
        for sid in FIGURE_1D_CONSTRUCTS:
            if sid not in bundles:
                continue
            df = bundles[sid]["cluster_rg"]
            stats = df.groupby("Cluster size")["Assembly COG Rg (Å)"].agg(
                median="median",
                q1=lambda x: np.quantile(x, .25),
                q3=lambda x: np.quantile(x, .75),
                n="size",
            ).reset_index()
            line, = ax.plot(stats["Cluster size"], stats["median"], marker="o", markersize=3.2, linewidth=1.35, label=sid)
            ax.fill_between(stats["Cluster size"], stats["q1"], stats["q3"], color=line.get_color(), alpha=.12)
        ax.set_xlabel("COG cluster size (molecules)")
        ax.set_ylabel("Assembly COG Rg (Å)")
        ax.set_title("D. Construct-specific assembly size–dimension relationship")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, ncol=2)

        fig.suptitle("Figure 1. Sequence-dependent assembly behaviour across MYC simulations", fontsize=16, y=.99)
        fig.tight_layout(rect=[0,0,1,.975])
        save_figure(fig, "Figure_1_sequence_dependent_assembly")
        plt.close(fig)

    def conformation():
        # ============================================================
        # 7. FIGURE 2 — CONFORMATIONAL RESPONSE TO CLUSTERING
        # ============================================================

        ordered_ids = sorted(bundles, key=system_sort_key)

        # A. Chain Rg medians.
        rg_rows = []
        for sid in ordered_ids:
            df = bundles[sid]["chain_rg"]
            mono = df[df["Population"] == "Monomer"]
            clus = df[df["Population"] == "Clustered"]
            rg_rows.append({
                "Construct": sid,
                "Monomer": float(mono.iloc[0]["median"]) if len(mono) else np.nan,
                "Clustered": float(clus.iloc[0]["median"]) if len(clus) else np.nan,
            })
        rg_summary = pd.DataFrame(rg_rows)
        rg_summary.to_csv(TABLE_DIR / "Figure_2_chain_Rg_summary.csv", index=False)

        # B/C stitched DSSP change summaries.
        def stitched_difference(metric):
            records=[]
            if dssp_difference_df.empty:
                return pd.DataFrame(columns=["Residue position","median","q1","q3","windows"])
            for pos, group in dssp_difference_df.groupby("Residue position"):
                vals=group[metric].to_numpy(float)
                records.append({"Residue position":int(pos),"median":np.nanmedian(vals),"q1":np.nanquantile(vals,.25),"q3":np.nanquantile(vals,.75),"windows":len(vals)})
            return pd.DataFrame(records).sort_values("Residue position")

        helix_stitched = stitched_difference("Helix change (pp)")
        beta_stitched = stitched_difference("Beta change (pp)")
        helix_stitched.to_csv(TABLE_DIR / "Figure_2_stitched_helix_change.csv", index=False)
        beta_stitched.to_csv(TABLE_DIR / "Figure_2_stitched_beta_change.csv", index=False)

        # D. Binned assembly-weighted DSSP tables.
        cluster_bin_order = ["Monomer (1)", "2–5", "6–10", "11–20", ">20"]
        helix_heat = np.full((len(ordered_ids), len(cluster_bin_order)), np.nan)
        beta_heat = np.full_like(helix_heat, np.nan)
        for r, sid in enumerate(ordered_ids):
            df = bundles[sid]["dssp_bins"]
            if df.empty:
                continue
            for c, label in enumerate(cluster_bin_order):
                row = df[df["Cluster-size bin"].astype(str) == label]
                if len(row):
                    helix_heat[r,c] = float(row.iloc[0]["helix_propensity_percent"])
                    beta_heat[r,c] = float(row.iloc[0]["beta_propensity_percent"])

        # E. Load LCP cached median profiles. No trajectory analysis is performed.

        window_lcp_records=[]
        missing_lcp=[]
        for sid in ordered_ids:
            if sid == FULL_LENGTH_SYSTEM:
                continue
            if bundles[sid]["length"] != WINDOW_LENGTH:
                continue
            profile=load_lcp_profile(sid, LCP_WINDOW_SEQUENCE_SEPARATION)
            if profile is None:
                missing_lcp.append(sid)
                continue
            profile["Construct"]=sid
            window_lcp_records.append(profile)
        window_lcp_df=pd.concat(window_lcp_records, ignore_index=True) if window_lcp_records else pd.DataFrame()

        stitched_lcp=[]
        if not window_lcp_df.empty:
            for pos, group in window_lcp_df.groupby("Residue position"):
                vals=group["Median LCP distance (Å)"].to_numpy(float)
                stitched_lcp.append({"Residue position":int(pos),"median":np.nanmedian(vals),"q1":np.nanquantile(vals,.25),"q3":np.nanquantile(vals,.75),"windows":len(vals)})
        stitched_lcp_df=pd.DataFrame(stitched_lcp)
        stitched_lcp_df.to_csv(TABLE_DIR / "Figure_2_stitched_LCP_s8.csv", index=False)

        full_lcp = load_lcp_profile(FULL_LENGTH_SYSTEM, LCP_FULL_LENGTH_SEQUENCE_SEPARATION) if FULL_LENGTH_SYSTEM in bundles else None
        if full_lcp is not None:
            full_lcp.to_csv(TABLE_DIR / "Figure_2_full_length_LCP_s40.csv", index=False)

        fig = plt.figure(figsize=(17, 15.2))
        gs = GridSpec(3, 2, figure=fig, height_ratios=[.9, .9, 1.05], hspace=.60, wspace=.25)

        # A grouped bars.
        ax=fig.add_subplot(gs[0,0])
        x=np.arange(len(rg_summary))
        w=.36
        ax.bar(x-w/2, rg_summary["Monomer"], width=w, label="Monomer", color="0.72")
        ax.bar(x+w/2, rg_summary["Clustered"], width=w, label="Clustered", color="0.12")
        ax.set_xticks(x, rg_summary["Construct"], rotation=65, ha="right")
        ax.set_ylabel("Median single-chain Cα Rg (Å)")
        ax.set_title("A. Monomer versus clustered-chain dimensions")
        ax.legend()
        ax.grid(axis="y", alpha=.2)

        # B stitched helix line.
        ax=fig.add_subplot(gs[0,1])
        if len(helix_stitched):
            ax.plot(helix_stitched["Residue position"], helix_stitched["median"], linewidth=1.5)
            ax.fill_between(helix_stitched["Residue position"], helix_stitched["q1"], helix_stitched["q3"], alpha=.2)
        ax.axhline(0, linewidth=.8, color="0.4")
        ax.set_xlabel("Absolute MYC residue position")
        ax.set_ylabel("Clustered − monomer helix propensity (percentage points)")
        ax.set_title("B. Stitched α-helical propensity change")
        ax.set_xticks(np.arange(0, max(181, int(helix_stitched["Residue position"].max()+10) if len(helix_stitched) else 181), 10))
        ax.grid(alpha=.18)

        # C stitched beta line.
        ax=fig.add_subplot(gs[1,0])
        if len(beta_stitched):
            ax.plot(beta_stitched["Residue position"], beta_stitched["median"], linewidth=1.5)
            ax.fill_between(beta_stitched["Residue position"], beta_stitched["q1"], beta_stitched["q3"], alpha=.2)
        ax.axhline(0, linewidth=.8, color="0.4")
        ax.set_xlabel("Absolute MYC residue position")
        ax.set_ylabel("Clustered − monomer β propensity (percentage points)")
        ax.set_title("C. Stitched β-structure propensity change")
        ax.set_xticks(np.arange(0, max(181, int(beta_stitched["Residue position"].max()+10) if len(beta_stitched) else 181), 10))
        ax.grid(alpha=.18)

        # D split heatmaps.
        outer=GridSpecFromSubplotSpec(1,2,subplot_spec=gs[1,1],wspace=.28)
        axh=fig.add_subplot(outer[0,0])
        imh=axh.imshow(helix_heat, aspect="auto", interpolation="nearest")
        axh.set_xticks(np.arange(len(cluster_bin_order)), cluster_bin_order, rotation=45, ha="right")
        axh.set_yticks(np.arange(len(ordered_ids)), ordered_ids)
        axh.set_title("D1. Helix propensity")
        cb=fig.colorbar(imh, ax=axh, fraction=.046, pad=.03); cb.set_label("Helix propensity (%)")
        axb=fig.add_subplot(outer[0,1])
        imb=axb.imshow(beta_heat, aspect="auto", interpolation="nearest")
        axb.set_xticks(np.arange(len(cluster_bin_order)), cluster_bin_order, rotation=45, ha="right")
        axb.set_yticks(np.arange(len(ordered_ids)), [""]*len(ordered_ids))
        axb.set_title("D2. β-structure propensity")
        cb=fig.colorbar(imb, ax=axb, fraction=.046, pad=.03); cb.set_label("β propensity (%)")

        # E two compatible-but-separate LCP views.
        outer=GridSpecFromSubplotSpec(1,2,subplot_spec=gs[2,:],wspace=.22,width_ratios=[1.25,1])
        ax=fig.add_subplot(outer[0,0])
        if len(stitched_lcp_df):
            ax.plot(stitched_lcp_df["Residue position"], stitched_lcp_df["median"], linewidth=1.5, label=f"70-aa window consensus, s={LCP_WINDOW_SEQUENCE_SEPARATION}")
            ax.fill_between(stitched_lcp_df["Residue position"], stitched_lcp_df["q1"], stitched_lcp_df["q3"], alpha=.2, label="IQR across covering windows")
        else:
            ax.text(.5,.5,"No cached s=8 LCP profiles found",ha="center",va="center",transform=ax.transAxes)
        ax.set_xlabel("Absolute MYC residue position (start residue i)")
        ax.set_ylabel("Median Cα–Cα distance (Å)")
        ax.set_title("E1. Stitched local compaction across 70-aa windows")
        ax.set_xticks(np.arange(0, max(181, int(stitched_lcp_df["Residue position"].max()+10) if len(stitched_lcp_df) else 181), 10))
        ax.grid(alpha=.18); ax.legend(fontsize=8)

        ax=fig.add_subplot(outer[0,1])
        if full_lcp is not None:
            ax.plot(full_lcp["Residue position"], full_lcp["Median LCP distance (Å)"], linewidth=1.3, label=f"MYC 1–350, s={LCP_FULL_LENGTH_SEQUENCE_SEPARATION}")
            ax.fill_between(full_lcp["Residue position"], full_lcp["Q1 LCP distance (Å)"], full_lcp["Q3 LCP distance (Å)"], alpha=.18)
        else:
            ax.text(.5,.5,f"Cached full-length LCP s={LCP_FULL_LENGTH_SEQUENCE_SEPARATION} not found\n(no trajectory reprocessing performed)",ha="center",va="center",transform=ax.transAxes)
        ax.set_xlabel("MYC residue position (start residue i)")
        ax.set_ylabel("Median Cα–Cα distance (Å)")
        ax.set_title("E2. Full-length local compaction (separate sequence separation)")
        ax.grid(alpha=.18); ax.legend(fontsize=8)

        fig.suptitle("Figure 2. Conformational response to MYC clustering", fontsize=16, y=.995)
        fig.tight_layout(rect=[0,0,1,.978])
        save_figure(fig, "Figure_2_conformational_response")
        plt.close(fig)

        if missing_lcp:
            print("NOTE — cached s=8 LCP files were not found for:", ", ".join(missing_lcp))
            print("They were skipped. This notebook deliberately does not reopen trajectories.")

    def secondary_structure():
        # ============================================================
        # SECONDARY-STRUCTURE THESIS FIGURE
        #
        # A. Stitched alpha-helix propensity across 70-aa windows
        # B. Stitched beta-structure propensity across 70-aa windows
        # C. Clustered minus monomer secondary-structure change
        # D. Alpha/beta propensity versus EXACT COG cluster size
        #
        # IMPORTANT:
        # - Reads cached CSV outputs only.
        # - Does NOT reopen PDB/DCD trajectories.
        # - Does NOT recalculate DSSP.
        # - No contact-occupancy thresholds are used here.
        # ============================================================

        from pathlib import Path
        import re
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors


        # ============================================================
        # 1. LOCATE EXISTING VERSION-1.8 OUTPUTS
        # ============================================================

        project_root = source_root.parent

        secondary_structure_output_roots = [
            project_root / "Multi_frame_analysis_1.8_batch_outputs",
            project_root / "Multi_frame_analysis_1.8_outputs",
        ]

        secondary_structure_output_roots = [
            path for path in secondary_structure_output_roots
            if path.exists()
        ]

        if not secondary_structure_output_roots:
            raise FileNotFoundError(
                "Could not find any version-1.8 output directories.\n"
                "Expected Multi_frame_analysis_1.8_batch_outputs and/or "
                "Multi_frame_analysis_1.8_outputs in the current project folder."
            )


        # Where this new thesis figure/table will be saved.
        # Keep all staged presentation exports beneath the central output root.
        secondary_structure_figure_dir = FIGURE_DIR
        secondary_structure_table_dir = TABLE_DIR

        secondary_structure_figure_dir.mkdir(parents=True, exist_ok=True)
        secondary_structure_table_dir.mkdir(parents=True, exist_ok=True)


        # ============================================================
        # 2. DISCOVER SYSTEMS
        # ============================================================

        def parse_system_bounds(system_id):
            match = re.search(r"MYC_(\d+)-(\d+)", str(system_id))

            if match is None:
                return None

            start = int(match.group(1))
            end = int(match.group(2))

            return start, end


        discovered_system_ids = set()

        for root in secondary_structure_output_roots:
            for path in root.rglob("dssp_per_residue_propensity.csv"):
                for part in path.parts:
                    if re.fullmatch(r"MYC_\d+-\d+", part):
                        discovered_system_ids.add(part)


        if not discovered_system_ids:
            raise FileNotFoundError(
                "No dssp_per_residue_propensity.csv files were found "
                "inside the version-1.8 output directories."
            )


        # Full length first, then sliding windows in sequence order.
        full_length_systems = []
        window_systems = []
        other_systems = []

        for system_id in discovered_system_ids:

            bounds = parse_system_bounds(system_id)

            if bounds is None:
                continue

            start, end = bounds
            length = end - start + 1

            if start == 1 and end == 350:
                full_length_systems.append(system_id)

            elif length == 70:
                window_systems.append(system_id)

            else:
                other_systems.append(system_id)


        full_length_systems = sorted(
            full_length_systems,
            key=lambda x: parse_system_bounds(x)[0]
        )

        window_systems = sorted(
            window_systems,
            key=lambda x: parse_system_bounds(x)[0]
        )

        other_systems = sorted(
            other_systems,
            key=lambda x: parse_system_bounds(x)[0]
        )

        secondary_structure_system_order = (
            full_length_systems
            + window_systems
            + other_systems
        )

        print("Secondary-structure systems found:")
        for system_id in secondary_structure_system_order:
            print("  ", system_id)


        # ============================================================
        # 3. ROBUST TABLE-LOADING HELPERS
        # ============================================================

        def find_cached_table(system_id, filename):
            """
            Prefer the batch-output copy.
            Fall back to any older version-1.8 output copy.
            """

            for root in secondary_structure_output_roots:

                matches = [
                    path
                    for path in root.rglob(filename)
                    if system_id in path.parts
                ]

                if matches:
                    return matches[0]

            return None


        def residue_position_column(dataframe):

            for candidate in [
                "Residue position",
                "MYC residue position",
                "Residue Position",
            ]:
                if candidate in dataframe.columns:
                    return candidate

            raise KeyError(
                "Could not identify residue-position column.\n"
                f"Available columns: {list(dataframe.columns)}"
            )


        def population_column(dataframe):

            for column in dataframe.columns:
                if "population" in str(column).lower():
                    return column

            return None


        def propensity_column(dataframe, structure, require_mean=False):
            """
            Finds helix or beta propensity column robustly.
            """

            structure = structure.lower()

            candidates = []

            for column in dataframe.columns:

                normalised = (
                    str(column)
                    .lower()
                    .replace("β", "beta")
                )

                if "propensity" not in normalised:
                    continue

                if structure == "helix":
                    structure_match = "helix" in normalised

                elif structure == "beta":
                    structure_match = "beta" in normalised

                else:
                    structure_match = False

                if not structure_match:
                    continue

                if require_mean and "mean" not in normalised:
                    continue

                candidates.append(column)

            if candidates:
                return candidates[0]

            # Fallback: allow non-"mean" column if exact-cluster table
            # uses a slightly different naming convention.
            if require_mean:
                return propensity_column(
                    dataframe,
                    structure,
                    require_mean=False
                )

            raise KeyError(
                f"Could not identify {structure} propensity column.\n"
                f"Available columns: {list(dataframe.columns)}"
            )


        def values_as_percent(series, column_name):
            """
            Respect outputs already labelled as percentages.
            Only convert fractions to percentages if the column is not
            explicitly labelled with %/percent.
            """

            values = pd.to_numeric(
                series,
                errors="coerce"
            ).to_numpy(float)

            column_text = str(column_name).lower()

            already_percent = (
                "%" in str(column_name)
                or "percent" in column_text
            )

            if already_percent:
                return values

            finite = values[np.isfinite(values)]

            if len(finite) and np.nanmax(np.abs(finite)) <= 1.0:
                values = values * 100.0

            return values


        def select_population(dataframe, population_type):

            pop_col = population_column(dataframe)

            if pop_col is None:
                raise KeyError(
                    "This DSSP table has no population column.\n"
                    f"Available columns: {list(dataframe.columns)}"
                )

            population_text = (
                dataframe[pop_col]
                .astype(str)
                .str.lower()
            )

            # Do not use late-window rows for the stitched figure.
            non_late = ~population_text.str.contains(
                "late",
                na=False
            )

            if population_type == "all":

                mask = (
                    population_text.str.contains("all", na=False)
                    & non_late
                )

            elif population_type == "monomer":

                mask = (
                    population_text.str.contains("monomer", na=False)
                    & ~population_text.str.contains("non-monomer", na=False)
                    & ~population_text.str.contains("cluster", na=False)
                    & non_late
                )

            elif population_type == "clustered":

                mask = (
                    (
                        population_text.str.contains("cluster", na=False)
                        | population_text.str.contains("non-monomer", na=False)
                    )
                    & non_late
                )

            else:
                raise ValueError(
                    "population_type must be 'all', 'monomer', or 'clustered'."
                )

            selected = dataframe.loc[mask].copy()

            if selected.empty:
                raise ValueError(
                    f"Could not identify '{population_type}' rows.\n"
                    f"Available population labels:\n"
                    f"{sorted(dataframe[pop_col].astype(str).unique())}"
                )

            return selected


        # ============================================================
        # 4. BUILD PER-RESIDUE WINDOW DATA
        # ============================================================

        all_molecule_records = []
        cluster_effect_records = []

        for system_id in window_systems:

            table_path = find_cached_table(
                system_id,
                "dssp_per_residue_propensity.csv"
            )

            if table_path is None:
                print(
                    f"WARNING: no DSSP per-residue table found for "
                    f"{system_id}; skipping."
                )
                continue

            dataframe = pd.read_csv(table_path)

            position_col = residue_position_column(dataframe)
            helix_col = propensity_column(dataframe, "helix")
            beta_col = propensity_column(dataframe, "beta")

            # --------------------------------------------------------
            # ALL MOLECULES
            # --------------------------------------------------------

            all_rows = select_population(
                dataframe,
                "all"
            ).copy()

            all_rows["_position"] = pd.to_numeric(
                all_rows[position_col],
                errors="coerce"
            )

            all_rows["_helix"] = values_as_percent(
                all_rows[helix_col],
                helix_col
            )

            all_rows["_beta"] = values_as_percent(
                all_rows[beta_col],
                beta_col
            )

            for _, row in all_rows.iterrows():

                if not np.isfinite(row["_position"]):
                    continue

                all_molecule_records.append({
                    "Construct": system_id,
                    "Residue position": int(row["_position"]),
                    "Helix propensity (%)": float(row["_helix"]),
                    "Beta propensity (%)": float(row["_beta"]),
                })

            # --------------------------------------------------------
            # CLUSTERED MINUS MONOMER
            # --------------------------------------------------------

            monomer_rows = select_population(
                dataframe,
                "monomer"
            ).copy()

            clustered_rows = select_population(
                dataframe,
                "clustered"
            ).copy()

            monomer_rows["_position"] = pd.to_numeric(
                monomer_rows[position_col],
                errors="coerce"
            )

            clustered_rows["_position"] = pd.to_numeric(
                clustered_rows[position_col],
                errors="coerce"
            )

            monomer_rows["_helix"] = values_as_percent(
                monomer_rows[helix_col],
                helix_col
            )

            monomer_rows["_beta"] = values_as_percent(
                monomer_rows[beta_col],
                beta_col
            )

            clustered_rows["_helix"] = values_as_percent(
                clustered_rows[helix_col],
                helix_col
            )

            clustered_rows["_beta"] = values_as_percent(
                clustered_rows[beta_col],
                beta_col
            )

            monomer_small = (
                monomer_rows[
                    ["_position", "_helix", "_beta"]
                ]
                .dropna(subset=["_position"])
                .drop_duplicates("_position")
            )

            clustered_small = (
                clustered_rows[
                    ["_position", "_helix", "_beta"]
                ]
                .dropna(subset=["_position"])
                .drop_duplicates("_position")
            )

            merged = monomer_small.merge(
                clustered_small,
                on="_position",
                suffixes=("_monomer", "_clustered")
            )

            for _, row in merged.iterrows():

                cluster_effect_records.append({
                    "Construct": system_id,
                    "Residue position": int(row["_position"]),
                    "Helix clustered minus monomer (percentage points)":
                        float(
                            row["_helix_clustered"]
                            - row["_helix_monomer"]
                        ),
                    "Beta clustered minus monomer (percentage points)":
                        float(
                            row["_beta_clustered"]
                            - row["_beta_monomer"]
                        ),
                })


        all_molecule_secondary_df = pd.DataFrame(
            all_molecule_records
        )

        cluster_effect_secondary_df = pd.DataFrame(
            cluster_effect_records
        )


        if all_molecule_secondary_df.empty:
            raise RuntimeError(
                "No 70-aa sliding-window DSSP data could be assembled."
            )


        # ============================================================
        # 5. STITCH OVERLAPPING WINDOWS
        # ============================================================

        def build_stitched_summary(dataframe, value_column):

            records = []

            for residue_position, group in dataframe.groupby(
                "Residue position"
            ):

                values = pd.to_numeric(
                    group[value_column],
                    errors="coerce"
                ).to_numpy(float)

                values = values[np.isfinite(values)]

                if not len(values):
                    continue

                records.append({
                    "Residue position": int(residue_position),
                    "Covering windows": int(
                        group["Construct"].nunique()
                    ),
                    "Median": float(np.nanmedian(values)),
                    "Q1": float(np.nanquantile(values, 0.25)),
                    "Q3": float(np.nanquantile(values, 0.75)),
                })

            return (
                pd.DataFrame(records)
                .sort_values("Residue position")
                .reset_index(drop=True)
            )


        stitched_helix_all = build_stitched_summary(
            all_molecule_secondary_df,
            "Helix propensity (%)"
        )

        stitched_beta_all = build_stitched_summary(
            all_molecule_secondary_df,
            "Beta propensity (%)"
        )

        stitched_helix_change = build_stitched_summary(
            cluster_effect_secondary_df,
            "Helix clustered minus monomer (percentage points)"
        )

        stitched_beta_change = build_stitched_summary(
            cluster_effect_secondary_df,
            "Beta clustered minus monomer (percentage points)"
        )


        # Save stitched numerical values.
        stitched_helix_all.to_csv(
            secondary_structure_table_dir
            / "secondary_structure_stitched_helix_all_molecules.csv",
            index=False
        )

        stitched_beta_all.to_csv(
            secondary_structure_table_dir
            / "secondary_structure_stitched_beta_all_molecules.csv",
            index=False
        )

        stitched_helix_change.to_csv(
            secondary_structure_table_dir
            / "secondary_structure_stitched_helix_cluster_effect.csv",
            index=False
        )

        stitched_beta_change.to_csv(
            secondary_structure_table_dir
            / "secondary_structure_stitched_beta_cluster_effect.csv",
            index=False
        )


        # ============================================================
        # 6. LOAD EXACT CLUSTER-SIZE SECONDARY-STRUCTURE DATA
        # ============================================================

        exact_cluster_records = []

        exact_cluster_filename_candidates = [
            "dssp_propensity_against_exact_cluster_size_assembly_weighted.csv",
            "dssp_propensity_against_exact_cluster_size_molecule_weighted.csv",
        ]

        for system_id in secondary_structure_system_order:

            table_path = None

            for filename in exact_cluster_filename_candidates:

                candidate = find_cached_table(
                    system_id,
                    filename
                )

                if candidate is not None:
                    table_path = candidate
                    break

            if table_path is None:
                print(
                    f"WARNING: exact cluster-size DSSP table not found "
                    f"for {system_id}; leaving this construct blank."
                )
                continue

            dataframe = pd.read_csv(table_path)

            # Cluster-size column.
            cluster_size_col = None

            for column in dataframe.columns:

                normalised = str(column).lower()

                if (
                    "cluster size" in normalised
                    or "cog cluster size" in normalised
                ):
                    cluster_size_col = column
                    break

            if cluster_size_col is None:
                raise KeyError(
                    f"{system_id}: could not identify cluster-size column.\n"
                    f"Available columns: {list(dataframe.columns)}"
                )

            helix_col = propensity_column(
                dataframe,
                "helix",
                require_mean=True
            )

            beta_col = propensity_column(
                dataframe,
                "beta",
                require_mean=True
            )

            cluster_sizes = pd.to_numeric(
                dataframe[cluster_size_col],
                errors="coerce"
            ).to_numpy(float)

            helix_values = values_as_percent(
                dataframe[helix_col],
                helix_col
            )

            beta_values = values_as_percent(
                dataframe[beta_col],
                beta_col
            )

            for cluster_size, helix_value, beta_value in zip(
                cluster_sizes,
                helix_values,
                beta_values
            ):

                if not np.isfinite(cluster_size):
                    continue

                exact_cluster_records.append({
                    "Construct": system_id,
                    "Cluster size": int(cluster_size),
                    "Helix propensity (%)":
                        float(helix_value)
                        if np.isfinite(helix_value)
                        else np.nan,
                    "Beta propensity (%)":
                        float(beta_value)
                        if np.isfinite(beta_value)
                        else np.nan,
                })


        exact_cluster_secondary_df = pd.DataFrame(
            exact_cluster_records
        )

        if exact_cluster_secondary_df.empty:
            raise RuntimeError(
                "No exact cluster-size secondary-structure tables "
                "could be loaded."
            )


        exact_cluster_secondary_df.to_csv(
            secondary_structure_table_dir
            / "secondary_structure_propensity_by_exact_cluster_size.csv",
            index=False
        )


        # ============================================================
        # 7. BUILD EXACT CLUSTER-SIZE MATRICES
        #
        # Columns are EVERY integer cluster size:
        # 1, 2, 3, 4 ... maximum observed size.
        #
        # Missing/unobserved sizes remain NaN and will plot WHITE.
        # No interpolation is performed.
        # ============================================================

        maximum_cluster_size = int(
            exact_cluster_secondary_df[
                "Cluster size"
            ].max()
        )

        cluster_size_axis = np.arange(
            1,
            maximum_cluster_size + 1,
            dtype=int
        )

        number_of_systems = len(
            secondary_structure_system_order
        )

        helix_cluster_matrix = np.full(
            (
                number_of_systems,
                maximum_cluster_size
            ),
            np.nan,
            dtype=float
        )

        beta_cluster_matrix = np.full_like(
            helix_cluster_matrix,
            np.nan
        )


        for row_index, system_id in enumerate(
            secondary_structure_system_order
        ):

            system_data = exact_cluster_secondary_df[
                exact_cluster_secondary_df["Construct"]
                == system_id
            ]

            for _, row in system_data.iterrows():

                cluster_size = int(
                    row["Cluster size"]
                )

                if not (
                    1 <= cluster_size <= maximum_cluster_size
                ):
                    continue

                column_index = cluster_size - 1

                helix_cluster_matrix[
                    row_index,
                    column_index
                ] = row["Helix propensity (%)"]

                beta_cluster_matrix[
                    row_index,
                    column_index
                ] = row["Beta propensity (%)"]


        # ============================================================
        # 8. ONE SHARED COLOUR SCALE FOR HELIX AND BETA
        # ============================================================

        combined_values = np.concatenate([
            helix_cluster_matrix[
                np.isfinite(helix_cluster_matrix)
            ],
            beta_cluster_matrix[
                np.isfinite(beta_cluster_matrix)
            ],
        ])

        if len(combined_values):
            shared_secondary_structure_vmax = float(
                np.nanmax(combined_values)
            )
        else:
            shared_secondary_structure_vmax = 1.0

        shared_secondary_structure_vmax = max(
            shared_secondary_structure_vmax,
            1e-9
        )

        shared_secondary_structure_norm = mcolors.Normalize(
            vmin=0,
            vmax=shared_secondary_structure_vmax
        )

        shared_secondary_structure_cmap = (
            plt.get_cmap("viridis").copy()
        )

        # Cluster sizes never observed remain white.
        shared_secondary_structure_cmap.set_bad(
            "white"
        )


        print(
            "\nShared alpha/beta heatmap colour scale:"
        )

        print(
            f"0 to {shared_secondary_structure_vmax:.2f}%"
        )

        print(
            f"Maximum observed exact COG cluster size: "
            f"{maximum_cluster_size} molecules"
        )


        # ============================================================
        # 9. MAKE THE FIGURE
        # ============================================================

        fig = plt.figure(
            figsize=(18, 18),
            constrained_layout=True
        )

        outer_grid = fig.add_gridspec(
            nrows=3,
            ncols=2,
            height_ratios=[
                1.0,
                0.95,
                1.25
            ]
        )


        # ============================================================
        # PANEL A — STITCHED HELIX PROPENSITY, ALL MOLECULES
        # ============================================================

        ax_a = fig.add_subplot(
            outer_grid[0, 0]
        )

        x = stitched_helix_all[
            "Residue position"
        ].to_numpy()

        median = stitched_helix_all[
            "Median"
        ].to_numpy()

        q1 = stitched_helix_all[
            "Q1"
        ].to_numpy()

        q3 = stitched_helix_all[
            "Q3"
        ].to_numpy()

        ax_a.plot(
            x,
            median,
            linewidth=1.8,
            label="Median across covering windows"
        )

        ax_a.fill_between(
            x,
            q1,
            q3,
            alpha=0.20,
            label="Interquartile range"
        )

        ax_a.set_title(
            "A. Stitched α-helix propensity — all molecules"
        )

        ax_a.set_xlabel(
            "Absolute MYC residue position"
        )

        ax_a.set_ylabel(
            "α-helix propensity (%)"
        )

        ax_a.legend(
            frameon=True
        )

        ax_a.grid(
            alpha=0.20
        )

        ax_a.set_ylim(0, 100)
        ax_a.set_yticks(np.arange(0, 101, 10))

        # ============================================================
        # PANEL B — STITCHED BETA PROPENSITY, ALL MOLECULES
        # ============================================================

        ax_b = fig.add_subplot(
            outer_grid[0, 1]
        )

        x = stitched_beta_all[
            "Residue position"
        ].to_numpy()

        median = stitched_beta_all[
            "Median"
        ].to_numpy()

        q1 = stitched_beta_all[
            "Q1"
        ].to_numpy()

        q3 = stitched_beta_all[
            "Q3"
        ].to_numpy()

        ax_b.plot(
            x,
            median,
            linewidth=1.8,
            label="Median across covering windows"
        )

        ax_b.fill_between(
            x,
            q1,
            q3,
            alpha=0.20,
            label="Interquartile range"
        )

        ax_b.set_title(
            "B. Stitched β-structure propensity — all molecules"
        )

        ax_b.set_xlabel(
            "Absolute MYC residue position"
        )

        ax_b.set_ylabel(
            "β-structure propensity (%)"
        )

        ax_b.legend(
            frameon=True
        )

        ax_b.grid(
            alpha=0.20
        )

        ax_b.set_ylim(0, 100)
        ax_b.set_yticks(np.arange(0, 101, 10))

        # ============================================================
        # COMMON DETAILED X-AXIS FOR PANELS A, B AND C
        # ============================================================

        maximum_window_residue = int(
            max(
                stitched_helix_all[
                    "Residue position"
                ].max(),
                stitched_beta_all[
                    "Residue position"
                ].max()
            )
        )

        display_x_maximum = int(
            np.ceil(
                maximum_window_residue / 10
            ) * 10
        )

        # Current sliding-window series reaches ~170.
        # Keep the visually useful 0–180 scale.
        display_x_maximum = max(
            display_x_maximum,
            180
        )

        secondary_structure_x_ticks = np.arange(
            0,
            display_x_maximum + 1,
            10
        )

        for axis in [ax_a, ax_b]:

            axis.set_xlim(
                0,
                display_x_maximum
            )

            axis.set_xticks(
                secondary_structure_x_ticks
            )


        # ============================================================
        # PANEL C — CLUSTERED MINUS MONOMER EFFECT
        #
        # Positive = greater propensity in clustered chains.
        # Negative = greater propensity in monomeric chains.
        # ============================================================

        ax_c = fig.add_subplot(
            outer_grid[1, :]
        )

        helix_x = stitched_helix_change[
            "Residue position"
        ].to_numpy()

        helix_median = stitched_helix_change[
            "Median"
        ].to_numpy()

        helix_q1 = stitched_helix_change[
            "Q1"
        ].to_numpy()

        helix_q3 = stitched_helix_change[
            "Q3"
        ].to_numpy()


        beta_x = stitched_beta_change[
            "Residue position"
        ].to_numpy()

        beta_median = stitched_beta_change[
            "Median"
        ].to_numpy()

        beta_q1 = stitched_beta_change[
            "Q1"
        ].to_numpy()

        beta_q3 = stitched_beta_change[
            "Q3"
        ].to_numpy()


        ax_c.axhline(
            0,
            linewidth=1,
            linestyle="--",
            alpha=0.7
        )

        ax_c.plot(
            helix_x,
            helix_median,
            linewidth=1.8,
            label="α-helix: clustered − monomer"
        )

        ax_c.fill_between(
            helix_x,
            helix_q1,
            helix_q3,
            alpha=0.15
        )

        ax_c.plot(
            beta_x,
            beta_median,
            linewidth=1.8,
            label="β-structure: clustered − monomer"
        )

        ax_c.fill_between(
            beta_x,
            beta_q1,
            beta_q3,
            alpha=0.15
        )

        ax_c.set_title(
            "C. Effect of clustering on secondary-structure propensity"
        )

        ax_c.set_xlabel(
            "Absolute MYC residue position"
        )

        ax_c.set_ylabel(
            "Clustered − monomer propensity\n(percentage points)"
        )

        ax_c.set_xlim(
            0,
            display_x_maximum
        )

        ax_c.set_xticks(
            secondary_structure_x_ticks
        )

        ax_c.legend(
            frameon=True,
            ncol=2
        )

        ax_c.grid(
            alpha=0.20
        )


        # ============================================================
        # PANEL D — SECONDARY STRUCTURE AGAINST EXACT CLUSTER SIZE
        # ============================================================

        d_grid = outer_grid[2, :].subgridspec(
            nrows=1,
            ncols=2,
            wspace=0.08
        )

        ax_d1 = fig.add_subplot(
            d_grid[0, 0]
        )

        ax_d2 = fig.add_subplot(
            d_grid[0, 1],
            sharex=ax_d1,
            sharey=ax_d1
        )


        # pcolormesh edges ensure each column represents
        # one exact integer cluster size.
        x_edges = np.arange(
            0.5,
            maximum_cluster_size + 1.5,
            1.0
        )

        y_edges = np.arange(
            -0.5,
            number_of_systems + 0.5,
            1.0
        )


        mesh_helix = ax_d1.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_invalid(
                helix_cluster_matrix
            ),
            cmap=shared_secondary_structure_cmap,
            norm=shared_secondary_structure_norm,
            shading="flat"
        )

        mesh_beta = ax_d2.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_invalid(
                beta_cluster_matrix
            ),
            cmap=shared_secondary_structure_cmap,
            norm=shared_secondary_structure_norm,
            shading="flat"
        )


        # Full-length MYC remains at the top.
        ax_d1.invert_yaxis()


        construct_labels = [
            system_id.replace(
                "MYC_",
                "MYC "
            )
            for system_id
            in secondary_structure_system_order
        ]

        y_positions = np.arange(
            number_of_systems
        )

        ax_d1.set_yticks(
            y_positions
        )

        ax_d1.set_yticklabels(
            construct_labels
        )

        ax_d2.tick_params(
            axis="y",
            labelleft=False
        )


        # Continuous exact-size axis.
        cluster_tick_step = (
            5
            if maximum_cluster_size <= 80
            else 10
        )

        cluster_ticks = np.arange(
            1,
            maximum_cluster_size + 1,
            cluster_tick_step
        )

        # Ensure final maximum is shown.
        if maximum_cluster_size not in cluster_ticks:
            cluster_ticks = np.append(
                cluster_ticks,
                maximum_cluster_size
            )


        for axis in [ax_d1, ax_d2]:

            axis.set_xlim(
                0.5,
                maximum_cluster_size + 0.5
            )

            axis.set_xticks(
                cluster_ticks
            )

            axis.set_xlabel(
                "Current COG cluster size (molecules)"
            )


        ax_d1.set_title(
            "D1. α-helix propensity versus exact cluster size"
        )

        ax_d2.set_title(
            "D2. β-structure propensity versus exact cluster size"
        )


        # ONE shared legend for alpha and beta.
        secondary_structure_colourbar = fig.colorbar(
            mesh_helix,
            ax=[ax_d1, ax_d2],
            fraction=0.025,
            pad=0.02
        )

        secondary_structure_colourbar.set_label(
            "Secondary-structure propensity (%)"
        )


        # ============================================================
        # 10. FINAL FIGURE TITLE + SAVE
        # ============================================================

        fig.suptitle(
            "Secondary-structure propensities of MYC and their "
            "relationship with intermolecular clustering",
            fontsize=17
        )

        secondary_structure_figure_path = (
            secondary_structure_figure_dir
            / "secondary_structure_thesis_figure.png"
        )

        fig.savefig(
            secondary_structure_figure_path,
            dpi=300,
            bbox_inches="tight"
        )

        # Optional PDF for thesis-quality vector output.
        secondary_structure_pdf_path = (
            secondary_structure_figure_dir
            / "secondary_structure_thesis_figure.pdf"
        )

        fig.savefig(
            secondary_structure_pdf_path,
            bbox_inches="tight"
        )



        # ============================================================
        # 11. DISPLAY SUPPORTING INFORMATION
        # ============================================================

        print(
            "\nSaved figure:"
        )

        print(
            secondary_structure_figure_path
        )

        print(
            secondary_structure_pdf_path
        )

        print(
            "\nPanel D uses EVERY integer cluster size from "
            f"1 to {maximum_cluster_size}."
        )

        print(
            "White cells represent cluster sizes that were never "
            "observed for that construct — they are NOT interpolated."
        )

        print(
            "D1 and D2 use the same absolute propensity colour scale."
        )

        print(
            "\nNo trajectory files were opened or reprocessed."
        )

    def lcp_landscape():
        # ============================================================
        # STANDALONE LCP THESIS FIGURE
        #
        # A. Stitched local compaction across 70-aa windows (s = 8)
        # B. Full-length MYC local compaction (s = 40)
        #
        # Full-length annotations:
        #   CR1 = 91–160
        #   CR2 = 171–220
        #   Simulation-derived compact region = 231–300
        #
        # IMPORTANT:
        # - Uses existing cached LCP data only.
        # - Does NOT reopen PDB/DCD trajectories.
        # - Does NOT recalculate LCP.
        # ============================================================


        # ============================================================
        # 1. HELPER — STANDARDISE LCP COLUMN NAMES FIRST
        # ============================================================



        # ============================================================
        # 2. LOAD / BUILD STITCHED 70-AA LCP PROFILE
        # ============================================================

        # Rebuild the stitched profile if necessary.
        if (
            "stitched_lcp_df" not in globals()
            or stitched_lcp_df is None
            or stitched_lcp_df.empty
        ):

            window_lcp_records = []

            for sid in sorted(
                bundles,
                key=system_sort_key
            ):

                # Exclude full-length MYC.
                if sid == FULL_LENGTH_SYSTEM:
                    continue

                # Only 70-aa sliding windows.
                if bundles[sid]["length"] != WINDOW_LENGTH:
                    continue

                profile = load_lcp_profile(
                    sid,
                    LCP_WINDOW_SEQUENCE_SEPARATION
                )

                if profile is None:
                    print(
                        f"WARNING: no cached s=8 LCP profile "
                        f"found for {sid}"
                    )
                    continue

                # CRITICAL:
                # standardise BEFORE accessing any columns.
                profile = standardise_lcp_columns(
                    profile,
                    f"{sid} cached LCP profile"
                )

                profile["Construct"] = sid

                window_lcp_records.append(
                    profile
                )

            if not window_lcp_records:
                raise RuntimeError(
                    "No cached s=8 LCP profiles were found for "
                    "the 70-residue windows.\n"
                    "Run Multi_frame_analysis_1.8_LCP_backfill.ipynb first."
                )

            window_lcp_df = pd.concat(
                window_lcp_records,
                ignore_index=True
            )

            # --------------------------------------------------------
            # STITCH WINDOW MEDIANS ACROSS ABSOLUTE MYC POSITIONS
            # --------------------------------------------------------

            stitched_lcp_records = []

            for position, group in window_lcp_df.groupby(
                "Residue position"
            ):

                values = pd.to_numeric(
                    group["Median LCP distance (Å)"],
                    errors="coerce"
                ).to_numpy(float)

                values = values[
                    np.isfinite(values)
                ]

                if not len(values):
                    continue

                stitched_lcp_records.append({
                    "Residue position":
                        int(position),

                    "Median LCP distance (Å)":
                        float(
                            np.nanmedian(values)
                        ),

                    "Q1 LCP distance (Å)":
                        float(
                            np.nanquantile(
                                values,
                                0.25
                            )
                        ),

                    "Q3 LCP distance (Å)":
                        float(
                            np.nanquantile(
                                values,
                                0.75
                            )
                        ),

                    "Covering windows":
                        int(
                            group["Construct"]
                            .nunique()
                        ),
                })

            stitched_lcp_df = (
                pd.DataFrame(
                    stitched_lcp_records
                )
                .sort_values(
                    "Residue position"
                )
                .reset_index(
                    drop=True
                )
            )

        else:

            # An earlier Part III cell already created it.
            # Standardise that existing table now.
            stitched_lcp_df = standardise_lcp_columns(
                stitched_lcp_df,
                "Existing stitched 70-aa LCP"
            )


        # ============================================================
        # 3. LOAD FULL-LENGTH MYC s=40 PROFILE
        # ============================================================

        if (
            "full_lcp" not in globals()
            or full_lcp is None
            or getattr(full_lcp, "empty", False)
        ):

            full_lcp = load_lcp_profile(
                FULL_LENGTH_SYSTEM,
                LCP_FULL_LENGTH_SEQUENCE_SEPARATION
            )

        if full_lcp is None:
            raise RuntimeError(
                "Cached MYC(1–350) s=40 LCP profile was not found.\n"
                "Run Multi_frame_analysis_1.8_LCP_backfill.ipynb first."
            )


        # Standardise BEFORE using the profile.
        full_lcp = standardise_lcp_columns(
            full_lcp,
            "Full-length MYC s=40 LCP"
        )


        # ============================================================
        # 4. SAVE NUMERICAL TABLES USED FOR THIS FIGURE
        # ============================================================

        stitched_lcp_df = stitched_lcp_df.rename(columns={"Covering windows": "windows"})
        stitched_lcp_df.to_csv(
            TABLE_DIR
            / "Standalone_LCP_stitched_70aa_windows_s8.csv",
            index=False
        )

        full_lcp.to_csv(
            TABLE_DIR
            / "Standalone_LCP_full_length_MYC_s40.csv",
            index=False
        )


        # ============================================================
        # 5. CREATE TWO-PANEL FIGURE
        # ============================================================

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(20, 7.2),
            gridspec_kw={
                "width_ratios": [
                    1,
                    1.18
                ]
            }
        )

        ax_a, ax_b = axes


        # ============================================================
        # PANEL A
        # STITCHED LOCAL COMPACTION ACROSS 70-AA WINDOWS
        # ============================================================

        x_a = stitched_lcp_df[
            "Residue position"
        ].to_numpy(float)

        median_a = stitched_lcp_df[
            "Median LCP distance (Å)"
        ].to_numpy(float)

        q1_a = stitched_lcp_df[
            "Q1 LCP distance (Å)"
        ].to_numpy(float)

        q3_a = stitched_lcp_df[
            "Q3 LCP distance (Å)"
        ].to_numpy(float)


        ax_a.plot(
            x_a,
            median_a,
            linewidth=1.8,
            label=r"70-aa window consensus, $s=8$"
        )

        ax_a.fill_between(
            x_a,
            q1_a,
            q3_a,
            alpha=0.20,
            linewidth=0,
            label="IQR across covering windows"
        )

        ax_a.set_title(
            "A. Stitched local compaction across 70-aa windows",
            fontsize=12,
            pad=10
        )

        ax_a.set_xlabel(
            r"Absolute MYC residue position (start residue $i$)"
        )

        ax_a.set_ylabel(
            r"Median C$\alpha$–C$\alpha$ distance (Å)"
        )

        ax_a.set_xlim(
            0,
            180
        )

        ax_a.set_xticks(
            np.arange(
                0,
                181,
                10
            )
        )

        ax_a.grid(
            alpha=0.18
        )

        ax_a.legend(
            frameon=True,
            loc="upper right"
        )


        # ============================================================
        # PANEL B
        # FULL-LENGTH MYC LOCAL COMPACTION
        # ============================================================

        x_b = full_lcp[
            "Residue position"
        ].to_numpy(float)

        median_b = full_lcp[
            "Median LCP distance (Å)"
        ].to_numpy(float)

        q1_b = full_lcp[
            "Q1 LCP distance (Å)"
        ].to_numpy(float)

        q3_b = full_lcp[
            "Q3 LCP distance (Å)"
        ].to_numpy(float)


        ax_b.plot(
            x_b,
            median_b,
            linewidth=1.8,
            label=r"MYC(1–350), $s=40$"
        )

        ax_b.fill_between(
            x_b,
            q1_b,
            q3_b,
            alpha=0.20,
            linewidth=0,
            label="Interquartile range"
        )

        ax_b.set_title(
            "B. Full-length MYC local compaction",
            fontsize=12,
            pad=10
        )

        ax_b.set_xlabel(
            r"Absolute MYC residue position (start residue $i$)"
        )

        ax_b.set_ylabel(
            r"Median C$\alpha$–C$\alpha$ distance (Å)"
        )


        # ============================================================
        # 6. DETAILED FULL-LENGTH X-AXIS
        #
        # With s=40, residue i is compared to residue i+40.
        # Therefore the final valid START residue is ~310.
        # ============================================================

        full_length_last_start = int(
            np.nanmax(x_b)
        )

        ax_b.set_xlim(
            0,
            full_length_last_start + 5
        )

        # Detailed axis: every 10 residues.
        ax_b.set_xticks(
            np.arange(
                0,
                full_length_last_start + 1,
                10
            )
        )

        ax_b.tick_params(
            axis="x",
            labelsize=8
        )

        ax_b.grid(
            alpha=0.18
        )

        ax_b.legend(
            frameon=True,
            loc="upper left"
        )


        # ============================================================
        # 7. FULL-LENGTH REGION ANNOTATIONS
        # ============================================================

        finite_upper = q3_b[
            np.isfinite(q3_b)
        ]

        finite_lower = q1_b[
            np.isfinite(q1_b)
        ]

        data_max = float(
            np.nanmax(
                finite_upper
            )
        )

        data_min = float(
            np.nanmin(
                finite_lower
            )
        )

        data_range = max(
            data_max - data_min,
            1.0
        )


        # Add enough headroom for annotation arrows.
        ax_b.set_ylim(
            data_min
            - 0.05 * data_range,

            data_max
            + 0.34 * data_range
        )


        # Experimental regions sit at one level.
        experimental_arrow_y = (
            data_max
            + 0.11 * data_range
        )

        # Simulation-derived region is placed above them.
        simulation_arrow_y = (
            data_max
            + 0.24 * data_range
        )


        def add_double_arrow(
            axis,
            start,
            end,
            y,
            label,
            linestyle="-",
            linewidth=1.4,
            fontstyle="normal",
        ):
            """
            Add a double-sided sequence-range arrow.
            """

            axis.annotate(
                "",
                xy=(end, y),
                xytext=(start, y),
                arrowprops=dict(
                    arrowstyle="<->",
                    linewidth=linewidth,
                    linestyle=linestyle,
                    shrinkA=0,
                    shrinkB=0,
                ),
                annotation_clip=False,
            )

            axis.text(
                (start + end) / 2,
                y + 0.025 * data_range,
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                fontstyle=fontstyle,
            )


        # ------------------------------------------------------------
        # CR1 — experimentally/literature-defined
        # ------------------------------------------------------------

        add_double_arrow(
            ax_b,
            91,
            160,
            experimental_arrow_y,
            "CR1 (91–160)"
        )


        # ------------------------------------------------------------
        # CR2 — experimentally/literature-defined
        # ------------------------------------------------------------

        add_double_arrow(
            ax_b,
            171,
            220,
            experimental_arrow_y,
            "CR2 (171–220)"
        )


        # ------------------------------------------------------------
        # Simulation-derived compact region
        # ------------------------------------------------------------

        add_double_arrow(
            ax_b,
            231,
            300,
            simulation_arrow_y,
            "Simulation-derived compact region (231–300)",
            linestyle="--",
            linewidth=1.5,
            fontstyle="italic"
        )


        # ============================================================
        # 8. FINAL FORMATTING
        # ============================================================

        fig.suptitle(
            "Local compaction landscapes of MYC sliding windows "
            "and full-length MYC",
            fontsize=16,
            y=1.02
        )

        fig.tight_layout(
            w_pad=3.0
        )


        # ============================================================
        # 9. SAVE
        # ============================================================

        save_figure(
            fig,
            "Figure_LCP_local_compaction_landscapes"
        )

        plt.close(fig)


        # ============================================================
        # 10. SUMMARY
        # ============================================================

        print(
            "\nStandalone LCP figure generated successfully "
            "from cached LCP data only."
        )

        print(
            "Panel A: 70-aa sliding-window consensus, s=8."
        )

        print(
            "Panel B: full-length MYC, s=40."
        )

        print(
            "CR1 and CR2 are experimentally/literature-defined."
        )

        print(
            "The 231–300 compact region is explicitly labelled "
            "as simulation-derived."
        )

        print(
            "\nNo PDB or DCD trajectories were reopened."
        )

    def full_length_hotspots():
        # ============================================================
        # 8. CANDIDATE FIGURE — FULL-LENGTH RESIDUE-LEVEL HOTSPOTS
        # ============================================================

        if FULL_LENGTH_SYSTEM not in bundles:
            print(f"{FULL_LENGTH_SYSTEM} not available; full-length hotspot figure skipped.")
        else:
            bundle=bundles[FULL_LENGTH_SYSTEM]
            matrices=bundle["contact_matrices"]
            pooled=get_matrix(matrices, "pooled_frequency", PRIMARY_CONTACT_CUTOFF_A)
            positions=np.asarray(matrices.get("residue_positions", np.arange(bundle["start"], bundle["end"]+1)), dtype=int)
            pair=select_primary_rows(bundle["pair_metrics"]).sort_values("Pooled pair-frame frequency (%)", ascending=False)
            occ=bundle["residue_occupancy"]
            occ=occ[np.isclose(occ["Cutoff (Å)"].astype(float), PRIMARY_CONTACT_CUTOFF_A)].sort_values("Residue position")
            top=pair.head(TOP_N_INTERACTIONS).copy()
            top["Interaction chemistry"] = top["Pair label"].map(interaction_chemistry)
            top.to_csv(TABLE_DIR / "Full_length_top_interactions.csv", index=False)

            fig=plt.figure(figsize=(17,12))
            gs=GridSpec(2,2,figure=fig,hspace=.32,wspace=.28)

            # A map
            ax=fig.add_subplot(gs[0,0])
            mask=np.triu(np.ones_like(pooled,dtype=bool),k=1)
            im=ax.imshow(np.ma.array(pooled,mask=mask),origin="lower",aspect="equal",interpolation="nearest")
            step=25
            idx=np.arange(0,len(positions),step)
            ax.set_xticks(idx, positions[idx], rotation=90)
            ax.set_yticks(idx, positions[idx])
            ax.set_xlabel("MYC residue"); ax.set_ylabel("Partner MYC residue")
            ax.set_title("A. Full MYC(1–350) intermolecular contact map")
            cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04); cb.set_label("Eligible pair-frames containing contact (%)")

            # B occupancy profile
            ax=fig.add_subplot(gs[0,1])
            ax.plot(occ["Residue position"],occ["Pooled copy-frame occupancy (%)"],linewidth=1.15)
            ax.set_xlabel("MYC residue position"); ax.set_ylabel("Clustered copy-frame occupancy (%)")
            ax.set_title("B. Full-length residue contact-occupancy profile")
            ax.set_xticks(np.arange(0,351,25)); ax.grid(alpha=.18)

            # C top interactions
            ax=fig.add_subplot(gs[1,0])
            plot=top.sort_values("Pooled pair-frame frequency (%)")
            ax.barh(plot["Pair label"],plot["Pooled pair-frame frequency (%)"])
            ax.set_xlabel("Pooled pair-frame frequency (%)")
            ax.set_title(f"C. Strongest {len(plot)} residue–residue interactions")
            ax.grid(axis="x",alpha=.18)

        # ============================================================
        # D. CLEAN TWO-COLUMN INTERACTION NETWORK
        # ============================================================

        ax = fig.add_subplot(gs[1, 1])

        from matplotlib.patches import FancyArrowPatch
        from matplotlib.lines import Line2D




        draw_network(
            ax,
            top,
            "D. Intermolecular interaction network",
            top_n_edges=15,
        )


        fig.suptitle(
            "Candidate figure. Residue-level analysis identifies "
            "MYC–MYC interaction hotspots",
            fontsize=16,
            y=.99
        )

        fig.tight_layout(
            rect=[0, 0, 1, .975]
        )

        save_figure(
            fig,
            "Candidate_full_length_residue_level_hotspots"
        )

        plt.close(fig)

    def contacts():
        contact_ids = [name for name in ("MYC_61-130", "MYC_91-160") if "contacts-"+name.removeprefix("MYC_").replace("_","-") in panels]
        FIGURE_3_CONSTRUCTS = contact_ids
        # ============================================================
        # 9. FIGURE 3 — TWO USER-SELECTED CONSTRUCTS
        # ============================================================


        # ============================================================
        # THESIS-STYLE 1D SEQUENCE CONTACT STRIP
        #
        # - Blue heat strip = clustered copy-frame occupancy
        # - Sequence letters underneath
        # - Display-hotspot residues = bold red letters
        # - Contiguous display-hotspot regions = brackets above strip
        #
        # IMPORTANT:
        # The percentile is ONLY used to highlight residues visually.
        # It does NOT filter the contact data or impose a hard
        # occupancy/persistence cutoff.
        # ============================================================

        DISPLAY_HOTSPOT_PERCENTILE = 75


        def plot_sequence_strip(
            axis,
            residue_map,
            occupancy,
            title,
            hotspot_percentile=DISPLAY_HOTSPOT_PERCENTILE,
        ):

            rm = residue_map.copy()

            # --------------------------------------------------------
            # Identify residue-position column in biological map
            # --------------------------------------------------------

            if "MYC residue position" in rm.columns:
                map_position_column = "MYC residue position"

            elif "Residue position" in rm.columns:
                map_position_column = "Residue position"

            else:
                raise KeyError(
                    "Could not identify residue-position column in residue map. "
                    f"Available columns: {list(rm.columns)}"
                )

            rm = (
                rm
                .sort_values(map_position_column)
                .reset_index(drop=True)
            )

            # --------------------------------------------------------
            # Contact occupancy table
            # --------------------------------------------------------

            if "Residue position" not in occupancy.columns:
                raise KeyError(
                    "Occupancy table does not contain 'Residue position'. "
                    f"Available columns: {list(occupancy.columns)}"
                )

            occupancy_lookup = (
                occupancy
                .set_index("Residue position")
                ["Pooled copy-frame occupancy (%)"]
            )

            positions = (
                rm[map_position_column]
                .astype(int)
                .to_numpy()
            )

            values = np.array(
                [
                    occupancy_lookup.get(
                        int(position),
                        np.nan
                    )
                    for position in positions
                ],
                dtype=float
            )

            # --------------------------------------------------------
            # Sequence letters
            # --------------------------------------------------------

            letters = []

            for _, row in rm.iterrows():

                if "One-letter code" in rm.columns:
                    letter = str(
                        row["One-letter code"]
                    ).strip().upper()

                else:
                    label = str(
                        row.get(
                            "Display label",
                            row.get("Residue", "X")
                        )
                    )

                    letter = residue_letter_from_label(
                        label
                    )

                letters.append(letter)

            # --------------------------------------------------------
            # Display hotspots
            #
            # Visual annotation only.
            # Does NOT remove/filter any residues.
            # --------------------------------------------------------

            finite_values = values[
                np.isfinite(values)
            ]

            if len(finite_values):

                hotspot_threshold = float(
                    np.nanpercentile(
                        finite_values,
                        hotspot_percentile
                    )
                )

            else:
                hotspot_threshold = np.inf

            hotspot_mask = (
                np.isfinite(values)
                & (values >= hotspot_threshold)
            )

            # --------------------------------------------------------
            # Identify contiguous hotspot regions
            # --------------------------------------------------------

            hotspot_regions = []

            region_start = None
            previous_position = None

            for position, is_hotspot in zip(
                positions,
                hotspot_mask
            ):

                if is_hotspot:

                    if region_start is None:
                        region_start = position

                    elif (
                        previous_position is not None
                        and position != previous_position + 1
                    ):

                        hotspot_regions.append(
                            (
                                region_start,
                                previous_position
                            )
                        )

                        region_start = position

                    previous_position = position

                else:

                    if region_start is not None:

                        hotspot_regions.append(
                            (
                                region_start,
                                previous_position
                            )
                        )

                        region_start = None
                        previous_position = None

            if region_start is not None:

                hotspot_regions.append(
                    (
                        region_start,
                        previous_position
                    )
                )

            # --------------------------------------------------------
            # DRAW HEAT STRIP
            #
            # Fixed 0–100% scale so MYC_61-130 and MYC_91-160
            # are directly comparable.
            # --------------------------------------------------------

            occupancy_matrix = values[
                np.newaxis,
                :
            ]

            image = axis.imshow(
                occupancy_matrix,
                aspect="auto",
                interpolation="nearest",
                cmap="Blues",
                vmin=0,
                vmax=100,
                extent=[
                    positions[0] - 0.5,
                    positions[-1] + 0.5,
                    0.34,
                    0.72,
                ],
                origin="lower",
            )

            # --------------------------------------------------------
            # SEQUENCE LETTERS BELOW HEAT STRIP
            # --------------------------------------------------------

            for position, letter, is_hotspot in zip(
                positions,
                letters,
                hotspot_mask
            ):

                axis.text(
                    position,
                    0.23,
                    letter,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=(
                        "red"
                        if is_hotspot
                        else "0.55"
                    ),
                    fontweight=(
                        "bold"
                        if is_hotspot
                        else "normal"
                    ),
                )

            # --------------------------------------------------------
            # HOTSPOT REGION BRACKETS ABOVE STRIP
            # --------------------------------------------------------

            # Stagger bracket heights to reduce collisions.
            bracket_levels = [
                0.79,
                0.88,
                0.97,
            ]

            for region_number, (
                start,
                end
            ) in enumerate(hotspot_regions):

                level = bracket_levels[
                    region_number
                    % len(bracket_levels)
                ]

                # Maximum occupancy within this region.
                region_mask = (
                    (positions >= start)
                    & (positions <= end)
                )

                region_values = values[
                    region_mask
                ]

                region_maximum = float(
                    np.nanmax(region_values)
                )

                # Small bracket.
                axis.plot(
                    [
                        start,
                        start,
                        end,
                        end,
                    ],
                    [
                        level - 0.035,
                        level,
                        level,
                        level - 0.035,
                    ],
                    color="black",
                    linewidth=1.2,
                    clip_on=False,
                )

                axis.text(
                    (start + end) / 2,
                    level + 0.025,
                    (
                        f"{start}–{end}\n"
                        f"max={region_maximum:.1f}%"
                    ),
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    clip_on=False,
                )

            # --------------------------------------------------------
            # AXIS FORMATTING
            # --------------------------------------------------------

            axis.set_xlim(
                positions[0] - 0.5,
                positions[-1] + 0.5
            )

            axis.set_ylim(
                0.10,
                1.12
            )

            axis.set_yticks([])

            # Residue-number ticks every 5 positions.
            tick_positions = np.arange(
                positions[0],
                positions[-1] + 1,
                5
            )

            axis.set_xticks(
                tick_positions
            )

            axis.set_xlabel(
                "Biological MYC residue position"
            )

            axis.set_title(
                title,
                pad=8
            )

            # --------------------------------------------------------
            # Colourbar object
            # --------------------------------------------------------

            sm = plt.cm.ScalarMappable(
                norm=mcolors.Normalize(
                    vmin=0,
                    vmax=100
                ),
                cmap="Blues"
            )

            sm.set_array([])

            return sm


        def draw_interaction_network(axis, top_pairs, title, experimental_residues=None):
            experimental_residues=set(experimental_residues or [])
            edges=[]; nodes=set()
            for _,row in top_pairs.head(NETWORK_TOP_N_EDGES).iterrows():
                a=int(row["Residue i position"]); b=int(row["Residue j position"])
                w=float(row["Pooled pair-frame frequency (%)"])
                edges.append((a,b,w)); nodes|={a,b}
            nodes=sorted(nodes)
            if not nodes:
                axis.text(.5,.5,"No contact edges",ha="center",va="center",transform=axis.transAxes); axis.axis("off"); return
            angles=np.linspace(0,2*np.pi,len(nodes),endpoint=False)
            coords={n:np.array([np.cos(a),np.sin(a)]) for n,a in zip(nodes,angles)}
            maxw=max([w for _,_,w in edges]+[1e-9])
            for a,b,w in edges:
                p1,p2=coords[a],coords[b]
                axis.plot([p1[0],p2[0]],[p1[1],p2[1]],linewidth=.5+4*w/maxw,alpha=.3+.6*w/maxw,zorder=1)
            for n in nodes:
                p=coords[n]
                letter=sequence_by_position.get(n,"X")
                edge="red" if n in experimental_residues else "black"
                lw=2.0 if n in experimental_residues else .9
                axis.scatter([p[0]],[p[1]],s=160,facecolor="white",edgecolor=edge,linewidth=lw,zorder=3)
                axis.text(p[0],p[1],f"{letter}{n}",ha="center",va="center",fontsize=7,zorder=4)
            axis.set_title(title); axis.set_aspect("equal"); axis.axis("off")


        for sid in FIGURE_3_CONSTRUCTS:
            if sid not in bundles:
                warnings.warn(f"Figure 3 construct not found: {sid}")
                continue
            bundle=bundles[sid]
            pairs=select_primary_rows(bundle["pair_metrics"]).sort_values("Pooled pair-frame frequency (%)",ascending=False)
            occ=bundle["residue_occupancy"]
            occ=occ[np.isclose(occ["Cutoff (Å)"].astype(float),PRIMARY_CONTACT_CUTOFF_A)].copy()
            top=pairs.head(TOP_N_INTERACTIONS).copy()
            top["Interaction chemistry"] = top["Pair label"].map(interaction_chemistry)
            display_cols=["Pair label","Persistence across all frames (%)","Breadth when present (%)","Pooled pair-frame frequency (%)","Interaction chemistry"]
            top[display_cols].to_csv(TABLE_DIR/f"Figure_3_{sid}_top_{TOP_N_INTERACTIONS}_interactions.csv",index=False)

            fig=plt.figure(figsize=(18,10.5))
            gs=GridSpec(2,2,figure=fig,width_ratios=[1.18,1],height_ratios=[1,.72],hspace=.34,wspace=.25)

            # A persistence-breadth landscape: every observed pair, no text labels, no 70% threshold.
            ax=fig.add_subplot(gs[0,0])
            sc=ax.scatter(
                pairs["Persistence across all frames (%)"],
                pairs["Breadth when present (%)"],
                c=pairs["Pooled pair-frame frequency (%)"],
                s=18,
                alpha=.72,
                cmap="viridis",
            )
            ax.set_xlim(0,100)
            ax.set_xlabel("Persistence across analysed frames (%)")
            ax.set_ylabel("Breadth when present (% of eligible MYC pairs)")
            ax.set_title("A. Persistence–breadth interaction landscape")
            ax.grid(alpha=.18)
            cb=fig.colorbar(sc,ax=ax,fraction=.046,pad=.03); cb.set_label("Pooled pair-frame frequency (%)")

            # C table on the right of A.
            ax=fig.add_subplot(gs[0,1]); ax.axis("off")
            table_df=top[display_cols].copy()
            table_df.columns=["Pair","Persistence\n(%)","Breadth\n(%)","Pooled\nfrequency (%)","Interaction chemistry"]
            for col in ["Persistence\n(%)","Breadth\n(%)","Pooled\nfrequency (%)"]:
                table_df[col]=table_df[col].map(lambda x:f"{float(x):.2f}")
            tbl=ax.table(cellText=table_df.values,colLabels=table_df.columns,cellLoc="left",colLoc="left",loc="center",colWidths=[.14,.12,.11,.13,.44])
            tbl.auto_set_font_size(False); tbl.set_fontsize(7.3); tbl.scale(1,1.45)
            ax.set_title(f"C. Top {len(table_df)} residue-pair interactions",pad=10)

            # B. Thesis-style 1D sequence contact strip
            ax = fig.add_subplot(
                gs[1, 0]
            )

            sm = plot_sequence_strip(
                ax,
                bundle["residue_map"],
                occ,
                "B. 1D sequence intermolecular-engagement profile",
                hotspot_percentile=75,
            )

            cb = fig.colorbar(
                sm,
                ax=ax,
                fraction=0.025,
                pad=0.02
            )

            cb.set_label(
                "Clustered copy-frame occupancy (%)"
            )

            cb.set_ticks(
                np.arange(
                    0,
                    101,
                    20
                )
            )

        # ============================================================
        # D. CLEAN TWO-COLUMN INTERMOLECULAR INTERACTION NETWORK
        # ============================================================

            ax = fig.add_subplot(gs[1, 1])

            draw_network(
                ax,
                top,
                "D. Leading intermolecular interaction network",
                top_n_edges=15,
            )

            #fig.suptitle(f"Figure 3. Intermolecular contact persistence, breadth and abundance — {sid}",fontsize=16,y=.995)
            #fig.tight_layout(rect=[0,0,1,.975])
            #save_figure(fig,f"Figure_3_{sid}_intermolecular_contacts")
            #plt.show(); plt.close(fig)

            fig.suptitle(
                f"Figure 3. Intermolecular contact persistence, breadth and abundance — {sid}",
                fontsize=16,
                y=.995
            )

            fig.tight_layout(
                rect=[0, 0, 1, .975]
            )

            save_figure(
                fig,
                f"Figure_3_{sid}_intermolecular_contacts"
            )

            plt.close(fig)

    def full_length_contact_strip():
        # ============================================================
        # FULL-LENGTH MYC(1–350) MULTI-ROW 1D CONTACT STRIP
        # SELF-CONTAINED VERSION — DOES NOT REQUIRE `bundles`
        #
        # Rows:
        #   1–80
        #   81–160
        #   161–240
        #   241–320
        #   321–350
        #
        # Uses cached version-1.8 CSV outputs ONLY.
        # Does NOT reopen PDB/DCD files.
        # ============================================================

        from pathlib import Path

        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors


        # ============================================================
        # SETTINGS
        # ============================================================

        SYSTEM_ID = "MYC_1-350"
        CONTACT_CUTOFF = 5.0

        # VISUAL highlighting only.
        # It does NOT remove contacts below this percentile.
        DISPLAY_HOTSPOT_PERCENTILE = 75

        ROWS = [
            (1, 70),
            (71, 140),
            (141, 210),
            (211, 280),
            (281, 350),
        ]


        # ============================================================
        # 1. FIND THE ALREADY-CACHED VERSION-1.8 TABLES
        # ============================================================

        project_root = source_root.parent

        search_roots = [
            project_root / "Multi_frame_analysis_1.8_batch_outputs",
            project_root / "Multi_frame_analysis_1.8_outputs",
        ]

        search_roots = [
            root for root in search_roots
            if root.exists()
        ]

        if not search_roots:
            raise FileNotFoundError(
                "Could not find Multi_frame_analysis_1.8_batch_outputs "
                "or Multi_frame_analysis_1.8_outputs in the current folder."
            )


        def find_system_file(filename):
            """
            Find filename specifically inside the MYC_1-350 output folder.
            """
            matches = []

            for root in search_roots:
                for path in root.rglob(filename):

                    if SYSTEM_ID in path.parts:
                        matches.append(path)

            if not matches:
                raise FileNotFoundError(
                    f"Could not find '{filename}' for {SYSTEM_ID}."
                )

            # Prefer batch outputs if both copies exist.
            matches = sorted(
                matches,
                key=lambda path:
                    0 if "Multi_frame_analysis_1.8_batch_outputs"
                    in str(path)
                    else 1
            )

            return matches[0]


        occupancy_path = find_system_file(
            "inter_per_residue_copy_frame_occupancy.csv"
        )

        residue_map_path = find_system_file(
            "biological_residue_mapping.csv"
        )


        print("Using occupancy table:")
        print(occupancy_path)

        print("\nUsing residue map:")
        print(residue_map_path)


        occupancy = pd.read_csv(
            occupancy_path
        )

        residue_map = pd.read_csv(
            residue_map_path
        )


        # ============================================================
        # 2. IDENTIFY RESIDUE-MAP POSITION COLUMN
        # ============================================================

        if "MYC residue position" in residue_map.columns:
            map_position_col = "MYC residue position"

        elif "Residue position" in residue_map.columns:
            map_position_col = "Residue position"

        else:
            raise KeyError(
                "Could not identify residue-position column in residue map.\n"
                f"Columns are: {list(residue_map.columns)}"
            )


        # ============================================================
        # 3. SELECT THE 5 Å OCCUPANCY DATA
        # ============================================================

        if "Residue position" not in occupancy.columns:
            raise KeyError(
                "Occupancy table does not contain 'Residue position'.\n"
                f"Columns are: {list(occupancy.columns)}"
            )


        occupancy_col = "Pooled copy-frame occupancy (%)"

        if occupancy_col not in occupancy.columns:
            raise KeyError(
                f"Could not find '{occupancy_col}'.\n"
                f"Columns are: {list(occupancy.columns)}"
            )


        # Find cutoff column robustly.
        cutoff_col = None

        for column in occupancy.columns:

            text = str(column).lower()

            if "cutoff" in text:
                cutoff_col = column
                break


        if cutoff_col is not None:

            cutoff_values = pd.to_numeric(
                occupancy[cutoff_col],
                errors="coerce"
            )

            occupancy = occupancy.loc[
                np.isclose(
                    cutoff_values,
                    CONTACT_CUTOFF
                )
            ].copy()

            if occupancy.empty:
                raise ValueError(
                    f"No {CONTACT_CUTOFF:.1f} Å rows were found.\n"
                    f"Cutoff column: {cutoff_col}"
                )

        else:
            print(
                "\nWARNING: no cutoff column found. "
                "Assuming this table already contains the desired cutoff."
            )


        # ============================================================
        # 4. BUILD FULL-LENGTH POSITION / OCCUPANCY ARRAYS
        # ============================================================

        positions = np.arange(
            1,
            351,
            dtype=int
        )


        # In case duplicate rows exist, reduce them safely by residue.
        occupancy_by_position = (
            occupancy
            .groupby("Residue position")[occupancy_col]
            .mean()
        )


        values = np.array(
            [
                occupancy_by_position.get(
                    position,
                    np.nan
                )
                for position in positions
            ],
            dtype=float
        )


        # ============================================================
        # 5. BUILD FULL-LENGTH SEQUENCE
        # ============================================================

        residue_map = (
            residue_map
            .sort_values(map_position_col)
            .drop_duplicates(map_position_col)
            .set_index(map_position_col)
        )


        letters = []

        for position in positions:

            if position not in residue_map.index:
                letters.append("X")
                continue

            row = residue_map.loc[position]

            if "One-letter code" in residue_map.columns:

                letter = str(
                    row["One-letter code"]
                ).strip().upper()

            else:

                # Fallback to first character of display label.
                label = str(
                    row.get(
                        "Display label",
                        row.get("Residue", "X")
                    )
                )

                letter = label[0].upper()

            letters.append(letter)


        letters = np.array(
            letters,
            dtype=object
        )


        # ============================================================
        # 6. DEFINE DISPLAY HOTSPOTS
        #
        # IMPORTANT:
        # This affects ONLY red/bold annotation.
        # ALL occupancy values remain plotted.
        # ============================================================

        finite_values = values[
            np.isfinite(values)
        ]

        if len(finite_values) == 0:
            raise RuntimeError(
                "No finite MYC(1–350) occupancy values were found."
            )


        display_threshold = float(
            np.nanpercentile(
                finite_values,
                DISPLAY_HOTSPOT_PERCENTILE
            )
        )


        hotspot_mask = (
            np.isfinite(values)
            & (values >= display_threshold)
        )


        print(
            f"\nDisplay-hotspot threshold = "
            f"{display_threshold:.2f}% "
            f"({DISPLAY_HOTSPOT_PERCENTILE}th percentile)"
        )

        print(
            "This is ONLY a visual highlighting rule."
        )


        # ============================================================
        # 7. CONTIGUOUS HOTSPOT-REGION HELPER
        # ============================================================

        def contiguous_regions(
            row_positions,
            row_hotspots
        ):

            regions = []

            start = None
            previous = None

            for position, is_hotspot in zip(
                row_positions,
                row_hotspots
            ):

                if is_hotspot:

                    if start is None:
                        start = position

                    elif (
                        previous is not None
                        and position != previous + 1
                    ):

                        regions.append(
                            (start, previous)
                        )

                        start = position

                    previous = position

                else:

                    if start is not None:

                        regions.append(
                            (start, previous)
                        )

                        start = None
                        previous = None

            if start is not None:
                regions.append(
                    (start, previous)
                )

            return regions


        # ============================================================
        # 8. PLOT
        # ============================================================

        fig, axes = plt.subplots(
            len(ROWS),
            1,
            figsize=(20, 13),
            constrained_layout=True
        )


        # One fixed scale for the entire MYC sequence.
        norm = mcolors.Normalize(
            vmin=0,
            vmax=100
        )

        cmap = plt.get_cmap(
            "Blues"
        )


        for axis, (row_start, row_end) in zip(
            axes,
            ROWS
        ):

            selector = (
                (positions >= row_start)
                & (positions <= row_end)
            )

            row_positions = positions[
                selector
            ]

            row_values = values[
                selector
            ]

            row_letters = letters[
                selector
            ]

            row_hotspots = hotspot_mask[
                selector
            ]


            # --------------------------------------------------------
            # OCCUPANCY HEAT STRIP
            # --------------------------------------------------------

            axis.imshow(
                row_values[np.newaxis, :],
                aspect="auto",
                interpolation="nearest",
                cmap=cmap,
                norm=norm,
                extent=[
                    row_start - 0.5,
                    row_end + 0.5,
                    0.34,
                    0.68,
                ],
                origin="lower",
            )


            # --------------------------------------------------------
            # AMINO-ACID LETTERS
            # --------------------------------------------------------

            for (
                position,
                letter,
                hotspot
            ) in zip(
                row_positions,
                row_letters,
                row_hotspots
            ):

                axis.text(
                    position,
                    0.20,
                    letter,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "red"
                        if hotspot
                        else "0.55"
                    ),
                    fontweight=(
                        "bold"
                        if hotspot
                        else "normal"
                    ),
                )


            # --------------------------------------------------------
            # CONTIGUOUS HOTSPOT BRACKETS
            # --------------------------------------------------------

            regions = contiguous_regions(
                row_positions,
                row_hotspots
            )

            bracket_levels = [
                0.77,
                0.86,
                0.95,
            ]


            for number, (
                start,
                end
            ) in enumerate(regions):

                level = bracket_levels[
                    number % len(bracket_levels)
                ]

                region_selector = (
                    (row_positions >= start)
                    & (row_positions <= end)
                )

                region_max = float(
                    np.nanmax(
                        row_values[
                            region_selector
                        ]
                    )
                )


                axis.plot(
                    [
                        start,
                        start,
                        end,
                        end,
                    ],
                    [
                        level - 0.025,
                        level,
                        level,
                        level - 0.025,
                    ],
                    color="black",
                    linewidth=1.1,
                    clip_on=False,
                )


                if start == end:
                    region_name = f"{start}"
                else:
                    region_name = f"{start}–{end}"


                axis.text(
                    (start + end) / 2,
                    level + 0.018,
                    f"{region_name}\nmax={region_max:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    clip_on=False,
                )


            # --------------------------------------------------------
            # FORMATTING
            # --------------------------------------------------------

            axis.set_xlim(
                row_start - 0.5,
                row_end + 0.5
            )

            axis.set_ylim(
                0.08,
                1.08
            )

            axis.set_yticks([])


            # Tick every 5 residues.
            ticks = np.arange(
                row_start,
                row_end + 1,
                5
            )

            # Always include final residue.
            if row_end not in ticks:
                ticks = np.append(
                    ticks,
                    row_end
                )

            axis.set_xticks(
                ticks
            )

            axis.tick_params(
                axis="x",
                labelsize=8
            )


            axis.set_ylabel(
                f"{row_start}–{row_end}",
                rotation=0,
                labelpad=34,
                va="center",
                fontsize=10,
                fontweight="bold",
            )


        axes[-1].set_xlabel(
            "Biological MYC residue position",
            fontsize=11
        )


        # ============================================================
        # 9. SHARED COLOURBAR
        # ============================================================

        sm = plt.cm.ScalarMappable(
            norm=norm,
            cmap=cmap
        )

        sm.set_array([])


        colourbar = fig.colorbar(
            sm,
            ax=axes,
            fraction=0.018,
            pad=0.015,
            aspect=35
        )

        colourbar.set_label(
            "Clustered copy-frame occupancy (%)",
            fontsize=10
        )

        colourbar.set_ticks(
            np.arange(
                0,
                101,
                20
            )
        )


        # ============================================================
        # 10. TITLE
        # ============================================================

        fig.suptitle(
            "Full-length MYC(1–350) intermolecular-engagement profile\n"
            "bold red sequence letters = display hotspot residues",
            fontsize=16
        )


        # ============================================================
        # 11. SAVE
        # ============================================================

        output_dir = FIGURE_DIR

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )


        output_path = (
            output_dir
            / "Full_length_MYC_1-350_multiline_sequence_contact_strip.png"
        )


        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )


        plt.close(fig)


        print(
            "\nSaved:"
        )

        print(
            output_path
        )

    def cr1_case_study():
        # ============================================================
        # 10. CANDIDATE FIGURE — CR1 CASE STUDY
        # ============================================================

        CR1_SYSTEM="MYC_91-160"
        if CR1_SYSTEM not in bundles:
            print(f"{CR1_SYSTEM} not available; CR1 candidate figure skipped.")
        else:
            bundle=bundles[CR1_SYSTEM]
            occ=bundle["residue_occupancy"]
            occ=occ[np.isclose(occ["Cutoff (Å)"].astype(float),PRIMARY_CONTACT_CUTOFF_A)].sort_values("Residue position")
            pairs=select_primary_rows(bundle["pair_metrics"]).sort_values("Pooled pair-frame frequency (%)",ascending=False)
            top=pairs.head(TOP_N_INTERACTIONS).copy()
            lcp=load_lcp_profile(CR1_SYSTEM,LCP_WINDOW_SEQUENCE_SEPARATION)

            fig=plt.figure(figsize=(16.5,10.5))
            gs=GridSpec(2,2,figure=fig,hspace=.34,wspace=.26)

            # A overview of analysed windows with CR1 shaded.
            ax=fig.add_subplot(gs[0,0])
            windows=[sid for sid in system_ids if sid!=FULL_LENGTH_SYSTEM and bundles[sid]["length"]==WINDOW_LENGTH
                     and bundles[sid]["start"]<=160 and bundles[sid]["end"]>=91]
            windows=sorted(windows,key=system_sort_key)
            for i,sid in enumerate(windows):
                s,e=parse_system_range(sid)
                ax.plot([s,e],[i,i],linewidth=7,solid_capstyle="butt")
            ax.axvspan(91,160,alpha=.12,label="CR1 (91–160)")
            ax.set_yticks(np.arange(len(windows)),windows)
            ax.set_xlim(0,max(180,max(bundles[s]["end"] for s in windows)+5))
            ax.set_xticks(np.arange(0,181,10))
            ax.set_xlabel("Absolute MYC residue position")
            ax.set_title("A. Sliding-window coverage of CR1")
            ax.legend(fontsize=8)

            # B 91-160 LCP.
            ax=fig.add_subplot(gs[0,1])
            if lcp is not None:
                ax.plot(lcp["Residue position"],lcp["Median LCP distance (Å)"],linewidth=1.4)
                ax.fill_between(lcp["Residue position"],lcp["Q1 LCP distance (Å)"],lcp["Q3 LCP distance (Å)"],alpha=.18)
                ax.set_ylabel("Median Cα–Cα distance (Å)")
            else:
                ax.text(.5,.5,"Cached MYC 91–160 LCP s=8 not found\n(no reprocessing performed)",ha="center",va="center",transform=ax.transAxes)
            ax.set_xlabel("MYC residue position (start residue i)")
            ax.set_xticks(np.arange(90,161,5))
            ax.set_title("B. CR1-window local compaction (s=8)")
            ax.grid(alpha=.18)

            # C occupancy profile.
            ax=fig.add_subplot(gs[1,0])
            ax.plot(occ["Residue position"],occ["Pooled copy-frame occupancy (%)"],linewidth=1.4)
            ax.set_xlabel("MYC residue position"); ax.set_ylabel("Clustered copy-frame occupancy (%)")
            ax.set_xticks(np.arange(90,161,5)); ax.set_title("C. CR1-window intermolecular contact occupancy")
            ax.grid(alpha=.18)
            # annotate known overlapping region boundaries only (not invented residue evidence)
            ax.axvspan(128,143,alpha=.08,label="MBII 128–143")
            ax.legend(fontsize=8)

            # D network.
            ax = fig.add_subplot(gs[1, 1])

            draw_network(
                ax,
                top,
                "D. Leading intermolecular interaction network",
                top_n_edges=15,
            )

            #ax=fig.add_subplot(gs[1,1])
            #draw_interaction_network(ax,top,"D. CR1 residue interaction network",CR1_EXPERIMENTAL_RESIDUES)
            #if not CR1_EXPERIMENTAL_RESIDUES:
            #    ax.text(.5,-.08,"Add exact experimentally implicated CR1 residues in Cell 2 to highlight them in red.",ha="center",va="top",transform=ax.transAxes,fontsize=8)

            fig.suptitle("CR1 case study: sliding-window simulation results",fontsize=15,y=.99)
            fig.tight_layout(rect=[0,0,1,.97])
            save_figure(fig,"cr1_case_study")
            plt.close(fig)

    def lcp_61_130():
        # ============================================================
        # MYC(61–130) LOCAL COMPACTION PROFILE — s = 8
        #
        # Uses cached LCP data only.
        # Does NOT reopen/reprocess the trajectory.
        # ============================================================

        LCP_SYSTEM = "MYC_61-130"
        LCP_SEQUENCE_SEPARATION = 8


        # ------------------------------------------------------------
        # 1. Load cached LCP profile
        # ------------------------------------------------------------

        lcp_61_130 = load_lcp_profile(
            LCP_SYSTEM,
            LCP_SEQUENCE_SEPARATION
        )

        if lcp_61_130 is None:
            raise RuntimeError(
                "Cached s=8 LCP profile for MYC_61-130 was not found. "
                "Run the LCP backfill notebook first."
            )


        # Use the standardisation helper already defined earlier
        # in notebook 2.0.
        lcp_61_130 = standardise_lcp_columns(
            lcp_61_130,
            "MYC_61-130 s=8 LCP"
        )


        # ------------------------------------------------------------
        # 2. Extract values
        # ------------------------------------------------------------

        x = lcp_61_130[
            "Residue position"
        ].to_numpy(float)

        median = lcp_61_130[
            "Median LCP distance (Å)"
        ].to_numpy(float)

        q1 = lcp_61_130[
            "Q1 LCP distance (Å)"
        ].to_numpy(float)

        q3 = lcp_61_130[
            "Q3 LCP distance (Å)"
        ].to_numpy(float)


        # ------------------------------------------------------------
        # 3. Plot
        # ------------------------------------------------------------

        fig, ax = plt.subplots(
            figsize=(7.5, 5.2)
        )

        ax.plot(
            x,
            median,
            linewidth=1.8,
            label=r"MYC(61–130), $s=8$"
        )

        ax.fill_between(
            x,
            q1,
            q3,
            alpha=0.20,
            linewidth=0,
            label="Interquartile range"
        )


        # ------------------------------------------------------------
        # 4. Formatting
        # ------------------------------------------------------------

        ax.set_title(
            r"MYC(61–130) local compaction ($s=8$)",
            fontsize=12
        )

        ax.set_xlabel(
            r"MYC residue position (start residue $i$)"
        )

        ax.set_ylabel(
            r"Median C$\alpha$–C$\alpha$ distance (Å)"
        )

        # s=8 means the final start position is residue 122,
        # because 122 + 8 = 130.
        ax.set_xlim(
            60,
            130
        )

        ax.set_xticks(
            np.arange(
                60,
                131,
                5
            )
        )

        ax.grid(
            alpha=0.18
        )

        ax.legend(
            frameon=True
        )

        fig.tight_layout()


        # ------------------------------------------------------------
        # 5. Save
        # ------------------------------------------------------------

        save_figure(
            fig,
            "MYC_61-130_local_compaction_s8"
        )

        plt.close(fig)

    def hotspot_landscape():
        # ============================================================
        # 11. FIGURE 4 — CONSENSUS MYC HOTSPOT LANDSCAPE
        # ============================================================

        ordered_ids=sorted(bundles,key=system_sort_key)
        min_pos=min(int(all_residue_occupancy_df["Residue position"].min()),1)
        max_pos=max(int(all_residue_occupancy_df["Residue position"].max()),350 if FULL_LENGTH_SYSTEM in bundles else 1)
        positions=np.arange(min_pos,max_pos+1)
        heat=np.full((len(ordered_ids),len(positions)),np.nan)
        for r,sid in enumerate(ordered_ids):
            group=all_residue_occupancy_df[all_residue_occupancy_df["Construct"]==sid]
            mapping=dict(zip(group["Residue position"].astype(int),group["Pooled copy-frame occupancy (%)"].astype(float)))
            for c,p in enumerate(positions):
                if p in mapping: heat[r,c]=mapping[p]

        # Normalized pattern comparison.
        window_profile=consensus_profile_df.copy()
        window_profile["normalized"] = window_profile["Median pooled copy-frame occupancy (%)"] / max(window_profile["Median pooled copy-frame occupancy (%)"].max(),1e-12)
        full_profile=pd.DataFrame()
        if FULL_LENGTH_SYSTEM in bundles:
            full_profile=all_residue_occupancy_df[all_residue_occupancy_df["Construct"]==FULL_LENGTH_SYSTEM].sort_values("Residue position").copy()
            full_profile["normalized"] = full_profile["Pooled copy-frame occupancy (%)"] / max(full_profile["Pooled copy-frame occupancy (%)"].max(),1e-12)

        # Recurrent positions for sequence strip E.
        recurrent_positions=set(consensus_profile_df.loc[
            consensus_profile_df["Hotspot-supporting windows"]>=RECURRENT_HOTSPOT_MIN_WINDOWS,
            "Residue position"
        ].astype(int))

        fig=plt.figure(figsize=(17.5,15.5))
        gs=GridSpec(3,2,figure=fig,height_ratios=[1.05,1,1.05],hspace=.38,wspace=.24)

        # A heatmap
        ax=fig.add_subplot(gs[0,0])
        im=ax.imshow(heat,aspect="auto",origin="upper",interpolation="nearest",extent=[positions.min()-.5,positions.max()+.5,len(ordered_ids)-.5,-.5])
        ax.set_yticks(np.arange(len(ordered_ids)),ordered_ids)
        ax.set_xlabel("Absolute MYC residue position"); ax.set_title("A. Per-residue intermolecular engagement")
        ax.set_xticks(np.arange(0,max_pos+1,25))
        cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.035); cb.set_label("Clustered copy-frame occupancy (%)")

        # B detailed stitched consensus
        ax=fig.add_subplot(gs[0,1])
        ax.plot(consensus_profile_df["Residue position"],consensus_profile_df["Median pooled copy-frame occupancy (%)"],linewidth=1.45)
        ax.fill_between(consensus_profile_df["Residue position"],consensus_profile_df["Q1 occupancy (%)"],consensus_profile_df["Q3 occupancy (%)"],alpha=.2,label="IQR across covering windows")
        ax.set_xlabel("Absolute MYC residue position"); ax.set_ylabel("Median pooled copy-frame occupancy (%)")
        ax.set_title("B. Stitched concentration-matched window consensus")
        ax.set_xticks(np.arange(0,max(181,int(consensus_profile_df["Residue position"].max()+10)),10))
        ax.grid(alpha=.18); ax.legend(fontsize=8)

        # C recurrence detail
        ax=fig.add_subplot(gs[1,0])
        ax.bar(consensus_profile_df["Residue position"],consensus_profile_df["Hotspot-supporting windows"],width=.9)
        ax.set_xlabel("Absolute MYC residue position"); ax.set_ylabel("Supporting windows")
        ax.set_title(f"C. Hotspot recurrence (≥{HOTSPOT_PERCENTILE_WITHIN_WINDOW:g}th percentile within each window)")
        ax.set_xticks(np.arange(0,max(181,int(consensus_profile_df["Residue position"].max()+10)),10))
        ax.grid(axis="y",alpha=.18)

        # D pattern-only comparison
        ax=fig.add_subplot(gs[1,1])
        ax.plot(window_profile["Residue position"],window_profile["normalized"],label="Window consensus")
        if not full_profile.empty:
            ax.plot(full_profile["Residue position"],full_profile["normalized"],label="MYC_1-350 pattern")
        ax.set_xlabel("Absolute MYC residue position"); ax.set_ylabel("Within-profile normalized engagement")
        ax.set_title("D. Pattern-only comparison with full-length MYC")
        ax.set_xticks(np.arange(0,351,25)); ax.grid(alpha=.18); ax.legend()

        # E sequence strip across 1-175 in three rows.
        ax=fig.add_subplot(gs[2,:]); ax.axis("off")
        row_ranges=[(1,60),(61,120),(121,175)]
        y_levels=[2.2,1.2,.2]
        for (start,end),y in zip(row_ranges,y_levels):
            n=end-start+1
            ax.text(-2,y+.25,f"{start}–{end}",ha="right",va="center",fontsize=9,fontweight="bold")
            for idx,pos in enumerate(range(start,end+1)):
                x=idx
                letter=sequence_by_position.get(pos,"X")
                is_hot=pos in recurrent_positions
                ax.text(x,y+.25,letter,ha="center",va="center",fontsize=9,color="red" if is_hot else "black",fontweight="bold" if is_hot else "normal",family="monospace")
                if (pos-start)%10==0:
                    ax.text(x,y-.15,str(pos),ha="center",va="top",fontsize=6.5,color="0.35")
        ax.set_xlim(-5,61); ax.set_ylim(-.2,3)
        ax.set_title(f"E. MYC sequence strip — red bold residues recur as within-window hotspots in ≥{RECURRENT_HOTSPOT_MIN_WINDOWS} windows",pad=8)

        fig.suptitle("Figure 4. Consensus MYC intermolecular-interaction landscape",fontsize=16,y=.995)
        fig.tight_layout(rect=[0,0,1,.975])
        save_figure(fig,"Figure_4_consensus_MYC_hotspot_landscape")
        plt.show(); plt.close(fig)

    def sequence_map():
        fig, ax = plt.subplots(figsize=(17, 7.2))

        category_y = {"Activation domain": 3.4, "Conserved region": 2.4, "Myc box": 1.4}
        category_height = 0.55
        category_colour = {
            "Activation domain": "#f4d35e",  # yellow
            "Conserved region": "#d9c7f5",    # lilac
            "Myc box": "#7ac7c4",             # teal
        }

        for region in REGION_DEFINITIONS:
            y = category_y[region["Category"]]
            start, end = int(region["Start"]), int(region["End"])
            ax.broken_barh(
                [(start, end - start + 1)],
                (y, category_height),
                facecolor=category_colour[region["Category"]],
                edgecolor="0.35",
                linewidth=0.8,
                alpha=0.82
            )
            ax.text(
                (start + end) / 2,
                y + category_height / 2,
                region["Region"],
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold"
            )

        # Full-length normalized interaction profile track.
        if not full_profile.empty:
            x = full_profile["Residue position"].to_numpy(float)
            y = .25 + .7 * full_profile["normalized"].to_numpy(float)
            ax.plot(x, y, linewidth=1.05, color="#3b5f8a", label="Full-length normalized engagement")

        # Sliding-window recurrence markers. Marker size scales with number of supporting windows.
        if len(consensus_profile_df):
            rec = consensus_profile_df[consensus_profile_df["Hotspot-supporting windows"] >= RECURRENT_HOTSPOT_MIN_WINDOWS]
            sizes = 18 + 16 * rec["Hotspot-supporting windows"].to_numpy(float)
            ax.scatter(
                rec["Residue position"],
                np.full(len(rec), .12),
                s=sizes,
                marker="|",
                linewidths=2,
                color="#2f4b7c",
                label="Recurrent sliding-window hotspot support"
            )

        ax.text(-8, 3.67, "AD", ha="right", va="center", fontweight="bold")
        ax.text(-8, 2.67, "CR", ha="right", va="center", fontweight="bold")
        ax.text(-8, 1.67, "Myc boxes", ha="right", va="center", fontweight="bold")
        ax.text(-8, .55, "Simulation", ha="right", va="center", fontweight="bold")
        ax.set_xlim(0, 350)
        ax.set_ylim(-.05, 4.25)
        ax.set_xticks(np.arange(0, 351, 10))
        ax.tick_params(axis="x", rotation=90)
        ax.set_yticks([])
        ax.set_xlabel("MYC residue position")
        ax.set_title("Sequence map: integrated MYC interaction hotspots")
        ax.grid(axis="x", alpha=.08)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -0.12), ncol=2, fontsize=8)
        fig.tight_layout()
        save_figure(fig, "sequence_map_coloured")
        plt.close(fig)

    def sequence_map_plain():
        # ============================================================
        # 12. FIGURE 5 — INTEGRATED MYC INTERACTION HOTSPOT MAP
        # ============================================================

        fig,ax=plt.subplots(figsize=(17,7.2))

        category_y={"Activation domain":3.4,"Conserved region":2.4,"Myc box":1.4}
        category_height=.55
        for region in REGION_DEFINITIONS:
            y=category_y[region["Category"]]
            start,end=int(region["Start"]),int(region["End"])
            ax.broken_barh([(start,end-start+1)],(y,category_height),alpha=.55)
            ax.text((start+end)/2,y+category_height/2,region["Region"],ha="center",va="center",fontsize=8,fontweight="bold")

        # Full-length normalized interaction profile track.
        if not full_profile.empty:
            x=full_profile["Residue position"].to_numpy(float)
            y=.25 + .7*full_profile["normalized"].to_numpy(float)
            ax.plot(x,y,linewidth=1.05,label="Full-length normalized engagement")

        # Sliding-window recurrence markers. Marker size scales with number of supporting windows.
        if len(consensus_profile_df):
            rec=consensus_profile_df[consensus_profile_df["Hotspot-supporting windows"]>=RECURRENT_HOTSPOT_MIN_WINDOWS]
            sizes=18+16*rec["Hotspot-supporting windows"].to_numpy(float)
            ax.scatter(rec["Residue position"],np.full(len(rec),.12),s=sizes,marker="|",linewidths=2,label="Recurrent sliding-window hotspot support")

        ax.text(-8,3.67,"AD",ha="right",va="center",fontweight="bold")
        ax.text(-8,2.67,"CR",ha="right",va="center",fontweight="bold")
        ax.text(-8,1.67,"Myc boxes",ha="right",va="center",fontweight="bold")
        ax.text(-8,.55,"Simulation",ha="right",va="center",fontweight="bold")
        ax.set_xlim(0,350); ax.set_ylim(-.05,4.25)
        ax.set_xticks(np.arange(0,351,10)); ax.tick_params(axis="x",rotation=90)
        ax.set_yticks([]); ax.set_xlabel("MYC residue position")
        ax.set_title("Sequence map: integrated MYC interaction hotspots")
        ax.grid(axis="x",alpha=.08)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,fontsize=8)
        fig.tight_layout()
        save_figure(fig, "sequence_map_plain")
        plt.show(); plt.close(fig)

    def tables_1():
        # ============================================================
        # 13. TABLE 1 — COMPREHENSIVE REGION + CONSTRUCT SUMMARY
        # ============================================================


        def top_residues_for_range(start,end,n=5):
            profile=consensus_profile_df[consensus_profile_df["Residue position"].between(start,end)].copy()
            if profile.empty:
                return "Not covered by sliding-window consensus"
            profile=profile.sort_values("Median pooled copy-frame occupancy (%)",ascending=False).head(n)
            return ", ".join(profile["Residue"].astype(str))


        def strongest_pair_in_range(start,end):
            if pair_consensus_df.empty:
                return None
            p=pair_consensus_df[
                pair_consensus_df["Residue i position"].between(start,end) |
                pair_consensus_df["Residue j position"].between(start,end)
            ].sort_values("median_pooled_frequency_percent",ascending=False)
            return p.iloc[0] if len(p) else None

        records=[]
        # Named experimental/literature regions.
        for region in REGION_DEFINITIONS:
            start,end=region["Start"],region["End"]
            pair=strongest_pair_in_range(start,end)
            profile=consensus_profile_df[consensus_profile_df["Residue position"].between(start,end)]
            supporting=int(profile["Hotspot-supporting windows"].max()) if len(profile) else 0
            records.append({
                "Category":"Lab/literature region",
                "Region / construct":region["Region"],
                "Residues":f"{start}–{end}",
                "Experimental / lab finding":"Boundary supplied by user; ADD exact finding and citation",
                "Simulation evidence":f"Sliding-window hotspot support up to {supporting} covering windows" if len(profile) else "Outside current sliding-window coverage",
                "Key simulation hotspot residues":top_residues_for_range(start,end),
                "Main interaction partners / representative pair":pair["Pair label"] if pair is not None else "Not available",
                "Interaction chemistry":interaction_chemistry(pair["Pair label"]) if pair is not None else "Not available",
                "Persistence (%)":float(pair["median_persistence_percent"]) if pair is not None else np.nan,
                "Breadth when present (%)":float(pair["median_breadth_percent"]) if pair is not None else np.nan,
                "Pooled pair-frame frequency (%)":float(pair["median_pooled_frequency_percent"]) if pair is not None else np.nan,
                "Proposed interaction / sticker role":"Simulation-supported candidate role; interpret with experiment before final wording",
            })

        # Every analysed construct as requested.
        for sid in ordered_ids:
            bundle=bundles[sid]
            pairs=select_primary_rows(bundle["pair_metrics"]).sort_values("Pooled pair-frame frequency (%)",ascending=False)
            top=pairs.iloc[0] if len(pairs) else None
            occ=bundle["residue_occupancy"]
            if not occ.empty:
                occ=occ[np.isclose(occ["Cutoff (Å)"].astype(float),PRIMARY_CONTACT_CUTOFF_A)].sort_values("Pooled copy-frame occupancy (%)",ascending=False)
            key=", ".join(occ.head(5)["Residue"].astype(str)) if len(occ) else "Not available"
            records.append({
                "Category":"Simulation construct",
                "Region / construct":sid,
                "Residues":f"{bundle['start']}–{bundle['end']}",
                "Experimental / lab finding":"Simulation construct; not itself an experimentally defined region",
                "Simulation evidence":"Cached 5 Å inter-MYC contact analysis",
                "Key simulation hotspot residues":key,
                "Main interaction partners / representative pair":top["Pair label"] if top is not None else "Not available",
                "Interaction chemistry":interaction_chemistry(top["Pair label"]) if top is not None else "Not available",
                "Persistence (%)":float(top["Persistence across all frames (%)"]) if top is not None else np.nan,
                "Breadth when present (%)":float(top["Breadth when present (%)"]) if top is not None else np.nan,
                "Pooled pair-frame frequency (%)":float(top["Pooled pair-frame frequency (%)"]) if top is not None else np.nan,
                "Proposed interaction / sticker role":"Use hotspot recurrence + chemistry + experimental context; no automatic sticker assignment",
            })

        Table_1_df=pd.DataFrame(records)
        Table_1_df.to_csv(TABLE_DIR/"Table_1_comprehensive_region_and_construct_summary.csv",index=False)
        try:
            Table_1_df.to_excel(TABLE_DIR/"Table_1_comprehensive_region_and_construct_summary.xlsx",index=False)
        except Exception as exc:
            warnings.warn(f"Excel export skipped: {exc}")


    def tables_2():
        # ============================================================
        # 14. TABLE 2 — SIMULATION-LEVEL SUMMARY
        # ============================================================

        summary=[]
        for sid in ordered_ids:
            bundle=bundles[sid]
            cluster=bundle["cluster"]
            late=cluster[cluster["Time (ns)"]>=LATE_WINDOW_START_NS]
            if late.empty: late=cluster.iloc[max(0,int(len(cluster)*.75)):]
            chain=bundle["chain_rg"]
            mono=chain[chain["Population"]=="Monomer"]
            clus=chain[chain["Population"]=="Clustered"]
            dssp=bundle["dssp_summary"]
            mono_dssp=population_row(dssp,[f"Monomers, ≥{LATE_WINDOW_START_NS:g} ns","COG monomers"])
            clus_dssp=population_row(dssp,[f"Clusters, ≥{LATE_WINDOW_START_NS:g} ns","Non-monomer COG clusters"])
            pairs=select_primary_rows(bundle["pair_metrics"]).sort_values("Pooled pair-frame frequency (%)",ascending=False)
            top=pairs.iloc[0] if len(pairs) else None
            summary.append({
                "Construct":sid,
                "Residue range":f"{bundle['start']}–{bundle['end']}",
                "Analysed time (ns)":f"0–{cluster['Time (ns)'].max():g}",
                "Late median clustered population (%)":float(late["Fraction of molecules clustered (%)"].median()),
                "Late median largest cluster (% molecules)":100*float(late["Largest cluster size"].median())/bundle["number_of_molecules"],
                "Median monomer Cα Rg (Å)":float(mono.iloc[0]["median"]) if len(mono) else np.nan,
                "Median clustered Cα Rg (Å)":float(clus.iloc[0]["median"]) if len(clus) else np.nan,
                "Clustered−monomer helix (pp)":float(clus_dssp["Helix propensity (%)"]-mono_dssp["Helix propensity (%)"]) if mono_dssp is not None and clus_dssp is not None else np.nan,
                "Clustered−monomer β (pp)":float(clus_dssp["Beta propensity (%)"]-mono_dssp["Beta propensity (%)"]) if mono_dssp is not None and clus_dssp is not None else np.nan,
                "Strongest residue pair":top["Pair label"] if top is not None else "Not available",
                "Persistence (%)":float(top["Persistence across all frames (%)"]) if top is not None else np.nan,
                "Breadth when present (%)":float(top["Breadth when present (%)"]) if top is not None else np.nan,
                "Pooled pair-frame frequency (%)":float(top["Pooled pair-frame frequency (%)"]) if top is not None else np.nan,
            })
        Table_2_df=pd.DataFrame(summary)
        Table_2_df.to_csv(TABLE_DIR/"Table_2_simulation_summary.csv",index=False)
        try:
            Table_2_df.to_excel(TABLE_DIR/"Table_2_simulation_summary.xlsx",index=False)
        except Exception as exc:
            warnings.warn(f"Excel export skipped: {exc}")


    def supplementary():
        # ============================================================
        # 15. SUPPLEMENTARY FIGURES — CACHED DATA ONLY
        # ============================================================

        rng=np.random.default_rng(LCP_RANDOM_SEED)
        supp_records=[]

        for sid in ordered_ids:
            bundle=bundles[sid]
            pair=select_primary_rows(bundle["pair_metrics"])
            occ=bundle["residue_occupancy"]
            occ=occ[np.isclose(occ["Cutoff (Å)"].astype(float),PRIMARY_CONTACT_CUTOFF_A)] if not occ.empty else occ

            # Supplementary persistence-breadth landscape without labels.
            if not pair.empty:
                fig,ax=plt.subplots(figsize=(6.2,5.1))
                sc=ax.scatter(pair["Persistence across all frames (%)"],pair["Breadth when present (%)"],c=pair["Pooled pair-frame frequency (%)"],s=16,alpha=.7,cmap="viridis")
                ax.set_xlim(0,100); ax.set_xlabel("Persistence (%)"); ax.set_ylabel("Breadth when present (%)")
                ax.set_title(f"{sid}: persistence–breadth landscape")
                cb=fig.colorbar(sc,ax=ax); cb.set_label("Pooled pair-frame frequency (%)")
                fig.tight_layout(); path=SUPPLEMENTARY_DIR/f"{sid}_persistence_breadth.png"; fig.savefig(path,dpi=FIGURE_DPI,bbox_inches="tight"); plt.close(fig)
                supp_records.append({"Construct":sid,"Output":path.name})

            # Supplementary intramolecular monomer versus clustered maps, if available.
            intra=bundle["intra_metrics"]
            if not intra.empty:
                intra=intra[np.isclose(intra["Cutoff (Å)"].astype(float),PRIMARY_CONTACT_CUTOFF_A)].copy()
                n=bundle["length"]; start=bundle["start"]
                matrices={}
                for pop in ["COG monomers","Non-monomer COG clusters"]:
                    mat=np.full((n,n),np.nan)
                    sub=intra[intra["Population"]==pop]
                    for _,row in sub.iterrows():
                        i=int(row["Residue i index"]); j=int(row["Residue j index"]); value=float(row["Intramolecular molecule-frame occupancy (%)"])
                        mat[i,j]=mat[j,i]=value
                    matrices[pop]=mat
                vmax=max(np.nanmax(matrices["COG monomers"]),np.nanmax(matrices["Non-monomer COG clusters"]),1e-9)
                fig,axes=plt.subplots(1,2,figsize=(10,4.5))
                for ax,pop in zip(axes,["COG monomers","Non-monomer COG clusters"]):
                    mask=np.triu(np.ones((n,n),dtype=bool),k=1)
                    im=ax.imshow(np.ma.array(matrices[pop],mask=mask),origin="lower",vmin=0,vmax=vmax,aspect="equal",interpolation="nearest")
                    ax.set_title(pop); ax.set_xlabel("Residue index"); ax.set_ylabel("Residue index")
                cb=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,pad=.03); cb.set_label("Intramolecular molecule-frame occupancy (%)")
                fig.suptitle(f"{sid}: intramolecular contact occupancy (all values retained)")
                path=SUPPLEMENTARY_DIR/f"{sid}_intramolecular_contacts.png"; fig.savefig(path,dpi=FIGURE_DPI,bbox_inches="tight"); plt.close(fig)
                supp_records.append({"Construct":sid,"Output":path.name})

            # Cached raw LCP traces only.
            separation=LCP_FULL_LENGTH_SEQUENCE_SEPARATION if sid==FULL_LENGTH_SYSTEM else LCP_WINDOW_SEQUENCE_SEPARATION
            lcp_path=resolve_cached_file(sid,f"cache/lcp_ca_separation_{separation}.npz")
            if lcp_path is not None:
                with np.load(lcp_path,allow_pickle=False) as data:
                    dist=np.asarray(data["distances"],dtype=float)
                traces=dist.reshape(-1,dist.shape[2])
                choose=np.arange(len(traces)) if len(traces)<=LCP_MAX_TRACES else rng.choice(len(traces),LCP_MAX_TRACES,replace=False)
                start_positions=np.arange(bundle["start"],bundle["start"]+dist.shape[2])
                fig,ax=plt.subplots(figsize=(10,5))
                for idx in choose:
                    ax.plot(start_positions,traces[idx],color="black",alpha=LCP_TRACE_ALPHA,linewidth=LCP_TRACE_LINEWIDTH)
                ax.plot(start_positions,np.nanmedian(traces,axis=0),linewidth=1.4,label="Median")
                ax.set_xlabel(f"Start residue i (distance to i+{separation})"); ax.set_ylabel("Cα–Cα distance (Å)")
                ax.set_title(f"{sid}: cached local-compaction traces (n≤{LCP_MAX_TRACES}, seed={LCP_RANDOM_SEED})")
                ax.legend(); ax.grid(alpha=.15)
                path=SUPPLEMENTARY_DIR/f"{sid}_LCP_raw_traces_s{separation}.png"; fig.savefig(path,dpi=FIGURE_DPI,bbox_inches="tight"); plt.close(fig)
                supp_records.append({"Construct":sid,"Output":path.name})

        supplementary_inventory_df=pd.DataFrame(supp_records)
        supplementary_inventory_df.to_csv(TABLE_DIR/"supplementary_output_inventory.csv",index=False)
        print(f"Supplementary cached-data outputs written to: {SUPPLEMENTARY_DIR}")

    if "assembly" in panels: assembly()
    if "conformation" in panels: conformation()
    if "secondary-structure" in panels: secondary_structure()
    if "lcp-landscape" in panels: lcp_landscape()
    if "full-length-hotspots" in panels: full_length_hotspots()
    if "contacts-61-130" in panels or "contacts-91-160" in panels: contacts()
    if "full-length-contact-strip" in panels: full_length_contact_strip()
    if "cr1-case-study" in panels: cr1_case_study()
    if "lcp-61-130" in panels: lcp_61_130()
    if "hotspot-landscape" in panels: hotspot_landscape()
    if "sequence-map" in panels: sequence_map()
    if "sequence-map-plain" in panels: sequence_map_plain()
    if "tables" in panels:
        tables_1()
        tables_2()
    if "supplementary" in panels: supplementary()
    if _input_digests(input_roots) != input_digests:
        raise RuntimeError("Saved analysis outputs changed during presentation rendering")
    files=sorted(path for path in output_root.rglob("*") if path.is_file())
    record={
        "engine":"direct Python cached-output presentation module",
        "source_root":str(source_root),
        "inputs":input_digests,
        "panels":list(panels),
        "outputs":{str(path.relative_to(output_root)):_sha256(path) for path in files},
    }
    manifest=output_root/"presentation_run.json"
    manifest.write_text(json.dumps(record,indent=2)+"\n")
    return files+[manifest]
