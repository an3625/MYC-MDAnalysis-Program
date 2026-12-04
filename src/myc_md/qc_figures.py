"""Save standard per-system QC figures from existing analysis outputs.

These plots read established caches and tables. They do not open trajectories,
recalculate contacts or alter numerical results. Publication figures remain a
separate notebook concern.
"""

import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .geometry import cog_cutoff_diagnostics
from .provenance import write_output_inventory


FIGURE_SOURCES = {
    "08_cog_nearest_neighbour_diagnostic.png": (
        "cache/pbc_molecule_cogs.npz", "analysis_manifest.json",
    ),
    "10_largest_cluster_sizes_through_time.png": (
        "tables/cog_cluster_metrics_by_frame.csv", "analysis_manifest.json",
    ),
    "10_fraction_of_molecules_clustered.png": (
        "tables/cog_cluster_metrics_by_frame.csv",
    ),
    "10_eligible_molecule_pairs_through_time.png": (
        "tables/cog_cluster_metrics_by_frame.csv",
    ),
    "25_inter_contact_selected_population.png": (
        "tables/inter_contact_population_by_frame.csv",
    ),
    "25_inter_contact_opportunities_and_direct_pairs.png": (
        "tables/inter_contact_population_by_frame.csv", "analysis_manifest.json",
    ),
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_digest(root: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(bytes.fromhex(_digest(root / name)))
    return digest.hexdigest()


def _render(name: str, root: Path, manifest: dict):
    """Use the established worker's axes, labels and values for six QC plots."""
    if name.startswith("08_"):
        with np.load(root / "cache/pbc_molecule_cogs.npz", allow_pickle=False) as cached:
            cogs, boxes = cached["cogs"], cached["box_dimensions"]
        molecules = [f"Molecule_{i + 1}" for i in range(cogs.shape[1])]
        nearest, _, _, _ = cog_cutoff_diagnostics(
            cogs, boxes, molecules, manifest["cog_cluster_cutoff_A"],
            use_periodic_boundaries=manifest.get("use_periodic_boundaries", True),
        )
        fig, ax = plt.subplots(figsize=(8.3, 4.8))
        upper_limit = min(np.nanpercentile(nearest, 99.5) * 1.1, 300.0)
        ax.hist(nearest, bins=50, range=(0, upper_limit), alpha=0.75)
        cutoff = manifest["cog_cluster_cutoff_A"]
        ax.axvline(cutoff, linestyle="--", linewidth=1.5, label=f"COG cutoff = {cutoff:g} Å")
        ax.set_xlabel("Nearest-neighbour molecule COG distance (Å)")
        ax.set_ylabel("Molecule-frame observations")
        ax.set_title("COG nearest-neighbour distance diagnostic")
        ax.legend()
    elif name.startswith("10_"):
        table = pd.read_csv(root / "tables/cog_cluster_metrics_by_frame.csv")
        time_values = table["Time (ns)"].to_numpy()
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        if name == "10_largest_cluster_sizes_through_time.png":
            ax.plot(time_values, table["Largest cluster size"], marker="o", markersize=3,
                    label="Largest cluster")
            ax.plot(time_values, table["Second-largest cluster size"], marker="o", markersize=3,
                    label="Second-largest cluster")
            ax.set_ylabel("Cluster size (molecules)")
            ax.set_title(f"COG cluster sizes through time ({manifest['cog_cluster_cutoff_A']:g} Å cutoff)")
            ax.legend()
        elif name == "10_fraction_of_molecules_clustered.png":
            ax.plot(time_values, table["Fraction of molecules clustered (%)"], marker="o", markersize=3)
            ax.set_ylabel("Molecules in non-monomer clusters (%)")
            ax.set_ylim(0, 100)
            ax.set_title("Selected clustered population through time")
        else:
            ax.plot(time_values, table["Eligible same-cluster molecule pairs"], marker="o", markersize=3)
            ax.set_ylabel("Eligible same-cluster molecule pairs")
            ax.set_title("Intermolecular contact opportunities through time")
        ax.set_xlabel("Elapsed time (ns)")
        ax.grid(alpha=0.25)
    else:
        table = pd.read_csv(root / "tables/inter_contact_population_by_frame.csv")
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        if name == "25_inter_contact_selected_population.png":
            ax.plot(table["Time (ns)"], table["Fraction of all molecules selected (%)"],
                    marker="o", markersize=3, label="Molecules in selected clusters (%)")
            ax.set_ylabel("Selected molecules (%)")
            ax.set_ylim(0, 100)
            ax.set_title("Population represented by the intermolecular contact analysis")
        else:
            ax.plot(table["Time (ns)"], table["Eligible same-cluster molecule pairs"],
                    marker="o", markersize=3, label="Eligible molecule pairs")
            for cutoff in manifest["contact_cutoffs_A"]:
                ax.plot(table["Time (ns)"],
                        table[f"Directly contacting selected pairs at {cutoff:g} Å"],
                        label=f"Directly contacting at {cutoff:g} Å")
            ax.set_ylabel("Molecule pairs per frame")
            ax.set_title("Eligible and directly contacting molecule pairs")
            ax.legend(fontsize=8)
        ax.set_xlabel("Elapsed time (ns)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def ensure_standard_qc_figures(output_root: Path) -> dict[str, str]:
    """Generate missing/stale standard QC PNGs; keep untracked existing files.

    A recorded figure with modified image bytes is kept rather than overwritten.
    Figures with missing scientific inputs are skipped. The inventory is updated
    only if a figure or its provenance record is newly written.
    """
    root = Path(output_root).resolve()
    manifest = json.loads((root / "analysis_manifest.json").read_text())
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    record_path = figures / "standard_qc_sources.json"
    records = json.loads(record_path.read_text()) if record_path.exists() else {}
    statuses = {}
    changed = False
    for name, sources in FIGURE_SOURCES.items():
        if not all((root / source).is_file() for source in sources):
            statuses[name] = "skipped: required saved input missing"
            continue
        source_hash = _source_digest(root, sources)
        target = figures / name
        old = records.get(name)
        if target.is_file() and target.stat().st_size > 0:
            if old is None:
                statuses[name] = "reused existing figure without provenance"
                continue
            if _digest(target) != old["figure_sha256"]:
                statuses[name] = "preserved externally modified figure"
                continue
            if old["source_sha256"] == source_hash:
                statuses[name] = "reused validated figure"
                continue
        fig = _render(name, root, manifest)
        pending = figures / (name + ".pending.png")
        try:
            fig.savefig(pending, dpi=180, bbox_inches="tight")
            os.replace(pending, target)
        finally:
            plt.close(fig)
            if pending.exists():
                pending.unlink()
        records[name] = {"source_sha256": source_hash, "figure_sha256": _digest(target)}
        statuses[name] = "generated" if old is None else "regenerated after input change"
        changed = True
    if changed:
        pending_record = figures / "standard_qc_sources.json.pending"
        pending_record.write_text(json.dumps(records, indent=2) + "\n")
        os.replace(pending_record, record_path)
        write_output_inventory(root, figures, root / "tables", root / "cache")
    return statuses
