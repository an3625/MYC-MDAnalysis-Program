"""Preview and run one discovered simulation with Python modules, no notebooks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd


PILOT = Path(__file__).resolve().parent
RUN_ROOT = PILOT / "run"
sys.path.insert(0, str(PILOT / "src"))

from myc_md.artifacts import audit_core_cache
from myc_md.core_targets import check_core_target
from myc_md.direct_core import rebuild_core_cache
from myc_md.direct_tables import (CLUSTER, COG, DSSP, INTER, INTRA, RG,
                                  TABLE_DEPENDENCIES, THREE_TO_ONE)
from myc_md.fresh_tables import write_tables
from myc_md.lcp import ca_indices_from_universe, calculate_lcp_frame, check_lcp_cache
from myc_md.provenance import write_run_records, write_output_inventory
from myc_md.qc_figures import ensure_standard_qc_figures
from myc_md.targets import check_target


CORE_ORDER = (COG, CLUSTER, RG, DSSP, INTER, INTRA)
RANGE = re.compile(r"(?<!\d)(\d{1,3})[-_](\d{1,3})(?!\d)")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def system_from_files(working_dir: Path, system_id: str) -> dict:
    matched = re.fullmatch(r"MYC_(\d{1,3})-(\d{1,3})", system_id)
    if not matched:
        raise ValueError("System ID must be MYC_start-end")
    start, end = map(int, matched.groups())
    if not 1 <= start <= end <= 1000:
        raise ValueError("Invalid construct range")
    candidates = {}
    for extension in ("pdb", "dcd"):
        candidates[extension] = sorted(path for path in working_dir.glob(f"*.{extension}")
                                       if (found := RANGE.search(path.name))
                                       and tuple(map(int, found.groups())) == (start, end))
        if len(candidates[extension]) != 1:
            raise ValueError(f"{system_id}: expected one {extension.upper()}, found {len(candidates[extension])}")
    pdb, dcd = candidates["pdb"][0].resolve(), candidates["dcd"][0].resolve()
    import MDAnalysis as mda
    topology = mda.Universe(str(pdb))
    amn = len(topology.select_atoms("resname AMN").residues)
    cbx = len(topology.select_atoms("resname CBX").residues)
    if amn and amn == cbx:
        molecules = amn
    elif len([segment for segment in topology.segments if len(segment.atoms)]) > 1:
        molecules = len([segment for segment in topology.segments if len(segment.atoms)])
    else:
        raise ValueError("Molecule count cannot be inferred from PDB caps/segments")
    length = end - start + 1
    if (start, end) == (1, 350):
        separation = 40
    elif 9 <= length <= 120:
        separation = 8
    else:
        raise ValueError("No validated LCP separation for this construct length")
    universe = mda.Universe(str(pdb), str(dcd))
    universe.trajectory[0]
    dimensions = universe.trajectory.ts.dimensions
    dims = None if dimensions is None else np.asarray(dimensions, dtype=float)
    if (dims is not None and dims.size >= 3 and np.all(np.isfinite(dims[:3]))
            and np.all(dims[:3] > 0) and np.ptp(dims[:3]) < 1e-3):
        fallback = float(np.mean(dims[:3]))
    else:
        fallback = 2000.0 if length >= 300 else 1000.0
    universe.trajectory.close()
    return {"system_id": system_id, "construct_start": start, "construct_end": end,
            "pdb": pdb, "dcd": dcd, "number_of_molecules": molecules,
            "fallback_box_length_A": fallback, "lcp_separation": separation}


def _version_table() -> pd.DataFrame:
    import matplotlib
    import MDAnalysis as mda
    import sklearn
    return pd.DataFrame({
        "Package": ["Python", "NumPy", "pandas", "Matplotlib", "MDAnalysis", "scikit-learn"],
        "Version": [platform.python_version(), np.__version__, pd.__version__,
                    matplotlib.__version__, mda.__version__, sklearn.__version__],
    })


def _analysis_settings(system: dict) -> dict:
    """Record fixed settings that older 1.8 manifests did not include."""
    return {
        "analysis_first_frame": 0, "analysis_last_frame": None,
        "analysis_frame_step": 1, "secondary_structure_frame_step": 1,
        "contact_frame_step": 1, "use_periodic_boundaries": True,
        "manual_box_angles_deg": [90.0, 90.0, 90.0],
        "cog_min_samples": 1,
        "dssp_cluster_size_bins": [0, 1, 5, 10, 20, "inf"],
        "dssp_cluster_size_bin_labels": ["Monomer (1)", "2–5", "6–10", "11–20", ">20"],
        "contact_top_n_pairs": 20, "selected_contact_pair": None,
        "lcp_sequence_separation": system["lcp_separation"],
    }


def _write_direct_settings(root: Path, system: dict) -> None:
    record = {
        "engine": "direct Python modules",
        "analysis_settings": _analysis_settings(system),
        "input_sha256": {kind: digest(system[kind]) for kind in ("pdb", "dcd")},
        "expected_table_files": sorted(path.name for path in (root / "tables").iterdir()
                                       if path.is_file()),
    }
    (root / "direct_run_settings.json").write_text(json.dumps(record, indent=2) + "\n")


def _fresh_manifest(system: dict) -> tuple[dict, pd.DataFrame]:
    import MDAnalysis as mda
    universe = mda.Universe(str(system["pdb"]), str(system["dcd"]))
    count = len(universe.trajectory)
    if count == 0:
        raise ValueError("Empty trajectory")
    molecules = system["number_of_molecules"]
    if universe.residues.n_residues % molecules:
        raise ValueError("Topology residues do not divide evenly among molecules")
    topology_residues = universe.residues.n_residues // molecules
    expected = system["construct_end"] - system["construct_start"] + 1
    names = [name for name in universe.residues[:topology_residues].resnames
             if name not in {"AMN", "CBX"}]
    if len(names) != expected:
        raise ValueError("Biological sequence length differs from construct")
    for molecule_index in range(1, molecules):
        first = molecule_index * topology_residues
        candidate = [name for name in universe.residues[first:first + topology_residues].resnames
                     if name not in {"AMN", "CBX"}]
        if candidate != names:
            raise ValueError(f"Biological sequence differs for molecule {molecule_index + 1}")
    sequence = "".join(THREE_TO_ONE.get(name, "X") for name in names)
    frames = np.arange(count, dtype=int)
    manual = np.asarray([system["fallback_box_length_A"]] * 3 + [90.0] * 3)
    trajectory_boxes = 0
    manual_boxes = 0
    for ts in universe.trajectory:
        dims = None if ts.dimensions is None else np.asarray(ts.dimensions, dtype=float)
        valid = (dims is not None and dims.shape == (6,) and np.all(np.isfinite(dims))
                 and np.all(dims[:3] > 0))
        trajectory_boxes += int(valid)
        manual_boxes += int(not valid)
    universe.trajectory[0]
    first_dims = universe.trajectory.ts.dimensions
    loaded_box = np.asarray(first_dims if first_dims is not None else manual, dtype=float)
    elapsed = (count - 1) * 17.5
    summary = pd.DataFrame({
        "Property": ["PDB", "DCD", "Atoms / HyRes sites", "Topology residues",
                     "Trajectory frames", "Retained-frame interval (ns)",
                     "Represented elapsed span (ns)", "Configured production target (µs)",
                     "Analysis first frame", "Analysis last frame", "Analysis frame count",
                     "Box at frame 0 (Å; degrees)", "Frames using trajectory box",
                     "Frames using manual fallback"],
        "Value": [str(system["pdb"]), str(system["dcd"]), universe.atoms.n_atoms,
                  universe.residues.n_residues, count, 17.5, elapsed, 1.75,
                  0, count - 1, count, np.array2string(loaded_box, precision=2),
                  trajectory_boxes, manual_boxes],
    })
    versions = _version_table()
    manifest = {
        "notebook_version": "1.8", "run_label": system["system_id"],
        "pdb_path": str(system["pdb"]), "dcd_path": str(system["dcd"]),
        "number_of_molecules": molecules,
        "construct_start_residue": system["construct_start"],
        "construct_end_residue": system["construct_end"],
        "biological_sequence": sequence, "terminal_caps_excluded": ["AMN", "CBX"],
        "retained_frame_interval_ns": 17.5, "trajectory_frames": count,
        "represented_elapsed_span_ns": elapsed, "analysis_frames": frames,
        "manual_box_lengths_A": [system["fallback_box_length_A"]] * 3,
        "cog_cluster_cutoff_A": 50.0, "contact_site_exclusion_names": ["H"],
        "contact_cutoffs_A": [5.0, 6.0], "contact_primary_cutoff_A": 5.0,
        "contact_population": "all_nonmonomer_current_cog_clusters",
        "intra_near_diagonal_mask": 3,
        "lcp_sequence_separation": system["lcp_separation"],
        "late_window_start_ns": 350.0,
        "software_versions": dict(zip(versions["Package"], versions["Version"])),
    }
    universe.trajectory.close()
    return manifest, summary


def _write_lcp_cache(root: Path, manifest: dict, system: dict) -> None:
    import MDAnalysis as mda
    universe = mda.Universe(str(system["pdb"]), str(system["dcd"]))
    frames = np.asarray(manifest["analysis_frames"], dtype=int)
    molecules = int(manifest["number_of_molecules"])
    residues = manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1
    s = int(manifest["lcp_sequence_separation"])
    indices = ca_indices_from_universe(universe, molecules, residues)
    manual = np.asarray([system["fallback_box_length_A"]] * 3 + [90.0] * 3)
    distances = np.zeros((len(frames), molecules, residues - s), dtype=np.float32)
    for index, frame in enumerate(frames):
        universe.trajectory[int(frame)]
        dimensions = universe.trajectory.ts.dimensions
        dims = None if dimensions is None else np.asarray(dimensions, dtype=float)
        if dims is None or dims.shape != (6,) or not np.all(np.isfinite(dims)) or np.any(dims[:3] <= 0):
            dims = manual
        positions = np.asarray(universe.atoms.positions[indices], dtype=float)
        distances[index] = calculate_lcp_frame(positions, s, dims[:3])
    cache = root / "cache" / f"lcp_ca_separation_{s}.npz"
    np.savez_compressed(cache, frames=frames, distances=distances,
                        sequence_separation=s)
    valid, reason = check_lcp_cache(cache, frames, molecules, residues - s, s)
    if not valid:
        raise RuntimeError(f"Direct LCP cache failed validation: {reason}")
    universe.trajectory.close()


def _verify_outputs(root: Path, manifest: dict) -> None:
    frames = manifest["analysis_frames"]
    molecules = int(manifest["number_of_molecules"])
    residues = manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1
    for target in CORE_ORDER:
        valid, reason = check_core_target(root / target, target, frames=frames,
                                          molecules=molecules, residues=residues,
                                          cutoffs=tuple(manifest["contact_cutoffs_A"]))
        if not valid:
            raise RuntimeError(f"New core cache {target} failed: {reason}")
    for target in TABLE_DEPENDENCIES:
        valid, reason = check_target(root / target, target, frames=len(frames),
                                     molecules=molecules, residues=residues,
                                     start=manifest["construct_start_residue"])
        if not valid:
            raise RuntimeError(f"New table {target} failed: {reason}")


def _plan(working_dir: Path, system: dict) -> dict:
    root = working_dir / "Multi_frame_analysis_1.8_batch_outputs" / system["system_id"]
    raw = {kind: {"path": str(system[kind]), "size": system[kind].stat().st_size,
                  "mtime_ns": system[kind].stat().st_mtime_ns}
           for kind in ("pdb", "dcd")}
    if not root.exists():
        action, reason = "calculate new system", "no existing output directory"
    elif not (root / "analysis_manifest.json").is_file():
        action, reason = "blocked", "partial output directory lacks a manifest"
    else:
        audit = audit_core_cache(root, system)
        if not audit["compatible"]:
            action, reason = "blocked", "; ".join(audit["issues"] + audit["incomplete"])
        else:
            manifest = json.loads((root / "analysis_manifest.json").read_text())
            problems = []
            for target in CORE_ORDER:
                valid, explanation = check_core_target(
                    root / target, target, frames=manifest["analysis_frames"],
                    molecules=system["number_of_molecules"],
                    residues=system["construct_end"] - system["construct_start"] + 1,
                    cutoffs=tuple(manifest["contact_cutoffs_A"]),
                )
                if not valid:
                    problems.append(f"{target}: {explanation}; use one-target repair")
            for target in TABLE_DEPENDENCIES:
                valid, explanation = check_target(
                    root / target, target, frames=len(manifest["analysis_frames"]),
                    molecules=system["number_of_molecules"],
                    residues=system["construct_end"] - system["construct_start"] + 1,
                    start=system["construct_start"],
                )
                if not valid:
                    problems.append(f"{target}: {explanation}")
            frames = np.asarray(manifest["analysis_frames"], dtype=int)
            s = system["lcp_separation"]
            lcp_ok, lcp_reason = check_lcp_cache(
                root / f"cache/lcp_ca_separation_{s}.npz", frames,
                system["number_of_molecules"], system["construct_end"] - system["construct_start"] + 1 - s, s,
            )
            if not lcp_ok:
                problems.append(f"LCP: {lcp_reason}")
            settings_path = root / "direct_run_settings.json"
            if settings_path.is_file():
                try:
                    settings = json.loads(settings_path.read_text())
                    if settings.get("engine") != "direct Python modules":
                        problems.append("unknown direct-run engine")
                    if settings.get("analysis_settings") != _analysis_settings(system):
                        problems.append("direct-run analysis settings differ")
                    if settings.get("input_sha256") != {
                            kind: digest(system[kind]) for kind in ("pdb", "dcd")}:
                        problems.append("direct-run raw input digest differs")
                    expected_tables = settings.get("expected_table_files")
                    if not isinstance(expected_tables, list) or len(expected_tables) < 40:
                        problems.append("direct-run expected table list is incomplete")
                        expected_tables = []
                    for name in expected_tables:
                        if not (root / "tables" / name).is_file():
                            problems.append(f"missing direct-run table: {name}")
                except Exception as error:
                    problems.append(f"unreadable direct-run settings: {error}")
            action = "reuse complete system" if not problems else "blocked"
            reason = "compatible saved core, tables and LCP" if not problems else "; ".join(problems)
    return {"system_id": system["system_id"], "action": action, "reason": reason,
            "output_root": str(root), "raw": raw}


def run(working_dir: Path, system_id: str, *, execute: bool) -> dict:
    working_dir = Path(working_dir).resolve()
    if not working_dir.is_relative_to(RUN_ROOT.resolve()):
        raise ValueError(f"Working folder must be inside this repository's run folder: {RUN_ROOT}")
    if not working_dir.is_dir():
        raise FileNotFoundError(
            f"Working folder does not exist: {working_dir}. Create it and add one matching PDB/DCD pair."
        )
    system = system_from_files(working_dir, system_id)
    current = _plan(working_dir, system)
    plan_file = working_dir / f"direct_execution_plan_{system_id}.json"
    if not execute:
        plan_file.write_text(json.dumps(current, indent=2) + "\n")
        return current
    if not plan_file.is_file() or json.loads(plan_file.read_text()) != current:
        raise RuntimeError("Inputs or execution plan changed; preview again")
    if current["action"] == "blocked":
        raise RuntimeError(current["reason"])
    root = Path(current["output_root"])
    if current["action"] == "reuse complete system":
        qc = ensure_standard_qc_figures(root)
        return {"action": "reused complete system", "system_id": system_id,
                "output_root": str(root), "qc_figures": qc}
    if root.exists():
        raise FileExistsError(root)
    scratch = working_dir / "direct_runs" / f"{system_id}_{uuid.uuid4().hex[:10]}"
    staged = scratch / system_id
    for folder in (staged / "cache", staged / "tables", staged / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest, trajectory_summary = _fresh_manifest(system)
    trajectory_summary.to_csv(staged / "tables/trajectory_summary.csv", index=False)
    for target in CORE_ORDER:
        rebuild_core_cache(staged, manifest, target, system["pdb"], system["dcd"])
        print(f"Built {target} in {time.monotonic() - started:.1f}s", flush=True)
    _write_lcp_cache(staged, manifest, system)
    print(f"Built LCP in {time.monotonic() - started:.1f}s", flush=True)
    write_tables(staged, manifest, system["pdb"])
    from myc_md.clustering import cluster_summary_tables
    with np.load(staged / CLUSTER, allow_pickle=False) as clusters:
        _, _, metrics = cluster_summary_tables(
            manifest["analysis_frames"],
            [int(frame) * 17.5 for frame in manifest["analysis_frames"]],
            [f"Molecule_{index + 1}" for index in range(system["number_of_molecules"])],
            clusters["labels"], system["number_of_molecules"],
        )
    manifest.update({
        "final_largest_cluster_size": int(metrics.iloc[-1]["Largest cluster size"]),
        "maximum_largest_cluster_size": int(metrics["Largest cluster size"].max()),
        "total_eligible_pair_frames": int(metrics["Eligible same-cluster molecule pairs"].sum()),
        "total_clustered_copy_frames": int(metrics["Molecules in non-monomer clusters"].sum()),
    })
    _verify_outputs(staged, manifest)
    _write_direct_settings(staged, system)
    write_run_records(manifest, _version_table(), staged, staged / "figures",
                      staged / "tables", staged / "cache")
    root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staged, root)
    qc = ensure_standard_qc_figures(root)
    write_output_inventory(root, root / "figures", root / "tables", root / "cache")
    result = {"action": "calculated new system", "system_id": system_id,
              "output_root": str(root), "elapsed_seconds": round(time.monotonic() - started, 1),
              "qc_figures": qc}
    (scratch / "direct_run_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", required=True, type=Path)
    parser.add_argument("--system", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.working_dir, args.system, execute=args.execute), indent=2))


if __name__ == "__main__":
    main()
