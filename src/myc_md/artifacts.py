"""Compatibility audit for saved 1.8 core caches.

This checks identity, settings and array schemas without reading large contact
tensors or assuming that an older file is invalid. It cannot prove raw-file
hash identity because historical manifests did not record those hashes.
"""

import json
import zipfile
from pathlib import Path

import numpy as np


CORE_CACHE_KEYS = {
    "pbc_molecule_cogs.npz": ("frames", "cogs", "box_dimensions", "molecule_sites"),
    "cog_cluster_assignments.npz": ("frames", "labels", "size_by_molecule"),
    "cluster_and_chain_rg.npz": ("frames", "chain_rg"),
    "dssp_codes_step_1.npz": ("frames", "codes"),
    "inter_contact_frame_arrays.npz": ("frames", "cutoffs", "pair_counts", "engaged_copy_counts",
                                        "direct_pair_counts", "global_direct_pair_counts"),
    "intramolecular_contact_counts.npz": ("frames", "cutoffs", "event_counts", "denominators"),
}


def _npz_headers(path: Path) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    result = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            with archive.open(member) as stream:
                major, minor = np.lib.format.read_magic(stream)
                if (major, minor) == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif (major, minor) in {(2, 0), (3, 0)}:
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY header version {(major, minor)}")
            result[Path(member).stem] = (tuple(shape), dtype)
    return result


def audit_core_cache(root: Path, system: dict, *, expected_cutoffs=(5.0, 6.0),
                     expected_cluster_cutoff=50.0, expected_frame_interval=17.5,
                     expected_primary_cutoff=5.0, expected_late_window=350.0,
                     expected_contact_population="all_nonmonomer_current_cog_clusters",
                     expected_contact_site_exclusions=("H",), expected_intra_mask=3,
                     require_dssp=True, require_inter=True, require_intra=True,
                     exclude_core_cache_names=(), only_core_cache_names=None) -> dict:
    """Classify historical core caches; never write or invalidate by age alone."""
    root = Path(root)
    issues = []
    incomplete = []
    manifest_path = root / "analysis_manifest.json"
    if not manifest_path.is_file():
        issues.append("analysis manifest missing; input identity cannot be checked")
        return {"compatible": False, "issues": issues, "incomplete": incomplete,
                "provenance": "unverified"}
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception as error:
        issues.append(f"analysis manifest unreadable: {error}")
        return {"compatible": False, "issues": issues, "incomplete": incomplete,
                "provenance": "unverified"}

    identity = {
        "run_label": str(system["system_id"]),
        "construct_start_residue": int(system["construct_start"]),
        "construct_end_residue": int(system["construct_end"]),
        "number_of_molecules": int(system["number_of_molecules"]),
    }
    for field, expected in identity.items():
        if manifest.get(field) != expected:
            issues.append(f"manifest {field}={manifest.get(field)!r}; expected {expected!r}")
    for field in ("pdb_path", "dcd_path"):
        expected = Path(system["pdb" if field == "pdb_path" else "dcd"]).name
        if Path(str(manifest.get(field, ""))).name != expected:
            issues.append(f"manifest {field} basename does not match selected input")
    for field, expected in {
        "cog_cluster_cutoff_A": expected_cluster_cutoff,
        "retained_frame_interval_ns": expected_frame_interval,
        "late_window_start_ns": expected_late_window,
    }.items():
        if manifest.get(field) != expected:
            issues.append(f"manifest {field} differs from requested setting")
    if require_inter or require_intra:
        if tuple(manifest.get("contact_cutoffs_A", ())) != tuple(expected_cutoffs):
            issues.append("manifest contact cutoffs differ from requested settings")
        if manifest.get("contact_primary_cutoff_A") != expected_primary_cutoff:
            issues.append("manifest primary contact cutoff differs from requested setting")
        if manifest.get("contact_population") != expected_contact_population:
            issues.append("manifest contact population differs from requested setting")
        if set(manifest.get("contact_site_exclusion_names", ())) != set(expected_contact_site_exclusions):
            issues.append("manifest contact-site exclusions differ from requested setting")
    if require_intra and manifest.get("intra_near_diagonal_mask") != expected_intra_mask:
        issues.append("manifest intramolecular display mask differs from requested setting")

    frames = np.asarray(manifest.get("analysis_frames", []), dtype=int)
    if frames.ndim != 1 or frames.size == 0 or np.any(frames < 0) or np.any(np.diff(frames) <= 0):
        issues.append("manifest analysis frames are invalid")
        return {"compatible": False, "issues": issues, "incomplete": incomplete,
                "provenance": "manifest and input names only"}
    excluded = set(exclude_core_cache_names)
    if excluded - CORE_CACHE_KEYS.keys():
        raise ValueError(f"Unknown excluded core caches: {sorted(excluded - CORE_CACHE_KEYS.keys())}")
    frame_count = len(frames)
    molecules = identity["number_of_molecules"]
    residues = identity["construct_end_residue"] - identity["construct_start_residue"] + 1
    cutoffs = len(expected_cutoffs)
    expected_shapes = {
        "pbc_molecule_cogs.npz": {"frames": (frame_count,), "cogs": (frame_count, molecules, 3),
                                   "box_dimensions": (frame_count, 6), "molecule_sites": ()},
        "cog_cluster_assignments.npz": {"frames": (frame_count,), "labels": (frame_count, molecules),
                                        "size_by_molecule": (frame_count, molecules)},
        "cluster_and_chain_rg.npz": {"frames": (frame_count,), "chain_rg": (frame_count, molecules)},
        "dssp_codes_step_1.npz": {"frames": (frame_count,), "codes": (molecules, frame_count, residues)},
        "inter_contact_frame_arrays.npz": {
            "frames": (frame_count,), "cutoffs": (cutoffs,),
            "pair_counts": (cutoffs, frame_count, residues, residues),
            "engaged_copy_counts": (cutoffs, frame_count, residues),
            "direct_pair_counts": (cutoffs, frame_count),
            "global_direct_pair_counts": (cutoffs, frame_count)},
        "intramolecular_contact_counts.npz": {
            "frames": (frame_count,), "cutoffs": (cutoffs,),
            "event_counts": (cutoffs, 3, residues, residues), "denominators": (3,)},
    }
    names = ["pbc_molecule_cogs.npz", "cog_cluster_assignments.npz",
             "cluster_and_chain_rg.npz"]
    if require_dssp:
        names.append("dssp_codes_step_1.npz")
    if require_inter:
        names.append("inter_contact_frame_arrays.npz")
    if require_intra:
        names.append("intramolecular_contact_counts.npz")
    if only_core_cache_names is not None:
        requested = set(only_core_cache_names)
        unknown = requested - CORE_CACHE_KEYS.keys()
        if unknown:
            raise ValueError(f"Unknown required core caches: {sorted(unknown)}")
        names = [name for name in names if name in requested]
    for name in names:
        if name in excluded:
            continue
        path = root / "cache" / name
        if not path.is_file():
            incomplete.append(f"cache/{name}")
            continue
        try:
            headers = _npz_headers(path)
            for key in CORE_CACHE_KEYS[name]:
                if key not in headers:
                    issues.append(f"cache/{name}: missing {key}")
                elif headers[key][0] != expected_shapes[name][key]:
                    issues.append(f"cache/{name}: {key} shape {headers[key][0]} differs")
            with np.load(path, allow_pickle=False) as data:
                if "frames" in data.files and not np.array_equal(data["frames"], frames):
                    issues.append(f"cache/{name}: frame selection differs")
                if "cutoffs" in data.files and not np.array_equal(data["cutoffs"], expected_cutoffs):
                    issues.append(f"cache/{name}: contact cutoffs differ")
        except Exception as error:
            issues.append(f"cache/{name} unreadable: {error}")
    return {"compatible": not issues and not incomplete,
            "issues": issues, "incomplete": incomplete,
            "provenance": "manifest, input basenames, settings and cache schemas; raw hashes unavailable",
            "frame_count": frame_count, "molecules": molecules, "residues": residues}
