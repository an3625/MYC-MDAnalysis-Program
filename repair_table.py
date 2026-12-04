"""Preview and selectively restore one derived table through Python modules."""

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from myc_md.artifacts import audit_core_cache
from myc_md.core_targets import check_core_target
from myc_md.direct_tables import TABLE_DEPENDENCIES, generate_table
from myc_md.targets import TABLE_CONTRACTS, check_target


def _digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _plan_path(working_dir: Path, system_id: str, target: str) -> Path:
    safe_name = target.replace("/", "__").replace(".", "_")
    return (working_dir / "Multi_frame_analysis_1.9_thesis_outputs/tables"
            / f"target_repair_plan_{system_id}_{safe_name}.json")


def make_plan(working_dir: Path, system_id: str, target: str) -> dict:
    if target not in TABLE_CONTRACTS:
        raise ValueError(f"Unsupported target {target!r}; choose one of {sorted(TABLE_CONTRACTS)}")
    root = working_dir / "Multi_frame_analysis_1.8_batch_outputs" / system_id
    manifest_path = root / "analysis_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Targeted table repair needs an existing system manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    system = {
        "system_id": system_id,
        "construct_start": manifest["construct_start_residue"],
        "construct_end": manifest["construct_end_residue"],
        "number_of_molecules": manifest["number_of_molecules"],
        "pdb": working_dir / Path(manifest["pdb_path"]).name,
        "dcd": working_dir / Path(manifest["dcd_path"]).name,
    }
    dependencies = TABLE_DEPENDENCIES[target]
    if target == "tables/biological_residue_mapping.csv" and not Path(system["pdb"]).is_file():
        raise FileNotFoundError("Selected PDB is needed to rebuild the biological-residue mapping")
    audit = audit_core_cache(root, system,
                             only_core_cache_names=[Path(name).name for name in dependencies])
    dependency_issues = []
    for dependency in dependencies:
        valid_cache, cache_reason = check_core_target(
            root / dependency, dependency, frames=manifest["analysis_frames"],
            molecules=int(system["number_of_molecules"]),
            residues=int(system["construct_end"] - system["construct_start"] + 1),
            cutoffs=tuple(manifest["contact_cutoffs_A"]),
        )
        if not valid_cache:
            dependency_issues.append(f"{dependency}: {cache_reason}")
    contract = TABLE_CONTRACTS[target]
    destination = root / target
    valid, reason = check_target(destination, target,
                                 frames=audit.get("frame_count", 0),
                                 molecules=system["number_of_molecules"],
                                 residues=system["construct_end"] - system["construct_start"] + 1,
                                 start=system["construct_start"])
    if not audit["compatible"] or dependency_issues:
        action = "blocked"
        explanation = "; ".join(audit["issues"] + audit["incomplete"] + dependency_issues)
    elif valid:
        action, explanation = "reuse target", reason
    else:
        action, explanation = "repair derived table", reason
    cache_stats = {}
    for dependency in dependencies:
        path = root / dependency
        if not path.is_file():
            continue
        stat = path.stat()
        cache_stats[path.name] = [stat.st_size, stat.st_mtime_ns]
    raw_stats = {}
    if target == "tables/biological_residue_mapping.csv":
        stat = Path(system["pdb"]).stat()
        raw_stats["pdb"] = [stat.st_size, stat.st_mtime_ns]
    return {
        "system_id": system_id, "target": target, "action": action,
        "reason": explanation, "output_root": str(root.resolve()),
        "target_sha256": _digest(destination),
        "manifest_sha256": _digest(manifest_path),
        "cache_stats": cache_stats, "raw_stats": raw_stats,
        "engine": "direct Python modules",
        "writer_cell": contract["writer_cell"],
        "core_audit": audit,
    }


def run(working_dir: Path, system_id: str, target: str, *, execute: bool,
        kernel: str = "python3") -> dict:
    working_dir = Path(working_dir).resolve()
    current = make_plan(working_dir, system_id, target)
    plan_path = _plan_path(working_dir, system_id, target)
    if not execute:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(current, indent=2) + "\n")
        return {"mode": "preview", "plan": str(plan_path),
                "action": current["action"], "reason": current["reason"]}
    if not plan_path.is_file():
        raise FileNotFoundError("Preview this target before --execute")
    approved = json.loads(plan_path.read_text())
    for key in ("system_id", "target", "action", "output_root", "target_sha256",
                "manifest_sha256", "cache_stats", "raw_stats", "engine"):
        if current[key] != approved[key]:
            raise RuntimeError(f"Target repair plan changed ({key}); preview again")
    if current["action"] == "blocked":
        raise RuntimeError(current["reason"])
    if current["action"] == "reuse target":
        return {"mode": "execute", "action": "reused valid target", "target": target}

    root = Path(current["output_root"])
    manifest = json.loads((root / "analysis_manifest.json").read_text())
    scratch = working_dir / "repair_runs" / f"{system_id}_{uuid.uuid4().hex[:10]}"
    scratch.mkdir(parents=True)
    generated = scratch / target
    generate_table(root, manifest, target, generated,
                   pdb_path=working_dir / Path(manifest["pdb_path"]).name)
    valid, reason = check_target(generated, target,
                                 frames=len(manifest["analysis_frames"]),
                                 molecules=int(manifest["number_of_molecules"]),
                                 residues=int(manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1),
                                 start=int(manifest["construct_start_residue"]))
    if not valid:
        raise RuntimeError(f"Direct module did not produce a valid target: {reason}")
    latest = make_plan(working_dir, system_id, target)
    for key in ("target_sha256", "manifest_sha256", "cache_stats", "raw_stats"):
        if latest[key] != current[key]:
            raise RuntimeError(f"Target inputs changed during repair ({key}); scratch: {scratch}")
    destination = root / target
    if destination.is_file():
        shutil.copy2(destination, scratch / (destination.name + ".before_repair"))
    pending = destination.with_name(destination.name + f".pending_{uuid.uuid4().hex[:8]}")
    try:
        shutil.copy2(generated, pending)
        pending_valid, pending_reason = check_target(
            pending, target, frames=len(manifest["analysis_frames"]),
            molecules=int(manifest["number_of_molecules"]),
            residues=int(manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1),
            start=int(manifest["construct_start_residue"]),
        )
        if not pending_valid:
            raise RuntimeError(f"Copied target failed validation: {pending_reason}")
        os.replace(pending, destination)
    finally:
        if pending.exists():
            pending.unlink()
    return {"mode": "execute", "action": "repaired derived table",
            "target": str(destination), "scratch": str(scratch),
            "generated_sha256": _digest(destination), "engine": "direct Python modules"}
