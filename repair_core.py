"""Preview and safely rebuild one selected core cache with Python modules."""

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from myc_md.artifacts import audit_core_cache
from myc_md.core_targets import CORE_REPAIR_CONTRACTS, check_core_target
from myc_md.direct_core import CORE_DEPENDENCIES, rebuild_core_cache, rebuild_witness_tables
from myc_md.direct_tables import CLUSTER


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
            / f"core_repair_plan_{system_id}_{safe_name}.json")


def _system_from_manifest(working_dir: Path, system_id: str, manifest: dict) -> dict:
    return {
        "system_id": system_id,
        "construct_start": manifest["construct_start_residue"],
        "construct_end": manifest["construct_end_residue"],
        "number_of_molecules": manifest["number_of_molecules"],
        "pdb": working_dir / Path(manifest["pdb_path"]).name,
        "dcd": working_dir / Path(manifest["dcd_path"]).name,
    }


def detect_damaged_core_targets(working_dir: Path, system_id: str) -> list[dict]:
    """Deep-check the six core caches for a selected saved system.

    An absent output root has no caches to repair and follows the normal new
    system path. Malformed saved manifests stop this preflight.
    """
    root = Path(working_dir) / "Multi_frame_analysis_1.8_batch_outputs" / system_id
    manifest_path = root / "analysis_manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["analysis_frames"]
    molecules = int(manifest["number_of_molecules"])
    residues = int(manifest["construct_end_residue"] - manifest["construct_start_residue"] + 1)
    cutoffs = tuple(manifest["contact_cutoffs_A"])
    damaged = []
    for target in CORE_REPAIR_CONTRACTS:
        valid, reason = check_core_target(root / target, target, frames=frames,
                                          molecules=molecules, residues=residues,
                                          cutoffs=cutoffs)
        if not valid:
            damaged.append({"target": target, "reason": reason})
    return damaged


def make_plan(working_dir: Path, system_id: str, target: str) -> dict:
    if target not in CORE_REPAIR_CONTRACTS:
        raise ValueError(f"Unsupported core target {target!r}; choose one of {sorted(CORE_REPAIR_CONTRACTS)}")
    root = working_dir / "Multi_frame_analysis_1.8_batch_outputs" / system_id
    manifest_path = root / "analysis_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Core repair needs an existing system manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    system = _system_from_manifest(working_dir, system_id, manifest)
    needs_raw = target != CLUSTER
    if needs_raw:
        for kind in ("pdb", "dcd"):
            if not Path(system[kind]).is_file():
                raise FileNotFoundError(f"Selected raw {kind.upper()} input is missing from isolated working directory")

    name = Path(target).name
    dependencies = CORE_DEPENDENCIES[target]
    audit = audit_core_cache(root, system,
                             only_core_cache_names=[Path(path).name for path in dependencies])
    dependency_issues = []
    for dependency in dependencies:
        valid_dependency, explanation = check_core_target(
            root / dependency, dependency, frames=manifest["analysis_frames"],
            molecules=int(system["number_of_molecules"]),
            residues=int(system["construct_end"] - system["construct_start"] + 1),
            cutoffs=tuple(manifest["contact_cutoffs_A"]),
        )
        if not valid_dependency:
            dependency_issues.append(f"{dependency}: {explanation}")
    frames = manifest["analysis_frames"]
    valid, reason = check_core_target(
        root / target, target, frames=frames,
        molecules=int(system["number_of_molecules"]),
        residues=int(system["construct_end"] - system["construct_start"] + 1),
        cutoffs=tuple(manifest["contact_cutoffs_A"]),
    )
    witnesses = CORE_REPAIR_CONTRACTS[target]["witnesses"]
    missing_witnesses = [name for name in witnesses if not (root / name).is_file()]
    if not audit["compatible"] or missing_witnesses or dependency_issues:
        action = "blocked"
        explanation = "; ".join(audit["issues"] + audit["incomplete"] + dependency_issues
                                + [f"missing witness: {name}" for name in missing_witnesses])
    elif valid:
        action, explanation = "reuse core target", reason
    else:
        action, explanation = "repair core cache", reason
    other_cache_stats = {}
    for dependency in dependencies:
        path = root / dependency
        if path.is_file():
            stat = path.stat()
            other_cache_stats[path.name] = [stat.st_size, stat.st_mtime_ns]
    raw_stats = {}
    if needs_raw:
        for kind in ("pdb", "dcd"):
            stat = Path(system[kind]).stat()
            raw_stats[kind] = [stat.st_size, stat.st_mtime_ns]
    return {
        "system_id": system_id, "target": target, "action": action,
        "reason": explanation, "output_root": str(root.resolve()),
        "target_sha256": _digest(root / target),
        "manifest_sha256": _digest(manifest_path),
        "witness_sha256": {name: _digest(root / name) for name in witnesses},
        "other_cache_stats": other_cache_stats, "raw_stats": raw_stats,
        "engine": "direct Python modules",
        "writer_cell": CORE_REPAIR_CONTRACTS[target]["writer_cell"],
        "core_audit_excluding_target": audit,
    }


def _compare_witness(original: Path, generated: Path) -> tuple[bool, str]:
    try:
        left, right = pd.read_csv(original), pd.read_csv(generated)
    except Exception as error:
        return False, f"unreadable witness: {type(error).__name__}: {error}"
    if list(left) != list(right) or left.shape != right.shape:
        return False, "columns or row count differ"
    for column in left:
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.allclose(a.to_numpy(float), b.to_numpy(float),
                               atol=1e-12, rtol=0, equal_nan=True):
                return False, f"numerical values differ in {column}"
        elif not a.fillna("<NA>").astype(str).equals(b.fillna("<NA>").astype(str)):
            return False, f"text values differ in {column}"
    return True, "matches saved witness within 1e-12"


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
        raise FileNotFoundError("Preview this core target before --execute")
    approved = json.loads(plan_path.read_text())
    for key in ("system_id", "target", "action", "output_root", "target_sha256",
                "manifest_sha256", "witness_sha256", "other_cache_stats", "raw_stats", "engine"):
        if current[key] != approved[key]:
            raise RuntimeError(f"Core repair plan changed ({key}); preview again")
    if current["action"] == "blocked":
        raise RuntimeError(current["reason"])
    if current["action"] == "reuse core target":
        return {"mode": "execute", "action": "reused valid core target", "target": target}

    root = Path(current["output_root"])
    manifest = json.loads((root / "analysis_manifest.json").read_text())
    system = _system_from_manifest(working_dir, system_id, manifest)
    scratch = working_dir / "repair_runs" / f"{system_id}_{Path(target).stem}_{uuid.uuid4().hex[:10]}"
    scratch.mkdir(parents=True)
    scratch_output = scratch / "outputs" / system_id
    shutil.copytree(root, scratch_output)
    (scratch_output / target).unlink(missing_ok=True)
    rebuild_core_cache(scratch_output, manifest, target,
                       Path(system["pdb"]) if target != CLUSTER else None,
                       Path(system["dcd"]) if target != CLUSTER else None)
    rebuild_witness_tables(scratch_output, manifest, target,
                           CORE_REPAIR_CONTRACTS[target]["witnesses"])
    generated = scratch_output / target
    valid, reason = check_core_target(
        generated, target, frames=manifest["analysis_frames"],
        molecules=int(system["number_of_molecules"]),
        residues=int(system["construct_end"] - system["construct_start"] + 1),
        cutoffs=tuple(manifest["contact_cutoffs_A"]),
    )
    if not valid:
        raise RuntimeError(f"Direct modules did not generate a valid core cache: {reason}")
    witness_checks = {}
    for name in CORE_REPAIR_CONTRACTS[target]["witnesses"]:
        equal, explanation = _compare_witness(root / name, scratch_output / name)
        witness_checks[name] = explanation
        if not equal:
            raise RuntimeError(f"Rebuilt cache differs from saved witness {name}: {explanation}; scratch: {scratch}")

    # The long replay may overlap another process; reject any changed inputs.
    latest = make_plan(working_dir, system_id, target)
    for key in ("target_sha256", "manifest_sha256", "witness_sha256",
                "other_cache_stats", "raw_stats"):
        if latest[key] != current[key]:
            raise RuntimeError(f"Core inputs changed during repair ({key}); scratch: {scratch}")
    destination = root / target
    pending = destination.with_name(destination.name + f".pending_{uuid.uuid4().hex[:8]}")
    try:
        shutil.copy2(generated, pending)
        pending_valid, reason = check_core_target(
            pending, target, frames=manifest["analysis_frames"],
            molecules=int(system["number_of_molecules"]),
            residues=int(system["construct_end"] - system["construct_start"] + 1),
            cutoffs=tuple(manifest["contact_cutoffs_A"]),
        )
        if not pending_valid:
            raise RuntimeError(f"Copied core cache failed validation: {reason}")
        os.replace(pending, destination)
    finally:
        if pending.exists():
            pending.unlink()
    result = {"mode": "execute", "action": "repaired core cache",
              "target": str(destination), "scratch": str(scratch),
              "generated_sha256": _digest(destination), "witness_checks": witness_checks,
              "engine": "direct Python modules"}
    (scratch / "core_repair_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
