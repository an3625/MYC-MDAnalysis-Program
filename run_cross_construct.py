"""Preview, build or reuse 1.9 numerical reports without executing notebooks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path


PILOT = Path(__file__).resolve().parent
RUN_ROOT = PILOT / "run"
sys.path.insert(0, str(PILOT / "src"))

from myc_md.cross_construct import build_tables, load_bundles


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _input_digests(source: Path) -> dict[str, str]:
    files = sorted(path for path in source.rglob("*") if path.is_file()
                   and (path.name == "analysis_manifest.json"
                        or path.parent.name == "tables" and path.suffix in {".csv", ".npz"}))
    return {str(path.relative_to(source)): digest(path) for path in files}


def _plan(working_dir: Path, output_dir: Path) -> dict:
    source = working_dir / "Multi_frame_analysis_1.8_batch_outputs"
    if not source.is_dir():
        raise FileNotFoundError(source)
    systems = sorted(path.name for path in source.glob("MYC_*")
                     if (path / "analysis_manifest.json").is_file())
    if not systems:
        raise ValueError("No per-system analysis outputs found")
    inputs = _input_digests(source)
    if not output_dir.exists():
        action, reason = "build cross-construct reports", "no existing report directory"
    else:
        manifest_path = output_dir / "report_run.json"
        if not manifest_path.is_file():
            action, reason = "blocked", "existing reports lack provenance"
        else:
            manifest = json.loads(manifest_path.read_text())
            outputs = manifest.get("outputs", {})
            if manifest.get("inputs") == inputs and outputs and all(
                    (output_dir / name).is_file() and digest(output_dir / name) == checksum
                    for name, checksum in outputs.items()):
                action, reason = "reuse cross-construct reports", "inputs and reports unchanged"
            else:
                action, reason = "blocked", "existing reports or inputs changed; choose a new output directory"
    return {"action": action, "reason": reason, "systems": systems,
            "source_root": str(source), "output_root": str(output_dir),
            "input_digests": inputs}


def run(working_dir: Path, output_dir: Path, *, execute: bool) -> dict:
    working_dir = Path(working_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not working_dir.is_dir() or not working_dir.is_relative_to(RUN_ROOT.resolve()):
        raise ValueError("Working directory must exist in this repository's run directory")
    if not output_dir.is_relative_to(RUN_ROOT.resolve()):
        raise ValueError("Report output must remain in this repository's run directory")
    current = _plan(working_dir, output_dir)
    plan_path = working_dir / "cross_construct_plan.json"
    if not execute:
        plan_path.write_text(json.dumps(current, indent=2) + "\n")
        return {key: value for key, value in current.items() if key != "input_digests"}
    if not plan_path.is_file() or json.loads(plan_path.read_text()) != current:
        raise RuntimeError("Cross-construct plan or source files changed; preview again")
    if current["action"] == "blocked":
        raise RuntimeError(current["reason"])
    if current["action"] == "reuse cross-construct reports":
        return {"action": current["action"], "systems": current["systems"],
                "output_root": str(output_dir)}
    if output_dir.exists():
        raise FileExistsError(output_dir)
    scratch = working_dir / "direct_runs" / f"cross_construct_{uuid.uuid4().hex[:10]}"
    scratch.mkdir(parents=True)
    bundles = load_bundles(Path(current["source_root"]))
    tables = build_tables(bundles)
    for name, table in tables.items():
        table.to_csv(scratch / name, index=False)
    latest = _plan(working_dir, output_dir)
    if latest != current:
        raise RuntimeError(f"Source files changed during report generation; scratch: {scratch}")
    manifest = {
        "engine": "direct Python cross-construct modules",
        "systems": list(bundles), "inputs": current["input_digests"],
        "outputs": {name: digest(scratch / name) for name in sorted(tables)},
    }
    (scratch / "report_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(scratch, output_dir)
    return {"action": "built cross-construct reports", "systems": list(bundles),
            "output_root": str(output_dir), "tables": sorted(tables)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.working_dir, args.output_dir, execute=args.execute), indent=2))


if __name__ == "__main__":
    main()
