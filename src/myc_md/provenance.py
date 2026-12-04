"""Write the unchanged per-system manifest and output inventory."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _json_value(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)}")


def write_run_records(analysis_manifest: dict, software_versions: pd.DataFrame,
                      output_root: Path, figure_dir: Path, table_dir: Path,
                      cache_dir: Path) -> pd.DataFrame:
    """Keep 1.8 field order, JSON formatting, CSV columns and inventory order."""
    output_root = Path(output_root)
    with (output_root / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis_manifest, handle, indent=2, default=_json_value)
    software_versions.to_csv(output_root / "software_versions.csv", index=False)

    return write_output_inventory(output_root, figure_dir, table_dir, cache_dir)


def write_output_inventory(output_root: Path, figure_dir: Path, table_dir: Path,
                           cache_dir: Path) -> pd.DataFrame:
    """Refresh the 1.8 inventory after later derived outputs such as QC figures."""
    output_root = Path(output_root)

    run_output_inventory = []
    for folder in [Path(figure_dir), Path(table_dir), Path(cache_dir)]:
        for path in sorted(folder.glob("*")):
            if path.is_file():
                run_output_inventory.append({
                    "Category": folder.name,
                    "File": path.name,
                    "Size (bytes)": path.stat().st_size,
                })
    run_output_inventory_df = pd.DataFrame(run_output_inventory)
    run_output_inventory_df.to_csv(output_root / "output_inventory.csv", index=False)
    return run_output_inventory_df
