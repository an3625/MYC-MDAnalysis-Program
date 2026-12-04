"""Locate saved per-construct analysis results for notebook interfaces."""

from __future__ import annotations

from pathlib import Path

RESULTS_NAME = "Multi_frame_analysis_1.8_batch_outputs"


def normalise_results_folder(value: str | Path, marker: str) -> Path:
    """Accept either a results collection or its parent, requiring a saved marker."""
    folder = Path(value).expanduser().resolve()
    nested = folder / RESULTS_NAME
    if nested.is_dir():
        folder = nested
    if not folder.is_dir() or not any(folder.glob(f"MYC_*/{marker}")):
        raise ValueError(
            f"Choose a folder containing MYC_* results with {marker}, or its parent. "
            "Run 01_analysis_and_qc first if you have no saved analysis."
        )
    return folder


def nearby_results_folders(project: str | Path, marker: str) -> list[Path]:
    """Find nearby saved collections without choosing between multiple matches."""
    project = Path(project).resolve()
    nearby = [
        project / "run" / RESULTS_NAME,
        project.parent / "MYC-MD_Batch_analysis" / RESULTS_NAME,
        project.parent.parent / "MYC-MD_Batch_analysis" / RESULTS_NAME,
    ]
    nearby.extend((project / "run").glob(f"*/{RESULTS_NAME}"))
    matches: list[Path] = []
    for candidate in nearby:
        if candidate.is_dir() and any(candidate.glob(f"MYC_*/{marker}")):
            resolved = candidate.resolve()
            if resolved not in matches:
                matches.append(resolved)
    return matches
