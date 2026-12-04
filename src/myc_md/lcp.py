"""LCP mathematics and cache checks shared by copied MYC notebooks.

The distance kernel retains the original NumPy operation order and float32
assignment. Frame selection, box fallback, output policy and CSV formatting
remain the caller's responsibilities.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def final_cluster_profiles(lcp_distances: np.ndarray,
                           tracked_final_cluster_molecule_sets,
                           lcp_start_positions: np.ndarray,
                           lcp_end_positions: np.ndarray
                           ) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Unchanged median LCP profile for each tracked final cluster."""
    profiles = []
    lcp_final_cluster_records = []
    for rank, member_set in enumerate(tracked_final_cluster_molecule_sets, start=1):
        members = np.asarray(sorted(member_set), dtype=int)
        selected = lcp_distances[:, members, :]
        median_profile = np.median(selected.reshape(-1, selected.shape[-1]), axis=0)
        profiles.append(median_profile)
        for local_index, start_position in enumerate(lcp_start_positions):
            lcp_final_cluster_records.append({
                "Final cluster rank": rank,
                "Final cluster size": len(members),
                "Start residue": int(start_position),
                "End residue": int(lcp_end_positions[local_index]),
                "Median LCP distance (Å)": float(median_profile[local_index]),
            })
    return profiles, pd.DataFrame(lcp_final_cluster_records)


def lcp_summary(lcp_distances: np.ndarray, lcp_sequence_separation: int,
                number_of_analysis_frames: int, number_of_molecules: int,
                number_of_start_positions: int) -> pd.DataFrame:
    """Worker cell 21's six-item LCP run summary."""
    return pd.DataFrame({
        "Property": [
            "Sequence separation", "Start positions", "Frames", "Molecules",
            "Available traces", "Overall median distance (Å)",
        ],
        "Value": [
            lcp_sequence_separation, number_of_start_positions,
            number_of_analysis_frames, number_of_molecules,
            number_of_analysis_frames * number_of_molecules,
            float(np.median(lcp_distances)),
        ],
    })


def calculate_lcp_frame(ca_positions, sequence_separation: int, box_lengths,
                        use_periodic_boundaries: bool = True) -> np.ndarray:
    """Return (molecules, residue starts) minimum-image CA distances.

    Input CA sites are ordered (molecule, biological residue, xyz). The
    orthorhombic MIC and round convention are exactly those of notebook 1.8.
    """
    positions = np.asarray(ca_positions, dtype=float)
    separation = int(sequence_separation)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("CA positions must have shape (molecules, residues, 3).")
    if not 1 <= separation < positions.shape[1]:
        raise ValueError("LCP separation must be between 1 and residue count minus 1.")
    lengths = np.asarray(box_lengths, dtype=float)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("LCP requires three positive, finite box lengths.")
    displacement = positions[:, separation:, :] - positions[:, :-separation, :]
    if use_periodic_boundaries:
        displacement = displacement - lengths * np.round(displacement / lengths)
    return np.linalg.norm(displacement, axis=2).astype(np.float32)


def ca_indices_from_universe(universe, number_of_molecules: int,
                             construct_length: int) -> np.ndarray:
    """Map one CA per uncapped biological residue and copy in topology order."""
    molecules = int(number_of_molecules)
    length = int(construct_length)
    if molecules < 1 or length < 2:
        raise ValueError("Molecule count and construct length must be positive.")
    if universe.residues.n_residues % molecules:
        raise ValueError("Topology residue count is not divisible by molecule count.")
    residues_per_molecule = universe.residues.n_residues // molecules
    indices = np.empty((molecules, length), dtype=np.int64)
    reference_sequence = None
    for molecule_index in range(molecules):
        first = molecule_index * residues_per_molecule
        residues = universe.residues[first:first + residues_per_molecule]
        biological = residues[np.asarray([
            name not in {"AMN", "CBX"} for name in residues.resnames
        ], dtype=bool)]
        if len(biological) != length:
            raise ValueError(
                f"Molecule {molecule_index + 1}: expected {length} biological residues, "
                f"found {len(biological)}."
            )
        sequence = tuple(biological.resnames)
        if reference_sequence is None:
            reference_sequence = sequence
        elif sequence != reference_sequence:
            raise ValueError(f"Molecule {molecule_index + 1} has a different sequence.")
        for local_residue_index, residue in enumerate(biological):
            ca = residue.atoms.select_atoms("name CA")
            if len(ca) != 1:
                raise ValueError(
                    f"Molecule {molecule_index + 1}, residue {local_residue_index+1}: "
                    f"expected exactly one CA site, found {len(ca)}."
                )
            indices[molecule_index, local_residue_index] = int(ca.indices[0])
    return indices


def check_lcp_cache(cache_path: Path, frames: np.ndarray, molecules: int,
                    nstarts: int, separation: int) -> tuple[bool, str]:
    """Apply the integrated 1.9 compatibility check to an existing NPZ."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return False, "missing"
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            required = {"frames", "distances", "sequence_separation"}
            if not required.issubset(set(data.files)):
                return False, f"missing keys: {sorted(required - set(data.files))}"
            saved_frames = np.asarray(data["frames"], dtype=int)
            distances = np.asarray(data["distances"])
            saved_separation = int(np.asarray(data["sequence_separation"]).reshape(-1)[0])
        expected_shape = (len(frames), molecules, nstarts)
        if not np.array_equal(saved_frames, frames):
            return False, "frame selection differs from core analysis"
        if distances.shape != expected_shape:
            return False, f"array shape {distances.shape} != {expected_shape}"
        if saved_separation != separation:
            return False, f"stored s={saved_separation} != requested s={separation}"
        if not np.issubdtype(distances.dtype, np.number) or not np.all(np.isfinite(distances)):
            return False, "distance array is non-numeric or contains non-finite values"
        return True, "valid"
    except Exception as error:
        return False, f"cannot read NPZ: {error}"
