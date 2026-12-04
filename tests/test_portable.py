"""Checks that need no original trajectory or thesis output files."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from myc_md.lcp import calculate_lcp_frame
from myc_md.presentation_2_0 import MAIN_PANELS, parse_panel_selection
from myc_md.presentation_cache import CachedPresentationData
from myc_md.presentation_lcp import standardise_lcp_columns
from myc_md.sensitivity_core import pbc_distance_matrix, dbscan_cluster_metrics
from myc_md.source_folders import nearby_results_folders, normalise_results_folder
from myc_md.visualisation import parse_figure_selection


class PortableChecks(unittest.TestCase):
    def test_panel_choices(self):
        self.assertEqual(parse_panel_selection("all"), MAIN_PANELS)
        self.assertEqual(parse_panel_selection("assembly,cr1-case-study"),
                         ("assembly", "cr1-case-study"))
        with self.assertRaises(ValueError):
            parse_panel_selection("assembly,assembly")
        self.assertEqual(parse_figure_selection("1,4"), (1, 4))

    def test_lcp_periodic_boundary_and_separation(self):
        positions = np.zeros((1, 41, 3), dtype=float)
        positions[0, 0, 0] = 0.2
        positions[0, 8, 0] = 9.8
        positions[0, 40, 0] = 4.2
        box = np.array([10.0, 10.0, 10.0])
        short = calculate_lcp_frame(positions, 8, box)
        full = calculate_lcp_frame(positions, 40, box)
        self.assertEqual(short.shape, (1, 33))
        self.assertEqual(full.shape, (1, 1))
        self.assertAlmostEqual(float(short[0, 0]), 0.4, places=6)
        self.assertAlmostEqual(float(full[0, 0]), 4.0, places=6)

    def test_dbscan_periodic_boundary(self):
        points = np.array([[0.2, 0, 0], [9.8, 0, 0]])
        distances = pbc_distance_matrix(points, np.array([10.0, 10.0, 10.0]))
        clustered, largest, size, _ = dbscan_cluster_metrics(
            distances, eps_A=0.5, min_samples=1, number_of_molecules=2,
        )
        self.assertAlmostEqual(float(distances[0, 1]), 0.4)
        self.assertEqual((clustered, largest, size), (100.0, 100.0, 2))

    def test_presentation_cache_uses_first_existing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first/MYC_1-70"
            second = root / "second/MYC_1-70"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            (second / "matrix.npz").write_bytes(b"second")
            data = CachedPresentationData((first.parent, second.parent), "MYC_1-350")
            self.assertEqual(data.system_ids, ["MYC_1-70"])
            self.assertEqual(data.resolve_cached_file("MYC_1-70", "matrix.npz"),
                             (second / "matrix.npz").resolve())
            (first / "matrix.npz").write_bytes(b"first")
            self.assertEqual(data.resolve_cached_file("MYC_1-70", "matrix.npz"),
                             (first / "matrix.npz").resolve())
            self.assertEqual(data.audit(8, 40).iloc[0]["Residues"], "1-70")

    def test_saved_result_discovery_requires_caches_and_handles_multiple_collections(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary) / "development/repository_candidate"
            local = project / "run/Multi_frame_analysis_1.8_batch_outputs"
            research = project.parent.parent / "MYC-MD_Batch_analysis/Multi_frame_analysis_1.8_batch_outputs"
            marker = "cache/pbc_molecule_cogs.npz"
            local.mkdir(parents=True)
            self.assertEqual(nearby_results_folders(project, marker), [])
            first = local / "MYC_1-70/cache"
            first.mkdir(parents=True)
            (first / "pbc_molecule_cogs.npz").touch()
            self.assertEqual(nearby_results_folders(project, marker), [local.resolve()])
            second = research / "MYC_1-350/cache"
            second.mkdir(parents=True)
            (second / "pbc_molecule_cogs.npz").touch()
            self.assertEqual(nearby_results_folders(project, marker), [local.resolve(), research.resolve()])
            self.assertEqual(normalise_results_folder(research.parent, marker), research.resolve())

    def test_lcp_presentation_accepts_historical_column_names(self):
        table = pd.DataFrame({
            "Start residue": [92, 91], "Median distance": ["2.0", "1.0"],
            "Q1": ["1.5", "0.5"], "Q3": ["2.5", "1.5"],
        })
        result = standardise_lcp_columns(table)
        self.assertEqual(result["Residue position"].tolist(), [91, 92])
        self.assertEqual(result["Median LCP distance (Å)"].tolist(), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
