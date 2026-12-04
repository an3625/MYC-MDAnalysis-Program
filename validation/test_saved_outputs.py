"""Optional read-only comparisons against the original research workspace.

Set MYC_MD_RESEARCH_ROOT to the folder containing MYC-MD_Batch_analysis and
MYC_MD_CACHE_ROOT to the copied per-system cache collection. When these are
absent, the comparisons are skipped; no original file is written.
"""

import os
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from myc_md.lcp import check_lcp_cache
from myc_md.presentation_2_0 import render_presentation
from myc_md.sensitivity import run_sensitivity

RESEARCH_ROOT = Path(os.environ.get('MYC_MD_RESEARCH_ROOT', '')).expanduser() if os.environ.get('MYC_MD_RESEARCH_ROOT') else None
CACHE_ROOT = Path(os.environ.get('MYC_MD_CACHE_ROOT', '')).expanduser() if os.environ.get('MYC_MD_CACHE_ROOT') else None


class SavedOutputChecks(unittest.TestCase):
    def setUp(self):
        if RESEARCH_ROOT is None or CACHE_ROOT is None:
            self.skipTest('Set MYC_MD_RESEARCH_ROOT and MYC_MD_CACHE_ROOT for saved-output checks')
        if not CACHE_ROOT.is_dir():
            self.skipTest(f'Cache root not found: {CACHE_ROOT}')

    def test_lcp_separations_on_all_cached_constructs(self):
        systems = sorted(p for p in CACHE_ROOT.glob('MYC_*') if p.is_dir())
        self.assertTrue(systems)
        for root in systems:
            manifest = root / 'analysis_manifest.json'
            if not manifest.is_file():
                continue
            import json
            record = json.loads(manifest.read_text())
            start, end = record['construct_start_residue'], record['construct_end_residue']
            separation = 40 if (start, end) == (1, 350) else 8
            lcp = root / f'cache/lcp_ca_separation_{separation}.npz'
            self.assertTrue(lcp.is_file(), f'{root.name}: missing LCP cache')
            frames = np.asarray(record['analysis_frames'])
            molecules = int(record['number_of_molecules'])
            valid, reason = check_lcp_cache(lcp, frames, molecules, end - start + 1 - separation, separation)
            self.assertTrue(valid, f'{root.name}: {reason}')

    def test_one_construct_epsilon_values_match_saved_report(self):
        saved = (RESEARCH_ROOT / 'MYC-MD_Batch_analysis'
                 / 'Multi_frame_analysis_2.1_epsilon_sensitivity_outputs/tables')
        if not saved.is_dir():
            self.skipTest('Historical epsilon tables unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'epsilon'
            run_sensitivity(CACHE_ROOT, out, ('MYC_1-70',))
            for name in ('epsilon_sensitivity_per_frame.csv',
                         'epsilon_sensitivity_late_summary.csv'):
                actual = pd.read_csv(out / 'tables' / name)
                expected = pd.read_csv(saved / name)
                expected = expected[expected['Construct'] == 'MYC_1-70'].reset_index(drop=True)
                self.assertTrue(actual.equals(expected), name)

    def test_assembly_panel_matches_saved_image(self):
        name = 'Figure_1_sequence_dependent_assembly.png'
        saved = (RESEARCH_ROOT / 'MYC-MD_Batch_analysis'
                 / 'Multi_frame_analysis_2.0_thesis_presentation_outputs/figures' / name)
        if not saved.is_file():
            self.skipTest('Historical assembly image unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'presentation'
            render_presentation(CACHE_ROOT, out, ('assembly',))
            actual = out / 'figures' / name
            digest = lambda path: hashlib.sha256(path.read_bytes()).digest()
            self.assertEqual(digest(actual), digest(saved))


if __name__ == '__main__':
    unittest.main()
