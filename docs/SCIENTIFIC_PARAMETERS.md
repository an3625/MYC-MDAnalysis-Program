# Scientific parameters and dataset records

I use the values below to describe the saved MYC analysis dataset. They are supported by the supplied trajectories, analysis manifests, tables, and numerical caches. The scientific calculations in this repository retain these established settings.

| Item | Recorded value | Supporting record |
|---|---|---|
| Compact-region construct | **MYC(231–300), 70 residues** | Matching PDB/DCD, analysis manifest, and biological sequence |
| LCP separation for 70-residue constructs | **s = 8** | Eleven saved short-construct LCP caches |
| LCP separation for MYC(1–350) | **s = 40** | Saved full-length LCP cache |
| MYC(1–350) analyzed trajectory | **174 frames, indices 0–173, through 3027.5 ns** | Raw DCD and saved frame list |
| MYC(71–140) analyzed trajectory | **50 frames, indices 0–49, through 857.5 ns** | Raw DCD and saved frame list |

The analysis time axis uses `frame index × 17.5 ns`. “Through” refers to this represented time axis, starting at frame zero; it does not independently establish the production duration of a simulation.

## Recorded software versions for the saved analysis

| Package | Version |
|---|---:|
| Python | 3.12.13 |
| NumPy | 2.4.6 |
| pandas | 2.3.3 |
| Matplotlib | 3.11.0 |
| MDAnalysis | 2.10.0 |
| scikit-learn | 1.9.0 |

These versions are recorded in the saved analysis manifests and software-version tables. A specific figure should be described using its own provenance when available.
