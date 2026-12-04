# Validation record — 3 December 2026

## Scope and preservation

Development and validation were performed in a separate copy of the original research project. This repository contains the analysis modules, three current notebooks, portable tests, optional saved-output checks, and comparison records. It contains no PDB, DCD or NPZ research data. The original-file inventory found zero size or modification-time changes among 3,119 research files.

Original notebooks and validated data remain in the separate research workspace. Some pilot records refer to that workspace; the raw data and full pilot harness are not distributed here.

## Checks performed

- A fresh macOS arm64 Conda environment was created from `environment.yml`, then the package installed with the README command. `pip check`, imports and all six portable tests passed. Earlier editable and wheel installations in separate environments also passed using pre-existing scientific dependencies. This is not an exact cross-platform lock-file check.
- Six data-free package checks passed: figure menu choices, s=8/s=40 LCP geometry with minimum-image periodic handling, periodic DBSCAN clustering, cache-root precedence, historical LCP presentation column handling, and saved-result collection discovery.
- Three optional saved-output checks passed against the supplied research files: all 12 existing LCP caches accepted their required s values, MYC(1–70) epsilon sensitivity matched its historical per-frame and late-summary tables, and the Detailed assembly PNG matched its saved image byte for byte. Selected comparison records are included under `validation/reports/`; the full pilot record remains in the separate research workspace.
- `run_direct.py` previewed MYC(1–70) from one matching PDB/DCD pair without running calculations. The Detailed renderer made its assembly panel from saved caches; its PNG matched the validated reference byte for byte. The presentation cache extraction has an exact-output comparison record in `validation/reports/presentation_cache_extraction.json`.
- All three current notebooks ran through real Jupyter kernels on 3 December using fixed selections: notebook 01 previewed MYC(1–70), notebook 02 generated both presentation assembly styles, and notebook 03 generated MYC(1–70) epsilon outputs. Both assembly images matched saved originals byte for byte; the sensitivity tables matched the historical values (205 per-frame and five late-summary rows). I subsequently tried the notebook prompts and reported setup issues that were corrected and retested.
- The optional CR1 case-study panel was generated separately from saved caches and visually inspected. I approved this drawing on 3 December 2026. Its earlier saved candidate has a different source state; the new image is the approved development version.

## Notebook interfaces

The notebooks find this repository's root when started from it or its `notebooks/` subfolder. Notebook 01 uses a work folder under `run/` with a matching PDB/DCD pair. Notebooks 02 and 03 can discover nearby saved results or accept an explicit source folder, and write new outputs under `run/`. The README explains preview, figure choices, saved reports, and manual VMD/Inkscape molecular-frame rendering.

A full cross-construct presentation needs the intended collection of per-system analysis outputs. A single-system folder is enough for analysis, standard QC, and single-system epsilon sensitivity, but may not supply every cross-construct panel. The current runner identifies one pair per construct, not independent repeat IDs.

## Limits and later work

Cached-output discovery/loading, cross-construct table preparation, and LCP presentation handling are separate modules. The remaining Detailed panel plotting code is long because distinct validated styles are preserved; all 77 comparable main/optional PNG and CSV files plus the approved CR1 PNG remained byte-identical after extraction. Further code division should recheck this parity. Independent repeat identities and between-repeat statistics are a later extension.

## Editable notebook plotting check — 3 December 2026

`02_visualisation.ipynb` contains an optional custom plotting area. A user walkthrough revealed that its original example depended on a cross-construct table produced only by Detailed. Its example now reads the two existing per-simulation contact tables directly, so Overview or Detailed can precede it. A real Jupyter run of Overview followed by custom plotting drew two panels (70 values each) and wrote a separate PNG, PDF and source/choice record. The custom PNG matched the earlier Detailed-based example byte for byte. The final cell now prompts yes or no unless the notebook setting is explicitly True or False. No original research file changed.

My first notebook 03 walkthrough found an empty cache list because that notebook looked only inside a new trial folder. A shared, non-scientific source-discovery helper now finds the existing 12-cache collection for notebook 03 and the existing result collection for notebook 02. Notebook 03 previewed MYC(1–70) in a real Jupyter kernel with `EXECUTE = False`; selecting `all` in an in-process preview listed all 12 without recalculation. The six portable tests include empty, single, and multiple collection discovery cases. The established epsilon settings and numerical calculation were unchanged.

## Figure menu and source discovery — 3 December 2026

The visualisation notebook shows Overview and Detailed figure collections. It found all 12 supplied per-system saved outputs and the existing cross-construct report without an input-path edit. Both collections ran through a real Jupyter kernel; each assembly PNG matched its historical saved image byte for byte. The typed prompts for each collection also passed in-process. All generated figures went to new folders under the candidate `run/`; the original research outputs were not changed.
