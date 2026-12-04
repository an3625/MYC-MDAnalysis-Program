# Local inputs and results

This folder starts without simulation inputs or analysis results. The software repository does not include PDB/DCD trajectories or saved analysis caches.

To analyse a simulation, create `run/my_trial/` and place one matching PDB and DCD pair in it, for example files whose names both contain `1-70` for MYC(1–70). Set `WORKING_DIR` and `SYSTEM_IDS` in `notebooks/01_analysis_and_qc.ipynb`. Preview with `EXECUTE = False` before choosing to calculate with `EXECUTE = True`.

Notebook 01 writes analysis results inside your working folder. Notebooks 02 and 03 can then read those saved results, or another saved-results collection that you select. Cross-construct Overview figures need the relevant collection of per-system outputs and report tables.

Your input files, caches and generated figures under `run/` are ignored by Git. Keep this guide when sharing the software; add your own research data only under a license and sharing plan appropriate to that data.
