# MYC molecular dynamics analysis

I originally developed this MYC molecular dynamics analysis for my Imperial College London MRes research. This repository presents the workflow as reusable Python modules and notebooks. I keep the research trajectories and saved analysis outputs separate from the software.

## What is here

- `src/myc_md/`: analysis calculations, cache checks, cross-construct summaries, quality-control figures, cached-output visualisation, and DBSCAN epsilon sensitivity. The Detailed figure cache reader, cross-construct table preparation, and LCP display helpers are separate from its plotting module.
- `notebooks/01_analysis_and_qc.ipynb`: choose a simulation, preview its analysis plan, run it, and save standard QC figures.
- `notebooks/02_visualisation.ipynb`: choose Overview or Detailed figures from existing analysis outputs. `all` selects the main choices in either collection; extra panels, including the CR1 case study, are optional.
- `notebooks/03_epsilon_sensitivity.ipynb`: preview or run the established DBSCAN epsilon sweep using saved molecule-centre coordinates.
- `run_direct.py`, `run_cross_construct.py`, `repair_core.py`, `repair_table.py`: direct analysis/reporting and selective repair.
- `tests/`: small tests that run without research data. `validation/test_saved_outputs.py` adds optional comparisons against existing research outputs; `validation/reports/` holds recorded pilot comparisons.
- `run/`: your local inputs and newly generated outputs. It starts with a short guide, not simulation data; new inputs and results in this folder are excluded from Git.

**No PDB/DCD trajectories or saved analysis outputs are included.** To run notebook 01, add a matching PDB/DCD pair under `run/`. Notebooks 02 and 03 need saved analysis outputs, either made by notebook 01 or supplied separately. See `run/README.md` for the folder layout.

I retain the established scientific parameters. In particular, I use **s = 8** for the short sliding windows and **s = 40** for MYC(1–350) in the LCP analysis. The confirmed construct is MYC(231–300). For epsilon sensitivity, I use 40, 45, 50, 55 and 60 Å, `min_samples = 1`, and frames from 350 ns onward. See `docs/SCIENTIFIC_PARAMETERS.md` for the recorded dataset values.

## Install

Use Conda or Mamba from this folder. Start Jupyter from this repository folder or its `notebooks/` subfolder so the notebooks select this installation:

```sh
conda env create -f environment.yml
conda activate myc-md-analysis
python -m pip install --no-build-isolation --no-deps -e '.[notebooks]'
python -m pip check
python -m unittest discover -s tests -v
```

The environment file creates `myc-md-analysis` with Python 3.12.13 and MDAnalysis 2.10.0, along with the other scientific packages. MDAnalysis is a Python library, not a Python version or a required environment name. The install command uses the build tools supplied by Conda. A fresh environment creation, package installation, `pip check`, and the portable tests passed on macOS arm64 on 3 December 2026. The package metadata gives compatible version ranges. An exact cross-platform lock file has not yet been produced.

## Analyse a simulation

Create a work folder under `run/` and place one matching PDB and DCD pair in it. Filenames must contain the construct range, for example `1-70`, and there must be exactly one matching pair for the requested construct. Copying an already analysed output folder into this work folder is optional when you want to reuse its valid caches. Older caches are checked rather than rejected for age.

```sh
mkdir -p run/my_trial
python run_direct.py --working-dir run/my_trial --system MYC_1-70
python run_direct.py --working-dir run/my_trial --system MYC_1-70 --execute
```

The first command writes a reviewable plan. The second runs that same plan if the inputs have not changed. Repeat it to reuse a complete saved analysis. For another construct, use its exact `MYC_start-end` ID. The direct runner currently requires one unique PDB and DCD pair per construct in a work folder; independent replicate IDs are a separate future feature.

Open `notebooks/01_analysis_and_qc.ipynb` for the same workflow through a notebook. First create `WORKING_DIR` under this repository's `run/` folder and put one matching PDB/DCD pair there; the public repository does not contain trajectory files. Set `SYSTEM_IDS` to the construct IDs you want. Preview with `EXECUTE = False` before setting it to `True`. It saves standard QC figures automatically after execution. If the input folder is missing, the notebook now explains what to add and its summary cell does not show a second, unrelated error.

To rebuild exactly one missing or damaged result, set `TARGET` in notebook 01 to a supported `cache/<file>.npz` or `tables/<file>.csv`. The repair checks dependent caches and saved witness tables before replacing a target. It blocks ambiguous or contradictory inputs.

## Cross-construct reports and figures

When the intended collection of per-system outputs exists, make the report tables. Cross-construct figures generally need multiple constructs; a single simulation is enough for analysis and standard QC but may not supply all panels:

```sh
python run_cross_construct.py --working-dir run/my_trial --output-dir run/my_trial/cross_construct_reports
python run_cross_construct.py --working-dir run/my_trial --output-dir run/my_trial/cross_construct_reports --execute
```

Then open `notebooks/02_visualisation.ipynb`. It looks for nearby saved analysis results and asks for their folder if it cannot find them. Choose **Overview** for cross-construct summary figures and appendix pages, or **Detailed** for construct-specific panels, sequence maps and supplements. Type choices at the prompts or fill in the selection variables for a repeatable run. The notebook reads saved tables and caches; it does not reopen trajectories. New figures go into a fresh timestamped folder under this repository’s `run/` directory. Saved results are never overwritten.

Each time you run the figure-generating cell, it creates another dated folder to preserve earlier exports. Overview `all` selects five main figures; each is saved as a PNG and a PDF, with one JSON run record, so that selection creates 11 files. The two image formats show the same figure: PNG is convenient for viewing and PDF for editing or publication. The JSON records which sources and choices produced the files. Running the optional custom figure similarly creates one separate folder containing its PNG, PDF and JSON record. Repeating the cell with the same choices produces another copy; answer **no** at the custom prompt when you do not need it. Set `CUSTOM_SAVE_PDF = False` if you only need the custom PNG.

The notebook also has an optional **Make your own presentation panel** section. Answer **yes** at its final prompt to draw an editable figure, or set `MAKE_CUSTOM_FIGURE` to `True` or `False` to skip that prompt. Its example compares MYC(61–130) and MYC(91–160) contact occupancy using their existing saved per-simulation tables, so it works after either figure collection. Change the panel list, colours, titles, axis labels, plot type, columns, or figure size in that notebook cell. The custom figure gets a separate output folder and a record of its input tables and choices. The validated default figures stay available exactly as before; the custom example does not recalculate the scientific data.

For Detailed figures, `all` draws the six main panel choices. Type optional names separately, such as `cr1-case-study`, `lcp-landscape`, or `supplementary`. For Overview figures, `all` draws the five main choices; choose appendix pages separately. The optional CR1 panel uses an empty list of exact experimental residue markers; edit that list if you have residue annotations to show.

For molecular frame illustrations, use VMD and Inkscape. For the supplied topology, VMD treated each molecule as a fragment: choose **Graphics → Representations → Coloring Method → Fragment** to colour the molecules. Confirm fragment assignment on any new topology, select and render frames in VMD, then annotate or assemble them in Inkscape. The generated Sequence map is a different figure.

## Epsilon sensitivity

Open `notebooks/03_epsilon_sensitivity.ipynb`. It finds nearby saved analysis caches automatically; set `SAVED_RESULTS_FOLDER` if yours are elsewhere. `WORKING_DIR` controls where new outputs go under this repository's `run/` folder and need not be the folder used by notebook 01. Choose `all` or a comma-separated set of construct IDs, and preview with `EXECUTE = False`. Set it to `True` only when you want a new output folder. It recomputes the established clustering sweep from saved PBC molecule-centre caches, without rereading PDB or DCD files.

The historical sensitivity report covered 11 constructs. A current all-construct run includes MYC(231–300) as a twelfth, so full-set plots and rankings can differ even though the shared 11 constructs match the saved numerical results.

## Validation and limits

Validation compared a fresh MYC(1–70) analysis with saved caches, checked MYC(1–350) against saved and selected raw inputs, compared presentation figures and tables, and checked epsilon sensitivity on the 11 constructs common to the historical report. The comparison records are in `validation/reports/`; they refer to research-workspace paths and are evidence, not portable example inputs. For optional saved-data checks, set `MYC_MD_RESEARCH_ROOT` to the folder containing your `MYC-MD_Batch_analysis` research folder and `MYC_MD_CACHE_ROOT` to a copied per-system cache collection, then run `python -m unittest discover -s validation -v`. These checks skip when the paths are unset.

The 01, 02, and 03 notebooks and Python modules provide the current workflow. Real Jupyter kernel runs passed for all three current notebooks. The long Detailed panel plotting code can be split further without changing the validated default figures. Independent replicate simulations and between-replicate statistics are planned separately.

## Planned work

I plan to add support for independently generated repeat simulations. Each repeat will have its own identity, analysis outputs, and caches. I then plan to add summaries and statistical comparisons across repeats, choosing an appropriate summary for each analysis measure. This is future work; the current release analyses one simulation per construct at a time.

Software is licensed under MIT; see `LICENSE`. Research data and source research materials are separate from this software license.
