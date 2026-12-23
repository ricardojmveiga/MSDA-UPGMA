# Emergent Hierarchical Taxonomy in Self-Supervised Vision Transformer Embeddings: Evidence at the Scale of Thousands of Fish Species

Ricardo J. M. Veiga and João M. F. Rodrigues
NOVA LINCS & ISE, Universidade do Algarve, Portugal

This repository holds the code, configuration, taxonomy metadata and the small result files behind the paper. The image embeddings are deposited separately (see *Data*).

## Licence

The code is released under the MIT License (`LICENSE`; copyright Ricardo J. M. Veiga and João M. F. Rodrigues). The note at the end of `LICENSE` releases the summary result files and the taxonomy tables under CC-BY-4.0; the files with one entry per image follow the terms of the dataset each image comes from. The Zenodo record of the embeddings states its own licences.

## Data

The embeddings used by the pipeline are deposited on Zenodo, together with the list of image files behind the embedding rows and a copy of this repository: DOI [10.5281/zenodo.25326539](https://doi.org/10.5281/zenodo.25326539).

## What the pipeline does

The pipeline works on frozen DINOv3-7B [CLS] embeddings (4,096 dimensions, 512 × 512 px input, ℓ2-normalised) of the Ensemble Fishes Dataset (391,374 images, 2,540 species; Order 68 under Betancur-R or 62 under ECoF, Family 252, Genus 982, Species 2,540).

The paper names the method MSDA-UPGMA. It has two parts: OC-UPGMA builds the hierarchy, and MSDA estimates the cluster count of each level.

OC-UPGMA (overclustering followed by UPGMA) builds one dendrogram and cuts it at every taxonomic level:

1. MiniBatch K-Means overclusters the embeddings into K_micro = 5,000 micro-clusters (`n_init = 3`, batch 10,000; for `max_iter` see the notes after the reproduction map).
2. The micro-cluster centroids are ℓ2-normalised and joined by average linkage (UPGMA) on cosine distance.
3. The dendrogram is cut with `fcluster(..., criterion="maxclust")` at the cluster count given for each level (the count of the taxonomy, called oracle K in the paper, or the count estimated by MSDA), and each image inherits the label of its micro-cluster.

The recovered levels are scored against the taxonomy with flat metrics (NMI, ARI, FMI, B-Cubed F1 and others) and with hierarchy-aware metrics: INP (inter-level nesting purity), TCQ (taxonomic clustering quality), CPCC (cophenetic correlation), and DP / LP / VI (dendrogram purity, leaf purity, variation of information).

## MSDA

Multi-Scale Density Analysis (MSDA) estimates the cluster count of each level without labels (`scripts/python/msda_v10_data_driven.py`; the curves it reads are produced by `scripts/python/hadak_v10_0_1_clean_grid.py` and `scripts/python/generate_staircase_lean.py`).

1. The species count is set to the effective rank of the embedding matrix, K_sp = erank(Z) (2,646 for DINOv3-7B on this dataset). It is set, not searched.
2. MiniBatch K-Means is run on a log-spaced grid of K between 10 and 0.9 K_sp. Each partition is compared with the partition at K_sp, which gives two curves over K (the staircases): NMI and inter-level nesting purity (INP).
3. The curves are smoothed at five scales (σ = 1, 1.5, 2, 3, 5). Three sets of candidate positions are taken in log K: the inflections of the NMI curve, the peaks of its curvature, and the peaks of the drop of the INP curve.
4. The number of levels above the species level, L*, is the elbow of the K-means inertia of the NMI-inflection set.
5. The count of each level is the weighted geometric mean of the pooled candidates inside a window around the centre of that level. The window factor is m = exp(n_σ · h_ISJ), with h_ISJ the Improved Sheather-Jones bandwidth of the inflection set and n_σ = 5.

Two inputs depend on the labels, as the paper states: n_σ = 5 was chosen on this dataset against the class counts of the taxonomy, so the count errors reported at n_σ = 5 are in-sample (sweep: `results/source_runs/msda_results/nsigma_sensitivity_sweep_v2.json`), and K_micro = 5,000 is about twice the known species count.

The 25 runs (seeds 42, 123, 456, 789, 2024 and 100 to 119) are in `results/source_runs/msda_results/msda_v10_data_driven.json`; `make tab3` prints the median count of each level.

## Reproducing the tables and figures of the main text

The `Makefile` has one target per table or figure of the main text. Each target recomputes the item from the result files in this repository and needs no embeddings:

```bash
make tab1    # dataset statistics
make tab2    # MSDA-UPGMA at oracle K, 5 seeds
make tab3    # MSDA: medians of the discovered counts over the 25 runs
make tab4    # MSDA-UPGMA: Dasgupta cost and dendrogram purity, 5 seeds
make tab5    # BioCLIP-2, DINOv3-Large and DINOv3-7B, 5 seeds
make fig3    # backbone-scaling figure (needs matplotlib), written to build/
```

`make fig1` and `make fig2` print why these two figures are not rebuilt. The targets cover the rows of the proposed method; the rows of the other methods come from the files named in the reproduction map below. `reproduction_manifest.json` lists, for every item of the main text, the script that produced the result files from the embeddings, its inputs, its outputs, its seeds, and the run time where the run recorded one.

## Repository layout

| Folder or file | Content |
|---|---|
| `Makefile`, `scripts/reproduce.py`, `reproduction_manifest.json` | one target per table or figure of the main text; the manifest of scripts, inputs, outputs and seeds |
| `config/` | `experiment.yaml` (run constants), `paths.yaml` (path and device profiles), `manuscript_truth.yaml` (values the tests check) |
| `metadata/` | taxonomy tables (dual Order taxonomy), species order, species-name corrections, phylogenetic distance matrix, validation report |
| `scripts/python/` | pipeline scripts, embedding extraction, evaluation runs, and the K_micro result files (`v10_results/`) |
| `scripts/manuscript_evaluation/`, `scripts/metrics/` | metric implementations (INP, TCQ, kNN, ecological metrics) and the baseline metric files (`scripts/metrics/results/`) |
| `scripts/figures/`, `scripts/figures_archive/` | figure generators |
| `scripts/labels_and_tables/` | taxonomy pickle, ground-truth labels and multi-seed table builders |
| `results/latex_tables/` | LaTeX table fragments |
| `results/experimental_results/`, `results/manuscript_results/` | ablation and control results, shared ground-truth arrays |
| `results/source_runs/` | raw run outputs (MSDA runs, NMI/INP staircases, matched-backbone runs, monotonicity tests, executed sanity-check notebook) |
| `tests/` | regression tests (see `tests/README.md`) |

Absolute paths inside the scripts and result files are written with the placeholders `<CRESCO8_ROOT>`, `<HPC_STORE>`, `<HPC_SCRATCH>`, `<DATA_ROOT>` and `<USER>`; host names, job numbers, process numbers and time stamps of the runs are written as `<HOST>`, `<JOB>`, `<PID>` and `<TIMESTAMP>`. Map the path placeholders to your own data location before running a script, or use the portable layer (`scripts/python/bundle_paths.py`, `$MSDA_DATA_ROOT`).

The scripts were prepared for release after the runs: machine paths became placeholders, some files, folders and output names were renamed, and options for data outside the paper were removed. Comments, docstrings, printed messages and descriptive text fields (such as `paper`, `purpose` and `note`) of some scripts and result files were edited as well, two key names were changed (`table_2` in `config/manuscript_truth.yaml` and `summary` in the output of `scripts/python/v7_99_10_synthesis/falsification_table_v2.py`), and `scripts/python/msda_v10_data_driven.py` was given a guard so that it can be imported where its output folder cannot be created. `scripts/reproduce.py` and `scripts/labels_and_tables/dataset_statistics_table.py` were written for this repository. C5-AutoHier (`C5AutoHier`, `c5_autohier`) is a working name used during the project; it remains in file names, identifiers, method labels and comments. `scripts/python/c5_autohier_v10_multiresolution.py` builds the OC-UPGMA hierarchy and also runs a search of its own for the cluster counts; that search is not MSDA. Use the reproduction map below to find the files behind a reported table or figure.

## Reproduction map

Main text (Tab., Fig.) and supplementary material (Tab. S, Fig. S). "Not included" marks a source that is not in this repository. Scripts that read the embeddings need the Zenodo record.

| Item | Script | Input | Output in this repository |
|---|---|---|---|
| Tab. 1 (dataset statistics) | `scripts/labels_and_tables/dataset_statistics_table.py` | `results/manuscript_results/shared_data/ground_truth/ground_truth_*.npy` | printed by `make tab1` |
| Fig. 1 (example images) | not included | images (not redistributed) | not included |
| Fig. 2 (pipeline diagram) | not included | not included | not included |
| Tab. 2, MSDA-UPGMA, oracle K (5 seeds) | `scripts/python/c5_autohier_v10_multiresolution.py` | embeddings | `scripts/python/v10_results/v10_7b_cls_average_K5000_seed*.json` |
| Tab. 2, MSDA-UPGMA, K from MSDA (25 seeds) | not included | `results/source_runs/msda_results/msda_v10_data_driven.json` | `results/latex_tables/table_e2e_msda_v2.tex` (per-seed outputs not included) |
| Tab. 2, single-run baselines | `scripts/metrics/evaluation/generate_metrics_v2.py` | embeddings, baseline predictions (not included) | `scripts/metrics/results/metrics_v2/` |
| Tab. 2, multi-seed baselines | `scripts/labels_and_tables/compute_multiseed_table.py` | per-seed predictions (not included) | not included |
| Tab. 2, kNN-10 row | source not traced | | |
| Tab. 3, MSDA-UPGMA row | `scripts/python/msda_v10_data_driven.py` | `results/source_runs/hadak_v10_0_1_results/` (staircases, incl. `multiseed/`) | `results/source_runs/msda_results/msda_v10_data_driven.json` |
| Tab. 3, baselines | `scripts/metrics/evaluation/generate_metrics_v2.py` | embeddings, baseline predictions (not included) | `scripts/metrics/results/metrics_v2/` (`K_discovered`) |
| NMI/INP staircases | `scripts/python/hadak_v10_0_1_clean_grid.py`, `scripts/python/generate_staircase_lean.py` | embeddings | `results/source_runs/hadak_v10_0_1_results/` |
| Fig. 3 (backbone scaling) | `scripts/figures/generate_fig_backbone_scaling_v5.py` | `scripts/metrics/results/parameter_matched_comparison/parameter_matched_comparison_summary_v2.csv` | drawn by `make fig3` (written to `build/`) |
| Tab. 4 (tree quality) | `scripts/python/hierarchy_battery_msda_k_v1.py` (cut at K from MSDA); oracle-K battery and INP column not included | embeddings | `scripts/python/hierarchy_battery_msda_k_v1_results.json` |
| Tab. 5 (SSL vs. supervised) | `scripts/python/dinov3_large_pca768_oc_upgma_v1.py`, `scripts/python/bioclip2_oc_upgma_evaluation_v1.py`; DINOv3-7B column: `scripts/python/c5_autohier_v10_multiresolution.py` | embeddings | `results/source_runs/dinov3_large_results/`, `results/source_runs/bioclip2_results/`, `scripts/python/v10_results/v10_7b_cls_average_K5000_seed*.json`, `results/latex_tables/table_pca_768_matched_v1.tex` |
| Tab. S1 (K_micro sensitivity) | `scripts/python/c5_autohier_v10_multiresolution.py` | embeddings | `scripts/python/v10_results/` (K_micro 2,000 / 5,000 / 10,000, 5 seeds each) |
| Tab. S2 to S6 (method comparison per level) | `scripts/metrics/generate_tables_v2.py` (the `.tex` files are adapted versions of generated tables; the generator of the species table is not included) | `scripts/metrics/results/metrics_v2/` | `results/latex_tables/table_species_v4_supp.tex`, `table_genus_v2_supp.tex`, `table_family_v2_supp.tex`, `table_order_dual_v2_supp.tex`; Order (Betancur-R) table not included |
| Tab. S7 (distance monotonicity) | `scripts/python/compute_monotonicity_significance_v3.py`, `scripts/python/compute_monotonicity_significance_v3_bioclip2.py` | embeddings | `results/source_runs/monotonicity_significance/`, `results/source_runs/monotonicity_significance_bioclip2/` |
| Tab. S9, parts of Tab. S8 and S11; Fig. S1, Fig. S2 | `scripts/python/dinov3_v2_3_visual_sanity_check_slurm_v4n_dualtax_v4.ipynb`; figures extracted by `scripts/figures_archive/extract_v4n_figures.py` | embeddings | `results/source_runs/sanity_check_results/sanity_check_7b_512px_v4n_executed.ipynb` |
| Tab. S10 (K-means, dual taxonomy) | source not traced | | |
| Tab. S12 (hyperparameters) | | | `config/experiment.yaml` (the MiniBatch K-Means parameters are set in each script; see the notes below) |
| Tab. S13 (PCA truncation) | `results/manuscript_results/k_species_estimation/pca_truncation_knn_v3.py` | embeddings | `results/manuscript_results/k_species_estimation/pca_truncation_knn_results_v3.json` |
| Tab. S14 (cross-model scaling) | sanity-check notebook run per DINOv3 size (only the 7B run is included) | embeddings | `results/source_runs/sanity_check_results/v3n_feasibility_metrics_summary.csv`, `results/latex_tables/table_cross_model_scaling_v5.tex` |
| Tab. S15, Fig. S4 (n_σ sensitivity) | `scripts/python/nsigma_sensitivity_sweep_v2.py`; figure `scripts/figures_archive/generate_fig_nsigma_sensitivity_v1.py` | `results/source_runs/hadak_v10_0_1_results/` | `results/source_runs/msda_results/nsigma_sensitivity_sweep_v1.json`, `nsigma_sensitivity_sweep_v2.json`, `results/latex_tables/table_nsigma_sensitivity_v1.tex` |
| Tab. S16 (cross-backbone MSDA) | `scripts/python/msda_v10_cross_backbone.py`, `msda_v10_cross_backbone_v2.py`, `msda_v10_siglip2_v2.py` | staircases of the other backbones (not included) | `results/source_runs/msda_results/msda_v10_cross_backbone.json`, `msda_v10_cross_backbone_v2.json`, `msda_v10_siglip2_v1.json`, `results/latex_tables/table_cross_backbone_msda_v5.tex` |
| Tab. S17 (MSDA component ablation) | `scripts/python/msda_v10_ablation_v1.py` | `results/source_runs/hadak_v10_0_1_results/` | `results/source_runs/msda_results/msda_v10_ablation_v1.json` |
| Tab. S18 (224 px vs. 512 px) | `scripts/python/extract_dinov3_7b_224px_v1.1.py`, `eval_224px_oc_upgma_v1.py`, `eval_224px_species_kmeans_v1.py`, `eval_224px_monotonicity_v1.py`, `eval_224px_resolution_control_v2.py`, `msda_224px_array_v1.py`, `merge_msda_224px_v1.py` | 224 px embeddings | `results/manuscript_results/224px_resolution_control/` (K-means and kNN outputs for all levels not included) |
| Tab. S19 (matched backbone comparison) | `scripts/python/compute_parameter_matched_comparison_v2.py`, `scripts/python/siglip2_fmi_b3f1_v1.py` | embeddings | `scripts/metrics/results/parameter_matched_comparison/`, `results/source_runs/siglip2_results/siglip2_fmi_b3f1_v1.json`, `results/latex_tables/table_backbone_comparison_v8.tex` |
| Tab. S20 (PCA-1536 control) | `scripts/python/pca_1536_backbone_control_v3.py` | embeddings | `results/latex_tables/table_pca_1536_control_v1.tex` (run output not included) |
| Tab. S21 (RankMe variants) | `scripts/python/erank_canonical_rankme_audit_v1.py` | embeddings | `results/source_runs/erank_experiments/erank_canonical_rankme_audit_v1.json` |
| Tab. S22 (whitening ablation) | `scripts/python/v7_99_10_whitening/whitening_ablation_v1.py` | embeddings | `results/experimental_results/J1_whitening_ablation.json` |
| Tab. S23 (ceiling-break portfolio) | `scripts/python/v7_99_10_synthesis/falsification_table_v2.py` (its input module `falsification_table_v1.py` not included); `scripts/python/v7_99_10_recursive/`; `scripts/python/s3ids_v2.py` | embeddings | `results/experimental_results/J4_falsification_table.json`, `results/experimental_results/Ensemble_Fishes_session/` |
| Tab. S24 (DP, LP, VI) | `scripts/python/v7_99_10_hier_metrics_dp_lp_vi/controlled_hier_metrics_v1_worker.py`, `..._aggregator.py` | embeddings | not included |
| Tab. S25 (confidence intervals) | source not traced | | |
| Fig. S3 (Order dendrogram) | `scripts/figures_archive/generate_order_dendrogram_v2.py` | embeddings | figure file not included |

Notes on the result files:

- `results/source_runs/monotonicity_significance/monotonicity_significance_v3.json` and `results/source_runs/monotonicity_significance_bioclip2/monotonicity_significance_v3.json` are truncated (not valid JSON) as found at the source. `monotonicity_significance_v3_complete.json` is the reconstruction recorded in its own `note` field.
- `results/experimental_results/J4_falsification_table.json` holds the five records reported in Tab. S23, each with its gate and its outcome.
- `scripts/python/hierarchy_battery_msda_k_v1_results.json` (Tab. 4) records the cut counts of its run in its `MSDA_K` field.

Notes on the scripts and the baselines:

- MiniBatch K-Means step of OC-UPGMA: `scripts/python/c5_autohier_v10_multiresolution.py` (MSDA-UPGMA row at oracle K of Tab. 2, DINOv3-7B column of Tab. 5, and Tab. S1) sets `max_iter = 100`; the scripts of the DINOv3-Large and BioCLIP-2 columns of Tab. 5 (`scripts/python/dinov3_large_pca768_oc_upgma_v1.py`, `scripts/python/bioclip2_oc_upgma_evaluation_v1.py`) set `max_iter = 300`. Every other script of this repository that overclusters into K_micro micro-clusters with MiniBatch K-Means sets `max_iter = 300`; comments and descriptions in scripts and result files that call these runs identical do not hold for `max_iter`.
- Tab. 4: `scripts/python/hierarchy_battery_msda_k_v1.py` takes its micro-clusters from a GPU K-means imported from `hierarchy_battery_v1.py`, which is not included.
- SCAN, TURTLE, TEMI and L2H: this repository holds their per-level metric files (`scripts/metrics/results/metrics_v2/`). The scripts that ran them, their configuration files, searched grids, per-run logs and predictions are not included.

## Seeds

- Seed 42 is the primary seed of every extraction and clustering run.
- Five-seed runs use seeds 42, 123, 456, 789 and 2024 (`config/experiment.yaml`).
- The 25-seed MSDA runs add seeds 100 to 119 (`results/source_runs/hadak_v10_0_1_results/multiseed/`).

## Environment

`requirements.txt` lists the dependencies found in the scripts, unpinned. The analysis and test stack needs only `numpy`, `scipy`, `scikit-learn`, `pandas` and `pyyaml`; `KDEpy` is needed for the ISJ bandwidth stage; `torch`, `transformers` and `faiss` are needed only for embedding extraction and GPU runs. The Intel-only packages at the end of `requirements.txt` are needed only on Intel GPUs. The workflow in `.github/workflows/tests.yml` runs the tests on Python 3.11 to 3.13.

## Tests

From the repository root:

```bash
python -m pip install numpy scipy scikit-learn pandas pyyaml pytest
python -m pytest -q
```

Tests that need `KDEpy` or `torch` are skipped when the package is missing. `tests/README.md` lists what each test file checks.

## Not included

- The images of the Ensemble Fishes Dataset (not redistributed).
- The embeddings (on Zenodo, see *Data*).
- The sources marked "not included" in the reproduction map.
