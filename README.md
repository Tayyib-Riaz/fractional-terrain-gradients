# Fractional gradients unify local slope and nonlocal hillslope geometry in landslide-prone landscapes

Code, development data and cross-validation outputs for the article

> *Fractional gradients unify local slope and nonlocal hillslope geometry in landslide-prone landscapes* (manuscript; the full citation will be added on publication).

The repository contains

- the isotropic Riesz fractional gradient for digital elevation models, its tempered variant and the two alternative
  constructions tested in the article (`code/fops.py`), with their numerical verification;
- the full analysis pipeline: terrain stacks, spatial block cross-validation, pooling, tables and figures;
- the Muzaffarabad development data (landslide inventory and 16 conditioning factors on a 12.5 m grid);
- every cross-validation output used in the article (`rep/*.csv`).

The inventories and DEMs of the other five regions are third-party data and are **not** redistributed here.
`data/README.md` lists where to obtain them and where to place them.

## Contents

| Path | What it holds |
|---|---|
| `code/` | Python scripts (operators, terrain stacks, cross-validation, pooling, tables, figures); `code/config/` holds the feature-set definitions of the sensitivity and benchmark runs |
| `v3/` | Muzaffarabad development data: `clean_stack_part1.npz` and `clean_stack_part2.npz` (conditioning factors including the DEM, mask and labels on the 12.5 m grid; see `v3/README.md`), `polys.pkl` (274 landslide polygons, grouped) and `frac/frac_cv_v3dev.csv` (16-factor development experiment) |
| `rep/` | Cross-validation outputs, one row per fold evaluation, landslide type and feature set (`auc`, `cap20` = top-20% capture, sample counts); pooled estimates (`v3_pool.csv`, `v4_pool.csv`) |
| `outputs/` | `verify_ops.json` (operator verification), `benchmarks/` (fixed-scale and kernel-shape summaries), and the generated `tables/` and `figures/` |
| `inputs_basemap/` | Natural Earth country outlines for the location map (public domain) |
| `inv2/`, `inv3/`, `uploads/` | Empty; the external inventories and DEMs go here (see `data/README.md`) |
| `run_all.sh` | Staged pipeline |

## Terrain characterization analyses

These scripts produce the analyses of what the attribute represents and of its parameter sensitivity. Their fold results
are in `rep/` and their summaries and figures in `outputs/characterization/`.

| Script | Analysis | Output |
|---|---|---|
| `code/synthetic_terrain.py`, `code/fig_synthetic.py` | Response to hillslope length, shape, crest proximity and wavelength at identical local slope | `synthetic_terrain.csv`, `Fig_synthetic_terrain.png` |
| `code/spectra_scale.py`, `code/fig_spectra.py` | Energy of slope and of the fractional gradient over terrain wavelengths; characteristic wavelengths | `spectra_scale.csv`, `Fig_spectra.png` |
| `code/sc_feats.py` | Exact decomposition of the tempered gradient into neighbourhood steepness S and directional coherence C | terrain stacks (`rep/*_sc.npz`, not distributed) |
| `code/sc_cv.py`, `code/sc_summary.py`, `code/fig_components.py` | S, C, both and their product added to the nine terrain attributes | `rep/sc_*.csv`, `steepness_coherence.csv`, `Fig_components.png` |
| `code/sc_matched.py` | S and C on landslide cells against background cells of the same slope class | `sc_matched_slope.csv` |
| `code/overlap.py` | Share of the attribute reproduced by conventional multiscale attributes | `overlap_conventional.csv` |
| `code/boundary_error.py` | Error from boundary extrapolation by distance from the DEM edge (Muzaffarabad) | `boundary_error_by_distance.csv` |
| `code/src_cv.py`, `code/src_summary.py` | Main comparison for the source area (upper 30% of each polygon by elevation) and the lower 30% | `rep/src_*.csv`, `source_areas.csv` |
| `code/scale_cv.py`, `code/scale_profiles.py` | Scale-response profiles of the conventional attributes and the order profile on the same evaluations | `rep/scl_*.csv`, `scale_profiles.csv`, `scale_summary.json` |
| `code/blk_cv.py` | Main comparison with 4 km blocks and a 500 m buffer | `rep/blk_*.csv`, `block_sensitivity.csv` |
| `code/fig_workflow.py` | Workflow diagram of the study (supplementary figure) | `Fig_workflow.png` |

## Figures of the article

| Article figure | Script | File in `outputs/` |
|---|---|---|
| Figure 1 (study regions) | `code/s76_map.py` | needs the external inventories |
| Figure 2 (attribute illustration) | `code/s82_fig2.py` | `figures/` |
| Figure 3 (numerical verification) | `code/s72_family_verif.py` | `figures/Fig3_verification.*` |
| Figure 4 (synthetic surfaces) | `code/fig_synthetic.py` | `characterization/Fig_synthetic_terrain.png` |
| Figure 5 (coherence at matched slope) | `code/fig5_coherence.py` | `figures/Fig5_coherence.*` |
| Figure 6 (external gains) | `code/s74_v4figs.py` | `figures/Fig4_forest.*` |
| Figure 7 (conventional attributes) | `code/s74_v4figs.py` | `figures/Fig6_benchmark.*` |
| Figure 8 (steepness and coherence) | `code/fig_components.py` | `characterization/Fig_components.png` |
| Figure 9 (order sensitivity) | `code/fig8_order_sensitivity.py` | `figures/Fig8_order_sensitivity.*` |

Output file names keep the numbers under which the scripts were written; the table above gives the figure numbers of the article.

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (numpy, scipy, pandas, scikit-learn, matplotlib, Pillow).
No GIS libraries are needed: shapefiles are read by `code/shp.py`, GeoTIFFs by Pillow and UTM conversion by `code/rio.py`.
The published results were obtained with scikit-learn 1.9.1 on two CPU cores and 7 GB of memory. Corrected standard errors use a
test/train ratio of 0.28, the largest regional mean of the realised ratio after buffering (`outputs/realised_ratios.csv`).

    pip install -r requirements.txt

## Use

Run from the repository root.

    bash run_all.sh tables      # pooled estimates and tables from the included outputs (minutes)
    bash run_all.sh figures     # result figures (Figs 4-8, S2, S4, S5) from the included outputs
    bash run_all.sh verify      # numerical verification of the operators

These three stages need nothing beyond this repository. The Muzaffarabad analyses can also be rerun from the included
data (`rep_build_mz.py`, `add_feats.py mz12 dev`, `add_bench.py mz12`, then the `mz12` lines of the `dev`, `external` and
`benchmarks` stages). Rerunning the external regions requires the data described in `data/README.md`:

    bash run_all.sh             # all stages; roughly 15-20 h on 2 cores, about 9 GB of intermediate rasters

Stages: `verify` → `build` (terrain stacks) → `features` (fractional and conventional attributes) → `dev` (development
profile and selection of the order in Muzaffarabad) → `external` (fixed order in all regions; families tuned inside the
training folds; gradient boosting) → `robust` (resolution, landslide-independent domains, boundary treatment) →
`benchmarks` (fixed conventional scales; kernel shape) → `stability` (order profiles in every region; real-terrain boundary
experiments; remaining robustness rows; gradient coherence) → `tables` → `figures`.

Random seeds are fixed in the scripts. Rerunning a stage reproduces the included outputs to within floating-point
rounding (differences in AUC of at most about 1e-6).

## Where each result comes from

| Item in the article | Script | Inputs |
|---|---|---|
| Fig. 1, study regions | `s76_map.py` | terrain stacks, `inputs_basemap/`, `rep/dk_tiles.json` |
| Fig. S3, workflow | `s81_real.py`, `figS3_workflow_strip.py` | terrain stacks, `rep/cv_mz12_dev.csv`, `rep/v4_pool.csv`, `outputs/verify_ops.json` |
| Fig. 2, the fractional gradient as a terrain attribute | `s82_fig2.py` | Muzaffarabad terrain stack and attributes |
| Fig. 3, verification | `verify_ops.py`, `s72_family_verif.py` | `outputs/verify_ops.json` |
| Fig. S4, development profile | `s74_v4figs.py` | `rep/cv_mz12_dev.csv`, `rep/cv_mz12_mem.csv` |
| Fig. 4, fixed order by region | `s74_v4figs.py` | `rep/v3_<region>_rf_r*.csv` |
| Fig. S2, gain against baseline | `figS2_gain_vs_baseline.py` | `rep/v3_<region>_rf_r*.csv` |
| Fig. 6, conventional multiscale attributes | `s74_v4figs.py` | `rep/v3_*`, `rep/v4_<region>_rf_r*.csv` |
| Fig. 7, robustness | `s74_v4figs.py` | `rep/v3_<tag>_rf_fixed*.csv`, `rep/v3_<region>_gbm.csv` |
| Fig. S1, cross-validation folds | `s73_folds.py` | terrain stacks |
| Table 1, inventories and DEMs | `v3_tables.py` | terrain stacks |
| Development, per-region and pooled tables | `v3_tables.py`, `v3_pool.py`, `v4_pool.py` | `rep/cv_mz12_*.csv`, `rep/v3_*`, `rep/v4_*` |
| Families tuned inside the training folds | `v4_tables.py` | `rep/v4_<region>_rf_r*.csv` |
| Alternative grids and domains; boundary padding (Muzaffarabad) | `v3_robust.py`, `v4_lib.py` | `rep/v3_<tag>_rf_fixed*.csv`, `rep/v4_mz12_rf_fixed_pad.csv` |
| Fixed conventional scales (Table S9) | `dev_scale_select.py`, `fixed_scale_analysis.py`, `supp_tables_S9_S11.py` | `rep/v4_mz12_rf_fixed_devscale.csv`, `rep/v4_<region>_rf_fixed_fixscale.csv` |
| Kernel shape (Table S10) | `kernel_feats.py`, `kernel_analysis.py`, `supp_tables_S9_S11.py` | `rep/v4_<region>_rf_fixed_kernel.csv`, `outputs/benchmarks/kernel_match.jsonl` |
| Top-20% capture (Table S11) | `supp_tables_S9_S11.py` | `rep/v3_<region>_rf_r*.csv` |
| Fig. 8, order profiles and boundary experiment (Tables S8, S12) | `boundary_feats.py`, `boundary_feats_nv.py`, `alpha_profiles.py`, `boundary_summary_mz.py`, `boundary_summary_nv.py`, `fig8_order_sensitivity.py` | `rep/v4_<region>_rf_fixed_alpha.csv`, `rep/cv_mz12b<margin>_alpha_sets.csv`, `rep/v4_nv30b<km>_rf_fixed_bnd.csv` |
| Fig. S5, benefit of tuning and paired contrast (Table S13) | `transfer_contrast.py`, `transfer_contrast_fdr.py`, `figS5_tuning_benefit.py` | `rep/v4_<region>_rf_r*.csv`, `rep/v4_<region>_rf_fixed_fixscale.csv` |
| Rainier boundary treatments (Table S3), Thurston without earthflows (Table S5), Wenchuan whole-DEM domain (Table S7) | `extra_tags.py` | `rep/v4_waR10_rf_fixed_pad.csv`, `rep/v3_waT10d_rf_fixed.csv`, `rep/v4_waT10d_rf.csv`, `rep/v3_wcf_rf_fixed.csv` |
| Gradient coherence at matched slope (Fig. 5, Note S3, Table S14) | `coherence_analysis.py`, `fig5_coherence.py` | terrain stacks |
| Realised test/train ratios (Section 3.5) | `realised_ratios.py` | terrain stacks; `outputs/realised_ratios.csv` |
| Note S1, slope variance by wavelength band | `noteS1_spectral_bands.py` | Muzaffarabad, Neelum and Rainier DEMs |

Region codes: `mz12`/`mz30` Muzaffarabad, `nv30` Neelum Valley, `waR` Mount Rainier, `waT` Thurston bluffs, `dk` Denmark
(tiles A–D), `wc` Wenchuan; suffix `a30` = 3DEP aggregated to 30 m, `f` = landslide-independent domain.
Feature sets: `T9` nine terrain factors; `T7` without slope and curvature; `G*` Riesz fractional gradient at α = 0.6;
`G1` the same operator at α = 1; `FRAC`, `SSLOPE`, `RELIEF`, `TPI` families tuned inside the training folds; `C3` the three
selected conventional attributes together; `SS50`, `RL50`, `TPI50` conventional attributes at the fixed 50 m scale;
`Gmatch` matched Gaussian-smoothed slope; `T250`, `T1000`, `T4000` tempered gradient with the tail cut beyond that length (m).

## Data sources

- **Muzaffarabad** (included): landslide inventory and conditioning factors from Riaz, M. T., Peng, M., Rehman, A.,
  Basharat, M., Rehman, H., Ijaz, Z., & Pham, Q. B. (2026). Type-resolved landslide modeling with PS-InSAR deformation and
  multi-decadal optical surface change. *Remote Sensing*, 18(23), 4083. Elevation is from the ALOS PALSAR RTC 12.5 m
  product (ASF DAAC; © JAXA/METI). Please cite that article when using these data.
- **External regions** (not included): see `data/README.md`.

## Licence and citation

Code: MIT licence (`LICENSE`). Muzaffarabad data in `v3/`: CC BY 4.0.
If you use this repository, please cite the article above and, for the Muzaffarabad data, Riaz et al. (2026).
