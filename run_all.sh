#!/bin/bash
# Pipeline for "Fractional Terrain Gradients for Representing Landslide-Relevant Topography".
# Run from the repository root:  bash run_all.sh [stage]
# Stages: verify | build | features | dev | external | robust | benchmarks | stability | tables | figures | all
# "tables" and the result figures (Figs 5-9) need only the result files in rep/ (minutes).
# Everything else needs the input data: Muzaffarabad is included (v3/); the external inventories
# and DEMs must be downloaded first (see data/README.md). A full run takes roughly 15-20 h on
# 2 CPU cores and regenerates about 9 GB of intermediate rasters in rep/.
set -e
S=${1:-all}
run(){ echo ">>> $*"; eval "$@"; }
mkdir -p outputs/figures outputs/tables outputs/benchmarks
EXT="nv30:nv30:RF,DF,Slide:20 waR10:waR10:RF,Slide:20 waT10:waT10:RF,Slide,DF:20 dk:dkA+dkB+dkC+dkD:RF,Slide,DF,Spread:20 wc:wc:Slide,DF:5"
if [[ $S == verify || $S == all ]]; then
  run python3 code/verify_ops.py            # operator verification -> outputs/verify_ops.json
  run python3 code/chk_ops.py               # Grünwald-Letnikov elevation response and Weyl anisotropy checks
fi
if [[ $S == build || $S == all ]]; then      # terrain stacks (nine terrain factors) for every region and grid
  run python3 code/rep_build_mz.py          # Muzaffarabad 12.5 m and 30 m from the included data in v3/
  run python3 code/rep_build_nv.py 30       # Neelum Valley 30 m
  run python3 code/rep_build_wa.py waR10 8c00055e-WA_Rainier_3DEP10.tif 10
  run python3 code/rep_build_wa.py waR30 04b1d06f-WA_Rainier_GLO30.tif 30
  run python3 code/rep_build_wa.py waT10 5f3c289f-WA_Thurston_3DEP10.tif 10
  run python3 code/rep_build_wa.py waT30 786dddad-WA_Thurston_GLO30.tif 30
  run python3 code/rep_build_dk.py          # Denmark tiles A-D, 30 m
  run python3 code/rep_build_wc.py          # Wenchuan 30 m
  run AGG=3 python3 code/rep_build_wa_free.py waR10a30 8c00055e-WA_Rainier_3DEP10.tif 30   # 3DEP aggregated to 30 m
  run AGG=3 python3 code/rep_build_wa_free.py waT10a30 5f3c289f-WA_Thurston_3DEP10.tif 30
  run FREE=1 python3 code/rep_build_wa_free.py waR10f 8c00055e-WA_Rainier_3DEP10.tif 10     # landslide-independent domains
  run FREE=1 python3 code/rep_build_wa_free.py waT10f 5f3c289f-WA_Thurston_3DEP10.tif 10
  run python3 code/rep_build_nv_free.py 30
  run python3 code/rep_build_dk_free.py
fi
if [[ $S == features || $S == all ]]; then   # fractional and conventional multiscale attributes
  run python3 code/add_feats.py mz12 dev    # includes the tempered operator for the development experiment
  for t in mz30 nv30 waR10 waR30 waT10 waT30 dkA dkB dkC dkD wc waR10a30 waT10a30 waR10f waT10f nv30f dkAf dkBf dkCf dkDf; do run python3 code/add_feats.py $t ext; done
  for t in mz12 nv30 waR10 waT10 dkA dkB dkC dkD wc; do run python3 code/add_bench.py $t; done
  run python3 code/add_pad.py               # padding / extrapolation sensitivity (Muzaffarabad)
  run python3 code/s50_v3rasters.py         # operator on the 16-factor grid
fi
if [[ $S == dev || $S == all ]]; then        # development region only (selection of the order)
  run python3 code/rep_cv.py mz12 mz12 RF,DF,Slide 50 150 dev
  run python3 code/rep_cv.py mz12 mz12 RF,DF,Slide 50 150 mem
  run python3 code/s51_frac_v3dev.py v3dev
fi
if [[ $S == external || $S == all ]]; then   # fixed sets, families tuned inside training folds, gradient boosting
  for a in mz12:mz12:RF,DF,Slide:50 $EXT; do
    IFS=: read r tags types cap <<< "$a"
    run REP0=0 NREP=1 SUF=_r0 python3 code/rep_v3.py $r $tags $types $cap 150 rf
    run REP0=1 NREP=1 SUF=_r1 python3 code/rep_v3.py $r $tags $types $cap 150 rf
    run python3 code/rep_v3.py $r $tags $types $cap 150 gbm
    run REP0=0 NREP=1 SUF=_r0 python3 code/rep_v4.py $r $tags $types $cap 150 rf
    run REP0=1 NREP=1 SUF=_r1 python3 code/rep_v4.py $r $tags $types $cap 150 rf
  done
fi
if [[ $S == robust || $S == all ]]; then
  for a in "waR10a30 RF,Slide" "waR30 RF,Slide" "waT10a30 RF,Slide,DF" "waT30 RF,Slide,DF" "waR10f RF,Slide" "waT10f RF,Slide,DF"; do set -- $a; run python3 code/rep_v3.py $1 $1 $2 20 150 rf fixed; done
  run python3 code/rep_v3.py mz30 mz30 RF,DF,Slide 50 150 rf fixed
  run REP0=0 NREP=1 SUF=_r0 python3 code/rep_v3.py nv30f nv30f RF,DF,Slide 20 150 rf fixed
  run REP0=1 NREP=1 SUF=_r1 python3 code/rep_v3.py nv30f nv30f RF,DF,Slide 20 150 rf fixed
  run python3 code/rep_v3.py dkf dkAf+dkBf+dkCf+dkDf RF,Slide,DF,Spread 20 150 rf fixed
  run NONEST=1 EXTRASETS=code/config/pad_sets.json SUF=_pad python3 code/rep_v4.py mz12 mz12 RF,DF,Slide 50 150 rf
fi
if [[ $S == benchmarks || $S == all ]]; then # fixed-scale and kernel-shape benchmarks (Sections 3.7 and 4.6)
  run NONEST=1 EXTRASETS=code/config/dev_scale_sets.json SUF=_devscale python3 code/rep_v4.py mz12 mz12 RF,DF,Slide 50 150 rf
  run python3 code/dev_scale_select.py      # selects the fixed scale per family (50 m); code/config/fixed_scale_sets.json uses it
  for t in nv30 waR10 waT10 dkA dkB dkC dkD wc; do run python3 code/kernel_feats.py $t; done
  for a in $EXT; do
    IFS=: read r tags types cap <<< "$a"
    run NONEST=1 EXTRASETS=code/config/fixed_scale_sets.json SUF=_fixscale python3 code/rep_v4.py $r $tags $types $cap 150 rf
    run NONEST=1 EXTRASETS=code/config/kernel_sets.json SUF=_kernel python3 code/rep_v4.py $r $tags $types $cap 150 rf
  done
  run python3 code/noteS1_spectral_bands.py # Note S1 (needs the Neelum DEM and the Rainier 3DEP tile)
fi
if [[ $S == stability || $S == all ]]; then  # order profiles, boundary experiments, remaining robustness rows (Sections 3.6-3.7, 4.5-4.7)
  run python3 code/realised_ratios.py       # realised test/train ratios after buffering -> outputs/realised_ratios.csv
  for a in $EXT; do IFS=: read r tags types cap <<< "$a"
    run NONEST=1 EXTRASETS=code/config/alpha_sets_ext.json SUF=_alpha python3 code/rep_v4.py $r $tags $types $cap 150 rf; done
  run python3 code/boundary_feats.py "$ALOS_MZ" 1000 2000 4000 6000   # ALOS_MZ: ALOS PALSAR RTC scene covering Muzaffarabad (data/README.md)
  for m in 1000 2000 4000 6000; do run python3 code/rep_cv.py mz12b$m mz12b$m RF,DF,Slide 50 150 code/config/alpha_sets_dev.json; mv rep/cv_mz12b${m}_alpha_sets_dev.csv rep/cv_mz12b${m}_alpha_sets.csv; done
  run python3 code/boundary_feats_nv.py rep $ALOS_NV                  # ALOS_NV: scenes covering Neelum, separated by spaces
  run NONEST=1 EXTRASETS=code/config/alpha_sets_ext.json SUF=_bnd python3 code/rep_v4.py nv30b8 nv30b8 RF,DF,Slide 20 150 rf
  run NONEST=1 SUF=_bnd python3 code/rep_v4.py nv30b4 nv30b4 RF,DF,Slide 20 150 rf
  run python3 code/extra_tags.py
  run NONEST=1 EXTRASETS=code/config/pad_sets_rainier.json SUF=_pad python3 code/rep_v4.py waR10 waR10 RF,Slide 20 150 rf
  run python3 code/rep_v3.py waT10d waT10d DF 20 150 rf fixed; run python3 code/rep_v4.py waT10d waT10d DF 20 150 rf
  run python3 code/rep_v3.py wcf wcf Slide,DF 5 150 rf fixed
  run python3 code/coherence_analysis.py    # gradient coherence at matched slope (Note S3)
fi
if [[ $S == tables || $S == all ]]; then     # from the result files in rep/
  run python3 code/v3_pool.py; run python3 code/v4_pool.py; run python3 code/v4_tables.py; run python3 code/v3_robust.py
  run python3 code/dev_scale_select.py; run python3 code/fixed_scale_analysis.py; run python3 code/kernel_analysis.py; run python3 code/transfer_contrast.py; run python3 code/transfer_contrast_fdr.py; run python3 code/supp_tables_S9_S11.py
  run python3 code/alpha_profiles.py; run python3 code/boundary_summary_mz.py; run python3 code/boundary_summary_nv.py
  if ls rep/*_stack.npz >/dev/null 2>&1; then run python3 code/v3_tables.py; else echo "skipping v3_tables.py (Table 1 needs the terrain stacks; run the build stage first)"; fi
fi
if [[ $S == figures || $S == all ]]; then
  run python3 code/s74_v4figs.py; run python3 code/figS2_gain_vs_baseline.py; run python3 code/fig10_order_stability.py; run python3 code/fig11_tuning_benefit.py; run python3 code/fig7_coherence.py   # Figs 5-11 and S2, from the result files
  if ls rep/*_stack.npz >/dev/null 2>&1; then run python3 code/s72_family_verif.py; run python3 code/s76_map.py; run python3 code/s81_real.py; run python3 code/fig2_stage4_strip.py outputs/figures/Fig2_workflow.png outputs/figures/Fig2_workflow.png; run python3 code/s82_fig3.py; run python3 code/s73_folds.py; else echo "skipping Figs 1-4 and S1 (they need the terrain stacks; run the build and features stages first)"; fi
fi
