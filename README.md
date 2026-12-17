# GravDiff-EMG

Code for the article

> **Gravity does not erase the individual: person-specific leg-muscle activity across simulated lunar, Martian and Earth gravity.**
> Md. Saiman Sakib. Submitted to *The Journal of Physiology*.

Each participant's leg-muscle activity at simulated Martian gravity (0.38 g) is held out and predicted from other people and from the same person's lunar (0.17 g) and Earth (1 g) recordings, with conventional predictors, a deterministic network and a personalized residual diffusion model. The repository also contains the analyses of shared and individual responses to gravity, muscle activation signatures, stride timing, and the realism and memorization checks of the generated strides.

## Data

The data are public but not included here. See [`DATA.md`](DATA.md): version 2 of the L.O.O.P. dataset (Santuz et al., 2026; doi:10.5281/zenodo.20508188; CC BY-NC 4.0).

## Installation

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

Model training used PyTorch on a Google Colab NVIDIA T4 GPU. Everything else runs on a CPU.

All scripts sit in the repository's top folder. Create a `data/` folder there for the raw file (see `DATA.md`); results go to `results/`, which the scripts create. These defaults can be changed with `GRAVDIFF_RAW`, `GRAVDIFF_EXP2` and `GRAVDIFF_FIGS` (see `paths.py`).

## Experiment 2 (main text): steps in order

Run from the repository's top folder.

| Step | Script | Output (in `results/exp2/`) | Used in the manuscript |
|---|---|---|---|
| 1 | `build_exp2.py` | `exp2_X_raw.npy`, `exp2_metadata.csv`, `exp2_channels.json`: 33 matched sets, 5,657 strides, 12 channels × 256 points | Table 2; Section 2.2 |
| 2 | `sat_check.py` | `saturation_all.csv` (amplifier clipping, channel masks) | Section 2.2 |
| 3 | `make_colab_package.py` | `GravDiff_Exp2_Data.zip` | input to step 4 |
| 4 | `gravdiff_exp2_colab.py` (Colab, GPU, about 2 h) | `GravDiff_Exp2_Results.zip`: unzip to `res_main/` | Eqs. 1–8; Tables 3–5; diffusion model, deterministic network, conventional predictors including nested ridge |
| 4b | `gravdiff_exp2_ablation_colab.py` | unzip to `res_abl/` | diffusion model without the person's own data (Table 5) |
| 4c | `gravdiff_exp2_long800_part1.py` (folds 1–6) and `gravdiff_exp2_long800_part2.py` (folds 7–11) | unzip to `res_long1/` and `res_long2/` | 800-epoch sensitivity analysis |
| 5 | `exp2_analyze.py`, then `exp2_b4.py`, then `exp2_long800.py` | `exp2_all_results_by_set.csv`, `exp2_all_results_by_participant.csv`, `exp2_paired_tests.csv` | Tables 4 and 5; Figure 3A; Supplementary Tables S5, S6 and S9 |
| 6 | `exp2_baselines.py`, `exp2_ridge.py`, `exp2_robust2.py` | `baselines_by_set.csv`; printed checks | noise ceiling (Eq. 11), learned weight, hierarchical bootstrap |
| 7 | `exp2_learning_curve.py` (about 15 min), then `exp2_learning_curve_summary.py` | `learning_curve_*.csv` | Eq. 13; Figure 3B |
| 8 | `exp2_robust.py`, then `exp2_decomposition_ci.py` | `decomposition_by_set.csv`, `decomposition_ci.csv`, `ridge_widened_by_participant.csv`, `duration_prediction.csv` | Eq. 12; Figure 4A; Supplementary Table S7 |
| 8b | `exp2_where.py` | `individuality_by_muscle_phase.csv`, `shared_share_support_vs_swing.csv`, `activation_peaks_by_set.csv`, `figs/fig_where.png` | Section 3.4; Figure 5 |
| 8c | `exp2_where_robust.py` | `robustness_support_vs_swing.csv`, `robustness_all_muscle_splits.csv` | Supplementary Table S14 |
| 9 | `exp2_physio.py` | `physio_*.csv` | Eq. 14; Figure 7; Supplementary Table S8 |
| 10 | `exp2_signature.py`, `exp2_sig_controls.py`, `exp2_sig_controls2.py`, `exp2_sig_within.py` | `signature_*.csv` | Table 6; Figure 6 |
| 11 | `exp2_realism.py`, `exp2_mem2.py` | `exp2_realism_by_set.csv`, `exp2_memorization_by_set.csv` | Eq. 10; Figure 8 |
| 12 | `exp2_reproducibility.py` | `retest_*.csv`, `identity_generated.csv`, `placement_positive_control.csv`, `fig1c_permutation.csv`, `supp_table_S12.md` | Figure 1C; Table 6 (generated strides); Supplementary Table S12 |
| 12b | `exp2_calibration.py` | `calibration_by_set.csv`, `calibration_summary.csv` | Eq. 15; Figure 9; Supplementary Table S13 |
| 13 | `make_figures.py` | `results/figures/fig01_finding.png` … `fig06_realism.png`, `fig02_method.png`, `fig08_calibration.png` | Figures 1–4 and 6–9 |

Manuscript figure numbers map to files as follows: Figure 1 `fig01_finding`, Figure 2 `fig02_method`, Figure 3 `fig02_limit`, Figure 4 `fig03_individual`, Figure 5 `fig_where` (step 8b), Figure 6 `fig04_signatures`, Figure 7 `fig05_timing`, Figure 8 `fig06_realism`, Figure 9 `fig08_calibration`.

Random seeds are fixed in every script: training uses seed 2026 + fold index, and bootstrap intervals use the seeds given in each script. The published figures were drawn with the same plotting code and a slightly different style helper, so the figures from `make_figures.py` match them in content but can differ in small typographic details.

## Experiment 1 (Supplementary Material)

First build the preprocessed walking export with `python gravdiff_preprocessing.py` (it writes `data/GravDiff_Colab_Export/` and a zip for Colab; this Python version reproduces the original R 4.5.1 preprocessing to within 10⁻¹¹). Then `gravdiff_rerun_T1000_v2.py` trains and evaluates the population model on Google Colab (eight leave-one-participant-out folds, T = 1,000). The other Experiment 1 scripts (`structure.py`, `memo2.py`, `memo_timing.py`, `personal.py` and `results_numbers2.py`) compute the supplementary numbers from its outputs. They read the preprocessed walking export (`GRAVDIFF_EXP1_DATA`) and the results folder (`GRAVDIFF_EXP1_RESULTS`).

## Reproducibility check

Before release, steps 1, 5, 8, 7 (summary only), 10 (`exp2_sig_within.py`), 12, 12b and 13 were re-run with these scripts from the raw data in an empty folder, using the trained-model outputs of step 4. The rebuilt strides and metadata were identical to those used for the manuscript. All 17 result tables matched the files used for the manuscript: 12 exactly and 5 within numerical precision (largest difference 4 × 10⁻⁴ in one set-level error, which changes no value reported in the manuscript). All eight figures were redrawn. Steps 4, 6, 7 (learning curve), 9, 10 (other scripts) and 11 were not re-run for this check; their outputs are the ones reported in the manuscript.

## Licence

The code is released under the MIT licence (see `LICENSE`). The data keep their own licence (CC BY-NC 4.0).

## Citation

Please cite the article and the dataset (see `CITATION.cff`).
