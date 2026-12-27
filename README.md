# nonExtensive-DBS

Tsallis q-statistics and superstatistics of subthalamic microelectrode recordings in Parkinson's
disease (4650 recordings, 46 patients). The heavy tail of the signal is decomposed into a variance
timescale T and a residual tail; the Beck–Cohen–Swinney conditions are tested on every recording; T
locates the subthalamic nucleus beyond power and multi-unit rate, and its lengthening by spike timing,
measured against each recording's own spikes re-inserted at random times, follows spike clustering.

**Author:** Bruno Duarte Gomes (ORCID [0000-0002-3646-7847](https://orcid.org/0000-0002-3646-7847)),
Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de Ciências Biológicas,
Universidade Federal do Pará, Belém, Pará, Brazil.

This repository holds the analysis code, per-recording derived tables, logs and figures for the
accompanying research article. The recordings themselves are not
redistributed. They belong to the open deposit of Ciecierski & Mandat (2023), *RAW deep brain
stimulation recordings*, Mendeley Data, doi:[10.17632/tr93krswn2.1](https://doi.org/10.17632/tr93krswn2.1).

## Layout

| folder | content |
|---|---|
| `scripts/` | analysis code, run in numerical order (table below) |
| `scripts/prep/organize_signals.py` | splits the deposit's `raw_all.npz` into one file per trajectory |
| `metadata/` | per-recording and per-trajectory metadata derived from the deposit, sha256 manifest |
| `tables/` | every derived quantity behind every number in the paper (one row per recording) |
| `logs/` | the console output of each script; numbers in the paper are copied from these |
| `figures/` | figures as produced by the scripts |

## Reproducing

1. Python 3.12, `pip install -r requirements.txt`.
2. Download `raw_all.npz` from the deposit. Make a data folder `<DATA>/ANALYSIS_READY/` with
   `metadata/` (copy this repository's `metadata/`) and run
   `python scripts/prep/organize_signals.py --npz <path to raw_all.npz>` from `<DATA>/ANALYSIS_READY`.
3. Set the environment variable `NEDBS_ROOT=<DATA>` (the folder that contains `ANALYSIS_READY`).
4. Run the scripts in order. Outputs go to `tables/`, `figures/` and `logs/` of this repository.

| script | what | time (8 cores) |
|---|---|---|
| `qstat.py` | q-Gaussian estimator (grid search on the q-logarithmic plane) | – |
| `s01b_features_4650.py` | per-recording q, residual q, T, surrogates, power, MUA; masks saturation and dropouts (runs of ≥ 1 ms of identical samples) | ~45 min |
| `s02_step1_full.py` | location beyond power: GEE, LMM, leave-one-patient-out AUC, power-matched, class 2, sensitivity | ~5 min |
| `s03_null_ceiling.py` | Gaussian null ceiling of the estimator at the deposit's N | ~2 min |
| `s04_step2_depth.py` | depth profiles and border fits against NRMS | ~1 min |
| `s05_figures.py` | figure for steps 1–2 | <1 min |
| `s06_bursts.py` | spike-train and burst statistics (same saturation and dropout mask) | ~4 min |
| `s22_spike_surrogate_T.py` | per-recording Poisson reference: own spikes re-inserted at random times into own background (T_Poisson), plus a phase-randomised-background variant; validation on simulated shot noise. Run before s08 | ~20 min |
| `s08_step3_T_mechanism.py` | what sets T: T_obs/T_Poisson by group, spike-timing share of the STN contrast, spike-train statistics, out-of-patient prediction | ~2 min |
| `s09_halfmm_border.py` | border check on 0.5 mm trajectories | <1 min |
| `s10_fig_step3.py` | figure for step 3 | <1 min |
| `s11_model_library.py [--v2]` | library of the two-state intermittent shot-noise model | ~9 min |
| `s12_model_inference.py [--v2]` | ABC inference per recording; out-of-fit prediction of T, residual q, global q | ~2 min |
| `s13_step5_clinical_anchor.py` | patient trait, hemisphere, electrode, STN length, held-out recalibration | ~3 min |
| `s13b_trait_control.py` | trait control outside the STN | <1 min |
| `s14_paper_fig1.py` | paper Figure 1 (record-selection flow, example decomposition) | ~1 min |
| `s17_bcs_full.py` | Beck–Cohen–Swinney tests per recording: relaxation time, noise-corrected cumulants of log β, q predicted from β, residual q in windows matched to T | ~40 min |
| `s18_bcs_tests.py` | group summaries, mixed models, held-out AUC and left-right agreement for the BCS tests; nested random effects | ~5 min |
| `s19_dropout_recheck.py` | diagnostic: change of every feature when dropouts are masked (292 affected recordings) | ~5 min |
| `s20_fig_bcs.py` | figure of the BCS tests (paper Figure 3) | <1 min |
| `s21a_extra_features.py` | aperiodic exponents and multi-unit rate at three thresholds | ~20 min |
| `s21b_T_robustness.py` | gain of T over richer baselines, analysis-choice sensitivity, per-patient consistency | ~5 min |
| `s21c_saturation_bilateral.py` | saturation dependence of the T contrast; inside-outside difference of bilateral agreement | ~1 min |
| `s23_size_vs_duration.py` | size (variance of log β) versus duration (T) of the variance fluctuations: which one q_glob, q_res and location follow | <1 min |

Conventions: the unit of inference is the patient (46). The deposit's train/validation/test split
shares patients across subsets and is never used. Random seeds are fixed in each script.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the data
deposit above.

## Licence

The MIT licence (see LICENSE) covers the code only: `scripts/`, including `scripts/prep/`.
The recordings are not included. Everything in `tables/`, `metadata/`, `logs/` and `figures/` is
derived from the deposit of Ciecierski & Mandat (2023), *RAW deep brain stimulation recordings*,
Mendeley Data, doi:10.17632/tr93krswn2.1, which is licensed CC BY-NC 3.0. These derived files are
distributed under the same terms (CC BY-NC 3.0, https://creativecommons.org/licenses/by-nc/3.0/):
non-commercial use, with attribution to the deposit and to this repository.
