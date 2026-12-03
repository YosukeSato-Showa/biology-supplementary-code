# Reproducibility Code, Methodological Audit & Blinded Validation Archive (Manuscript ID: biology-4702472)

This archive (34 files) provides the complete end-to-end Python analysis pipeline (`step1`–`step11`),
standardized 18-channel longitudinal TCP bipolar preprocessing, non-overlapping blinded IED validation
sampling and epoch-level scores (`N = 120` 10-second pages; primary independent Rater 1 and secondary
Rater 2), Sample Entropy / Gamma Oscillation Regularity (GOR) variance-scaling audit, and the stepwise
Gaussian Copula Transfer Entropy methodological audit (shared-electrode exclusion, BIC multi-lag immediate
target-history conditioning, three-scenario 300-trial 18-channel volume-conduction/propagation simulation,
1:1 amplitude/morphology matching against largely non-epileptiform referral transients, minimum detectable
effect [MDE] power calculations, and time-reversal testing).

## 1. NEDC Data Usage Agreement Compliance
Raw EDF recordings and clinical text reports from the **Temple University Hospital EEG Epilepsy Corpus
(TUEP v3.0.0)** are **NOT** redistributed in this repository and must be obtained directly from the
Neural Engineering Data Consortium (https://isip.piconepress.com/projects/tuh_eeg/) under the standard
NEDC Data Usage Agreement. Only de-identified relative corpus identifiers and derived summary metrics
are archived here.

## 2. Environment Setup & Execution Order
```bash
pip install -r requirements.txt
export TUEP_ROOT="/path/to/tuh_eeg_epilepsy_v3.0.0"
export BIOLOGY_OUT_DIR="./output"

python3 code/step1_core_preprocessing_and_gor.py
python3 code/step2_copula_te_multilag.py
python3 code/step3_spatial_distance_and_clinical.py
python3 code/step4_lag20ms_sensitivity_suite.py
python3 code/step6_round2_methodological_audit.py
python3 code/step7_round2_matching_and_trends.py
python3 code/step8_sample_blinded_120epochs_viewer.py
python3 code/step9_evaluate_dual_rater_validation.py
python3 code/step10_render_all_600dpi_figures.py
python3 code/step11_three_scenario_simulation_and_figures.py
```

## 3. Complete Manifests & Canonical Tables (`manifests_and_tables/`, 20 files)
- `TUEP_2821_EDF_Analysis_Manifest.csv`: File-by-file QC, native sampling rate, ictal-masking, and locked event audit across all 2,821 EDFs.
- `Age_Matched_174Subjects_Manifest.csv`: Deterministic 1:1 ≤5.0-year caliper age-matched cohort (`N = 174`: 87 vs. 87).
- `Medication_Unique_Tokens_Validation.csv`: Exhaustive lexical classification audit of all 473 unique medication tokens from `DOCS/metadata_v00r.xlsx` (55 ASM vs. 418 non-ASM).
- `Blinded_120Epochs_DualRater_Validation_Scores.csv`: Epoch-level identifiers, strata, timestamps, channels, primary independent Rater 1 (Dr. Y. Kawauchi) scores, and secondary Rater 2 (Prof. Y. Sato) scores across all 120 blinded 10-s, 18-channel TCP pages.
- `Sampling_Frame_Weights_Metadata.json`: Exact 6.0-s decision window counts across Epilepsy and Referral cohorts for inverse-probability sampling-weighted (IPW) sensitivity and specificity.
- `Simulation_18Ch_Bipolar_3Scenarios_300Trials.csv` & `TableS5_Simulation_3Scenarios_Summary.csv`: Trial-level and summary outputs of the 300-trial, 3-scenario 18-channel TCP bipolar simulation (pure instantaneous SNR mixing, combined instantaneous mixing + 20-ms propagation, and pure ~20-ms propagation).
- `Table1_PartI_Cohort_Demographics_and_Detection.csv`, `Table1_PartII_Clinical_Comorbidities_N200.csv`, `Table1_PartIII_DualRater_120Epochs_Summary.csv`: Canonical Table 1 source tables.
- `Table2A_Static_OLS_FullModel.csv`, `Table2B_SpikeFree_GOR_and_Controls.csv`, `Table2_PartC_Round2_Audit_Estimators_GEE.csv`, `Table2_PartD_Local_GOR_Variance_Scaling_Audit.csv`, `Table2C_Lag20ms_Complete_Sensitivity_GEE.csv`, `Table2C_MultiLag_and_Window_GEE.csv`: Canonical Table 2 & Supplementary Table S1A source tables.
- `TableS1_PartB_PrimaryCopulaTE_SpikeExcised_and_SurrogateNull.csv`, `TableS2_Spatial_Distance_Gradient_GEE.csv`, `TableS3_Unilateral_vs_Multifocal_Subject_Metrics.csv`, `TableS4_Unified_CopulaTE_Static_OLS_N200.csv`: Canonical Supplementary Tables S1B–S4.
