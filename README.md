# Reproducibility Code and Analysis Manifests (Manuscript ID: biology-4702472)

This archive provides the complete end-to-end Python source code, preprocessing and
artifact-veto spike detection algorithms, Gamma Oscillation Regularity (GOR) and
rank-based Gaussian Copula Effective Transfer Entropy (EffTE) estimators, statistical
models (HC3 multivariable OLS and subject-clustered exchangeable GEE), figure
rendering scripts, and canonical summary tables aligned 1-to-1 with the manuscript.

## 1. Clinical EEG Dataset Access
Raw EDF recordings from the **TUH EEG Epilepsy Corpus (v3.0.0)** are available from
the Temple University Neural Engineering Data Consortium (NEDC:
https://isip.piconepress.com/projects/tuh_eeg/). In compliance with the NEDC Data
Usage Agreement, no raw EEG waveform data or clinical text reports are redistributed.

## 2. Environment Configuration
```bash
pip install -r requirements.txt
export TUEP_ROOT="/path/to/tuh_eeg_epilepsy_v3.0.0"
export BIOLOGY_OUT_DIR="./output"
```

## 3. End-to-End Execution Pipeline
```bash
python3 code/step1_core_preprocessing_and_gor.py
python3 code/step2_copula_te_multilag.py
python3 code/step3_spatial_distance_and_clinical.py
python3 code/step4_lag20ms_sensitivity_suite.py
python3 code/step5_generate_all_figures.py
```

## 4. Manifests & Canonical Tables (`manifests_and_tables/`)
- `TUEP_2821_EDF_Analysis_Manifest.csv`: Complete manifest of all 2,821 EDF files.
- `Age_Matched_174Subjects_Manifest.csv`: 1:1 age-matched sensitivity cohort (N = 174).
- `Table1_PartI_*.csv` to `Table1_PartIII_*.csv`: Main Manuscript Table 1.
- `Table2_PartA_*.csv` to `Table2_PartD_*.csv`: Main Manuscript Table 2.
- `TableS1_*.csv` to `TableS4_*.csv`: Supplementary Tables S1-S4.
- `manifests_and_tables/TableS1_PartB_SpikeCoreExcised_and_SurrogateNull.csv`: Subject-level phase-specific circular-shift surrogate null tests and spike-core-excised peri-IED verification (n = 56).
- `manifests_and_tables/Medication_Unique_Tokens_Validation.csv`: Exhaustive manual/programmatic classification audit of all 473 unique medication tokens extracted from TUEP v3.0.0 metadata_v00r.xlsx (55 ASM tokens vs. 418 non-ASM tokens).
