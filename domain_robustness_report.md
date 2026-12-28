# Phase 2 domain robustness report

## What is and is not validated

- Labeled training data contain 1146 patients, all STUDYTYPE=2 ({2: 1146}); this report contains no STUDYTYPE=1 outcome validation.
- The local test file contains 6 synthetic placeholder patients ({1: 3, 2: 3}). Their feature summaries are descriptive file-compatibility checks only, not representative domain-shift estimates.
- No labels or unobserved training distributions were imputed or invented. The official two-domain mean C-index remains unavailable locally.

## Audited risks

- 60 training all-zero features are retained in the audit; they are not automatically discarded as potentially domain-specific indicators.
- `THERAPY5` is zero in training and nonzero in some synthetic test rows. It is not used as a predictor pending a verified feature dictionary.
- ECG `QRSINTERV` and `PRINTERV` missingness is documented in `cleaned_data/missingness_report.csv`; structural absence is not filled with fabricated measurements.
- Feature-wise descriptive summaries are in `phase2_domain_distribution_report.csv`. Test groups are tiny and synthetic, so mean/median differences and missingness rates are not inferential domain-shift estimates.
- Fold-specific coefficient consistency is in `phase2_coefficient_stability.csv`; it describes STUDYTYPE=2 resampling instability only and does not establish cross-domain transportability.
- AE/SAE/CTC/MH/CM fields remain excluded from ablation and deployment because their Day-99 availability is unverified.

## Nested-CV robustness

- Outer fold C-indices: [0.594271, 0.61394, 0.650063, 0.615888, 0.655924]; mean 0.626017, sample SD 0.026119, descriptive 95% interval [0.593586, 0.658449].
- Selected preprocessing/regularization configurations by outer fold: {"a20_l1_08_standard_median_noind": 4, "a20_l1_08_standard_median_top50": 1}.
- The nested estimate evaluates inner-CV selection, not an independent trial-domain test.

## Optional model dependency/API status

Local availability: `{"numpy": "2.2.2", "pandas": "3.1.2", "scipy": "1.15.1", "scikit-learn": "1.6.1", "sksurv": "not installed", "xgboost": "not installed", "catboost": "not installed"}`. Kaggle's offline image and its exact versions are not accessible from this environment; therefore RSF, XGBoost AFT, and CatBoost SurvivalAft were not scored in Phase 2 unless they had executable OOF outputs. All three are recorded without scores where blocked. Before running on Kaggle, confirm the installed package version and its survival API/label interval behavior; do not install from the network during competition execution.


## ECG missingness evidence

The table below reports the available raw-table counts; absent measurements remain missing:

```
  dataset    column  rows  missing_count  missing_percent
train_ECG QRSINTERV  2324            161         6.927711
train_ECG  PRINTERV  2324            329        14.156627
 test_ECG QRSINTERV     6              3        50.000000
 test_ECG  PRINTERV     6              3        50.000000
```
