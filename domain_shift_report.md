# Domain shift audit

## Evidence

- Labeled train: 1146 patients; STUDYTYPE counts: {2: 1146}.
- Local test: 6 patients; STUDYTYPE counts: {1: 3, 2: 3}.
- Labeled training contains no STUDYTYPE=1 outcomes. Test has visible domains [1, 2], but only six synthetic placeholder rows; these cannot establish domain distributions or validate domain-1 discrimination.
- All-zero training columns are preserved in `cleaned_data/all_zero_features.csv` and not removed from model features solely for being zero. The audit found 59 all-zero SAEHLG/CMATC aliases; date-free `THERAPY*` indicators are excluded from predictors pending a data dictionary. `THERAPY5` is zero throughout labeled training and nonzero in 1 of the six synthetic test rows (including 1 StudyType=1 placeholder rows); this is a compatibility flag, not evidence of population prevalence.
- Column/missingness compatibility is available in `cleaned_data/feature_compatibility_report.csv`; per-source missingness is in `cleaned_data/missingness_report.csv`. These are descriptive for these files only.
- ECG missingness is row-level: QRSINTERV 161/2324 train and 3/6 test values missing; PRINTERV 329/2324 train and 3/6 test values missing. Test rates are based on only six placeholder rows. Any model imputation is fitted within each training fold; no domain values are invented.

## Interpretation limits

`domain_comparison.csv` compares the labeled STUDYTYPE=2 training cohort with the six visible synthetic test rows, including their domains. It is not a representative domain-shift estimate. No STUDYTYPE=1 C-index, calibration, or generalization claim is made. Do not remove all-zero columns just because their signal is absent in labeled StudyType 2; verify semantics and availability with the competition data dictionary.

## Generated evidence

- `all_zero_features.csv`
- `feature_compatibility_report.csv`
- `missingness_report.csv`
- `domain_comparison.csv`
- `survival_model_comparison.csv`
- `experiment_log.csv`
