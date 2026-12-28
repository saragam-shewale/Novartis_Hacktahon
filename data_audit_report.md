# Pre-implementation audit

## Scope inspected

Read every code and markdown cell in `novartis_hackathon.ipynb`, inspected `main.py`, and read the headers, rows, identifiers, and label distributions for all files under `cleaned_data/` and `dataset/`.

## Dataset facts

- `cleaned_data/train.csv`: 1,146 unique patients; every labeled record has `STUDYTYPE=2`; `PROGRESS` has 606 events and 540 censored observations.
- `PROGRESSDAY` ranges from 100 to 2,515 days. The survival follow-up clock must therefore start at the Day-99 landmark (`PROGRESSDAY - 99`).
- `cleaned_data/test.csv` and `sample_submission.csv` each contain six rows. Test has three rows in each study domain; this synthetic-size file is not a representative validation cohort.
- The eight longitudinal/history tables are repeated-record tables, with train row counts from 738 to 4,632. Several contain multiple observations per patient.
- Main train/test schemas differ by the two outcome columns, as expected. Test records contain some pre-Day-0 measurements; those do not satisfy the requested Day 0–99 longitudinal window.
- The checked local Python environment has NumPy 2.2.2, pandas 3.1.2, SciPy 1.15.1, scikit-learn 1.6.1, and nbformat 5.11.0. `lifelines`, `scikit-survival`, `xgboost`, and `catboost` are not installed.

## Existing notebook findings

1. It trained a binary random-forest classifier on `PROGRESS`, using ROC AUC/average precision rather than right-censor-aware survival ranking.
2. Its holdout split stratified only on the event label, not a patient-level survival cross-validation workflow; it did not calculate Harrell's C-index or OOF predictions.
3. It filtered all longitudinal records after Day 0, excluding valid Day 1–99 observations. Its prior-treatment tables were treated like visit tables even though their dates can precede Day 0.
4. It applied generic mean/min/max/std/last aggregations to every numeric side-table field without using field meanings or distinguishing repeated measurements from coded categories.
5. It excluded `PROGRESSDAY`, but did not use it as the survival time or subtract the landmark. The new workflow must exclude both target fields from predictors.
6. It used all main-table columns except IDs/targets. Without a data dictionary this risks using post-baseline summaries. The replacement explicitly curates baseline predictors, reports excluded/ambiguous fields, and retains all-zero features for auditing.
7. The previous synthetic test output contains only six predictions; no StudyType=1 labeled patients are available for local domain-1 validation.
8. The previous notebook's local holdout ROC AUC (0.5849) is not comparable to the competition's domain-stratified survival C-index.

## Required corrections

Use the Day-99 landmark time, right-censoring indicator, a direction-tested Harrell C-index, shared event-stratified folds, and fold-local preprocessing. Restrict visit measurements to Day 0–99 inclusive; retain eligible prior-treatment history based on its start/end semantics. Report study-domain and missingness compatibility explicitly. Survival libraries absent from this environment must be logged as unavailable rather than reported as completed experiments.

## Executed survival baseline results

- CV: 5-fold event-stratified patient folds; identical fold assignments for all fitted experiments.
- Full engineered ridge-stabilized CoxPH (`alpha=10`) mean fold C-index (STUDYTYPE=2 only): 0.5883.
- Selected full-feature candidate: ElasticNetCox; STUDYTYPE=2 mean fold C-index: 0.6271.
- The official two-domain mean remains unavailable because there are no labeled STUDYTYPE=1 patients.
- Optional package states: {'numpy': '2.2.2', 'pandas': '3.1.2', 'scipy': '1.15.1', 'scikit-learn': '1.6.1', 'sksurv': 'not installed', 'xgboost': 'not installed', 'catboost': 'not installed'}.
- Final predictions are unthresholded risk scores; larger means higher risk. The six local test rows are not representative validation data.
