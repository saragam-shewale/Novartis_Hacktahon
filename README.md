# Novartis Day-99 survival baseline

## Run

1. Keep the notebook at the project root and ensure `cleaned_data/` contains `train.csv`, `test.csv`, `sample_submission.csv`, and the eight `train/` and `test/` side-table CSVs.
2. Open `novartis_hackathon.ipynb` from the repository root and run all cells, or execute it with:

   ```powershell
   python -m jupyter nbconvert --to notebook --execute --inplace novartis_hackathon.ipynb
   ```

3. The notebook verifies its data schema and prediction constraints, creates shared patient-level event-stratified folds, fits the core Cox models, records optional-model availability, and writes the outputs below.

The local tested core stack is Python 3.13, NumPy 2.2.2, pandas 3.1.2, SciPy 1.15.1, scikit-learn 1.6.1, matplotlib, Jupyter, and nbformat. No packages are installed by the notebook. In the checked local kernel, `scikit-survival`, `xgboost`, and `catboost` were unavailable. Their experiments are explicitly logged as blocked; install/preload the matching libraries in an offline environment before expecting those experiments to train. In a Kaggle offline kernel, use only packages already present in the selected image or attached competition data.

## Method

- Landmark survival time is `PROGRESSDAY - 99`; `PROGRESS` is the event indicator. Both outcome fields, `USUBJID`, and `STUDYTYPE` are excluded from predictors.
- Visit tables use Day 0–99 inclusive. Prior-medication, radiation, and surgery records with known start/surgery dates no later than Day 99 may include negative historical days; end dates are capped at Day 99. Unknown starts and future starts are excluded. Missing treatment end dates are not interpreted as proof of ongoing treatment.
- Repeated records are aggregated by patient before one-to-one left joins. Numerical assessments get count, earliest/latest, mean, median, min/max, standard deviation, change, and time-since-last summaries where applicable. Coded categories get frequency/unique-count features.
- Models are evaluated on identical five-fold patient-level folds stratified by event status. Preprocessing is fit inside each training fold. Harrell C-index uses larger risk for shorter survival and is tested for direction.
- CoxPH uses a disclosed ridge penalty (`alpha=10`) because unpenalized high-dimensional fits did not converge reliably in this small cohort. Elastic Net Cox compares three penalty strengths/mixes. This is a regularized baseline, not an unpenalized Cox estimate.
- RSF uses `scikit-survival`; XGBoost AFT uses lower/upper censoring bounds; CatBoost SurvivalAft uses interval labels with upper bound `-1` for right-censored records. Optional experiments run only if the corresponding library is available.
- The main table has many ambiguous adverse-event and history summary columns. These are excluded until a data dictionary confirms that they are available at Day 99. Date-free `THERAPY*` fields are audited but excluded. All-zero training columns are reported and not dropped solely because they are all zero.

## Validation limitations

The local labeled data has 1,146 STUDYTYPE=2 patients and no labeled STUDYTYPE=1 patients. The six local test rows are synthetic placeholders, not a validation cohort. The notebook therefore reports only STUDYTYPE=2 cross-validation performance. Domain-1 C-index and the official two-domain mean remain unavailable and are not fabricated. The experimental scores should not be interpreted as evidence that the competition can be won.

The Cox PH assumption output is an exploratory Schoenfeld-residual time-trend screen with unadjusted p-values, not a formal assumption test. Verify proportional hazards more formally with an installed survival library before clinical interpretation.

## Outputs

Repository root:

- `submission.csv` — exact sample schema and ID order; raw risk scores (higher means greater progression risk).
- `survival_model_comparison.csv` — cross-validation comparison by feature set and model, with blocked dependencies explicit.
- `experiment_log.csv` — configuration, domain-2 fold scores, runtime, status, and decision.
- `data_audit_report.md` — pre-change audit and executed-run appendix.
- `domain_shift_report.md` — data-domain facts and limitations.

`cleaned_data/`:

- `submission.csv` — same survival predictions.
- `oof_predictions.csv` — held-out risk predictions for each labeled patient and fitted experiment.
- `missingness_report.csv`, `all_zero_features.csv`, `feature_compatibility_report.csv`, and `domain_comparison.csv`.
- `cox_feature_importance.csv` and `cox_ph_assumption_screen.csv`.

The notebook uses only the local data, does not call external services, and makes no network dependency install attempts.

## Phase 2 survival experiments

Run `novartis_hackathon.ipynb` from the repository root, top to bottom, with the recorded local Python packages already available. Phase 2 freezes the pre-existing results in `phase1_baseline/`, audits the original folds, runs same-fold Elastic-Net feature ablations and nested hyperparameter selection, then writes the validation, ablation, optimization, ensemble, and domain-robustness reports at the repository root. Optional RSF/XGBoost/CatBoost experiments are not scored unless their packages and APIs execute successfully; Kaggle offline package availability must be checked in that environment. No STUDYTYPE=1 validation is possible from the current labeled data. The submission is only promoted from the frozen baseline when the predeclared nested-CV improvement criterion in the notebook is met.

Phase 2 outputs include `feature_ablation_report.csv`/`.md`, `hyperparameter_optimization_report.csv`, `ensemble_comparison.csv`, `validation_audit_report.md`, and `domain_robustness_report.md`. Nested fold results and OOF risk are in `phase2_nested_cv_folds.csv` and `phase2_nested_oof_predictions.csv`; coefficient stability and descriptive feature distributions are in `phase2_coefficient_stability.csv` and `phase2_domain_distribution_report.csv`. The exact pre-Phase-2 experiment log, comparison, OOF predictions, and submission are preserved in `phase1_baseline/`.
