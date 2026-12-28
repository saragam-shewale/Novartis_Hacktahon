# Phase 2 validation audit

## Frozen Phase 1 champion

- Experiment: `enet-full_engineered-a20.0-l10.8`; model: `ElasticNetCox`; feature set: `full_engineered`.
- Score `0.6270` was the arithmetic mean of the five fold-specific STUDYTYPE=2 Harrell C-indices, not the pooled OOF C-index.
- Fold C-indices: [0.605903, 0.610642, 0.650242, 0.612434, 0.655924].
- Mean: 0.627029; sample SD: 0.023987; descriptive t-based 95% interval: [0.597245, 0.656813].
- Pooled OOF C-index diagnostic: 0.624579. This is not used as the primary estimate because risk-score scales from independently fitted folds need not be comparable.
- The interval is descriptive only: CV folds overlap in their training patients and are not independent replicates.

## Checks

- IDs are unique in training and exactly cover the frozen OOF file; every patient has one held-out prediction.
- No patient overlaps between the train and validation indices in any fold; event/censoring status is the stratification variable.
- Follow-up is `PROGRESSDAY - 99`; `PROGRESS` is the event indicator. Neither outcome nor ID nor `STUDYTYPE` is used as a predictor.
- The existing preprocessing is fit within each training fold before transforming that fold's validation patients.
- Higher risk correctly yields a higher C-index for an earlier event; reversed risk yields the inverse direction in a two-patient test.
- All local validation results are STUDYTYPE=2 only. The six local test rows are synthetic placeholders and cannot validate STUDYTYPE=1.


## Phase 2 nested optimization

- Nested outer fold C-indices: [0.594271, 0.61394, 0.650063, 0.615888, 0.655924].
- Nested mean 0.626017; sample SD 0.026119; descriptive 95% interval [0.593586, 0.658449].
- Final-selection rule: retain the frozen Phase 1 submission unless nested outer CV exceeds the frozen champion by more than 0.01 and is higher in at least four of five corresponding folds.
- Final decision: retain frozen Phase 1 submission; nested-CV improvement did not exceed the predeclared >0.01 and 4-of-5-fold criterion.
