# Feature ablation report

```text
                     feature_group_or_set  included_features  studytype2_mean_fold_c_index  delta_vs_baseline  folds_better_than_baseline                                   status
                         demographic_only                  3                        0.5502            -0.0610                      0.0000                                completed
             disease_characteristics_only                 12                        0.6094            -0.0018                      2.0000                                completed
             baseline_demographic_disease                 15                        0.6112             0.0000                      0.0000                                completed
          baseline_plus_prior_medications                 42                        0.6216             0.0103                      3.0000                                completed
baseline_plus_prior_radiation_and_surgery                 44                        0.6127             0.0015                      2.0000                                completed
                baseline_plus_vital_signs                 65                        0.6034            -0.0078                      1.0000                                completed
                       baseline_plus_ECOG                 29                        0.6173             0.0061                      3.0000                                completed
                        baseline_plus_ECG                 79                        0.6123             0.0010                      2.0000                                completed
            baseline_plus_quality_of_life                 70                        0.6099            -0.0013                      3.0000                                completed
      combined_baseline_plus_longitudinal                198                        0.6117             0.0005                      3.0000                                completed
  combined_baseline_plus_prior_treatments                 71                        0.6284             0.0172                      4.0000                                completed
                 combined_full_engineered                254                        0.6271             0.0159                      4.0000                                completed
       adverse_events_and_medical_history                268                           NaN                NaN                         NaN blocked_temporal_availability_unverified
```

Deltas are paired fold-mean differences from the demographic+disease baseline (mean C-index 0.611210) using identical validation folds. They are descriptive comparisons, not independently tested treatment effects. The AE/medical-history group is blocked because Day-99 availability is unverified.
