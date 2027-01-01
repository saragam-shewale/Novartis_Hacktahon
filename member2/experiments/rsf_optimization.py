from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

SEED = 42
N_TRIALS = 10
INNER_FOLDS = 3
THREADS = 4

optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 70)
print("M2-005 RANDOM SURVIVAL FOREST OPTIMIZATION")
print("=" * 70)

features = pd.read_csv(
    OUTPUT / "patient_features.csv",
    dtype={"USUBJID": str}
)

reference = pd.read_csv(
    OUTPUT / "M2_004_oof_predictions.csv",
    dtype={"USUBJID": str}
)

assert features["USUBJID"].is_unique
assert reference["USUBJID"].is_unique
assert set(features["USUBJID"]) == set(reference["USUBJID"])

X = features.set_index("USUBJID").loc[
    reference["USUBJID"]
]

forbidden = {
    "PROGRESS",
    "PROGRESSDAY",
    "STUDYTYPE",
    "event",
    "fold",
    "prediction",
    "followup_days_after_day99"
}

assert not forbidden.intersection(X.columns)

assert not any(
    c.lower().startswith(("oof_", "target", "prediction"))
    for c in X.columns
)

X = X.apply(pd.to_numeric, errors="raise")
X = X.replace([np.inf, -np.inf], np.nan)

time = reference["followup_days_after_day99"].to_numpy(float)
event = reference["event"].to_numpy(int)
folds = reference["fold"].to_numpy(int)

assert X.shape == (1146, 254)
assert set(event) == {0, 1}
assert set(folds) == set(range(5))
assert set(reference["STUDYTYPE"]) == {2}
assert np.isfinite(time).all()
assert (time > 0).all()

y = Surv.from_arrays(
    event=event.astype(bool),
    time=time
)

print("Patients:", len(X))
print("Features:", X.shape[1])
print("Events:", event.sum())
print("Censored:", len(event) - event.sum())


def score(t, e, risk):

    risk = np.asarray(risk, dtype=float)

    assert np.isfinite(risk).all()

    return float(
        concordance_index(t, -risk, e)
    )


def make_model(params):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )
        ),
        (
            "rsf",
            RandomSurvivalForest(
                **params,
                random_state=SEED,
                n_jobs=THREADS,
                low_memory=True
            )
        )
    ])


def suggest_params(trial):

    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 400, step=100
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 3, 10
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split", 10, 50
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 5, 25
        ),

        "max_features": trial.suggest_float(
            "max_features", 0.1, 0.8
        ),

        "max_samples": trial.suggest_float(
            "max_samples", 0.65, 1.0
        )
    }


# Synthetic survival smoke test

rng = np.random.default_rng(SEED)

sx = rng.normal(size=(200, 4))

st = np.exp(
    5 - 1.5 * sx[:, 0]
    + rng.normal(0, 0.15, 200)
)

se = np.ones(200, dtype=bool)
se[::5] = False

sx[::10, 2] = np.nan

sy = Surv.from_arrays(
    event=se,
    time=st
)

smoke = make_model({
    "n_estimators": 50,
    "max_depth": 4,
    "min_samples_leaf": 5
})

smoke.fit(sx[:150], sy[:150])

smoke_risk = smoke.predict(sx[150:])

smoke_score = score(
    st[150:],
    se[150:],
    smoke_risk
)

assert smoke_score > 0.65

print("RSF smoke test: PASS")
print("Synthetic C-index:", smoke_score)


# Nested cross-validation

oof = np.full(len(X), np.nan)

fold_results = []
trial_results = []

for outer_fold in sorted(np.unique(folds)):

    tr = np.flatnonzero(folds != outer_fold)
    va = np.flatnonzero(folds == outer_fold)

    X_train = X.iloc[tr]
    X_valid = X.iloc[va]

    y_train = y[tr]

    t_train = time[tr]
    e_train = event[tr]

    print("\n" + "=" * 70)
    print("OUTER FOLD:", outer_fold)
    print("Training patients:", len(tr))
    print("Validation patients:", len(va))

    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + int(outer_fold)
    )

    inner_splits = list(
        inner_cv.split(X_train, e_train)
    )

    def objective(trial):

        params = suggest_params(trial)

        scores = []

        for itr, iva in inner_splits:

            model = make_model(params)

            model.fit(
                X_train.iloc[itr],
                y_train[itr]
            )

            risk = model.predict(
                X_train.iloc[iva]
            )

            scores.append(
                score(
                    t_train[iva],
                    e_train[iva],
                    risk
                )
            )

        result = float(np.mean(scores))

        print(
            f"Fold {outer_fold} | "
            f"Trial {trial.number + 1}/{N_TRIALS} | "
            f"Inner C-index: {result:.6f}"
        )

        return result

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=SEED + int(outer_fold)
        )
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        n_jobs=1
    )

    best = study.best_params

    final_model = make_model(best)

    final_model.fit(X_train, y_train)

    risk = final_model.predict(X_valid)

    assert np.isfinite(risk).all()

    oof[va] = risk

    outer_score = score(
        time[va],
        event[va],
        risk
    )

    fold_results.append({
        "fold": int(outer_fold),
        "inner_best_score": study.best_value,
        "outer_c_index": outer_score,
        **best
    })

    trials = study.trials_dataframe()
    trials["outer_fold"] = outer_fold

    trial_results.append(trials)

    print("Best parameters:", best)
    print("Outer C-index:", round(outer_score, 6))

    pd.DataFrame(fold_results).to_csv(
        OUTPUT / "M2_005_fold_results.csv",
        index=False
    )

    pd.concat(
        trial_results,
        ignore_index=True
    ).to_csv(
        OUTPUT / "M2_005_optuna_trials.csv",
        index=False
    )

assert np.isfinite(oof).all()

reference["oof_rsf_optimized"] = oof

reference.to_csv(
    OUTPUT / "M2_005_oof_predictions.csv",
    index=False
)


# Compare all seven models

models = {
    "ElasticNet": "oof_elastic_a20.0_l10.8",
    "CatBoost_Original": "oof_catboost_aft",
    "CatBoost_Optimized": "oof_catboost_optimized",
    "RSF_Original": "oof_rsf_config1",
    "RSF_Optimized": "oof_rsf_optimized",
    "XGBoost_AFT": "oof_xgboost_aft",
    "XGBoost_Cox": "oof_xgboost_cox"
}

results = []

for name, column in models.items():

    assert np.isfinite(reference[column]).all()

    scores = []

    for fold in sorted(np.unique(folds)):

        mask = folds == fold

        scores.append(
            score(
                time[mask],
                event[mask],
                reference.loc[mask, column].to_numpy()
            )
        )

    results.append({
        "model": name,
        "mean_c_index": np.mean(scores),
        "fold_sd": np.std(scores, ddof=1),
        "worst_fold": min(scores),
        **{
            f"fold_{i}": s
            for i, s in enumerate(scores)
        }
    })

report = pd.DataFrame(results).sort_values(
    "mean_c_index",
    ascending=False
)

report.to_csv(
    OUTPUT / "M2_005_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(report.round(6).to_string(index=False))

print("\nM2-005 RSF OPTIMIZATION COMPLETED")
