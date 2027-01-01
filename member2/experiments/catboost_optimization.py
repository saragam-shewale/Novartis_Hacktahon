from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_TRIALS = 10
INNER_FOLDS = 3
THREADS = 4

FEATURE_PATH = OUTPUT / "patient_features.csv"
OOF_PATH = OUTPUT / "cleaned_data" / "oof_predictions.csv"

optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 80)
print("M2-003 CATBOOST SURVIVAL OPTIMIZATION")
print("=" * 80)

if not FEATURE_PATH.exists():
    raise FileNotFoundError(
        "Export the existing audited patient-level feature matrix "
        "to member2/outputs/patient_features.csv first."
    )

features = pd.read_csv(
    FEATURE_PATH,
    dtype={"USUBJID": str}
)

reference = pd.read_csv(
    OOF_PATH,
    dtype={"USUBJID": str}
)

assert features["USUBJID"].is_unique
assert reference["USUBJID"].is_unique
assert set(features["USUBJID"]) == set(reference["USUBJID"])

features = features.set_index("USUBJID").loc[
    reference["USUBJID"]
].reset_index()

excluded = {
    "USUBJID",
    "PROGRESS",
    "PROGRESSDAY",
    "STUDYTYPE",
    "fold",
    "event",
    "prediction",
    "followup_days_after_day99",
    "phase2_nested_elasticnet_risk"
}

feature_cols = [
    c for c in features.columns
    if c not in excluded
    and not c.lower().startswith("oof_")
    and not c.lower().startswith("target")
    and not c.lower().startswith("prediction")
]

X = features[feature_cols].copy()

if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
    raise ValueError(
        "Expected audited numeric patient-level features."
    )

X = X.replace([np.inf, -np.inf], np.nan)

time = reference["followup_days_after_day99"].to_numpy(
    dtype=float
)

event = reference["event"].to_numpy(dtype=int)

folds = reference["fold"].to_numpy(dtype=int)

assert len(X) == 1146
assert X.shape[1] > 0
assert set(folds) == set(range(5))
assert set(event) == {0, 1}
assert set(reference["STUDYTYPE"]) == {2}
assert np.isfinite(time).all()
assert (time > 0).all()

print("Patients:", len(X))
print("Features:", X.shape[1])
print("Events:", event.sum())
print("Censored:", len(event) - event.sum())


def aft_labels(t, e):
    upper = np.where(e == 1, t, -1.0)
    return np.column_stack([t, upper])


def score(t, e, risk):
    return concordance_index(t, -risk, e)


def make_model(params):
    params = params.copy()

    distribution = params.pop("distribution")
    scale = params.pop("scale")

    return CatBoostRegressor(
        **params,
        loss_function=(
            "SurvivalAft:"
            f"dist={distribution};scale={scale}"
        ),
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=THREADS,
        task_type="CPU", use_best_model=False
    )


def predict_risk(model, data):
    raw = model.predict(
        data,
        prediction_type="RawFormulaVal"
    )

    risk = -np.asarray(raw, dtype=float)

    assert np.isfinite(risk).all()

    return risk


def suggest_params(trial):
    return {
        "iterations": trial.suggest_int(
            "iterations", 300, 1200, step=100
        ),
        "depth": trial.suggest_int(
            "depth", 3, 6
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.10, log=True
        ),
        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg", 3.0, 30.0, log=True
        ),
        "random_strength": trial.suggest_float(
            "random_strength", 0.0, 5.0
        ),
        "distribution": trial.suggest_categorical(
            "distribution",
            ["Normal", "Logistic", "Extreme"]
        ),
        "scale": trial.suggest_float(
            "scale", 0.5, 2.0
        )
    }


oof = np.full(len(X), np.nan)

fold_results = []
trial_results = []

for outer_fold in sorted(np.unique(folds)):

    train_idx = np.flatnonzero(
        folds != outer_fold
    )

    valid_idx = np.flatnonzero(
        folds == outer_fold
    )

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    t_train = time[train_idx]
    e_train = event[train_idx]

    t_valid = time[valid_idx]
    e_valid = event[valid_idx]

    print("\n" + "=" * 70)
    print("OUTER FOLD:", outer_fold)
    print("Train patients:", len(train_idx))
    print("Validation patients:", len(valid_idx))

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

        for tr, va in inner_splits:

            model = make_model(params)

            model.fit(
                X_train.iloc[tr],
                aft_labels(
                    t_train[tr],
                    e_train[tr]
                )
            )

            risk = predict_risk(
                model,
                X_train.iloc[va]
            )

            value = score(
                t_train[va],
                e_train[va],
                risk
            )

            scores.append(value)

        mean_score = float(np.mean(scores))

        print(
            f"Fold {outer_fold} | "
            f"Trial {trial.number + 1}/{N_TRIALS} | "
            f"Inner C-index: {mean_score:.6f}"
        )

        return mean_score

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

    best_params = study.best_params

    final_model = make_model(best_params)

    final_model.fit(
        X_train,
        aft_labels(t_train, e_train)
    )

    valid_risk = predict_risk(
        final_model,
        X_valid
    )

    oof[valid_idx] = valid_risk

    fold_score = score(
        t_valid,
        e_valid,
        valid_risk
    )

    fold_results.append({
        "fold": int(outer_fold),
        "inner_best_score": study.best_value,
        "outer_c_index": fold_score,
        **best_params
    })

    trials = study.trials_dataframe()
    trials["outer_fold"] = outer_fold

    trial_results.append(trials)

    print("Best parameters:", best_params)
    print("Outer C-index:", round(fold_score, 6))

    pd.DataFrame(fold_results).to_csv(
        OUTPUT / "M2_003_fold_results.csv",
        index=False
    )

    pd.concat(
        trial_results,
        ignore_index=True
    ).to_csv(
        OUTPUT / "M2_003_optuna_trials.csv",
        index=False
    )

assert np.isfinite(oof).all()

reference["oof_catboost_optimized"] = oof

reference.to_csv(
    OUTPUT / "M2_003_oof_predictions.csv",
    index=False
)

report = pd.DataFrame(fold_results)

mean_score = report["outer_c_index"].mean()
fold_sd = report["outer_c_index"].std(ddof=1)

old_scores = []

for fold in sorted(np.unique(folds)):
    mask = folds == fold

    old_scores.append(
        score(
            time[mask],
            event[mask],
            reference.loc[
                mask, "oof_catboost_aft"
            ].to_numpy()
        )
    )

old_mean = np.mean(old_scores)

summary = pd.DataFrame([{
    "model": "CatBoost_Optimized",
    "mean_c_index": mean_score,
    "fold_sd": fold_sd,
    "original_catboost": old_mean,
    "delta": mean_score - old_mean
}])

summary.to_csv(
    OUTPUT / "M2_003_summary.csv",
    index=False
)

print("\n" + "=" * 80)
print("FINAL CATBOOST OPTIMIZATION RESULTS")
print("=" * 80)

print(report.to_string(index=False))
print(summary.to_string(index=False))

print("\nM2-003 COMPLETED")

