from pathlib import Path
import numpy as np
import pandas as pd
import optuna
import xgboost as xgb

from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

SEED = 42
N_TRIALS = 10
INNER_FOLDS = 3
THREADS = 4

optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 70)
print("M2-004 XGBOOST COX SURVIVAL OPTIMIZATION")
print("=" * 70)

features = pd.read_csv(
    OUTPUT / "patient_features.csv",
    dtype={"USUBJID": str}
)

reference = pd.read_csv(
    OUTPUT / "M2_003_oof_predictions.csv",
    dtype={"USUBJID": str}
)

assert features["USUBJID"].is_unique
assert reference["USUBJID"].is_unique
assert set(features["USUBJID"]) == set(reference["USUBJID"])

features = features.set_index("USUBJID").loc[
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

assert not forbidden.intersection(features.columns)
assert not any(
    c.lower().startswith(("oof_", "target", "prediction"))
    for c in features.columns
)

X = features.apply(pd.to_numeric, errors="raise")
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

print("Patients:", len(X))
print("Features:", X.shape[1])
print("Events:", event.sum())
print("Censored:", len(event) - event.sum())


def cox_labels(t, e):
    return np.where(e == 1, t, -t)


def score(t, e, risk):
    return float(concordance_index(t, -risk, e))


def make_model(params):
    return xgb.XGBRegressor(
        **params,
        objective="survival:cox",
        eval_metric="cox-nloglik",
        tree_method="hist",
        random_state=SEED,
        n_jobs=THREADS,
        verbosity=0
    )


def predict_risk(model, data):
    risk = np.asarray(
        model.predict(data, output_margin=True),
        dtype=float
    )
    assert np.isfinite(risk).all()
    return risk


def suggest_params(trial):
    return {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 700, step=100
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 5
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.10, log=True
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 2, 20
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.65, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.001, 10.0, log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1.0, 30.0, log=True
        ),
        "gamma": trial.suggest_float(
            "gamma", 0.0, 3.0
        )
    }


# Synthetic survival smoke test

rng = np.random.default_rng(SEED)

sx = rng.normal(size=(200, 4))
st = np.exp(
    5 - 1.5 * sx[:, 0]
    + rng.normal(0, 0.15, 200)
)

se = np.ones(200, dtype=int)
se[::5] = 0

smoke = make_model({
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.05
})

smoke.fit(
    sx[:150],
    cox_labels(st[:150], se[:150])
)

smoke_risk = predict_risk(smoke, sx[150:])

smoke_score = score(
    st[150:],
    se[150:],
    smoke_risk
)

assert smoke_score > 0.65

print("XGBoost Cox smoke test: PASS")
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
                cox_labels(
                    t_train[itr],
                    e_train[itr]
                )
            )

            risk = predict_risk(
                model,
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

    final_model.fit(
        X_train,
        cox_labels(t_train, e_train)
    )

    risk = predict_risk(final_model, X_valid)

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
        OUTPUT / "M2_004_fold_results.csv",
        index=False
    )

    pd.concat(
        trial_results,
        ignore_index=True
    ).to_csv(
        OUTPUT / "M2_004_optuna_trials.csv",
        index=False
    )

assert np.isfinite(oof).all()

reference["oof_xgboost_cox"] = oof

reference.to_csv(
    OUTPUT / "M2_004_oof_predictions.csv",
    index=False
)

models = {
    "ElasticNet": "oof_elastic_a20.0_l10.8",
    "CatBoost_Original": "oof_catboost_aft",
    "CatBoost_Optimized": "oof_catboost_optimized",
    "RSF": "oof_rsf_config1",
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
    OUTPUT / "M2_004_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(report.round(6).to_string(index=False))
print("\nM2-004 XGBOOST COX COMPLETED")
