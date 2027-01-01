from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

OOF_PATH = OUTPUT / "cleaned_data" / "oof_predictions.csv"
FROZEN_PATH = OUTPUT / "phase1_baseline" / "phase1_oof_predictions.csv"

MODELS = {
    "ElasticNet": "oof_elastic_a20.0_l10.8",
    "CatBoost": "oof_catboost_aft",
    "RSF": "oof_rsf_config1",
    "XGBoost": "oof_xgboost_aft",
}

df = pd.read_csv(OOF_PATH, dtype={"USUBJID": str})
frozen = pd.read_csv(FROZEN_PATH, dtype={"USUBJID": str})

# OOF validation
assert len(df) == 1146
assert df["USUBJID"].is_unique
assert frozen["USUBJID"].is_unique
assert set(df["USUBJID"]) == set(frozen["USUBJID"])

frozen = frozen.set_index("USUBJID").loc[df["USUBJID"]]

assert np.array_equal(
    df["fold"].to_numpy(),
    frozen["fold"].to_numpy()
), "Fold alignment failed"

assert set(df["fold"]) == set(range(5))
assert set(df["STUDYTYPE"]) == {2}
assert set(df["event"]) == {0, 1}
assert (df["followup_days_after_day99"] > 0).all()
assert np.isfinite(df[list(MODELS.values())]).all().all()

print("OOF alignment checks passed.")

# Within-fold percentile ranking
ranks = pd.DataFrame(index=df.index)

for name, column in MODELS.items():
    ranks[name] = df.groupby("fold")[column].rank(
        method="average",
        pct=True
    )


def evaluate(name, risk):
    scores = []

    for fold in sorted(df["fold"].unique()):
        mask = df["fold"] == fold

        score = concordance_index(
            df.loc[mask, "followup_days_after_day99"],
            -risk.loc[mask],
            df.loc[mask, "event"]
        )

        scores.append(score)

    return {
        "experiment": name,
        "mean_c_index": np.mean(scores),
        "fold_sd": np.std(scores, ddof=1),
        "worst_fold": min(scores),
        **{
            f"fold_{i}": score
            for i, score in enumerate(scores)
        }
    }


results = []

# Individual model benchmarks
for name, column in MODELS.items():
    results.append(evaluate(name, df[column]))

baseline = results[0]["mean_c_index"]

# Fixed-weight exploratory ensembles
experiments = {
    "ElasticNet_CatBoost_50_50": {
        "ElasticNet": 0.5,
        "CatBoost": 0.5,
    },
    "ElasticNet_RSF_50_50": {
        "ElasticNet": 0.5,
        "RSF": 0.5,
    },
    "ElasticNet_XGBoost_50_50": {
        "ElasticNet": 0.5,
        "XGBoost": 0.5,
    },
    "CatBoost_XGBoost_50_50": {
        "CatBoost": 0.5,
        "XGBoost": 0.5,
    },
    "ElasticNet_CatBoost_RSF": {
        "ElasticNet": 0.4,
        "CatBoost": 0.4,
        "RSF": 0.2,
    },
    "All_Models_Equal": {
        "ElasticNet": 0.25,
        "CatBoost": 0.25,
        "RSF": 0.25,
        "XGBoost": 0.25,
    },
    "ElasticNet_CatBoost_Dominant": {
        "ElasticNet": 0.4,
        "CatBoost": 0.4,
        "RSF": 0.1,
        "XGBoost": 0.1,
    },
}

for name, weights in experiments.items():
    assert np.isclose(sum(weights.values()), 1.0)

    risk = pd.Series(0.0, index=df.index)

    for model, weight in weights.items():
        risk += weight * ranks[model]

    results.append(evaluate(name, risk))

report = pd.DataFrame(results)

report["delta_vs_baseline"] = (
    report["mean_c_index"] - baseline
)

report = report.sort_values(
    "mean_c_index",
    ascending=False
)

report.to_csv(
    OUTPUT / "M2_002_ensemble_results.csv",
    index=False
)

correlation = ranks.corr(method="pearson")

correlation.to_csv(
    OUTPUT / "M2_002_model_correlation.csv"
)

print("\n" + "=" * 90)
print("M2-002 SURVIVAL ENSEMBLE RESULTS")
print("=" * 90)

print(report.round(6).to_string(index=False))

print("\nMODEL RANK CORRELATION")
print(correlation.round(4).to_string())

print("\nBest exploratory configuration:")
print(report.iloc[0].to_string())

print("\nM2-002 EXPERIMENT COMPLETED")
