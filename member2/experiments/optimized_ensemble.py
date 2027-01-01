from pathlib import Path

import numpy as np
import pandas as pd

from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

df = pd.read_csv(
    OUTPUT / "M2_003_oof_predictions.csv",
    dtype={"USUBJID": str}
)

models = {
    "ElasticNet": "oof_elastic_a20.0_l10.8",
    "CatBoostOld": "oof_catboost_aft",
    "CatBoostNew": "oof_catboost_optimized",
    "RSF": "oof_rsf_config1",
    "XGBoost": "oof_xgboost_aft"
}

assert df["USUBJID"].is_unique
assert np.isfinite(
    df[list(models.values())]
).all().all()

ranks = pd.DataFrame(index=df.index)

for name, col in models.items():
    ranks[name] = df.groupby("fold")[col].rank(
        method="average",
        pct=True
    )

experiments = {
    "Previous_Ensemble": {
        "ElasticNet": 0.4,
        "CatBoostOld": 0.4,
        "RSF": 0.1,
        "XGBoost": 0.1
    },
    "Optimized_Ensemble": {
        "ElasticNet": 0.4,
        "CatBoostNew": 0.4,
        "RSF": 0.1,
        "XGBoost": 0.1
    },
    "Optimized_CatBoost_ElasticNet": {
        "ElasticNet": 0.5,
        "CatBoostNew": 0.5
    },
    "Both_CatBoost_Models": {
        "ElasticNet": 0.4,
        "CatBoostOld": 0.2,
        "CatBoostNew": 0.2,
        "RSF": 0.1,
        "XGBoost": 0.1
    }
}

results = []

for name, weights in experiments.items():

    assert np.isclose(sum(weights.values()), 1.0)

    risk = sum(
        ranks[model] * weight
        for model, weight in weights.items()
    )

    scores = []

    for fold in sorted(df["fold"].unique()):

        mask = df["fold"] == fold

        value = concordance_index(
            df.loc[mask, "followup_days_after_day99"],
            -risk.loc[mask],
            df.loc[mask, "event"]
        )

        scores.append(value)

    results.append({
        "experiment": name,
        "mean_c_index": np.mean(scores),
        "fold_sd": np.std(scores, ddof=1),
        "worst_fold": min(scores),
        **{
            f"fold_{i}": s
            for i, s in enumerate(scores)
        }
    })

report = pd.DataFrame(results)

baseline = report.loc[
    report["experiment"] == "Previous_Ensemble",
    "mean_c_index"
].iloc[0]

report["delta_vs_previous"] = (
    report["mean_c_index"] - baseline
)

report = report.sort_values(
    "mean_c_index",
    ascending=False
)

report.to_csv(
    OUTPUT / "M2_003_ensemble_comparison.csv",
    index=False
)

print(report.round(6).to_string(index=False))

print("\nOPTIMIZED ENSEMBLE COMPARISON COMPLETE")
