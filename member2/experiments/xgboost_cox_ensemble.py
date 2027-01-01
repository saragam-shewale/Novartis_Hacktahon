from pathlib import Path

import numpy as np
import pandas as pd

from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

df = pd.read_csv(
    OUTPUT / "M2_004_oof_predictions.csv",
    dtype={"USUBJID": str}
)

models = {
    "EN": "oof_elastic_a20.0_l10.8",
    "CB1": "oof_catboost_aft",
    "CB2": "oof_catboost_optimized",
    "RSF": "oof_rsf_config1",
    "AFT": "oof_xgboost_aft",
    "COX": "oof_xgboost_cox"
}

assert len(df) == 1146
assert df["USUBJID"].is_unique
assert set(df["fold"]) == set(range(5))
assert set(df["STUDYTYPE"]) == {2}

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
    "M2_003_Champion": {
        "EN": 0.40,
        "CB1": 0.20,
        "CB2": 0.20,
        "RSF": 0.10,
        "AFT": 0.10
    },

    "All_Six_Equal": {
        name: 1 / 6 for name in models
    },

    "Balanced_Six": {
        "EN": 0.30,
        "CB1": 0.20,
        "CB2": 0.20,
        "RSF": 0.10,
        "AFT": 0.10,
        "COX": 0.10
    },

    "Cox_Heavy": {
        "EN": 0.35,
        "CB1": 0.15,
        "CB2": 0.15,
        "RSF": 0.10,
        "AFT": 0.05,
        "COX": 0.20
    },

    "Replace_AFT_With_Cox": {
        "EN": 0.40,
        "CB1": 0.20,
        "CB2": 0.20,
        "RSF": 0.10,
        "COX": 0.10
    },

    "ElasticNet_Cox": {
        "EN": 0.50,
        "COX": 0.50
    },

    "ElasticNet_CatBoost_Cox": {
        "EN": 0.40,
        "CB1": 0.20,
        "CB2": 0.20,
        "COX": 0.20
    },

    "Boosting_Ensemble": {
        "CB1": 0.25,
        "CB2": 0.25,
        "AFT": 0.25,
        "COX": 0.25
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
    report["experiment"] == "M2_003_Champion",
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
    OUTPUT / "M2_004_ensemble_comparison.csv",
    index=False
)

ranks.corr().to_csv(
    OUTPUT / "M2_004_model_correlation.csv"
)

print("=" * 70)
print("M2-004 ADVANCED ENSEMBLE RESULTS")
print("=" * 70)

print(report.round(6).to_string(index=False))

print("\nMODEL CORRELATION")
print(ranks.corr().round(4))

print("\nM2-004 ENSEMBLE COMPLETED")
print("Note: Ensemble selection remains exploratory.")
