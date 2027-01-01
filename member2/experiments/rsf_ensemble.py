from pathlib import Path

import numpy as np
import pandas as pd

from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"

df = pd.read_csv(
    OUTPUT / "M2_005_oof_predictions.csv",
    dtype={"USUBJID": str}
)

models = {
    "EN": "oof_elastic_a20.0_l10.8",
    "CB1": "oof_catboost_aft",
    "CB2": "oof_catboost_optimized",
    "RSF1": "oof_rsf_config1",
    "RSF2": "oof_rsf_optimized",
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

for name, column in models.items():

    ranks[name] = df.groupby("fold")[column].rank(
        method="average",
        pct=True
    )

experiments = {
    "M2_004_Champion": {
        "EN": 0.40,
        "CB1": 0.20,
        "CB2": 0.20,
        "COX": 0.20
    },

    "RSF_5_Percent": {
        "EN": 0.35,
        "CB1": 0.20,
        "CB2": 0.20,
        "COX": 0.20,
        "RSF2": 0.05
    },

    "RSF_10_Percent": {
        "EN": 0.30,
        "CB1": 0.20,
        "CB2": 0.20,
        "COX": 0.20,
        "RSF2": 0.10
    },

    "RSF_20_Percent": {
        "EN": 0.30,
        "CB1": 0.15,
        "CB2": 0.15,
        "COX": 0.20,
        "RSF2": 0.20
    },

    "Dual_RSF_Ensemble": {
        "EN": 0.30,
        "CB1": 0.20,
        "CB2": 0.20,
        "COX": 0.20,
        "RSF1": 0.05,
        "RSF2": 0.05
    },

    "All_Seven_Equal": {
        name: 1 / 7 for name in models
    },

    "ElasticNet_RSF": {
        "EN": 0.50,
        "RSF2": 0.50
    },

    "Diverse_Ensemble": {
        "EN": 0.35,
        "CB1": 0.15,
        "CB2": 0.15,
        "COX": 0.20,
        "RSF2": 0.10,
        "AFT": 0.05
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

        scores.append(
            concordance_index(
                df.loc[mask, "followup_days_after_day99"],
                -risk.loc[mask],
                df.loc[mask, "event"]
            )
        )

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
    report["experiment"] == "M2_004_Champion",
    "mean_c_index"
].iloc[0]

assert np.isclose(
    baseline,
    0.6407762119132757,
    atol=0.000001,
    rtol=0
), "Previous ensemble score mismatch"

report["delta_vs_previous"] = (
    report["mean_c_index"] - baseline
)

report = report.sort_values(
    "mean_c_index",
    ascending=False
)

report.to_csv(
    OUTPUT / "M2_005_ensemble_comparison.csv",
    index=False
)

ranks.corr().to_csv(
    OUTPUT / "M2_005_model_correlation.csv"
)

print("=" * 70)
print("M2-005 ENSEMBLE RESULTS")
print("=" * 70)

print(report.round(6).to_string(index=False))

print("\nMODEL CORRELATION")
print(ranks.corr().round(4))

print("\nM2-005 ENSEMBLE COMPLETED")
print("Ensemble selection remains exploratory.")
