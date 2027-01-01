import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

from IPython.display import display

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "member2" / "outputs"
SOURCE = OUTPUT / "notebook_source.py"

assert SOURCE.exists(), "Notebook source missing"

os.chdir(OUTPUT)

source = SOURCE.read_text(encoding="utf-8-sig")

parts = re.split(
    r"(?m)^# CELL (\d+)\s*$",
    source
)

namespace = {
    "__name__": "__main__",
    "display": display
}

executed = []

for i in range(1, len(parts), 2):
    number = int(parts[i])

    if number > 5:
        break

    print(f"Executing feature pipeline cell {number}")

    exec(
        compile(parts[i+1], str(SOURCE), "exec"),
        namespace
    )

    executed.append(number)

assert 5 in executed

features = namespace["train_features"]
columns = namespace["feature_sets"]["full_engineered"]
train = namespace["train_main"]

forbidden = {
    "USUBJID",
    "PROGRESS",
    "PROGRESSDAY",
    "STUDYTYPE",
    "event",
    "fold",
    "prediction"
}

assert not set(columns).intersection(forbidden)

matrix = features[["USUBJID"] + columns].copy()

assert len(matrix) == 1146
assert matrix["USUBJID"].is_unique
assert set(matrix["USUBJID"]) == set(train["USUBJID"])

for column in columns:
    original = matrix[column]
    converted = pd.to_numeric(original, errors="coerce")

    if (original.notna() & converted.isna()).any():
        raise ValueError(f"Unexpected nonnumeric feature: {column}")

    matrix[column] = converted.replace(
        [np.inf, -np.inf], np.nan
    )

reference = pd.read_csv(
    OUTPUT / "cleaned_data" / "oof_predictions.csv",
    dtype={"USUBJID": str}
)

assert reference["USUBJID"].is_unique
assert set(matrix["USUBJID"]) == set(reference["USUBJID"])

aligned = train.set_index("USUBJID").loc[
    reference["USUBJID"]
]

assert np.array_equal(
    aligned["PROGRESS"].to_numpy(),
    reference["event"].to_numpy()
)

assert np.allclose(
    aligned["PROGRESSDAY"].to_numpy() - 99,
    reference["followup_days_after_day99"].to_numpy()
)

assert np.array_equal(
    aligned["STUDYTYPE"].to_numpy(),
    reference["STUDYTYPE"].to_numpy()
)

expected_folds = pd.Series(
    namespace["fold_assignment"],
    index=train["USUBJID"]
)

assert np.array_equal(
    expected_folds.loc[reference["USUBJID"]].to_numpy(),
    reference["fold"].to_numpy()
)

matrix.to_csv(
    OUTPUT / "patient_features.csv",
    index=False
)

print("=" * 70)
print("FEATURE EXPORT SUCCESSFUL")
print("Patients:", len(matrix))
print("Predictors:", len(columns))
print("Patient alignment: PASS")
print("Outcome alignment: PASS")
print("Fold alignment: PASS")
print("Target exclusion: PASS")
print("Saved:", OUTPUT / "patient_features.csv")
print("=" * 70)
