
import os
import pandas as pd
import numpy as np

# Main project directory
DATA_PATH = "dataset"

# Load main datasets
train = pd.read_csv(
    os.path.join(DATA_PATH, "train.csv")
)

test = pd.read_csv(
    os.path.join(DATA_PATH, "test.csv")
)

sample_submission = pd.read_csv(
    os.path.join(DATA_PATH, "sample_submission.csv")
)

# Load longitudinal and prior-treatment tables
table_names = [
    "VS",
    "ECOG",
    "ECG",
    "QS1",
    "QS2",
    "PriorMED",
    "PriorRAD",
    "PriorSUR"
]

train_tables = {}
test_tables = {}

for name in table_names:

    train_tables[name] = pd.read_csv(
        os.path.join(DATA_PATH, "train", name + ".csv")
    )

    test_tables[name] = pd.read_csv(
        os.path.join(DATA_PATH, "test", name + ".csv")
    )

print("All datasets loaded successfully!")

print("\n========== DATASET SHAPES ==========")

print("TRAIN:", train.shape)
print("TEST:", test.shape)

for name in table_names:
    print(
        name,
        "Train:", train_tables[name].shape,
        "| Test:", test_tables[name].shape
    )

print("\n========== TRAIN COLUMN INFORMATION ==========")

for column in train.columns:
    print(column, ":", train[column].dtype)

print("\n========== TEST COLUMN INFORMATION ==========")

for column in test.columns:
    print(column, ":", test[column].dtype)

for name in table_names:

    print("\n==========", name, "TRAIN COLUMNS ==========")

    print(train_tables[name].columns.tolist())

    print("\n==========", name, "TEST COLUMNS ==========")

    print(test_tables[name].columns.tolist())

print("\n========== MISSING VALUES IN TRAIN ==========")

missing_train = train.isnull().sum()

missing_train = missing_train[
    missing_train > 0
].sort_values(ascending=False)

print(missing_train)

print("\n========== MISSING VALUES IN TEST ==========")

missing_test = test.isnull().sum()

missing_test = missing_test[
    missing_test > 0
].sort_values(ascending=False)

print(missing_test)

for name in table_names:

    print("\nMissing values in", name)

    print(
        train_tables[name]
        .isnull()
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )

print("\n========== DUPLICATE RECORDS ==========")

print("Train duplicates:", train.duplicated().sum())

print("Test duplicates:", test.duplicated().sum())

for name in table_names:

    print(
        name,
        "Train duplicates:",
        train_tables[name].duplicated().sum()
    )

    print(
        name,
        "Test duplicates:",
        test_tables[name].duplicated().sum()
    )

print("\n========== PATIENT ID CHECK ==========")

print("Train missing IDs:", train["USUBJID"].isnull().sum())

print("Test missing IDs:", test["USUBJID"].isnull().sum())

print("Train unique IDs:", train["USUBJID"].nunique())

print("Test unique IDs:", test["USUBJID"].nunique())

overlap = set(train["USUBJID"]) & set(test["USUBJID"])

print("Train-Test ID overlap:", len(overlap))

for name in table_names:

    train_unknown = (
        set(train_tables[name]["USUBJID"].dropna())
        - set(train["USUBJID"])
    )

    test_unknown = (
        set(test_tables[name]["USUBJID"].dropna())
        - set(test["USUBJID"])
    )

    print(
        name,
        "Unknown train IDs:", len(train_unknown),
        "| Unknown test IDs:", len(test_unknown)
    )

print("\n========== DATA VALIDATION ==========")

# Check target values
print(
    "Invalid PROGRESS values:",
    (~train["PROGRESS"].isin([0, 1])).sum()
)

print(
    "PROGRESSDAY <= 99:",
    (train["PROGRESSDAY"] <= 99).sum()
)

# Check age groups
print(
    "Invalid AGEGROUP values:",
    (~train["AGEGROUP"].isin([1, 2, 3, 4, 5])).sum()
)

# Check ECOG scores
if "ECOG" in train_tables["ECOG"].columns:

    print(
        "Invalid ECOG values:",
        (~train_tables["ECOG"]["ECOG"].isin(
            [0, 1, 2, 3, 4]
        )).sum()
    )

# Check assessment days
day_columns = {
    "VS": "VSTESTDAY",
    "ECOG": "ECOGDAY",
    "ECG": "ECGDAY",
    "QS1": "QSDAY",
    "QS2": "QSDAY"
}

for name, day_column in day_columns.items():

    df = train_tables[name]

    invalid_days = (
        (df[day_column] > 99) |
        (df[day_column].isna())
    )

    print(
        name,
        "Invalid assessment days:",
        invalid_days.sum()
    )

print("\n========== NUMERICAL DATA SUMMARY ==========")

print(train.describe().T)

print("\n========== CATEGORICAL DATA SUMMARY ==========")

print(train.describe(include="object").T)

for name in table_names:

    print("\n==========", name, "STATISTICS ==========")

    print(train_tables[name].describe().T)

# ==========================================
#        CLEAN AND SAVE DATASETS
# ==========================================

import os

OUTPUT_PATH = "cleaned_data"

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/train", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/test", exist_ok=True)

# Cleaning function
def clean_dataset(df):

    df = df.copy()

    # Remove spaces from column names
    df.columns = df.columns.str.strip()

    # Standardize patient IDs
    if "USUBJID" in df.columns:
        df["USUBJID"] = (
            df["USUBJID"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    return df


# Clean main datasets
clean_train = clean_dataset(train)
clean_test = clean_dataset(test)

clean_sample = clean_dataset(sample_submission)

# Save main datasets
clean_train.to_csv(
    f"{OUTPUT_PATH}/train.csv",
    index=False
)

clean_test.to_csv(
    f"{OUTPUT_PATH}/test.csv",
    index=False
)

clean_sample.to_csv(
    f"{OUTPUT_PATH}/sample_submission.csv",
    index=False
)

# Clean and save additional tables
for name in table_names:

    clean_train_table = clean_dataset(
        train_tables[name]
    )

    clean_test_table = clean_dataset(
        test_tables[name]
    )

    clean_train_table.to_csv(
        f"{OUTPUT_PATH}/train/{name}.csv",
        index=False
    )

    clean_test_table.to_csv(
        f"{OUTPUT_PATH}/test/{name}.csv",
        index=False
    )

print("\nAll cleaned datasets saved successfully!")

# ==========================================
#        MISSING VALUE REPORT
# ==========================================

missing_reports = []

all_datasets = {
    "train": clean_train,
    "test": clean_test
}

for name in table_names:

    all_datasets[f"train_{name}"] = train_tables[name]
    all_datasets[f"test_{name}"] = test_tables[name]

for dataset_name, df in all_datasets.items():

    for column in df.columns:

        missing_count = df[column].isnull().sum()

        missing_percentage = (
            missing_count / len(df) * 100
            if len(df) > 0 else 0
        )

        missing_reports.append({
            "Dataset": dataset_name,
            "Column": column,
            "Missing_Count": missing_count,
            "Missing_Percentage": round(
                missing_percentage, 2
            )
        })

missing_report = pd.DataFrame(missing_reports)

missing_report.to_csv(
    f"{OUTPUT_PATH}/missing_value_report.csv",
    index=False
)

print("\nMissing value report generated!")

print("\n========== FINAL DATASET VERIFICATION ==========")

print("Clean training shape:", clean_train.shape)
print("Clean testing shape:", clean_test.shape)

print("\nTraining missing values:",
      clean_train.isnull().sum().sum())

print("Testing missing values:",
      clean_test.isnull().sum().sum())

print("\nTraining duplicate rows:",
      clean_train.duplicated().sum())

print("Testing duplicate rows:",
      clean_test.duplicated().sum())

print("\nCleaned files are stored in:", OUTPUT_PATH)

print("\nDATA CLEANING COMPLETED!")
