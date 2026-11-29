"""
prep.py - Job 2 of the pipeline (Data Preparation)

Purpose: turn the registered raw file into clean, model-ready train/test splits.
Every cleaning rule below is deliberate and printed, so the GitHub Actions log
doubles as a record of exactly what was changed and why.
Outputs (repo root): Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv
-> uploaded by the workflow as the 'data-splits' artifact for the training job.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# ---- 1. Load the dataset directly from the repository data folder ----
df = pd.read_csv(RAW_PATH)
print(f"Loaded {RAW_PATH}: {df.shape[0]} rows x {df.shape[1]} columns")

# ---- 2. Remove unnecessary columns ----
# 'Unnamed: 0' is a leftover pandas index and 'CustomerID' is a unique identifier.
# Neither carries behavioural signal; keeping IDs invites the model to memorise rows.
drop_cols = [c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns]
df = df.drop(columns=drop_cols)
print(f"Dropped identifier columns: {drop_cols}")

# ---- 3. Standardise text categories ----
# Strip stray whitespace first so ' Male' and 'Male' are not treated as two levels.
obj_cols = df.select_dtypes(include="object").columns
df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())

# 'Fe Male' is a data-entry error for 'Female' (a gender variable has two levels in the
# data dictionary). Left as-is it would split one group into two and dilute the signal.
n_fix = int((df["Gender"] == "Fe Male").sum())
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
print(f"Corrected Gender 'Fe Male' -> 'Female': {n_fix} rows")

# 'Single' and 'Unmarried' both describe customers who are not married. As advised in the
# project support session, they are merged into one level so the group is larger and cleaner.
n_merge = int((df["MaritalStatus"] == "Unmarried").sum())
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
print(f"Merged MaritalStatus 'Unmarried' -> 'Single': {n_merge} rows")

# ---- 4. Remove exact duplicate records ----
# Once IDs are removed, identical rows add no information and, if they fall on both
# sides of the split, leak test rows into training and inflate test scores.
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed exact duplicate rows: {n_dup}  ->  {df.shape[0]} rows remain")

# ---- 5. Guard rail: no missing values should reach the model ----
n_missing = int(df.isna().sum().sum())
if n_missing:
    # Median for numeric / mode for categorical is a safe default for a tree model.
    for col in df.columns:
        if df[col].isna().any():
            fill = df[col].median() if df[col].dtype != "object" else df[col].mode()[0]
            df[col] = df[col].fillna(fill)
    print(f"Imputed {n_missing} missing cells (median / mode)")
else:
    print("Missing values: none - no imputation required")

# Outliers (e.g. DurationOfPitch = 127, NumberOfTrips = 22, MonthlyIncome = 1,000 / 98,678)
# are deliberately retained: they are plausible values, and tree-based ensembles split on
# thresholds, so extreme values do not distort the fit the way they would in linear models.

# ---- 6. Separate features and target ----
X = df.drop(columns=[TARGET])
y = df[TARGET]

# ---- 7. Train / test split ----
# stratify=y keeps the ~19% buyer rate identical in both splits, so the test set is a
# fair miniature of production. random_state fixes the split for reproducible runs.
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- 8. Save the splits locally (the workflow uploads them as an artifact) ----
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"\nTrain: {Xtrain.shape[0]} rows | Test: {Xtest.shape[0]} rows | Features: {Xtrain.shape[1]}")
print(f"Buyer rate - train: {ytrain.mean():.1%} | test: {ytest.mean():.1%}")
print("Data preparation complete: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv written.")
