"""
data_register.py - Job 1 of the pipeline (Data Registration)

Purpose: act as a lightweight "data registration gate". The dataset lives inside
the GitHub repo (tourism_project/data/), so registering it means proving that the
file is present, readable and has the schema the downstream jobs expect.
If any check fails, the script raises an error -> the GitHub Actions job fails ->
data prep and training never run on a bad file (fail fast, fail early).
"""
import sys
import pandas as pd

RAW_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# The schema contract: every column the brief's data dictionary promises.
# Kept explicit (not inferred) so that a silent upstream schema change is caught here.
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

# ---- 1. Load the raw dataset from the repository data folder ----
df = pd.read_csv(RAW_PATH)

# ---- 2. Validate the schema: all expected columns must be present ----
missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
if missing:
    raise ValueError(f"Registration failed - dataset is missing expected columns: {missing}")

# Extra columns are reported but not fatal (e.g. a leftover index column);
# the data preparation step decides what to drop.
extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

# ---- 3. Validate the target: it must be binary 0/1 with no missing labels ----
if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError(f"Registration failed - '{TARGET}' must be binary (0/1) with no missing values.")

# ---- 4. Print a registration summary (this becomes the audit trail in the Actions log) ----
print("=" * 60)
print("DATASET REGISTERED SUCCESSFULLY")
print("=" * 60)
print(f"Source file        : {RAW_PATH}")
print(f"Rows x Columns     : {df.shape[0]} x {df.shape[1]}")
print(f"Expected columns   : {len(EXPECTED_COLUMNS)} / {len(EXPECTED_COLUMNS)} present")
print(f"Extra columns      : {extra if extra else 'None'}")
print(f"Missing values     : {int(df.isna().sum().sum())} cells")
print(f"Duplicate rows     : {int(df.duplicated().sum())}")
print(f"Unique CustomerIDs : {df['CustomerID'].nunique()}")
print(f"\nTarget '{TARGET}' distribution:")
counts = df[TARGET].value_counts().sort_index()
for label, n in counts.items():
    print(f"  {label}: {n:>5}  ({n / len(df):.1%})")
sys.exit(0)
