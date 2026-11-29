# Wellness Tourism Package – Purchase Prediction (MLOps Pipeline)

An end-to-end MLOps pipeline that trains, validates and deploys a classifier estimating whether a customer will buy a new Wellness Tourism Package. GitHub Actions automates every step from data validation to model delivery, MLflow tracks each experiment, and a Streamlit app serves the model.

**Live app:** https://tourism-wellness-predictor.streamlit.app/

---

## Business objective

A travel company wants to target its new Wellness Tourism Package more efficiently than manual selection allows. This project builds a reproducible, automated pipeline that scores customers on their likelihood of purchase, so sales effort can be focused where it is most likely to convert.

> **Scope note:** the model uses sales-interaction features (pitch duration, pitch satisfaction, number of follow-ups, product pitched). It therefore estimates purchase likelihood **after a customer has been pitched**, and supports follow-up prioritisation rather than pre-contact targeting. See [Limitations](#limitations).

---

## Pipeline architecture

```
push to main
   │
   ▼
[Job 1] Register Dataset ──► [Job 2] Data Preparation ──► [Job 3] Model Training
   schema + target checks        clean, de-duplicate,          MLflow-tracked grid search
   (fails fast on bad data)      stratified 80/20 split        validation gate (test F1 ≥ 0.60)
                                 → artifact: data-splits       model smoke test
                                                               commit model to main [skip ci]
                                                                        │
                                                                        ▼
                                                     Streamlit Community Cloud redeploys the app
```

| Job | Script | Output |
|---|---|---|
| Register Dataset | `model_building/data_register.py` | `registered-data` artifact |
| Data Preparation | `model_building/prep.py` | `data-splits` artifact (kept 7 days) |
| Model Training | `model_building/train.py` | Committed model + `mlflow-tracking` artifact (kept 30 days) |

Jobs are chained with `needs:`, so a failure stops everything downstream. The bot's model commit carries `[skip ci]` to avoid re-triggering the pipeline.

---

## Repository structure

```
.github/workflows/
└── pipeline.yml                  # GitHub Actions CI/CD workflow
tourism_project/
├── requirements.txt              # Pinned dependencies for pipeline jobs
├── data/
│   └── tourism.csv               # Registered dataset
├── model_building/
│   ├── data_register.py          # Job 1: schema and target validation
│   ├── prep.py                   # Job 2: cleaning and train/test split
│   └── train.py                  # Job 3: tuning, MLflow tracking, validation, save model
└── deployment/
    ├── app.py                    # Streamlit front end
    ├── requirements.txt          # Pinned dependencies for Streamlit Community Cloud
    └── best_tourism_model_v1.joblib  # Model committed by the pipeline
```

---

## Data preparation

- Dropped identifier columns (`Unnamed: 0`, `CustomerID`)
- Corrected `Fe Male` → `Female` (155 rows); merged `Unmarried` → `Single` (682 rows)
- Removed 117 exact duplicate rows → 4,011 rows
- Stratified 80/20 split (3,208 / 803 rows, 18 features); buyer rate 19.3% in both sets

---

## Model and evaluation

**Model:** XGBoost classifier inside a scikit-learn pipeline (`StandardScaler` for numeric features, `OneHotEncoder` for nominal categories, `OrdinalEncoder` for `Designation`). Class imbalance is handled with `scale_pos_weight` (≈ 4.18).

**Tuning:** `GridSearchCV`, 5-fold cross-validation, 32 combinations, optimised for **F1 on the buyer class**. Every combination is logged to MLflow as a nested run.

**Best parameters:** `n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, `colsample_bytree=0.6`, `reg_lambda=1` (best mean CV F1 = 0.777).

**Held-out test performance of the deployed model** (803 customers, decision threshold 0.45):

| Metric | Value |
|---|---|
| F1 (buyer class) | 0.777 |
| Recall | 0.819 |
| Precision | 0.738 |
| ROC-AUC | 0.942 |
| Accuracy | 0.909 |

Confusion matrix: 127 buyers correctly identified, 28 missed, 45 non-buyers flagged, 603 non-buyers correctly not flagged.

Accuracy is reported for completeness only. With 19.3% buyers, a model predicting "no purchase" for everyone would reach about 81% accuracy, so F1, recall and precision are the primary measures.

---

## Limitations

- **Post-pitch, not pre-contact:** `DurationOfPitch`, `NumberOfFollowups`, `PitchSatisfactionScore` and `ProductPitched` are known only during or after contact. Results should not be read as evidence of pre-contact targeting performance. A separate model trained only on pre-contact features is the recommended next step.
- **Overfitting:** train F1 0.95 vs test F1 0.78. Further regularisation is recommended.
- **Single test split:** results come from one 803-row hold-out set; repeated cross-validation would give a more robust estimate.
- **Package and designation overlap:** each designation maps to exactly one pitched package in this data, so their effects cannot be separated.
- **Sensitive attributes:** `Gender` and `MaritalStatus` are used as predictors and should be reviewed before use in targeting decisions.
- **Monitoring:** the pipeline enforces a fixed F1 floor but does not yet compare against the previously deployed model or monitor data drift.
- **Retrospective evidence:** metrics describe performance on historical data and do not by themselves show that model-guided follow-up increases conversion.

---

## Reproduce locally

Requires Python 3.11.

```bash
git clone https://github.com/Sangeetapm111/tourism-wellness-mlops.git
cd tourism-wellness-mlops
pip install -r tourism_project/requirements.txt

# Start an MLflow tracking server in a separate terminal
mlflow ui --host 0.0.0.0 --port 5000

# Run the pipeline steps in order
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
python tourism_project/model_building/train.py

# Run the app
pip install -r tourism_project/deployment/requirements.txt
streamlit run tourism_project/deployment/app.py
```

## Deploy

1. **Pipeline:** any push to `main` (or **Actions → Run workflow**) runs the three jobs and commits a validated model to `tourism_project/deployment/`. The workflow needs `contents: write` permission, which is set in `pipeline.yml`.
2. **App:** on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository with branch `main`, main file `tourism_project/deployment/app.py` and Python 3.11. The app redeploys when the pipeline commits a new model.

---

## Tech stack

Python 3.11 · pandas · scikit-learn · XGBoost · MLflow · GitHub Actions · Streamlit Community Cloud
