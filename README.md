# Wellness Tourism Package — Purchase Prediction (MLOps Pipeline)

An end-to-end MLOps project that trains, validates, and deploys a classifier to estimate whether a customer will purchase a wellness tourism package. GitHub Actions runs the pipeline, MLflow records the training experiments, and Streamlit serves the model.

**Demo:** [Wellness Tourism Package Predictor](https://tourism-wellness-predictor.streamlit.app/)

## Business objective

The project brief asks whether a travel company can predict purchase before contacting a customer. The implemented model uses sales-interaction inputs, including the package pitched, pitch duration, pitch satisfaction, and the number of follow-ups already completed.

**Intended use:** Estimate purchase likelihood once all required inputs are available, to help prioritise further follow-up. The model has not been validated for deciding whom to contact first.

## Pipeline architecture

```mermaid
flowchart TD
    A["Push to main or manual run"] --> B["Register dataset"]
    B --> C["Clean and split data"]
    C -->|"Train and test artifacts"| D["Tune model and log runs in MLflow"]
    D --> E["Check held-out F1 and smoke-test saved model"]
    E -->|"Both checks pass"| F["Commit model to main"]
    F --> G["Serve model in Streamlit"]
```

| Job | Script | Output |
|---|---|---|
| Register Dataset | `model_building/data_register.py` | Schema and target checks, dataset summary, and `registered-data` artifact |
| Data Preparation | `model_building/prep.py` | Stratified train and test splits in the `data-splits` artifact (7 days) |
| Model Training | `model_building/train.py` | Saved model if validation passes, and `mlflow-tracking` artifact (30 days) |

The jobs run in sequence. The workflow publishes a model only if held-out buyer-class F1 is at least **0.60** and the saved model can be reloaded and used to score sample rows. Model commits include `[skip ci]` to avoid retriggering the training workflow.

## Repository structure

```text
tourism-wellness-mlops/
├── .github/workflows/
│   └── pipeline.yml
├── tourism_project/
│   ├── data/
│   │   └── tourism.csv
│   ├── deployment/
│   │   ├── app.py
│   │   ├── best_tourism_model_v1.joblib
│   │   └── requirements.txt
│   ├── model_building/
│   │   ├── data_register.py
│   │   ├── prep.py
│   │   └── train.py
│   └── requirements.txt
└── README.md
```

## Data preparation

- Dropped the identifier columns `Unnamed: 0` and `CustomerID`.
- Corrected `Fe Male` to `Female` in 155 rows and merged `Unmarried` into `Single` in 682 rows.
- Removed 117 exact duplicate rows before splitting, leaving 4,011 rows.
- Created a stratified 80/20 split: 3,208 training rows and 803 test rows, with 18 features and a 19.3% buyer rate in both sets.

## Model and evaluation

The model is an **XGBoost classifier** in a scikit-learn pipeline. The pipeline scales numeric features, one-hot encodes nominal categories, and ordinal-encodes `Designation`. XGBoost uses `scale_pos_weight` (approximately 4.18) to account for class imbalance.

`GridSearchCV` evaluated 32 parameter combinations using five-fold cross-validation and buyer-class F1. Each combination was logged as a nested MLflow run. The deployed configuration used `n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, `colsample_bytree=0.6`, and `reg_lambda=1`. Its mean cross-validation F1 was **0.777**.

**Deployed model, held-out test set:** 803 customers, classification threshold **0.45**.

| Metric | Value |
|---|---:|
| F1 — buyer class | 0.777 |
| Recall — buyer class | 0.819 |
| Precision — buyer class | 0.738 |
| ROC-AUC | 0.942 |
| Accuracy | 0.909 |

The model correctly flagged 127 buyers, missed 28 buyers, flagged 45 non-buyers, and correctly left 603 non-buyers unflagged. Of the 172 customers flagged, 73.8% purchased in the historical test set, compared with 19.3% across the full test set. This does not show that using the model would increase conversion.

Predicting “no purchase” for everyone would achieve about 81% accuracy while finding no buyers. Buyer-class F1, recall, and precision therefore provide more useful measures for this task.

## Limitations

- **Feature timing:** Some inputs are available only during or after customer contact. A separate model using only information available before contact is needed to evaluate first-contact prioritisation.
- **Generalisation:** Training F1 was approximately 0.95 versus 0.78 on one held-out test set. Further regularisation and evaluation on a separate campaign cohort would help assess how well the model generalises.
- **Package and designation overlap:** Each designation corresponds to one pitched package and vice versa in this dataset. The observed purchase-rate differences cannot be attributed to the package alone.
- **Predictor suitability:** Review whether `Gender` and `MaritalStatus` should be used in targeting and assess performance across relevant customer groups before operational use.
- **Model monitoring:** The workflow checks a fixed F1 floor. It does not compare the candidate with the deployed model or monitor data drift.

## Reproduce locally

Requires Python 3.11 and authorised access to the coursework dataset at `tourism_project/data/tourism.csv`. The commands below use Bash or Zsh.

**Terminal 1 — set up the environment and leave MLflow running:**

```bash
git clone https://github.com/Sangeetapm111/tourism-wellness-mlops.git
cd tourism-wellness-mlops
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r tourism_project/requirements.txt
mlflow ui --host 127.0.0.1 --port 5000
```

**Terminal 2 — from the repository root, run the project scripts and start the app:**

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

python tourism_project/model_building/data_register.py &&
python tourism_project/model_building/prep.py &&
python tourism_project/model_building/train.py &&
python -m pip install -r tourism_project/deployment/requirements.txt &&
python -m streamlit run tourism_project/deployment/app.py
```

## Deploy

1. **GitHub Actions:** Push to `main` or select **Run workflow** under **Actions**. The workflow uses `contents: write` to commit the saved model to `tourism_project/deployment/`, but only after both model checks pass.
2. **Streamlit Community Cloud:** Connect the repository, select branch `main`, set the entry point to `tourism_project/deployment/app.py`, and use Python 3.11 to match the training environment. After a successful workflow run, confirm that the app loads the updated model and returns a prediction.

## Tech stack

Python 3.11 · pandas · scikit-learn · XGBoost · MLflow · GitHub Actions · Streamlit Community CloudCloud
