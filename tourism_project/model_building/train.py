"""
train.py - Job 3 of the pipeline (Model Training with Experimentation Tracking)

Purpose: tune an XGBoost classifier, log every hyperparameter combination and the
final metrics to MLflow, and save the best model into tourism_project/deployment/
so the workflow can commit it back to the repo for the Streamlit app.
Inputs: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv (downloaded from the
'data-splits' artifact produced by the data preparation job).
"""
import os
import json
import pandas as pd
import joblib
import mlflow
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score

# ---- 1. MLflow set-up ----
# In GitHub Actions the workflow starts an MLflow server on localhost:5000.
# Reading the URI from an environment variable lets the same script run unchanged
# in Colab (pointed at the ngrok tunnel) or in CI (default localhost).
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("tourism-wellness-package-training")

# ---- 2. Load the train/test splits produced by the previous job ----
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()
print(f"Loaded splits - train: {Xtrain.shape}, test: {Xtest.shape}")

# ---- 3. Feature groups ----
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
# Nominal categories (no natural order) -> one-hot encoded
categorical_features = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus",
]
# Designation has a natural seniority order -> ordinal encoded (advised in the support session)
ordinal_features = ["Designation"]
designation_order = [["Executive", "Manager", "Senior Manager", "AVP", "VP"]]

# ---- 4. Handle class imbalance ----
# Only ~19% of customers bought. scale_pos_weight = (#non-buyers / #buyers) makes each
# missed buyer cost the model as much as the whole majority class, instead of letting it
# win on accuracy by predicting "no purchase" for everyone.
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
print(f"scale_pos_weight (class weight): {class_weight:.2f}")

# ---- 5. Preprocessing + model in ONE pipeline ----
# Bundling the scaler/encoder with the model means the saved .joblib file accepts raw
# inputs - the Streamlit app never has to re-implement preprocessing (no train/serve skew).
# handle_unknown='ignore' protects the app if it ever sees an unseen category.
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
    # unknown_value=-1 keeps the app working if it ever sends an unseen designation
    (OrdinalEncoder(categories=designation_order,
                    handle_unknown="use_encoded_value", unknown_value=-1), ordinal_features),
)
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight, random_state=42, eval_metric="logloss"
)
model_pipeline = make_pipeline(preprocessor, xgb_model)

# ---- 6. Hyperparameter grid ----
# 32 combinations x 5 folds = 160 fits: wide enough to matter, small enough to finish in
# a few minutes on a free GitHub Actions runner.
# reg_lambda and colsample_bytree are included to counter the overfitting observed in
# development (train F1 far above test F1 with depth-5 trees).
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__reg_lambda": [1, 5],
}

# Decision threshold applied to predicted probabilities. 0.45 (slightly below 0.5)
# leans towards recall: missing a likely buyer costs more than one extra sales call.
CLASSIFICATION_THRESHOLD = 0.45

# ---- 7. Tune, track and evaluate ----
with mlflow.start_run(run_name="xgb_gridsearch"):
    # scoring='f1' balances precision (wasted calls) and recall (missed buyers)
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    # Log every tuned combination as a nested run -> full experiment history in MLflow
    results = grid_search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"combo_{i:02d}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    # Log the winning configuration on the parent run
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_param("classification_threshold", CLASSIFICATION_THRESHOLD)
    mlflow.log_param("scale_pos_weight", round(class_weight, 4))
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)
    print("Best params:", grid_search.best_params_)
    print(f"Best mean CV F1: {grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_

    # Evaluate on train AND test: the gap between them is the overfitting check
    train_proba = best_model.predict_proba(Xtrain)[:, 1]
    test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_train = (train_proba >= CLASSIFICATION_THRESHOLD).astype(int)
    y_pred_test = (test_proba >= CLASSIFICATION_THRESHOLD).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    print("\nTest set classification report (threshold = %.2f):" % CLASSIFICATION_THRESHOLD)
    print(classification_report(ytest, y_pred_test))

    metrics = {
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1": test_report["1"]["f1-score"],
        "test_roc_auc": roc_auc_score(ytest, test_proba),
    }
    mlflow.log_metrics(metrics)
    print("Logged metrics:", json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))

    # ---- 8. Validation gate: only a model that clears the bar is saved (and so committed) ----
    # If the gate fails, the script exits with an error -> the GitHub Actions job fails ->
    # the "Commit Trained Model" step never runs, so main keeps the last good model.
    MIN_TEST_F1 = 0.60
    mlflow.log_param("min_test_f1_gate", MIN_TEST_F1)
    if metrics["test_f1"] < MIN_TEST_F1:
        raise SystemExit(f"Model rejected: test F1 {metrics['test_f1']:.3f} < {MIN_TEST_F1}")
    print(f"Validation gate passed: test F1 {metrics['test_f1']:.3f} >= {MIN_TEST_F1}")

    # ---- 9. Save the best model next to app.py so the workflow can commit it ----
    os.makedirs("tourism_project/deployment", exist_ok=True)
    model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")  # traceability in MLflow
    print(f"Best model saved to {model_path}")
