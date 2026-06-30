#!/usr/bin/env python3
"""
clean_and_model_loan_data.py

Clean Loan_Data.csv per user preferences and build a classification model.

Preferences applied:
- Target: Loan_Status (categorical, mapped Y->1, N->0)
- Drop exact duplicates
- Drop rows with missing Loan_Status
- Train/test split: 80/20 stratified by Loan_Status (random_state=42)
- Outlier handling: remove rows outside IQR bounds on numeric columns of training set (factor=1.5)
- Missing values: numeric -> median; categorical -> mode
- Categorical encoding: OneHotEncoder(handle_unknown='ignore')
- Numeric scaling: RobustScaler
- Models tried: LogisticRegression and RandomForest (RandomizedSearchCV)
- Model selection: chosen by CV ROC AUC
- Saves cleaned CSVs and final pipeline and evaluation plots to cleaning_outputs/

Usage:
    - Place Loan_Data.csv in the same folder or update DATA_PATH variable.
    - Install dependencies (see README.md)
    - Run: python clean_and_model_loan_data.py
"""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

SEED = 42
DATA_PATH = "Loan_Data.csv"   # change if needed
TARGET = "Loan_Status"
TEST_SIZE = 0.2
IQR_FACTOR = 1.5
RANDOM_STATE = SEED
OUTPUT_DIR = "cleaning_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 1. Load and inspect
df = pd.read_csv(DATA_PATH)
n_rows_orig = df.shape[0]

report_lines = []
report_lines.append(f"Original rows: {n_rows_orig}")
report_lines.append("Initial column dtypes:\n" + str(df.dtypes))

# Drop exact duplicates
n_dup = df.duplicated().sum()
if n_dup > 0:
    df = df.drop_duplicates().reset_index(drop=True)
report_lines.append(f"Exact duplicates dropped: {n_dup}")

# Standardize Loan_Status and map to binary
df[TARGET] = df[TARGET].astype(str).str.strip()
df.loc[df[TARGET].isin(["Y","y","Yes","YES","yes"]), TARGET] = "Y"
df.loc[df[TARGET].isin(["N","n","No","NO","no"]), TARGET] = "N"
df.loc[~df[TARGET].isin(["Y","N"]), TARGET] = np.nan

# Drop rows with missing target
n_missing_target = df[TARGET].isna().sum()
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
report_lines.append(f"Rows dropped due to missing target ({TARGET}): {n_missing_target}")
report_lines.append(f"Rows after target-drop: {df.shape[0]}")

# Drop Loan_ID as an ID column
if "Loan_ID" in df.columns:
    df = df.drop(columns=["Loan_ID"])
    report_lines.append("Dropped column: Loan_ID")

# --- 2. Convert / normalize certain columns
if "Dependents" in df.columns:
    df["Dependents"] = df["Dependents"].replace("3+", 3)
    df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")

numeric_candidates = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
for col in numeric_candidates:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

for col in df.select_dtypes(include=["object"]).columns:
    if col == TARGET:
        continue
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})

missing_before = df.isna().sum().sort_values(ascending=False)
report_lines.append("Missing values before cleaning (top 20):")
report_lines.append(str(missing_before.head(20)))

# --- 3. Train/test split (stratified by target)
df[TARGET] = df[TARGET].map({"Y": 1, "N": 0}).astype(int)
X = df.drop(columns=[TARGET])
y = df[TARGET]

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

report_lines.append(f"Numeric columns detected: {numeric_cols}")
report_lines.append(f"Categorical columns detected: {categorical_cols}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
report_lines.append(f"Train/Test split: {X_train.shape[0]} train, {X_test.shape[0]} test")
report_lines.append(f"Train class balance (counts): {Counter(y_train)}")
report_lines.append(f"Test class balance (counts): {Counter(y_test)}")

# --- 4. Outlier removal on numeric features using IQR (training set only)
def remove_outliers_iqr(X_df, y_series, numeric_columns, factor=1.5):
    mask = pd.Series(True, index=X_df.index)
    removed_reasons = {}
    for col in numeric_columns:
        if col not in X_df.columns:
            continue
        col_vals = X_df[col]
        if col_vals.dropna().empty:
            continue
        q1 = col_vals.quantile(0.25)
        q3 = col_vals.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        outside = ~col_vals.between(lower, upper)
        outside = outside & col_vals.notna()
        removed_reasons[col] = int(outside.sum())
        mask &= ~outside
    X_clean = X_df.loc[mask].copy()
    y_clean = y_series.loc[mask].copy()
    return X_clean, y_clean, removed_reasons

X_train_clean, y_train_clean, removed_counts = remove_outliers_iqr(X_train, y_train, numeric_cols, factor=IQR_FACTOR)
n_removed_outliers = X_train.shape[0] - X_train_clean.shape[0]
report_lines.append("Outlier removal counts per numeric column (training set):")
report_lines.append(str(removed_counts))
report_lines.append(f"Total training rows removed by IQR outlier removal: {n_removed_outliers}")
report_lines.append(f"Train rows after outlier removal: {X_train_clean.shape[0]}")

if n_removed_outliers > X_train.shape[0] * 0.2:
    report_lines.append("WARNING: More than 20% of training rows were removed by IQR outlier removal.")

# --- 5. Imputation (fit on cleaned training set)
num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent") if categorical_cols else None

if numeric_cols:
    num_imputer.fit(X_train_clean[numeric_cols])
if categorical_cols and cat_imputer is not None:
    cat_imputer.fit(X_train_clean[categorical_cols])

X_train_imp = X_train_clean.copy()
X_test_imp = X_test.copy()

if numeric_cols:
    X_train_imp[numeric_cols] = num_imputer.transform(X_train_imp[numeric_cols])
    X_test_imp[numeric_cols] = num_imputer.transform(X_test_imp[numeric_cols])

if categorical_cols and cat_imputer is not None:
    X_train_imp[categorical_cols] = cat_imputer.transform(X_train_imp[categorical_cols])
    X_test_imp[categorical_cols] = cat_imputer.transform(X_test_imp[categorical_cols])

# --- 6. Preprocessing pipelines
numeric_pipeline = Pipeline([("scaler", RobustScaler())])
categorical_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))]) if categorical_cols else None

transformers = []
if numeric_cols:
    transformers.append(("num", numeric_pipeline, numeric_cols))
if categorical_cols:
    transformers.append(("cat", categorical_pipeline, categorical_cols))

preprocessor = ColumnTransformer(transformers, remainder="drop")
preprocessor.fit(X_train_imp)

X_train_final = preprocessor.transform(X_train_imp)
X_test_final = preprocessor.transform(X_test_imp)

# Feature names for interpretation
feature_names = []
feature_names += numeric_cols
if categorical_cols:
    ohe = preprocessor.named_transformers_.get("cat")
    if ohe is not None:
        try:
            cat_feature_names = ohe.named_steps["onehot"].get_feature_names_out(categorical_cols)
        except Exception:
            cat_feature_names = ohe.named_steps["onehot"].get_feature_names(categorical_cols)
        feature_names += list(cat_feature_names)

# --- 7. Save cleaned CSVs (imputed)
train_out = X_train_imp.copy()
train_out[TARGET] = y_train_clean
test_out = X_test_imp.copy()
test_out[TARGET] = y_test

train_out.to_csv(os.path.join(OUTPUT_DIR, "cleaned_train.csv"), index=False)
test_out.to_csv(os.path.join(OUTPUT_DIR, "cleaned_test.csv"), index=False)
report_lines.append(f"Saved cleaned_train.csv and cleaned_test.csv to {OUTPUT_DIR}/")

# --- 8. Modeling: Logistic Regression and RandomForest (pipeline)
pipe_lr = Pipeline([("preproc", preprocessor), ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))])
lr_cv_scores = cross_val_score(pipe_lr, X_train_imp, y_train_clean, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1)
report_lines.append(f"LogisticRegression pipeline CV ROC AUC mean={lr_cv_scores.mean():.4f} std={lr_cv_scores.std():.4f}")

pipe_rf = Pipeline([("preproc", preprocessor), ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
rand_search = RandomizedSearchCV(
    pipe_rf,
    param_distributions={
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10],
        "model__max_features": ["sqrt", "auto", 0.5]
    },
    n_iter=20, scoring="roc_auc", cv=3, random_state=RANDOM_STATE, n_jobs=-1
)
rand_search.fit(X_train_imp, y_train_clean)
best_rf = rand_search.best_estimator_
report_lines.append(f"RandomForest best params: {rand_search.best_params_}")
report_lines.append(f"RandomForest best CV ROC AUC: {rand_search.best_score_:.4f}")

rf_cv_scores = cross_val_score(best_rf, X_train_imp, y_train_clean, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1)
report_lines.append(f"RandomForest pipeline CV ROC AUC mean={rf_cv_scores.mean():.4f} std={rf_cv_scores.std():.4f}")

# Choose final model
if rf_cv_scores.mean() >= lr_cv_scores.mean():
    final_pipeline = best_rf
    chosen = "RandomForest"
else:
    final_pipeline = pipe_lr.fit(X_train_imp, y_train_clean)
    chosen = "LogisticRegression"
report_lines.append(f"Chosen final model: {chosen}")

final_pipeline.fit(X_train_imp, y_train_clean)

# --- 9. Evaluate on test set
y_pred = final_pipeline.predict(X_test_imp)
y_proba = final_pipeline.predict_proba(X_test_imp)[:, 1] if hasattr(final_pipeline, "predict_proba") else None

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

report_lines.append("Test set evaluation:")
report_lines.append(f"Accuracy: {acc:.4f}")
report_lines.append(f"Precision: {prec:.4f}")
report_lines.append(f"Recall: {rec:.4f}")
report_lines.append(f"F1: {f1:.4f}")
report_lines.append(f"ROC AUC: {roc_auc:.4f}" if roc_auc is not None else "ROC AUC: unavailable")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (test)")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()

if y_proba is not None:
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (test)")
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"))
    plt.close()

# Feature importances / coefficients
feat_imp_lines = []
model_obj = final_pipeline.named_steps["model"] if isinstance(final_pipeline, Pipeline) else final_pipeline
if hasattr(model_obj, "feature_importances_"):
    importances = model_obj.feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(20)
    feat_imp_lines.append("Top feature importances (RandomForest):")
    feat_imp_lines.append(str(fi))
elif hasattr(model_obj, "coef_"):
    coefs = model_obj.coef_.ravel()
    coef_ser = pd.Series(coefs, index=feature_names).sort_values(key=abs, ascending=False).head(20)
    feat_imp_lines.append("Top coefficients (Linear model):")
    feat_imp_lines.append(str(coef_ser))
else:
    feat_imp_lines.append("No feature importance/coefficients available for chosen model type.")

joblib.dump(final_pipeline, os.path.join(OUTPUT_DIR, "final_model_pipeline.joblib"))
report_lines.append(f"Final pipeline saved to {OUTPUT_DIR}/final_model_pipeline.joblib")
report_lines += feat_imp_lines

with open(os.path.join(OUTPUT_DIR, "cleaning_report.txt"), "w") as f:
    f.write("\n".join(report_lines))

print("Cleaning and modeling complete. Outputs are in the folder:", OUTPUT_DIR)
for r in report_lines:
    print(r)