"""Train, compare and save the heart disease model.

Run from the project root:   cd src && python -m heart_disease.train
Outputs: models/heart_attack_pipeline.pkl, models/features.pkl,
         reports/metrics.json, reports/model_comparison.csv
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import features, load_clean, target

try:                                   # xgboost is optional: skipped if not installed
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def make_logreg() -> Pipeline:
    """The model we ship: scaler + logistic regression in ONE pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(solver="liblinear", C=config.LR_C)),
    ])


def make_candidates() -> dict:
    """The four models compared in the README, with the settings chosen in the notebook."""
    rs = config.RANDOM_STATE
    knn = GridSearchCV(
        KNeighborsClassifier(), {"n_neighbors": range(1, 32)},
        cv=StratifiedKFold(5, shuffle=True, random_state=rs),
        scoring="f1", n_jobs=-1)
    models = {
        "KNN": make_pipeline(StandardScaler(), knn),
        "Logistic Regression": make_logreg(),
        "Random Forest": RandomForestClassifier(
            max_depth=2, min_samples_split=2, n_estimators=100, random_state=rs),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=40, learning_rate=0.05, max_depth=2, min_child_weight=3,
            reg_lambda=10, colsample_bytree=1.0, subsample=1.0, random_state=rs)
    else:
        print("xgboost not installed: skipping XGBoost in the comparison")
    return models


def specificity(y_true, y_pred) -> float:
    """Share of healthy patients correctly called healthy (recall of class 0)."""
    return recall_score(y_true, y_pred, pos_label=0)


def compare_models(x: pd.DataFrame, y: pd.Series, n_repeats: int | None = None) -> pd.DataFrame:
    """Repeated stratified CV on ALL patients; every model sees identical folds."""
    n_repeats = n_repeats or config.CV_REPEATS
    cv = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=n_repeats,
                                 random_state=config.RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "specificity": make_scorer(specificity), "f1": "f1", "roc_auc": "roc_auc"}
    rows = []
    for name, model in make_candidates().items():
        s = cross_validate(model, x, y, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "Accuracy": round(s["test_accuracy"].mean() * 100, 1),
            "Precision": round(s["test_precision"].mean() * 100, 1),
            "Recall": round(s["test_recall"].mean() * 100, 1),
            "Specificity": round(s["test_specificity"].mean() * 100, 1),
            "F1": round(s["test_f1"].mean() * 100, 1),
            "F1 spread +/-": round(s["test_f1"].std() * 100, 1),
            "ROC-AUC": round(s["test_roc_auc"].mean(), 3),
        })
    return pd.DataFrame(rows)


def holdout_metrics(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Metrics on the untouched test patients (disease = positive class)."""
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": round(accuracy_score(y_test, pred) * 100, 2),
        "precision": round(precision_score(y_test, pred) * 100, 2),
        "recall": round(recall_score(y_test, pred) * 100, 2),
        "specificity": round(float(tn / (tn + fp)) * 100, 2),
        "f1": round(f1_score(y_test, pred) * 100, 2),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
        "prob_min": round(float(proba.min()), 3),
        "prob_max": round(float(proba.max()), 3),
    }


def main() -> None:
    df = load_clean()
    x, y = features(df), target(df)
    print(f"{len(df)} patients, {int(y.sum())} with disease")

    # 1) Fair model comparison with repeated CV on all patients
    table = compare_models(x, y)
    print("\nRepeated CV comparison:\n", table.to_string(index=False))

    # 2) Split, fit the chosen model on the training part, test on the held-out part
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    model = make_logreg().fit(x_train, y_train)
    held = holdout_metrics(model, x_test, y_test)
    print(f"\nHeld-out test ({len(y_test)} patients):", held)

    # 3) Save everything
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(list(x.columns), config.FEATURES_PATH)
    table.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    with open(config.REPORTS_DIR / "metrics.json", "w") as f:
        json.dump({"n_patients": len(df), "n_train": len(y_train), "n_test": len(y_test),
                   "model": f"StandardScaler + LogisticRegression(C={config.LR_C})",
                   "cv_comparison": table.to_dict(orient="records"),
                   "holdout": held}, f, indent=2)
    print(f"\nSaved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
