"""Latih, bandingkan, evaluasi, dan simpan pipeline Titanic."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Survived"
RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("preprocessing", make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessing", make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ]),
    }


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    if TARGET not in data or set(data[TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("Dataset harus memiliki target Survived berlabel 0 dan 1.")
    X, y = data[FEATURES].copy(), data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    result_rows, detail = [], {}
    fitted = {}

    for name, pipeline in build_models().items():
        cv_f1 = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=1
        )
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]

        scores = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "recall": float(recall_score(y_test, prediction, zero_division=0)),
            "f1": float(f1_score(y_test, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probability)),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
        }

        result_rows.append({"model": name, **scores})
        detail[name] = {
            **scores,
            "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
            "classification_report": classification_report(
                y_test, prediction, output_dict=True, zero_division=0
            ),
        }
        fitted[name] = pipeline

    # Pilih model berdasarkan rata-rata CV F1 pada data training.
    # Holdout test hanya digunakan untuk evaluasi performa akhir.
    best_name = max(
        result_rows,
        key=lambda row: row["cv_f1_mean"]
    )["model"]

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    artifact = {
        "pipeline": fitted[best_name],
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": detail[best_name],
    }

    joblib.dump(artifact, MODELS_DIR / "model.joblib")
    pd.DataFrame(result_rows).to_csv(
        REPORTS_DIR / "model_comparison.csv", index=False
    )

    summary = {
        "dataset": "Kaggle Titanic competition train.csv",
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "features": FEATURES,
        "target": TARGET,
        "split": {
            "test_size": 0.2,
            "stratified": True,
            "random_state": RANDOM_STATE,
        },
        "selection_rule": (
            "highest mean 5-fold stratified cross-validation F1 "
            "on training data"
        ),
        "best_model": best_name,
        "results": detail,
    }

    (REPORTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(pd.DataFrame(result_rows).to_string(index=False))
    print(f"Model terbaik: {best_name}")


if __name__ == "__main__":
    main()
